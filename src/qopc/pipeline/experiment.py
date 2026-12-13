r"""The cross-validated experiment: backbone -> embeddings -> PCA -> heads -> fusion -> report.

For every split (repetition x fold) and every view:

1. train the backbone (ViT or Wave-ViT) on the training part, early-stopped on the
   validation part; a fixed transform (``haar``) is not trained;
2. score the backbone itself (model named after it, e.g. ``vit`` or ``wavevit``: its
   own linear head);
3. extract embeddings ([CLS] token or global average) for train / val / test;
4. for every head configuration: fit ``StandardScaler`` (+ ``PCA(k)``) on the
   training embeddings, train the head on train (early stopping on val), and
   predict val and test;
5. after all views: fuse the per-plane predictions of each model with every late
   fusion rule (weights and stacking fitted on validation predictions only).

Outputs in ``<output_dir>/<name>_<timestamp>/``:

``metrics.csv``           one row per repetition x fold x view x model;
``predictions.csv.gz``    every validation and test probability (re-analysis, fusion);
``splits.csv``            the exact partition of every fold;
``embeddings/``           embeddings of the first fold (``artifacts.save_embeddings: first_fold``,
                          used by ``qopc verify``) or of every split and view (``all``,
                          ``r<r>f<f>_<view>.npz`` with indices; ``qopc fit-heads`` reuses them);
``split_overlap.csv``     test samples whose group also occurs in train/val, per split;
``config_resolved.yaml``  the configuration actually used; ``environment.json``;
``report/``               summaries, paired comparisons, LaTeX tables, figures.
"""
from __future__ import annotations

import json
import logging
import platform
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from ..data import check_split, load_dataset, make_splits, shared_groups
from ..evaluation import FUSION_RULES, binary_metrics, fuse, write_report
from ..models import backbone_spec, build_backbone, build_head, count_parameters, embed_dim_of
from ..training import FeaturePipeline, FitConfig, extract_embeddings, fit, predict_proba, seed_everything

__all__ = ["expand_heads", "run_experiment"]
log = logging.getLogger("qopc")


def expand_heads(models: list[dict], embed_dim: int) -> list[dict]:
    """Turn head families (with lists of ``k`` and ``h``) into concrete configurations.

    ``k`` larger than the embedding dimension is skipped; ``h > k`` is skipped unless
    the family sets ``allow_expand: true`` (the paper's head, for its (2, 4) rows).
    Names follow ``<name>_k<k>_h<h>`` (QOPC, paper head, its MLP control),
    ``<name>_k<k>`` (linear, MLP) or ``<name>`` when no PCA is used (``pca: false``).
    """
    with_h = ("qopc", "paper", "mlp_bn")
    out = []
    for fam in models:
        base = {key: val for key, val in fam.items() if key not in ("k", "h", "name")}
        name = fam.get("name", fam["type"])
        if fam.get("pca", True) is False:
            if fam["type"] == "qopc":                     # circuit on the standardised embedding
                for h in fam.get("h", [embed_dim]):
                    if h <= embed_dim:
                        out.append({**base, "name": f"{name}_h{h}", "k": None, "h": h, "pca": False})
            else:
                out.append({**base, "name": name, "k": None, "pca": False})
            continue
        for k in fam.get("k", [embed_dim]):
            if k > embed_dim:
                continue
            if fam["type"] in with_h:
                for h in fam.get("h", [k]):
                    if h <= k or fam.get("allow_expand", False):
                        out.append({**base, "name": f"{name}_k{k}_h{h}", "k": k, "h": h})
            else:
                out.append({**base, "name": f"{name}_k{k}", "k": k})
    return out


def _device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _setup_run_dir(cfg: dict) -> Path:
    resume = cfg["experiment"].get("resume")
    if resume:                                   # continue an interrupted run in its own folder
        run = Path(resume)
        if not (run / "config_resolved.yaml").exists():
            raise FileNotFoundError(f"{run} is not a run folder (no config_resolved.yaml)")
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run = Path(cfg["experiment"]["output_dir"]) / f"{cfg['experiment']['name']}_{stamp}"
        run.mkdir(parents=True, exist_ok=False)
    handler = logging.FileHandler(run / "log.txt")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logging.getLogger("qopc").addHandler(handler)
    return run


def _environment() -> dict:
    env = {"python": platform.python_version(), "torch": torch.__version__, "platform": platform.platform(),
           "cuda": torch.cuda.is_available()}
    try:
        import sklearn

        env["sklearn"] = sklearn.__version__
    except ImportError:  # pragma: no cover
        pass
    try:
        import pennylane

        env["pennylane"] = pennylane.__version__
    except ImportError:
        env["pennylane"] = None
    return env


@torch.no_grad()
def _ms_per_sample(model, x, device) -> float:
    model.eval()
    start = time.perf_counter()
    model(x.to(device))
    return 1000.0 * (time.perf_counter() - start) / max(1, len(x))


class Checkpoints:
    """Per-split copies of the metrics and predictions, so an interrupted run can continue.

    After each split, ``checkpoints/r<r>f<f>_metrics.csv``, ``..._predictions.csv.gz`` and a
    ``.done`` marker are written. ``experiment.resume: <run folder>`` (``qopc run --resume``)
    restores the finished splits and computes only the others; every unit has its own seed,
    so the result is the same as that of an uninterrupted run.
    """

    def __init__(self, run: Path) -> None:
        self.dir = Path(run) / "checkpoints"
        self.dir.mkdir(exist_ok=True)

    def _paths(self, repeat: int, fold: int) -> tuple[Path, Path, Path]:
        tag = f"r{repeat}f{fold}"
        return (self.dir / f"{tag}_metrics.csv", self.dir / f"{tag}_predictions.csv.gz", self.dir / f"{tag}.done")

    def save(self, repeat: int, fold: int, metrics: list[dict], preds: list[pd.DataFrame]) -> None:
        m, p, done = self._paths(repeat, fold)
        pd.DataFrame(metrics).to_csv(m, index=False)
        (pd.concat(preds, ignore_index=True) if preds else pd.DataFrame()).to_csv(p, index=False, compression="gzip")
        done.write_text("done\n")

    def restore(self, repeat: int, fold: int, metric_rows: list, pred_rows: list) -> bool:
        m, p, done = self._paths(repeat, fold)
        if not done.exists():
            return False
        metric_rows += pd.read_csv(m).to_dict("records")
        pr = pd.read_csv(p)
        if len(pr):
            pred_rows.append(pr)
        return True


def run_experiment(cfg: dict) -> Path:
    """Run the full experiment described by ``cfg`` and return the run folder."""
    run = _setup_run_dir(cfg)
    if not cfg["experiment"].get("resume"):
        (run / "config_resolved.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    (run / "environment.json").write_text(json.dumps(_environment(), indent=2))
    device = _device(cfg["experiment"]["device"])
    seed = int(cfg["experiment"]["seed"])
    log.info("run folder %s, device %s", run, device)

    data = load_dataset(cfg["data"])
    size = int(cfg["data"].get("image_size", 32))
    views = ["image"] if data.kind == "image" else list(cfg["views"])
    images = {v: torch.from_numpy(data.images(v, size)) for v in views}
    y_all = torch.as_tensor(np.array(data.y), dtype=torch.long)

    sp = cfg["splits"]
    splits = list(make_splits(data.y, data.groups, mode=sp["mode"], n_splits=sp["n_splits"],
                              n_repeats=sp["n_repeats"], val_fraction=sp["val_fraction"],
                              test_fraction=sp.get("test_fraction", 0.147), seed=seed,
                              official=data.official_split))
    if sp.get("repeats") is not None:                 # run a subset of the repetitions (same folds)
        keep = {int(r) for r in sp["repeats"]}
        splits = [s for s in splits if s.repeat in keep]
    split_rows, overlap_rows = [], []
    for s in splits:
        check_split(s, data.groups, check_groups=bool(sp.get("check_groups", True)))
        ov = shared_groups(s, data.groups)
        overlap_rows.append({"repeat": s.repeat, "fold": s.fold, **ov})
        if ov["shared_groups"]:
            log.warning("r%df%d: %d test samples belong to %d groups that also occur in train/val",
                        s.repeat, s.fold, ov["test_in_shared_groups"], ov["shared_groups"])
        for part in ("train", "val", "test"):
            split_rows += [{"repeat": s.repeat, "fold": s.fold, "part": part, "index": int(i),
                            "id": data.ids[i], "group": data.groups[i]} for i in getattr(s, part)]
    pd.DataFrame(split_rows).to_csv(run / "splits.csv", index=False)
    pd.DataFrame(overlap_rows).to_csv(run / "split_overlap.csv", index=False)
    log.info("%d splits; %s", len(splits), ", ".join(f"{len(s.train)}/{len(s.val)}/{len(s.test)}" for s in splits[:3]))

    bb = backbone_spec(cfg)
    bb_name = bb["name"]
    vit_fit = FitConfig.from_dict(bb.get("training"))
    head_fit = FitConfig.from_dict(cfg["heads"]["training"])
    use_ln = bool(cfg["features"].get("use_layernorm", True))
    metric_rows, pred_rows = [], []

    def record(split, view, model, family, p_val, p_test, extra):
        for part, idx, p in (("val", split.val, p_val), ("test", split.test, p_test)):
            pred_rows.append(pd.DataFrame({"repeat": split.repeat, "fold": split.fold, "view": view, "model": model,
                                           "part": part, "index": idx, "y": data.y[idx], "prob": p}))
        row = {"repeat": split.repeat, "fold": split.fold, "view": view, "model": model, "family": family,
               "n_train": len(split.train), "n_val": len(split.val), "n_test": len(split.test), **extra}
        row.update(binary_metrics(data.y[split.test], p_test))
        metric_rows.append(row)

    qsvm_cfg = cfg.get("qsvm", {}) or {}
    threads = cfg["experiment"].get("threads")
    if threads:
        torch.set_num_threads(int(threads))
        log.info("torch threads: %d", int(threads))

    s0 = splits[0]
    ckpt = Checkpoints(run)
    for s in splits:
        if ckpt.restore(s.repeat, s.fold, metric_rows, pred_rows):
            log.info("r%df%d restored from checkpoint", s.repeat, s.fold)
            continue
        n_metrics, n_preds = len(metric_rows), len(pred_rows)
        split_emb = {}
        for view in views:
            x = images[view]
            tag = f"r{s.repeat}f{s.fold}:{view}"
            unit_seed = seed + 100 * s.repeat + s.fold
            seed_everything(unit_seed)
            vit = build_backbone(bb, image_height=x.shape[2], image_width=x.shape[3]).float()
            d_emb = embed_dim_of(vit)
            if getattr(vit, "trainable", True):
                vit_cfg = FitConfig(**{**vit_fit.__dict__, "seed": unit_seed})
                res = fit(vit, x[s.train], y_all[s.train], x[s.val], y_all[s.val], vit_cfg, device)
                vit_params = count_parameters(vit)
                pv, pt = predict_proba(vit, x[s.val], device), predict_proba(vit, x[s.test], device)
                record(s, view, bb_name, bb["type"], pv, pt,
                       {"head_params": 2 * d_emb + 2, "inference_params": vit_params, "train_seconds": res.seconds,
                        "best_epoch": res.best_epoch, "epochs_run": res.epochs_run,
                        "infer_ms_per_sample": _ms_per_sample(vit, x[s.test], device)})
                log.info("%s %s AUC=%.3f acc=%.3f (epoch %d of %d, %.1fs)", tag, bb_name, metric_rows[-1]["auc"],
                         metric_rows[-1]["accuracy"], res.best_epoch, res.epochs_run, res.seconds)
            else:
                vit_params = 2 * d_emb + 2                     # nothing trained; the heads carry the model
                vit.to(device)

            emb = {part: extract_embeddings(vit, x[getattr(s, part)], device, use_layernorm=use_ln)
                   for part in ("train", "val", "test")}
            save = cfg["artifacts"].get("save_embeddings")
            if save in ("first_fold", "all"):
                (run / "embeddings").mkdir(exist_ok=True)
                payload = {**{f"x_{p}": e for p, e in emb.items()}, **{f"y_{p}": data.y[getattr(s, p)] for p in emb},
                           **{f"idx_{p}": getattr(s, p) for p in emb}}
                if save == "first_fold" and s.repeat == s0.repeat and s.fold == s0.fold:
                    np.savez_compressed(run / "embeddings" / f"{view.replace('+', '-')}.npz", **payload)
                if save == "all":
                    np.savez_compressed(run / "embeddings" / f"r{s.repeat}f{s.fold}_{view.replace('+', '-')}.npz",
                                        backbone_params=vit_params - (2 * d_emb + 2), **payload)
            d = emb["train"].shape[1]
            backbone = vit_params - (2 * d + 2)          # ViT without its own linear head
            _fit_heads(expand_heads(cfg["heads"]["models"], d), emb, s, view, unit_seed, backbone, head_fit,
                       y_all, record)
            split_emb[view] = (emb, backbone)
            if qsvm_cfg.get("enabled") and view in qsvm_cfg.get("views", views):
                _fit_qsvm(qsvm_cfg, x, s, view, unit_seed, data, record, emb=emb)
            log.info("%s heads done", tag)
        _embedding_fusion(cfg, s, split_emb, seed + 100 * s.repeat + s.fold, head_fit, y_all, record)
        _late_fusion(cfg, s, data, pred_rows, metric_rows)
        ckpt.save(s.repeat, s.fold, metric_rows[n_metrics:], pred_rows[n_preds:])
        pd.DataFrame(metric_rows).to_csv(run / "metrics.csv", index=False)

    pd.concat(pred_rows, ignore_index=True).to_csv(run / "predictions.csv.gz", index=False, compression="gzip")
    pd.DataFrame(metric_rows).to_csv(run / "metrics.csv", index=False)
    write_report(run, reference=cfg["statistics"]["reference"], margins=cfg["statistics"].get("margins"))
    log.info("finished: %s", run)
    return run


def _fit_heads(specs, emb, split, view, unit_seed, backbone, head_fit, y_all, record) -> None:
    """Fit every head of ``specs`` on embeddings ``emb`` (dict train/val/test) and record it."""
    d = emb["train"].shape[1]
    for spec in specs:
        k = spec["k"]
        fp = FeaturePipeline(k, seed=unit_seed, post=spec.get("features", "none"),
                             standardize=bool(spec.get("standardize", True))).fit(emb["train"])
        z = {p: torch.from_numpy(fp.transform(e)).float() for p, e in emb.items()}
        k_eff = z["train"].shape[1]
        seed_everything(unit_seed)
        head = build_head(spec, k_eff).float()
        hres = fit(head, z["train"], y_all[split.train], z["val"], y_all[split.val],
                   FitConfig(**{**head_fit.__dict__, "seed": unit_seed}), "cpu")
        hp = count_parameters(head)
        record(split, view, spec["name"], spec["type"], predict_proba(head, z["val"]), predict_proba(head, z["test"]),
               {"k": k_eff, "h": spec.get("h"), "readout": spec.get("readout"), "head_params": hp,
                "inference_params": backbone + fp.n_constants(d) + hp,
                "pca_variance": fp.explained_variance, "train_seconds": hres.seconds,
                "best_epoch": hres.best_epoch, "infer_ms_per_sample": _ms_per_sample(head, z["test"], "cpu")})


def _embedding_fusion(cfg, split, split_emb, unit_seed, head_fit, y_all, record) -> None:
    """Intermediate fusion: concatenate the per-plane ViT embeddings and fit heads on them.

    The ViT of each plane was trained on the same training nodules, so the concatenated
    ``(N, 16 m)`` embedding uses no test information. Recorded as view ``fusion:embedding``.
    """
    ecfg = (cfg.get("fusion", {}) or {}).get("embedding") or {}
    eviews = ecfg.get("views", [])
    if len(eviews) < 2 or not all(v in split_emb for v in eviews) or not ecfg.get("models"):
        return
    emb = {p: np.concatenate([split_emb[v][0][p] for v in eviews], axis=1) for p in ("train", "val", "test")}
    backbone = sum(split_emb[v][1] for v in eviews)
    specs = expand_heads(ecfg["models"], emb["train"].shape[1])
    _fit_heads(specs, emb, split, "fusion:embedding", unit_seed, backbone, head_fit, y_all, record)
    log.info("r%df%d embedding fusion of %s done", split.repeat, split.fold, "+".join(eviews))


def _fit_qsvm(qcfg, x, split, view, unit_seed, data, record, emb=None) -> None:
    """QSVM and classical SVM baselines on image features (PCA / DCT-II) or on the
    backbone's embeddings (feature ``emb``), see :mod:`qopc.models.qsvm`."""
    from ..models.qsvm import fit_svm_family

    imgs = x[:, 0].numpy().reshape(len(x), -1) if x.ndim == 4 else x.numpy()
    shape = tuple(x.shape[2:])
    full = None
    if emb is not None:
        full = np.zeros((len(x), emb["train"].shape[1]))
        for part in ("train", "val", "test"):
            full[getattr(split, part)] = emb[part]
    for res in fit_svm_family(imgs, shape, data.y, split, qcfg, seed=unit_seed, embeddings=full):
        record(split, view, res["name"], "qsvm", res["p_val"], res["p_test"],
               {"k": res["n_components"], "head_params": res["n_params"], "inference_params": res["n_params"],
                "train_seconds": res["seconds"], "C": res["C"], "bandwidth": res["bandwidth"],
                "infer_ms_per_sample": res["infer_ms"]})
    log.info("r%df%d:%s QSVM/SVM done", split.repeat, split.fold, view)


def _late_fusion(cfg, split, data, pred_rows, metric_rows) -> None:
    """Fuse the per-plane predictions of every model for one split."""
    fviews = [v for v in cfg["fusion"].get("views", []) if v != "image"]
    if len(fviews) < 2:
        return
    preds = pd.concat([p for p in pred_rows if p["repeat"].iat[0] == split.repeat and p["fold"].iat[0] == split.fold],
                      ignore_index=True)
    preds = preds[preds["view"].isin(fviews)]
    wanted = cfg["fusion"].get("models", "all")
    for model, g in preds.groupby("model"):
        if wanted != "all" and model not in wanted:
            continue
        if g["view"].nunique() < len(fviews):
            continue
        tables = {part: g[g["part"] == part].pivot(index="index", columns="view", values="prob")[fviews]
                  for part in ("val", "test")}
        y_val = data.y[tables["val"].index.to_numpy()]
        test_idx = tables["test"].index.to_numpy()
        for rule in cfg["fusion"].get("rules", FUSION_RULES):
            p = fuse(rule, tables["test"].to_numpy(), tables["val"].to_numpy(), y_val)
            row = {"repeat": split.repeat, "fold": split.fold, "view": f"fusion:{rule}", "model": model,
                   "family": "fusion", "n_train": len(split.train), "n_val": len(split.val),
                   "n_test": len(split.test)}
            row.update(binary_metrics(data.y[test_idx], p))
            metric_rows.append(row)
