r"""Re-use finished runs: merge partial runs, and fit new heads on saved embeddings.

``merge_runs``
    One evaluation can be spread over several processes by giving each a subset of
    the repetitions (``splits.repeats``); the folds are the same as in a single run.
    This concatenates their ``metrics.csv``, ``predictions.csv.gz``, ``splits.csv`` and
    ``split_overlap.csv`` and rebuilds the report.

``fit_heads_on_saved``
    A run made with ``artifacts.save_embeddings: all`` keeps, for every split and view,
    the backbone's embeddings of the training, validation and test samples with their
    indices. New head families can then be trained and compared on exactly the same
    splits without training the backbone again. The backbone's own rows are copied from
    the source run, so paired comparisons against it stay possible.
"""
from __future__ import annotations

import logging
import re
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from ..data import Split
from ..evaluation import binary_metrics, write_report
from ..training import FitConfig
from .experiment import _fit_heads, _late_fusion, expand_heads

__all__ = ["merge_runs", "fit_heads_on_saved"]

log = logging.getLogger("qopc")
_TABLES = ("metrics.csv", "predictions.csv.gz", "splits.csv", "split_overlap.csv")


def _new_run_dir(out_dir: str | Path, name: str) -> Path:
    run = Path(out_dir) / f"{name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run.mkdir(parents=True, exist_ok=False)
    return run


def merge_runs(runs: list[str | Path], out_dir: str | Path, name: str = "merged", reference: str = "vit",
               margins: dict | None = None) -> Path:
    """Concatenate the tables of ``runs`` into a new run folder and write its report."""
    runs = [Path(r) for r in runs]
    out = _new_run_dir(out_dir, name)
    for table in _TABLES:
        parts = [pd.read_csv(r / table) for r in runs if (r / table).exists()]
        if parts:
            df = pd.concat(parts, ignore_index=True).drop_duplicates()
            kw = {"compression": "gzip"} if table.endswith(".gz") else {}
            df.to_csv(out / table, index=False, **kw)
    shutil.copy(runs[0] / "config_resolved.yaml", out / "config_resolved.yaml")
    (out / "merged_from.txt").write_text("\n".join(str(r) for r in runs) + "\n")
    write_report(out, reference=reference, margins=margins)
    log.info("merged %d runs into %s", len(runs), out)
    return out


def fit_heads_on_saved(source_runs: list[str | Path], cfg: dict, out_dir: str | Path, name: str = "heads",
                       keep_models: tuple[str, ...] = ()) -> Path:
    """Fit the head families of ``cfg['heads']`` on the embeddings saved by ``source_runs``.

    Args:
        source_runs: Runs made with ``artifacts.save_embeddings: all``.
        cfg: A configuration; only ``heads``, ``fusion`` and ``statistics`` are read.
        out_dir: Parent folder of the new run.
        keep_models: Models of the source runs to copy into the new tables (for
            example the backbone, so the report can compare the new heads with it).
    """
    out = _new_run_dir(out_dir, name)
    (out / "config_resolved.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    head_fit = FitConfig.from_dict(cfg["heads"]["training"])
    seed = int(cfg.get("experiment", {}).get("seed", 42))
    metric_rows, pred_rows = [], []
    for src in map(Path, source_runs):
        files = sorted((src / "embeddings").glob("r*f*_*.npz"))
        if not files:
            raise FileNotFoundError(f"{src} has no per-split embeddings (run it with save_embeddings: all)")
        y_full = _labels(src)
        if keep_models:                                # per-plane rows; fusion is recomputed below
            m = pd.read_csv(src / "metrics.csv")
            m = m[m["model"].isin(keep_models) & ~m["view"].astype(str).str.startswith("fusion:")]
            metric_rows += m.to_dict("records")
            pr = pd.read_csv(src / "predictions.csv.gz")
            pr = pr[pr["model"].isin(keep_models)]
            pred_rows += [g for _, g in pr.groupby(["repeat", "fold"])]   # one frame per split, as _late_fusion expects
        by_split: dict[tuple[int, int], list[Path]] = {}
        for f in files:
            r, fo = map(int, re.match(r"r(\d+)f(\d+)_", f.name).groups())
            by_split.setdefault((r, fo), []).append(f)
        for (r, fo), fs in sorted(by_split.items()):
            split = None
            for f in fs:
                z = np.load(f)
                view = f.stem.split("_", 1)[1].replace("-", "+")
                split = Split(r, fo, z["idx_train"], z["idx_val"], z["idx_test"])
                emb = {p: z[f"x_{p}"] for p in ("train", "val", "test")}
                d = emb["train"].shape[1]
                y_all = torch.as_tensor(y_full, dtype=torch.long)
                unit_seed = seed + 100 * r + fo

                def record(sp, v, model, family, p_val, p_test, extra, _y=y_full):
                    for part, idx, p in (("val", sp.val, p_val), ("test", sp.test, p_test)):
                        pred_rows.append(pd.DataFrame({"repeat": sp.repeat, "fold": sp.fold, "view": v, "model": model,
                                                       "part": part, "index": idx, "y": _y[idx], "prob": p}))
                    row = {"repeat": sp.repeat, "fold": sp.fold, "view": v, "model": model, "family": family,
                           "n_train": len(sp.train), "n_val": len(sp.val), "n_test": len(sp.test), **extra}
                    row.update(binary_metrics(_y[sp.test], p_test))
                    metric_rows.append(row)

                _fit_heads(expand_heads(cfg["heads"]["models"], d), emb, split, view, unit_seed,
                           int(z["backbone_params"]) if "backbone_params" in z else 0, head_fit, y_all, record)
                log.info("%s r%df%d:%s heads done", src.name, r, fo, view)
            if split is not None and cfg.get("fusion", {}).get("views"):
                _late_fusion(cfg, split, _Labels(y_full), pred_rows, metric_rows)
        pd.DataFrame(metric_rows).to_csv(out / "metrics.csv", index=False)
    pd.concat(pred_rows, ignore_index=True).to_csv(out / "predictions.csv.gz", index=False, compression="gzip")
    pd.DataFrame(metric_rows).to_csv(out / "metrics.csv", index=False)
    for table in ("splits.csv", "split_overlap.csv"):
        parts = [pd.read_csv(Path(r) / table) for r in source_runs if (Path(r) / table).exists()]
        if parts:
            pd.concat(parts, ignore_index=True).to_csv(out / table, index=False)
    (out / "source_runs.txt").write_text("\n".join(str(r) for r in source_runs) + "\n")
    stats = cfg.get("statistics", {})
    write_report(out, reference=stats.get("reference", "vit"), margins=stats.get("margins"))
    return out


class _Labels:
    """The ``.y`` attribute that :func:`_late_fusion` reads from a dataset."""

    def __init__(self, y: np.ndarray) -> None:
        self.y = y


def _labels(run: Path) -> np.ndarray:
    """Label of every sample index, from the run's saved embeddings."""
    ys: dict[int, int] = {}
    for f in (run / "embeddings").glob("r*f*_*.npz"):
        z = np.load(f)
        for p in ("train", "val", "test"):
            ys.update(zip(z[f"idx_{p}"].tolist(), z[f"y_{p}"].tolist()))
    y = np.zeros(max(ys) + 1, dtype=int)
    for i, v in ys.items():
        y[i] = v
    return y
