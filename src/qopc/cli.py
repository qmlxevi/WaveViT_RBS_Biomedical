r"""Command-line interface: ``python -m qopc <command> [options]``.

Commands
--------
``run``            run a cross-validated experiment from a YAML configuration;
``report``         rebuild the report of a finished run;
``merge-runs``     merge runs made on subsets of the repetitions and rebuild the report;
``fit-heads``      fit new heads on the embeddings saved by earlier runs (no backbone training);
``verify``         simulator equivalence, timing and (optionally) shot study, with figures;
``inspect-data``   print dataset statistics and save the model inputs and the three plane cuts;
``make-synthetic`` write a synthetic folder with the LIDC layout.

Examples
--------
::

    qopc inspect-data --config configs/paper_vit1.yaml
    qopc run --config configs/paper_vit1.yaml
    qopc run --config configs/paper_vit1.yaml --data-root /path/to/data --set splits.n_repeats=3
    qopc run --resume runs/<interrupted run>
    qopc verify --out verification --embeddings runs/<run>/embeddings/axial.npz
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import yaml

__all__ = ["main"]


def _parse_set(items) -> dict:
    """``["a.b=1", "c=[2,3]"]`` -> nested dict with YAML-typed values."""
    out: dict = {}
    for item in items or []:
        key, _, raw = item.partition("=")
        node = out
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(raw)
    return out


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="qopc", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("run", help="run an experiment")
    p.add_argument("--config", help="YAML configuration (not needed with --resume)")
    p.add_argument("--resume", help="continue an interrupted run in this folder (finished splits are kept)")
    p.add_argument("--data-root", help="override data.root (folder with metadata and cubes)")
    p.add_argument("--set", nargs="*", help="override keys, e.g. splits.n_repeats=5 vit.preset=vit2")

    p = sub.add_parser("report", help="rebuild the report of a run")
    p.add_argument("run_dir")
    p.add_argument("--reference", default="vit")

    p = sub.add_parser("merge-runs", help="merge runs made on subsets of the repetitions")
    p.add_argument("runs", nargs="+")
    p.add_argument("--out", default="runs")
    p.add_argument("--name", default="merged")
    p.add_argument("--reference", default="vit")

    p = sub.add_parser("fit-heads", help="fit new heads on the embeddings saved by earlier runs")
    p.add_argument("runs", nargs="+", help="runs made with artifacts.save_embeddings: all")
    p.add_argument("--config", required=True, help="configuration whose heads/fusion/statistics are used")
    p.add_argument("--out", default="runs")
    p.add_argument("--name", default="heads")
    p.add_argument("--keep", nargs="*", default=[], help="models of the source runs to copy (e.g. wavevit)")
    p.add_argument("--set", nargs="*", help="override keys of the configuration")

    p = sub.add_parser("verify", help="simulator equivalence, timing and shots, with figures")
    p.add_argument("--out", default="verification")
    p.add_argument("--embeddings", help="embeddings .npz saved by a run (enables the shot study)")
    p.add_argument("--no-pennylane", action="store_true")
    p.add_argument("--only", nargs="*", choices=["figures", "equivalence", "timing", "shots"],
                   help="run only these parts (default: all)")

    p = sub.add_parser("inspect-data", help="dataset statistics and orientation pictures")
    p.add_argument("--config", required=True)
    p.add_argument("--data-root")
    p.add_argument("--out", default="data_inspection")

    p = sub.add_parser("make-synthetic", help="write a synthetic LIDC-like folder")
    p.add_argument("--out", default="data_synthetic")
    p.add_argument("--n", type=int, default=240)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")

    if args.command in ("run", "inspect-data"):
        from .pipeline import load_config

        overrides = _parse_set(getattr(args, "set", None))
        if args.data_root:
            overrides.setdefault("data", {})["root"] = args.data_root
        resume = getattr(args, "resume", None)
        if resume:
            cfg = load_config(str(Path(resume) / "config_resolved.yaml"), overrides)
            cfg["experiment"]["resume"] = resume
        elif args.config:
            cfg = load_config(args.config, overrides)
        else:
            parser.error("give --config (or --resume RUN_FOLDER)")
        if args.command == "run":
            from .pipeline import run_experiment

            print(run_experiment(cfg))
        else:
            _inspect(cfg, Path(args.out))
    elif args.command == "report":
        from .evaluation import write_report

        print(write_report(args.run_dir, reference=args.reference))
    elif args.command == "merge-runs":
        from .pipeline import merge_runs

        print(merge_runs(args.runs, args.out, name=args.name, reference=args.reference))
    elif args.command == "fit-heads":
        from .pipeline import fit_heads_on_saved, load_config

        cfg = load_config(args.config, _parse_set(args.set))
        print(fit_heads_on_saved(args.runs, cfg, args.out, name=args.name, keep_models=tuple(args.keep)))
    elif args.command == "verify":
        from .pipeline.verify import make_verification_assets

        res = make_verification_assets(args.out, args.embeddings, with_pennylane=not args.no_pennylane,
                                       parts=args.only or None)
        print(json.dumps(res, indent=2, default=float))
    elif args.command == "make-synthetic":
        from .data import make_synthetic_lidc

        print(make_synthetic_lidc(args.out, n=args.n))


def _inspect(cfg: dict, out: Path) -> None:
    """Print what was loaded; save the model inputs of three samples per class and, for
    volumes, the three plane cuts with their index expressions."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    from .data import load_dataset

    data = load_dataset(cfg["data"])
    out.mkdir(parents=True, exist_ok=True)
    print(f"samples {len(data)}, class 1: {int(data.y.sum())}, class 0: {int(len(data) - data.y.sum())}, "
          f"groups {len(set(data.groups))}, kind {data.kind}, shape {data.data.shape[1:]}, dtype {data.data.dtype}, "
          f"range [{data.data.min()}, {data.data.max()}], intensity -> {data.resolved_intensity()}, "
          f"normalize {data.normalize}, slice {data.slice_index}")
    for k_, v_ in data.info.items():
        print(f"  {k_}: {v_}")
    size = int(cfg["data"].get("image_size", 32))
    views = ["image"] if data.kind == "image" else list(cfg["views"])
    picks = list(np.flatnonzero(data.y == 0)[:3]) + list(np.flatnonzero(data.y == 1)[:3])
    fig, axes = plt.subplots(len(picks), len(views), figsize=(1.9 * len(views) * max(1, len(views[0].split("+"))),
                                                               1.9 * len(picks)), squeeze=False)
    for c, view in enumerate(views):
        imgs = data.images(view, size)
        for r, i in enumerate(picks):
            axes[r, c].imshow(imgs[i, 0], cmap="gray")
            axes[r, c].set_axis_off()
            if r == 0:
                axes[r, c].set_title(view, fontsize=8)
            if c == 0:
                axes[r, c].text(-3, size / 2, f"class {int(data.y[i])}", rotation=90, va="center", ha="right",
                                fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "model_inputs.png", dpi=150)
    print(f"saved {out / 'model_inputs.png'} (the images exactly as the backbone receives them)")
    if data.kind == "volume":
        _plane_cuts(data, out)


def _plane_cuts(data, out: Path) -> None:
    """Two samples, three planes, each titled with the index expression of its cut."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    from .data.views import plane_slice

    idx = data.slice_index if data.slice_index is not None else data.data.shape[1] // 2
    # picture: two nodules, three planes, with the index expression of each cut
    picks = [int(np.flatnonzero(data.y == 0)[0]), int(np.flatnonzero(data.y == 1)[0])]
    exprs = {"axial": f"V[{idx}, :, :]", "sagittal": f"V[:, {idx}, :]", "coronal": f"V[:, :, {idx}]"}
    axes_lbl = {"axial": ("axis 1", "axis 2"), "sagittal": ("axis 0", "axis 2"), "coronal": ("axis 0", "axis 1")}
    fig, axes = plt.subplots(2, 3, figsize=(6.2, 4.4))
    for r, i in enumerate(picks):
        for c, plane in enumerate(("axial", "sagittal", "coronal")):
            ax = axes[r, c]
            cut = plane_slice(data.data[i], plane, idx).astype(float)
            ax.imshow(cut, cmap="gray")
            n = cut.shape[0]
            ax.set_xticks([0, n // 2, n - 1]); ax.set_yticks([0, n // 2, n - 1])
            ax.tick_params(labelsize=6)
            ax.set_xlabel(axes_lbl[plane][1], fontsize=7); ax.set_ylabel(axes_lbl[plane][0], fontsize=7)
            if r == 0:
                ax.set_title(f"{plane}: {exprs[plane]}", fontsize=8)
        axes[r, 0].annotate(f"class {int(data.y[i])}: {data.ids[i]}", (0, 0),
                            xytext=(-0.55, 0.5), textcoords="axes fraction", rotation=90, va="center", fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "plane_cuts.png", dpi=150)
    print(f"saved {out / 'plane_cuts.png'} (where each plane cuts the volume)")


if __name__ == "__main__":
    main()
