r"""Verification study: the three simulators agree, what they cost, and what shots do.

``equivalence_study``
    random angles and inputs; maximum absolute difference between the unary
    (orthogonal-matrix) backend and the full statevector simulator (native and
    decomposed RBS) and PennyLane (three RBS implementations), for amplitudes and
    probabilities, plus the probability that leaks out of the unary subspace.
``timing_study``
    wall-clock time of one forward pass versus the number of qubits.
``shot_study``
    trains a probability-read-out head on saved ViT embeddings, then replaces the
    exact probabilities by estimates from ``N`` shots (multinomial sampling in the
    unary backend, and PennyLane's sampler) and reports AUC/accuracy against ``N``.
``make_verification_assets``
    runs everything and writes figures (PNG) and tables (CSV and Markdown).
"""
from __future__ import annotations

import logging
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..quantum.layer import sample_unary_probabilities
from ..quantum.layouts import diagonal_loader_pairs, pyramid
from ..quantum.loaders import loader_angles, normalize_rows
from ..quantum.statevector import hamming_weight_leakage, simulate, unary_amplitudes
from ..quantum.unary import orthogonal_matrix, unary_forward

__all__ = ["equivalence_study", "timing_study", "shot_study", "make_verification_assets"]
log = logging.getLogger("qopc")


def equivalence_study(configs=((4, 4), (4, 2), (6, 3), (8, 8), (8, 4), (8, 2)), n_samples: int = 32,
                      seed: int = 0, with_pennylane: bool = True) -> pd.DataFrame:
    """Maximum absolute differences between backends (float64)."""
    torch.manual_seed(seed)
    rows = []
    for n, d in configs:
        lay = pyramid(n, d)
        th = (torch.rand(lay.n_angles, dtype=torch.float64) * 2 - 1) * math.pi
        x = normalize_rows(torch.randn(n_samples, n, dtype=torch.float64))
        ref = unary_forward(lay, th, x)
        row = {"n": n, "d": d, "angles": lay.n_angles}
        for impl in ("native", "decomposed"):
            st = simulate(lay, th, x, loader="rbs", impl=impl)
            row[f"statevector_{impl}"] = float((unary_amplitudes(st, lay.out_wires, n) - ref).abs().max())
            row[f"leakage_{impl}"] = float(hamming_weight_leakage(st, n).abs().max())
        if with_pennylane:
            from ..quantum.pennylane_backend import PennyLaneCircuit

            for impl in ("native", "single_excitation", "decomposed"):
                amp = PennyLaneCircuit(lay, "amplitude", rbs_impl=impl)(th, x)
                prob = PennyLaneCircuit(lay, "probability", rbs_impl=impl)(th, x)
                row[f"pennylane_{impl}_amp"] = float((amp - ref).abs().max())
                row[f"pennylane_{impl}_prob"] = float((prob - ref ** 2).abs().max())
        rows.append(row)
    return pd.DataFrame(rows)


def _time(fn, repeats: int = 3) -> float:
    fn()
    best = math.inf
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - start)
    return best


def timing_study(ns=(2, 4, 6, 8, 10, 12, 14, 16), batch: int = 32, max_statevector: int = 16,
                 max_pennylane: int = 12, seed: int = 0) -> pd.DataFrame:
    """Seconds per forward pass (batch of ``batch`` inputs) for each backend."""
    torch.manual_seed(seed)
    rows = []
    for n in ns:
        lay = pyramid(n)
        th = torch.randn(lay.n_angles, dtype=torch.float64)
        x = normalize_rows(torch.randn(batch, n, dtype=torch.float64))
        row = {"n": n, "angles": lay.n_angles, "unary": _time(lambda: unary_forward(lay, th, x))}
        if n <= max_statevector:
            row["statevector"] = _time(lambda: simulate(lay, th, x), repeats=1 if n > 12 else 3)
        if n <= max_pennylane:
            from ..quantum.pennylane_backend import PennyLaneCircuit

            circ = PennyLaneCircuit(lay, "amplitude")
            row["pennylane"] = _time(lambda: circ(th, x), repeats=1 if n > 10 else 3)
        rows.append(row)
        log.info("timing n=%d: %s", n, row)
    return pd.DataFrame(rows)


def shot_study(embeddings_npz: str | Path, k: int = 8, h: int = 4,
               shots=(10, 30, 100, 300, 1000, 3000, 10000), seeds=(0, 1, 2), with_pennylane: bool = True,
               fit_overrides: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Effect of finite shots on a trained probability-read-out head.

    Returns a table (one row per backend x shots x seed) and the exact metrics.
    """
    from sklearn.metrics import accuracy_score, roc_auc_score

    from ..models import QOPCHead
    from ..training import FeaturePipeline, FitConfig, fit, predict_proba

    e = np.load(embeddings_npz)
    fp = FeaturePipeline(k, post="minmax").fit(e["x_train"])
    z = {p: torch.from_numpy(fp.transform(e[f"x_{p}"])).double() for p in ("train", "val", "test")}
    y = {p: torch.from_numpy(e[f"y_{p}"]).long() for p in ("train", "val", "test")}
    torch.manual_seed(0)
    head = QOPCHead(k, h, readout="probability").double()
    cfg = FitConfig(**{"lr": 1e-2, "weight_decay": 1e-3, "batch_size": 32, "max_epochs": 300, "patience": 30,
                       **(fit_overrides or {})})
    fit(head, z["train"], y["train"], z["val"], y["val"], cfg)
    yt = e["y_test"]
    p_exact = predict_proba(head, z["test"])
    exact = {"auc": roc_auc_score(yt, p_exact), "accuracy": accuracy_score(yt, p_exact >= 0.5)}
    layer = head.circuit
    x_unit = normalize_rows(z["test"])
    with torch.no_grad():
        p_all = (x_unit @ orthogonal_matrix(layer.layout, layer.theta).T) ** 2
        f_exact = p_all[:, list(layer.layout.out_wires)]
    rows = []
    for n_shots in shots:
        for s in seeds:
            g = torch.Generator().manual_seed(1000 * s + n_shots)
            with torch.no_grad():
                f_hat = sample_unary_probabilities(p_all, layer.layout.out_wires, n_shots, g)
                prob = torch.softmax(head.linear(f_hat), 1)[:, 1].numpy()
            rows.append({"backend": "unary sampling", "shots": n_shots, "seed": s,
                         "auc": roc_auc_score(yt, prob), "accuracy": accuracy_score(yt, prob >= 0.5),
                         "mean_abs_error": float((f_hat - f_exact).abs().mean())})
        if with_pennylane and k <= 12:
            import pennylane as qml

            from ..quantum.pennylane_backend import PennyLaneCircuit

            np.random.seed(n_shots)
            circ = PennyLaneCircuit(layer.layout, "probability", shots=n_shots)
            with torch.no_grad():
                f_hat = circ(layer.theta.detach(), x_unit)
                prob = torch.softmax(head.linear(f_hat), 1)[:, 1].numpy()
            rows.append({"backend": "PennyLane shots", "shots": n_shots, "seed": 0,
                         "auc": roc_auc_score(yt, prob), "accuracy": accuracy_score(yt, prob >= 0.5),
                         "mean_abs_error": float((f_hat - f_exact).abs().mean())})
        log.info("shots=%d done", n_shots)
    return pd.DataFrame(rows), exact


# ----------------------------------------------------------------------------- figures
def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    return plt


def draw_layout(ax, layout, title: str, loader: bool = False) -> None:
    """Draw wires and RBS gates (vertical links) of a layout, read-out wires in blue."""
    n = layout.n_in
    steps = [[p] for p in diagonal_loader_pairs(n)] if loader else []
    steps += [list(layer) for layer in layout.layers]
    width = len(steps)
    for q in range(n):
        col = "#257de0" if (q in layout.out_wires and not loader) else "#888888"
        ax.plot([-0.6, width - 0.4], [q, q], color=col, lw=1.2 if col != "#888888" else 0.8, zorder=0)
        ax.text(-0.9, q, f"$q_{{{q}}}$", ha="right", va="center", fontsize=8)
    for t, layer in enumerate(steps):
        is_loader = loader and t < n - 1
        for i, j in layer:
            ax.plot([t, t], [i, j], color="#f47230" if is_loader else "#222222", lw=2, zorder=2)
            ax.plot([t, t], [i, j], "o", color="#f47230" if is_loader else "#222222", ms=3.5, zorder=3)
    ax.set_xlim(-1.6, width)
    ax.set_ylim(n - 0.4, -0.8)
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def _layout_figures(out: Path) -> None:
    plt = _plt()
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 7.6), height_ratios=(1, 1, 1))
    draw_layout(axes[0], pyramid(8), "square pyramid, n = 8: 28 RBS gates, depth 13 (read-out: all wires)")
    draw_layout(axes[1], pyramid(8, 4), "truncated pyramid 8 -> 4: 22 gates, depth 10, read-out on wires 4-7 (blue)")
    draw_layout(axes[2], pyramid(6, 3), "diagonal loader (orange) followed by the pyramid 6 -> 3", loader=True)
    fig.tight_layout()
    fig.savefig(out / "layouts.png", dpi=150)
    plt.close(fig)

    x = torch.tensor([[0.5, -0.3, 0.6, 0.1, -0.4, 0.35]], dtype=torch.float64)
    v = normalize_rows(x)[0]
    a = loader_angles(normalize_rows(x))[0]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.3))
    axes[0].bar(range(6), v.numpy(), color="#257de0")
    axes[0].set_title("unit vector to load", fontsize=8)
    axes[0].set_xlabel("wire")
    axes[1].bar(range(1, 6), a.numpy(), color="#f47230")
    axes[1].set_title(r"loader angles $\alpha_k$ (rad)", fontsize=8)
    axes[1].set_xlabel("gate k on wires (k-1, k)")
    fig.tight_layout()
    fig.savefig(out / "loader_example.png", dpi=150)
    plt.close(fig)


def make_verification_assets(out_dir: str | Path, embeddings_npz: str | Path | None = None,
                              with_pennylane: bool = True, parts=None) -> dict:
    """Write the verification figures (``figures/``) and tables (``tables/``) into ``out_dir``.

    ``parts`` selects a subset of ``("figures", "equivalence", "timing", "shots")``; the
    timing study should run on an otherwise idle machine.
    """
    parts = set(parts or ("figures", "equivalence", "timing", "shots"))
    out = Path(out_dir)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    plt = _plt()
    results = {}

    if "figures" in parts:
        _layout_figures(out / "figures")
    if with_pennylane and "figures" in parts:
        from ..quantum.pennylane_backend import draw_circuit

        draw_circuit(pyramid(4, 2), str(out / "figures" / "pennylane_circuit.png"))
        draw_circuit(pyramid(3, 3), str(out / "figures" / "pennylane_circuit_decomposed.png"), rbs_impl="decomposed")

    if "equivalence" in parts:
        results.update(_equivalence_assets(out, with_pennylane))
    if "timing" in parts:
        _timing_assets(out, with_pennylane, plt)
    if embeddings_npz is not None and "shots" in parts:
        results.update(_shot_assets(out, embeddings_npz, with_pennylane, plt))
    return results


def equivalence_table_md(eq: pd.DataFrame) -> str:
    """Markdown table of :func:`equivalence_study` (maximum absolute differences)."""
    cols = [c for c in eq.columns if c not in ("n", "d", "angles")]
    lines = ["| n | d | angles | " + " | ".join(cols) + " |", "|" + "---|" * (3 + len(cols))]
    for _, r in eq.iterrows():
        lines.append(f"| {int(r.n)} | {int(r.d)} | {int(r.angles)} | " + " | ".join(f"{r[c]:.1e}" for c in cols) + " |")
    return "\n".join(lines) + "\n"


def _equivalence_assets(out: Path, with_pennylane: bool) -> dict:
    eq = equivalence_study(with_pennylane=with_pennylane)
    eq.to_csv(out / "tables" / "equivalence.csv", index=False)
    (out / "tables" / "equivalence.md").write_text(equivalence_table_md(eq))
    cols = [c for c in eq.columns if c not in ("n", "d", "angles")]
    return {"max_difference": float(eq[cols].to_numpy().max())}


def _timing_assets(out: Path, with_pennylane: bool, plt) -> None:
    tm = timing_study(max_pennylane=12 if with_pennylane else 0)
    tm.to_csv(out / "tables" / "timing.csv", index=False)
    fig, ax = plt.subplots(figsize=(5.4, 3.2))
    for col, lab, colr, mk in (("unary", "unary subspace (n x n matrix)", "#257de0", "o"),
                               ("statevector", "full statevector, PyTorch", "#666666", "s"),
                               ("pennylane", "PennyLane default.qubit", "#f47230", "^")):
        if col in tm:
            g = tm.dropna(subset=[col])
            ax.plot(g["n"], g[col], "-", marker=mk, label=lab, color=colr, ms=3.5)
    ax.set_yscale("log")
    ax.set_xlabel("qubits n (square pyramid)")
    ax.set_ylabel("seconds per forward pass (batch 32)")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "figures" / "timing.png", dpi=150)
    plt.close(fig)


def _shot_assets(out: Path, embeddings_npz, with_pennylane: bool, plt) -> dict:
    results = {}
    sh, exact = shot_study(embeddings_npz, with_pennylane=with_pennylane)
    sh.to_csv(out / "tables" / "shots.csv", index=False)
    results["shots_exact"] = exact
    import json

    (out / "tables" / "shots_exact.json").write_text(json.dumps({k_: float(v) for k_, v in exact.items()}))
    agg = sh.groupby(["backend", "shots"]).agg(auc=("auc", "mean"), acc=("accuracy", "mean"),
                                                err=("mean_abs_error", "mean")).reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for backend, colr in (("unary sampling", "#257de0"), ("PennyLane shots", "#f47230")):
        g = agg[agg["backend"] == backend]
        if g.empty:
            continue
        mk = "o" if backend.startswith("unary") else "^"
        axes[0].plot(g["shots"], g["auc"], "-", marker=mk, color=colr, ms=3.5, label=backend)
        axes[1].plot(g["shots"], g["err"], "-", marker=mk, color=colr, ms=3.5, label=backend)
    axes[0].axhline(exact["auc"], ls="--", color="#888888", label="exact probabilities")
    nn_ = np.array(sorted(sh["shots"].unique()), dtype=float)
    axes[1].plot(nn_, 0.25 / np.sqrt(nn_), ":", color="#888888", label=r"$0.25/\sqrt{N}$")
    for ax, lab in ((axes[0], "test ROC-AUC"), (axes[1], "mean |p_hat - p|")):
        ax.set_xscale("log")
        ax.set_xlabel("shots per input N")
        ax.set_ylabel(lab)
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
    axes[1].set_yscale("log")
    fig.tight_layout()
    fig.savefig(out / "figures" / "shots.png", dpi=150)
    plt.close(fig)
    return results
