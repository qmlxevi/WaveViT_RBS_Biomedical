"""Structural facts about the paper's head and the RBS heads.

No data are used: everything follows from the layouts and the modules.

Outputs (CSV files in ``--out``, default ``head_geometry/``):

* ``counts.csv``   - rotation and parameter counts per (k, k_out);
* ``support.csv``  - inputs that can reach the read-out, per layout;
* ``reach.csv``    - read-out weight per input at initialisation;
* ``alpha_bn.csv`` - BN(alpha y) against sign(alpha) BN(y).

``scripts/make_results.py`` imports ``support``, ``reach`` and ``counts`` for the results page.

Usage::

    python scripts/head_geometry.py [--draws 500] [--seed 0] [--out head_geometry]
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from qopc.models.heads import (LinearHead, MLPBNHead, PaperHead, QOPCHead, count_parameters,
                               paper_layout)
from qopc.quantum.layouts import pyramid
from qopc.quantum.unary import readout_matrix

KS = (2, 4, 8, 16, 32, 64)
KOUTS = (2, 4)


def counts() -> pd.DataFrame:
    """Rotations (Eq. 15 and Eqs. 16-17) and trainable parameters of every head."""
    rows = []
    for k in KS:
        for ko in KOUTS:
            d = min(k, ko)
            tri = PaperHead(k, ko, layout="triangle")
            pf = PaperHead(k, ko, layout="pyramid_first")
            rows.append({
                "k": k, "k_out": ko, "d": d,
                "eq15_rotations": (2 * k - 1 - d) * d // 2,
                "eq1617_rotations": k * (k - 1) // 2,
                "paper_triangle_params": count_parameters(tri),
                "paper_pyramid_first_params": count_parameters(pf),
                "qopc_params": count_parameters(QOPCHead(k, d)),
                "mlp_bn_params": count_parameters(MLPBNHead(k, ko)),
                "linear_params": count_parameters(LinearHead(k)),
                "triangle_depth": paper_layout(k, ko, "triangle").depth,
                "pyramid_first_depth": paper_layout(k, ko, "pyramid_first").depth,
            })
    return pd.DataFrame(rows)


def _support(layout, rng: np.random.Generator) -> np.ndarray:
    """Exact structural support of the read-out matrix (angles away from 0 and pi/2)."""
    theta = torch.tensor(0.2 + rng.random(layout.n_angles), dtype=torch.float64)
    return (readout_matrix(layout, theta) != 0).numpy()


def support(rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for k in KS:
        for ko in KOUTS:
            d = min(k, ko)
            lays = {"paper triangle (first wires)": paper_layout(k, ko, "triangle"),
                    "paper pyramid (first wires)": paper_layout(k, ko, "pyramid_first"),
                    "RBS pyramid (last wires)": pyramid(k, d)}
            for name, lay in lays.items():
                s = _support(lay, rng)
                rows.append({"k": k, "k_out": ko, "layout": name,
                             "inputs_reaching_any_output": int(s.any(axis=0).sum()),
                             "inputs_reaching_every_output": int(s.all(axis=0).sum())})
    return pd.DataFrame(rows)


def reach(draws: int, rng: np.random.Generator) -> pd.DataFrame:
    """Column energy ||W[:, j]||^2 of the read-out matrix at initialisation.

    The rows of W are orthonormal, so the column energies sum to d: they say how the
    read-out divides its attention among the k inputs (the PCA components, in order).
    """
    rows = []
    for k in (16, 64):
        ko = 2
        lays = {"paper triangle (first wires)": (paper_layout(k, ko, "triangle"), math.pi / 4),
                "paper pyramid (first wires)": (paper_layout(k, ko, "pyramid_first"), math.pi / 4),
                "RBS pyramid (last wires)": (pyramid(k, ko), math.pi)}
        for name, (lay, half) in lays.items():
            energy = np.empty((draws, k))
            for t in range(draws):
                theta = torch.tensor(rng.uniform(-half, half, lay.n_angles), dtype=torch.float64)
                w = readout_matrix(lay, theta).numpy()
                energy[t] = (w ** 2).sum(axis=0)
            for j in range(k):
                rows.append({"k": k, "k_out": ko, "layout": name, "init_half_range": half,
                             "input": j + 1, "median": np.median(energy[:, j]),
                             "q10": np.quantile(energy[:, j], 0.10),
                             "q90": np.quantile(energy[:, j], 0.90),
                             "mean": energy[:, j].mean()})
    return pd.DataFrame(rows)


def alpha_bn(rng: np.random.Generator) -> pd.DataFrame:
    """BatchNorm in training mode absorbs the scale alpha except when alpha^2 var ~ eps."""
    y = torch.tensor(rng.normal(0.0, 0.3, (256, 2)), dtype=torch.float64)
    rows = []
    for alpha in (2.0, 1.0, 0.1, 0.01, 1e-3, -1.0):
        bn = torch.nn.BatchNorm1d(2, eps=1e-5).double().train()
        ref = bn(y) * math.copysign(1.0, alpha)
        bn2 = torch.nn.BatchNorm1d(2, eps=1e-5).double().train()
        out = bn2(alpha * y)
        rows.append({"alpha": alpha, "max_abs_diff": float((out - ref).abs().max()),
                     "alpha2_var_over_eps": float(alpha ** 2 * y.var(0, unbiased=False).min() / 1e-5)})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--draws", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("head_geometry"), help="folder for the CSV files")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    res = args.out
    res.mkdir(parents=True, exist_ok=True)
    c, s = counts(), support(rng)
    r, a = reach(args.draws, rng), alpha_bn(rng)
    for name, df in {"counts": c, "support": s, "reach": r, "alpha_bn": a}.items():
        df.to_csv(res / f"{name}.csv", index=False)
    print(s.pivot_table(index=["k", "k_out"], columns="layout", values="inputs_reaching_any_output").to_string())
    print(a.to_string(index=False))
    tri = r[(r.layout == "paper triangle (first wires)") & (r.k == 64)]
    print(tri[tri.input.isin([1, 2, 3, 4, 6, 8, 10, 16, 20, 32, 64])][["input", "median", "q10", "q90"]].to_string(index=False))
    print(c.to_string(index=False))


if __name__ == "__main__":
    main()
