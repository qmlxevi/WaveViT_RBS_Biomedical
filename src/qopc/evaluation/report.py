r"""Summaries, paired comparisons, LaTeX/Markdown tables and figures for a run.

Input: ``metrics.csv`` written by :mod:`qopc.pipeline.experiment` (one row per
repetition x fold x view x model). Output, in ``<run>/report``:

* ``summary.csv`` / ``summary.md`` - mean, SD and corrected 95% CI per metric;
* ``comparisons.csv`` - paired differences to the reference model of the same view
  (corrected t-test, Holm-adjusted p, TOST equivalence p);
* ``tables/*.tex`` - LaTeX (booktabs) tables, ready for a manuscript;
* ``figures/*.pdf`` - AUC per model with CIs, and AUC against head size.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .stats import corrected_ttest, holm, tost

__all__ = ["summarize", "compare_to_reference", "write_report"]
KEYS = ["view", "model"]


def summarize(m: pd.DataFrame, metrics=("auc", "accuracy", "balanced_accuracy", "f1", "brier")) -> pd.DataFrame:
    """Mean, SD and corrected 95% CI of each metric per (view, model)."""
    rows = []
    for (view, model), g in m.groupby(KEYS, sort=False):
        row = {"view": view, "model": model, "folds": len(g)}
        for col in ("family", "k", "h", "readout", "head_params", "inference_params"):
            if col in g:
                row[col] = g[col].iloc[0]
        ntr, nte = g["n_train"].mean(), g["n_test"].mean()
        for met in metrics:
            r = corrected_ttest(g[met].to_numpy(), ntr, nte)
            row[f"{met}_mean"] = g[met].mean()
            row[f"{met}_sd"] = g[met].std(ddof=1) if len(g) > 1 else np.nan
            row[f"{met}_lo"], row[f"{met}_hi"] = r["ci_low"], r["ci_high"]
        for col in ("train_seconds", "infer_ms_per_sample"):
            if col in g:
                row[col] = g[col].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def compare_to_reference(m: pd.DataFrame, reference: str = "vit", metrics=("auc", "accuracy"),
                         margins: dict | None = None) -> pd.DataFrame:
    """Paired comparison of every model with ``reference`` on the same view and folds."""
    margins = margins or {"auc": 0.02, "accuracy": 0.02}
    rows = []
    for view, gv in m.groupby("view", sort=False):
        ref = gv[gv["model"] == reference].set_index(["repeat", "fold"])
        if ref.empty:
            continue
        for model, g in gv.groupby("model", sort=False):
            if model == reference:
                continue
            g = g.set_index(["repeat", "fold"])
            common = g.index.intersection(ref.index)
            ntr, nte = g.loc[common, "n_train"].mean(), g.loc[common, "n_test"].mean()
            row = {"view": view, "model": model, "reference": reference, "folds": len(common)}
            for met in metrics:
                d = (g.loc[common, met] - ref.loc[common, met]).to_numpy()
                r = corrected_ttest(d, ntr, nte)
                row.update({f"d_{met}": r["mean"], f"d_{met}_lo": r["ci_low"], f"d_{met}_hi": r["ci_high"],
                            f"p_{met}": r["p"], f"tost_{met}": tost(d, margins.get(met, 0.02), ntr, nte)})
            rows.append(row)
    out = pd.DataFrame(rows)
    for met in metrics:
        if f"p_{met}" in out:
            out[f"p_{met}_holm"] = holm(out[f"p_{met}"].to_numpy())
    return out


def _markdown(df: pd.DataFrame) -> str:
    """Render a DataFrame as a GitHub-flavoured Markdown table (no extra dependency)."""
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in r.to_list()) + " |")
    return "\n".join(lines)


def _fmt(mean, lo, hi, digits=3):
    if np.isnan(lo):
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def _latex_escape(s: str) -> str:
    return str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def _table_tex(df: pd.DataFrame, caption: str, label: str) -> str:
    cols = list(df.columns)
    lines = [r"\begin{table}[htbp]", r"\centering\small", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             r"\begin{tabular}{" + "l" * 2 + "r" * (len(cols) - 2) + "}", r"\toprule",
             " & ".join(_latex_escape(c) for c in cols) + r" \\", r"\midrule"]
    for _, r in df.iterrows():
        lines.append(" & ".join(_latex_escape(v) for v in r.to_list()) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def _view_table(s: pd.DataFrame, c: pd.DataFrame, view: str) -> pd.DataFrame:
    sv = s[s["view"] == view].copy()
    cv = c[c["view"] == view].set_index("model") if not c.empty else pd.DataFrame()
    rows = []
    for _, r in sv.iterrows():
        d = cv.loc[r["model"]] if (not cv.empty and r["model"] in cv.index) else None
        rows.append({
            "model": r["model"],
            "head params": "" if pd.isna(r.get("head_params")) else int(r["head_params"]),
            "AUC [95% CI]": _fmt(r["auc_mean"], r["auc_lo"], min(1.0, r["auc_hi"])),
            "accuracy": f"{r['accuracy_mean']:.3f}",
            "bal. acc.": f"{r['balanced_accuracy_mean']:.3f}",
            "dAUC vs ref": "" if d is None else f"{d['d_auc']:+.3f}",
            "p (Holm)": "" if d is None else f"{d['p_auc_holm']:.3f}",
            "TOST p": "" if d is None else f"{d['tost_auc']:.3f}",
        })
    return pd.DataFrame(rows)


def _figures(s: pd.DataFrame, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    views = list(dict.fromkeys(s["view"]))
    fig, axes = plt.subplots(1, len(views), figsize=(4.2 * len(views), 0.28 * s["model"].nunique() + 1.6),
                             sharey=True, squeeze=False)
    for ax, view in zip(axes[0], views):
        sv = s[s["view"] == view].reset_index(drop=True)
        ypos = np.arange(len(sv))
        lo = (sv["auc_mean"] - sv["auc_lo"]).fillna(0).clip(lower=0)
        hi = (sv["auc_hi"] - sv["auc_mean"]).fillna(0).clip(lower=0)
        colors = ["#257de0" if str(f) == "qopc" else "#666666" for f in sv.get("family", ["x"] * len(sv))]
        ax.errorbar(sv["auc_mean"], ypos, xerr=[lo, hi], fmt="none", ecolor="#999999", lw=1)
        ax.scatter(sv["auc_mean"], ypos, c=colors, s=18, zorder=3)
        ax.set_yticks(ypos, sv["model"], fontsize=7)
        ax.set_title(view, fontsize=9)
        ax.set_xlabel("test ROC-AUC (mean, corrected 95% CI)", fontsize=8)
        ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "auc_by_model.pdf")
    plt.close(fig)

    q = s[s.get("family", pd.Series(dtype=str)).isin(["qopc", "linear", "mlp"])] if "family" in s else s
    if not q.empty and "head_params" in q:
        fig, ax = plt.subplots(figsize=(5.2, 3.4))
        for fam, col in (("qopc", "#257de0"), ("linear", "#666666"), ("mlp", "#f47230")):
            g = q[q["family"] == fam]
            ax.scatter(g["head_params"], g["auc_mean"], s=14, label=fam, color=col)
        ax.set_xscale("log")
        ax.set_xlabel("trainable parameters of the head (log)")
        ax.set_ylabel("test ROC-AUC (mean)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out / "auc_vs_head_size.pdf")
        plt.close(fig)


def write_report(run_dir: str | Path, reference: str = "vit", margins: dict | None = None) -> Path:
    """Build every summary, table and figure of a finished run."""
    run = Path(run_dir)
    out = run / "report"
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    m = pd.read_csv(run / "metrics.csv")
    s = summarize(m)
    c = compare_to_reference(m, reference=reference, margins=margins)
    s.to_csv(out / "summary.csv", index=False)
    c.to_csv(out / "comparisons.csv", index=False)
    md = ["# Summary", ""]
    for view in dict.fromkeys(s["view"]):
        t = _view_table(s, c, view)
        md += [f"## {view}", "", _markdown(t), ""]
        safe = view.replace("+", "-").replace(":", "-")
        (out / "tables" / f"view_{safe}.tex").write_text(
            _table_tex(t, f"Test performance, view \\texttt{{{_latex_escape(view)}}} "
                          f"(mean over folds, corrected 95\\% CI; reference: {reference}).", f"tab:view-{safe}"))
    if "train_seconds" in s:
        timing = s[["view", "model", "train_seconds", "infer_ms_per_sample"]].dropna()
        md += ["## Timing", "", _markdown(timing.round(3)), ""]
    (out / "summary.md").write_text("\n".join(md))
    _figures(s, out / "figures")
    return out
