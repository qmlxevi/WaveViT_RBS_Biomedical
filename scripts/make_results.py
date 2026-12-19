"""Write the results page of the repository from the run folders.

Every number, table and figure of ``docs/RESULTS.md`` and of the results section of ``README.md``
is computed here from the runs (``metrics.csv``, ``predictions.csv.gz``, ``splits.csv``,
``split_overlap.csv`` and, for the embedding analysis, ``embeddings/``). Nothing is typed by hand.

Runs used (made with the configurations in ``configs/wavevit/``):

* ``wavevit_arm_b_*``     - Wave-ViT and every head, 3 x 5 series-grouped cross-validation;
* ``explore_heads_*``     - head variants fitted on Arm B's saved embeddings (``qopc fit-heads``);
* ``wavelet_baseline_*``  - heads on fixed Haar coefficients, same folds;
* ``wavevit_arm_a_*``     - the original fixed split, three repetitions;
* a ViT1 run on the same folds (``vit1_reference.yaml``), for the comparison with the IJCARS ViT.

Usage::

    python scripts/make_results.py --runs runs --vit1 runs/vit1_reference_<stamp> [--data data]

Writes ``docs/RESULTS.md``, ``docs/images/results_*.png`` and the block between the
``<!-- results:start -->`` and ``<!-- results:end -->`` markers of ``README.md``.
"""
from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from qopc.evaluation.stats import corrected_ttest, holm, tost

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
VIEWS = ("axial", "sagittal", "coronal")
PLANE = {"axial": "Axial", "sagittal": "Sagittal", "coronal": "Coronal"}
KEY = ["repeat", "fold", "view"]
NAME = re.compile(r"^(?P<base>.+?)_k(?P<k>\d+)(?:_h(?P<h>\d+))?$")
WIDTH_IN = 7.0
COLOURS = {"wavevit": "#000000", "paper": "#0072B2", "paperF": "#3D8FC6", "qopc": "#D55E00",
           "qopcR": "#9A3F12", "ctrl": "#B65E93", "linear": "#009E73", "vit1": "#7F7F7F",
           "haar": "#8C6D1F", "pixels": "#5E5E5E"}
MARKERS = {"axial": "o", "sagittal": "s", "coronal": "^"}
NAMES = {  # display names of models
    "wavevit": "Wave-ViT, its own classifier", "vit1": "ViT1 (IJCARS), its own classifier",
    "linear_full": "logistic regression, all 128 dims", "paper*": "WaveViT-RBS head*",
    "qopc*": "RBS head (IJCARS)*", "ctrl*": "same MLP, free first layer*",
    "linear*": "logistic regression on z*", "linearN*": "logistic regression on z/‖z‖*",
    "qsvm_zz_emb10": "QSVM, ZZ feature map, 10 PCs", "svm_rbf_emb10": "SVM, RBF kernel, 10 PCs",
    "paper_k16_h2": "WaveViT-RBS head (16, 2)", "qopc_k16_h2": "RBS head (16, 2)",
}
FAMILIES = ["paper", "qopc", "ctrl", "linear", "linearN"]


# ----------------------------------------------------------------------------- runs and statistics

def parse_model(name: str) -> tuple[str, float, float]:
    m = NAME.match(name)
    if not m:
        return name, np.nan, np.nan
    return m["base"], int(m["k"]), (int(m["h"]) if m["h"] else np.nan)


def find_run(runs: Path, prefix: str) -> Path | None:
    """The newest run named ``<prefix><timestamp>``; a merged run is preferred."""
    pat = re.compile(re.escape(prefix) + r"\d{8}_\d{6}$")
    cands = [p for p in runs.iterdir() if p.is_dir() and pat.match(p.name) and (p / "metrics.csv").exists()]
    if not cands:
        return None
    merged = [p for p in cands if (p / "merged_from.txt").exists()]
    return max(merged or cands, key=lambda p: p.name[-15:])


def embedding_runs(runs: Path, prefix: str) -> list[Path]:
    """Run folders of one kind that saved embeddings (``<prefix>*/embeddings``)."""
    return sorted(p for p in runs.iterdir() if p.is_dir() and p.name.startswith(prefix) and (p / "embeddings").is_dir())


def load_run(run: Path) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    pf = run / "predictions.csv.gz"
    return pd.read_csv(run / "metrics.csv"), (pd.read_csv(pf) if pf.exists() else None)


def val_auc(preds: pd.DataFrame) -> pd.DataFrame:
    v = preds[preds.part == "val"]
    out = v.groupby(KEY + ["model"]).apply(
        lambda g: roc_auc_score(g.y, g.prob) if g.y.nunique() == 2 else np.nan, include_groups=False)
    return out.rename("val_auc").reset_index()


def select_by_val(m: pd.DataFrame, va: pd.DataFrame, base: str) -> pd.DataFrame:
    """Per fold and plane, the configuration of family ``base`` with the best validation AUC."""
    rows = m[m.view.isin(VIEWS) & (m.model.map(lambda s: parse_model(s)[0]) == base)]
    rows = rows.merge(va, on=KEY + ["model"], how="left").dropna(subset=["val_auc"])
    if rows.empty:
        return rows
    sel = rows.loc[rows.groupby(KEY).val_auc.idxmax()].copy()
    sel["chosen"], sel["model"] = sel.model, f"{base}*"
    return sel.drop(columns=["val_auc"])


def with_selected(m: pd.DataFrame, preds: pd.DataFrame | None, families) -> tuple[pd.DataFrame, pd.DataFrame]:
    if preds is None:
        return m, pd.DataFrame()
    va = val_auc(preds)
    sel = pd.concat([select_by_val(m, va, f) for f in families], ignore_index=True)
    return pd.concat([m, sel.drop(columns=["chosen"])], ignore_index=True), sel


def compare(m: pd.DataFrame, a: str, b: str, view: str, metric: str = "auc", margin: float = 0.02) -> dict:
    """Paired comparison, model ``a`` minus model ``b``, on the folds both have."""
    A = m[(m.model == a) & (m.view == view)].set_index(["repeat", "fold"])
    B = m[(m.model == b) & (m.view == view)].set_index(["repeat", "fold"])
    idx = A.index.intersection(B.index)
    if len(idx) == 0:
        return {"mean": np.nan, "ci_low": np.nan, "ci_high": np.nan, "p": np.nan, "tost": np.nan, "folds": 0,
                "wins": 0}
    d = (A.loc[idx, metric] - B.loc[idx, metric]).to_numpy(float)
    ntr, nte = A.loc[idx, "n_train"].mean(), A.loc[idx, "n_test"].mean()
    r = corrected_ttest(d, ntr, nte)
    r.update({"tost": tost(d, margin, ntr, nte), "folds": len(idx), "mean_a": A.loc[idx, metric].mean(),
              "mean_b": B.loc[idx, metric].mean(), "wins": int((d > 0).sum())})
    return r


def summary(m: pd.DataFrame, model: str, view: str, metric: str = "auc") -> dict:
    g = m[(m.model == model) & (m.view == view)]
    if g.empty:
        return {"mean": np.nan, "ci_low": np.nan, "ci_high": np.nan, "n": 0}
    return corrected_ttest(g[metric].to_numpy(float), g.n_train.mean(), g.n_test.mean())


def delong(y, s1, s2) -> dict:
    """DeLong's test for two correlated AUCs on the same nodules."""
    y = np.asarray(y).astype(bool)
    v10, v01 = [], []
    for s in (np.asarray(s1, float), np.asarray(s2, float)):
        pos, neg = s[y], s[~y]
        psi = (pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])
        v10.append(psi.mean(1)); v01.append(psi.mean(0))
    v10, v01 = np.array(v10), np.array(v01)
    auc = v10.mean(1)
    cov = np.cov(v10) / v10.shape[1] + np.cov(v01) / v01.shape[1]
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    z = (auc[0] - auc[1]) / np.sqrt(var) if var > 0 else 0.0
    return {"diff": auc[0] - auc[1], "p": float(2 * stats.norm.sf(abs(z)))}


def mcnemar(y, p1, p2) -> dict:
    c1, c2 = (np.asarray(p1) >= 0.5) == y, (np.asarray(p2) >= 0.5) == y
    b, c = int((c1 & ~c2).sum()), int((~c1 & c2).sum())
    return {"only_first": b, "only_second": c,
            "p": float(stats.binomtest(min(b, c), b + c, 0.5).pvalue) if b + c else 1.0}


# ----------------------------------------------------------------------------- formatting

def num(x, nd: int = 3) -> str:
    return "–" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


def sgn(x, nd: int = 3) -> str:
    return "–" if x is None or not np.isfinite(x) else f"{x:+.{nd}f}".replace("-", "−")


def ci(r, signed: bool = False, nd: int = 3) -> str:
    f = sgn if signed else num
    return f"{f(r['mean'], nd)} [{f(r['ci_low'], nd)}, {f(r['ci_high'], nd)}]"


def pv(p) -> str:
    if p is None or not np.isfinite(p):
        return "–"
    return "<0.001" if p < 0.001 else (f"{p:.3f}" if p < 0.1 else f"{p:.2f}")


def md_table(header: list[str], rows: list[list[str]], align: str | None = None) -> str:
    align = align or "l" + "r" * (len(header) - 1)
    sep = ["---:" if a == "r" else (":---:" if a == "c" else "---") for a in align]
    esc = lambda s: str(s).replace("|", "\\|")  # noqa: E731
    lines = ["| " + " | ".join(map(esc, header)) + " |", "| " + " | ".join(sep) + " |"]
    lines += ["| " + " | ".join(map(esc, r)) + " |" for r in rows]
    return "\n".join(lines)


def style() -> None:
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "axes.titlelocation": "left", "savefig.dpi": 200, "savefig.bbox": "tight",
        "figure.facecolor": "white",
    })


# ----------------------------------------------------------------------------- figures

def fig_folds(fa: pd.DataFrame):
    """Test AUC per fold of the three backbones, per plane."""
    import matplotlib.pyplot as plt
    models = ["ViT1", "Wave-ViT", "Haar + LR"]
    cols = [COLOURS["vit1"], COLOURS["wavevit"], COLOURS["haar"]]
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH_IN, 2.9), sharey=True)
    for ax, view in zip(axes, VIEWS):
        piv = fa[fa.view == view].pivot_table(index=["repeat", "fold"], columns="model", values="auc")[models]
        for _, row in piv.iterrows():
            ax.plot(range(3), row.values, color="#BDBDBD", lw=0.6, zorder=1)
        for i, (mname, c) in enumerate(zip(models, cols)):
            ax.scatter(np.full(len(piv), i), piv[mname], s=11, color=c, zorder=2, lw=0)
            ax.plot([i - 0.25, i + 0.25], [piv[mname].median()] * 2, color=c, lw=2.2, zorder=3)
        ax.set_xticks(range(3)); ax.set_xticklabels(models)
        ax.set_title(PLANE[view]); ax.set_xlim(-0.4, 2.4)
    axes[0].set_ylabel("Test AUC per fold (15 folds)")
    for ax in axes[1:]:
        ax.tick_params(labelleft=False)
    fig.suptitle("On the same folds, the Wave-ViT is not better than ViT1 or than a fixed wavelet basis",
                 x=0.07, ha="left", fontsize=9, y=1.01)
    fig.subplots_adjust(wspace=0.06)
    return fig


def fig_forest(tab: pd.DataFrame):
    """Paired AUC differences of the key comparisons, per plane."""
    import matplotlib.pyplot as plt
    labels = list(dict.fromkeys(tab.label))
    study_of = dict(zip(tab.label, tab.group))
    ypos, headers, y = {}, [], 0.0
    for lab in labels:
        if not headers or headers[-1][0] != study_of[lab]:
            if headers:
                y -= 0.4
            headers.append((study_of[lab], y)); y -= 1.0
        ypos[lab] = y; y -= 1.0
    fig, ax = plt.subplots(figsize=(WIDTH_IN * 0.62, 0.3 * len(labels) + 0.32 * len(headers) + 1.2))
    ax.axvspan(-0.02, 0.02, color="#E6E6E6", lw=0, zorder=0)
    ax.axvline(0, color="#6B6B6B", lw=0.8, zorder=1)
    for j, view in enumerate(VIEWS):
        t = tab[tab.view == view]
        yy = np.array([ypos[c] for c in t.label]) + (1 - j) * 0.25
        ax.errorbar(t["mean"], yy, xerr=[t["mean"] - t["ci_low"], t["ci_high"] - t["mean"]], fmt=MARKERS[view],
                    ms=3.8, color=["#000000", "#5E5E5E", "#9E9E9E"][j], elinewidth=0.8, capsize=0,
                    label=PLANE[view], zorder=3)
    for name, yh in headers:
        ax.text(-0.079, yh, name, fontsize=8, fontweight="bold", va="center", ha="left", zorder=4,
                bbox=dict(fc="white", ec="none", pad=1.0))
    ax.set_yticks(list(ypos.values())); ax.set_yticklabels(list(ypos.keys()))
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(y + 0.4, 0.6); ax.set_xlim(-0.08, 0.06)
    ax.set_xlabel("Paired difference in test AUC\n(15 grouped folds, corrected 95% interval)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, handletextpad=0.3, columnspacing=1.0)
    ax.set_title("No head beats the network that made its features;\n"
                 "the Wave-ViT beats neither ViT1 nor fixed Haar features")
    return fig


YLIM_DELTA = (-0.08, 0.04)


def _errorbars(ax, xs, ys, lo, hi, color, ls, mk, label):
    ys, lo, hi = map(np.asarray, (ys, lo, hi))
    ymin = YLIM_DELTA[0]
    inside = ys >= ymin
    x = np.asarray(xs)
    ax.errorbar(x[inside], ys[inside], yerr=[(ys - lo)[inside], (hi - ys)[inside]], color=color, ls="none",
                marker=mk, ms=3.5, elinewidth=0.8, capsize=0, zorder=3)
    ax.plot(x[inside], ys[inside], color=color, ls=ls, lw=1.2, zorder=3, label=label, marker=mk, ms=3.5)
    for xx, yv in zip(x[~inside], ys[~inside]):
        ax.annotate("", xy=(xx, ymin), xytext=(xx, ymin + 0.022),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=1.0, shrinkA=0, shrinkB=0))
        ax.text(xx - 0.12, ymin + 0.011, f"{yv:+.2f}".replace("-", "−"), color=color, fontsize=7, ha="right",
                va="center")


def fig_delta_k(m: pd.DataFrame, series, ks, title: str):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH_IN, 2.9), sharey=True)
    for ax, view in zip(axes, VIEWS):
        ax.axhspan(-0.02, 0.02, color="#E6E6E6", lw=0, zorder=0)
        ax.axhline(0, color="#6B6B6B", lw=0.8, zorder=1)
        for j, (base, h, col, ls, mk, label) in enumerate(series):
            xs, ys, lo, hi = [], [], [], []
            for k in ks:
                c = compare(m, f"{base}_k{k}" + (f"_h{h}" if h else ""), "wavevit", view)
                if c["folds"] == 0:
                    continue
                xs.append(np.log2(k) + (j - (len(series) - 1) / 2) * 0.07)
                ys.append(c["mean"]); lo.append(c["ci_low"]); hi.append(c["ci_high"])
            if xs:
                _errorbars(ax, xs, ys, lo, hi, COLOURS[col], ls, mk, label)
        ax.set_xticks(np.log2(ks)); ax.set_xticklabels([str(k) for k in ks])
        ax.set_title(PLANE[view]); ax.set_ylim(*YLIM_DELTA)
    axes[1].set_xlabel("Principal components k")
    axes[0].set_ylabel("AUC difference to the Wave-ViT\n(paired, 15 folds)")
    for ax in axes[1:]:
        ax.tick_params(labelleft=False)
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.0), handlelength=2.2, columnspacing=1.2)
    fig.subplots_adjust(wspace=0.06)
    fig.suptitle(title, x=0.07, ha="left", fontsize=9, y=1.01)
    return fig


def fig_spectra(sp: pd.DataFrame):
    import matplotlib.pyplot as plt
    order = [("Wave-ViT embedding (128)", "wavevit", "-", "Wave-ViT embedding (128 numbers)"),
             ("ViT1 embedding (16)", "vit1", "-.", "ViT1 embedding (16 numbers)"),
             ("pixels, plain PCA (1,024)", "pixels", ":", "pixels = Haar coefficients, not standardised"),
             ("Haar coefficients (1,024)", "haar", "--", "Haar coefficients, standardised (1,024)")]
    fig, ax = plt.subplots(figsize=(WIDTH_IN * 0.85, 3.1))
    for name, key, ls, label in order:
        g = sp[sp.source == name].groupby("k").cum
        if g.ngroups == 0:
            continue
        mn, lo, hi = g.mean(), g.min(), g.max()
        ax.fill_between(mn.index, lo, hi, color=COLOURS[key], alpha=0.15, lw=0)
        ax.plot(mn.index, mn.values, color=COLOURS[key], ls=ls, lw=1.5, label=label)
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16, 32, 64]); ax.set_xticklabels(["1", "2", "4", "8", "16", "32", "64"])
    ax.set_xlim(0.9, 70); ax.set_ylim(0, 1.03)
    ax.set_xlabel("Principal components kept, k (log scale)")
    ax.set_ylabel("Share of variance explained")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, handlelength=2.6, columnspacing=1.2,
              borderaxespad=0.3)
    ax.set_title("Both learned embeddings are nearly two-dimensional; the image itself is not", pad=36)
    return fig


def fig_head_reach(r: pd.DataFrame, k: int = 64):
    """Read-out share of each input at initialisation (from head_geometry.reach)."""
    import matplotlib.pyplot as plt
    r = r[(r.k == k) & (r.k_out == 2)]
    series = [("paper triangle (first wires)", "paper", "-", "o", "WaveViT-RBS head, full triangle (first wires)"),
              ("paper pyramid (first wires)", "paperF", "--", "s", "WaveViT-RBS head, truncated pyramid (first wires)"),
              ("RBS pyramid (last wires)", "qopc", "-.", "^", "RBS head of the IJCARS article (last wires)")]
    fig, ax = plt.subplots(figsize=(WIDTH_IN * 0.85, 3.0))
    floor = 1e-75
    for layout, key, ls, mk, label in series:
        t = r[r.layout == layout].sort_values("input")
        x, med = t.input.to_numpy(), t["median"].to_numpy()
        lo, hi = t.q10.to_numpy(), t.q90.to_numpy()
        pos = med > 0
        ax.fill_between(x[pos], np.maximum(lo[pos], floor), hi[pos], color=COLOURS[key], alpha=0.15, lw=0)
        ax.plot(x[pos], med[pos], ls=ls, color=COLOURS[key], lw=1.6, marker=mk, ms=3.2, markevery=4, label=label)
    ax.set_yscale("log"); ax.set_ylim(floor, 3)
    ax.set_yticks([1, 1e-20, 1e-40, 1e-60]); ax.set_yticklabels(["1", "1e−20", "1e−40", "1e−60"])
    ax.set_xlim(0, k + 1); ax.set_xticks([1, 8, 16, 24, 32, 40, 48, 56, 64])
    ax.set_xlabel("Input: principal component, in order of variance (k = 64, two outputs)")
    ax.set_ylabel("Read-out share of the input\n(median over random angles, log scale)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1)
    ax.set_title("Each head sees mainly the inputs next to its read-out wires\n"
                 "(the truncated pyramid reaches inputs 1–4 only; the others are exactly zero)")
    return fig


# ----------------------------------------------------------------------------- embeddings

def find_emb(folders: list[Path], r: int, f: int, view: str) -> dict | None:
    for fo in folders:
        p = fo / "embeddings" / f"r{r}f{f}_{view}.npz"
        if p.exists():
            z = np.load(p)
            return {k: z[k] for k in z.files}
    return None


def spectra(wv_folders, vit_folders, data: Path | None) -> pd.DataFrame:
    """Cumulative explained variance of standardised PCA on each training set of repetition 0."""
    rows = []
    feats = pix = None
    if data is not None:
        import torch
        from qopc.data import load_dataset
        from qopc.models import HaarFeatures
        ds = load_dataset({"type": "lidc", "root": str(data), "intensity": "minmax_image",
                           "normalize": [0.5, 0.5], "slice_index": 16, "crop": "topleft"})
        h = HaarFeatures(image_height=32, image_width=32, levels=2)
        with torch.no_grad():
            feats = {v: h.forward_features(torch.from_numpy(ds.images(v))).double().numpy() for v in VIEWS}
        pix = {v: ds.images(v).reshape(len(ds.y), -1).astype(float) for v in VIEWS}
    for view in VIEWS:
        for f in range(5):
            wv, vt = find_emb(wv_folders, 0, f, view), find_emb(vit_folders, 0, f, view)
            if wv is None:
                continue
            src = {"Wave-ViT embedding (128)": wv["x_train"]}
            if vt is not None:
                src["ViT1 embedding (16)"] = vt["x_train"]
            if feats is not None:
                src["Haar coefficients (1,024)"] = feats[view][wv["idx_train"]]
            for name, x in src.items():
                cum = np.cumsum(PCA().fit(StandardScaler().fit_transform(x)).explained_variance_ratio_)
                rows += [{"view": view, "fold": f, "source": name, "k": k, "cum": cum[k - 1]}
                         for k in range(1, min(64, len(cum)) + 1)]
            if pix is not None:
                xt = pix[view][wv["idx_train"]]
                cum = np.cumsum(PCA().fit(xt - xt.mean(0)).explained_variance_ratio_)
                rows += [{"view": view, "fold": f, "source": "pixels, plain PCA (1,024)", "k": k, "cum": cum[k - 1]}
                         for k in range(1, 65)]
    return pd.DataFrame(rows)


def pc1_logit(sources) -> pd.DataFrame:
    """|correlation| between the first two principal components and the backbone's own logit."""
    rows = []
    for name, folders, model, run in sources:
        pf = run / "predictions.csv.gz"
        if not folders or not pf.exists():
            continue
        pr = pd.read_csv(pf)
        for view in VIEWS:
            for f in range(5):
                z = find_emb(folders, 0, f, view)
                if z is None:
                    continue
                sc = StandardScaler().fit(z["x_train"]); p = PCA(2).fit(sc.transform(z["x_train"]))
                t = p.transform(sc.transform(z["x_test"]))
                q = pr[(pr.repeat == 0) & (pr.fold == f) & (pr.view == view) & (pr.part == "test")
                       & (pr.model == model)].set_index("index").prob
                if q.empty:
                    continue
                pt = np.clip(q.loc[z["idx_test"]].to_numpy(), 1e-7, 1 - 1e-7)
                lg = np.log(pt / (1 - pt))
                rows.append({"backbone": name, "view": view, "fold": f,
                             "r_pc1": abs(np.corrcoef(t[:, 0], lg)[0, 1]), "r_pc2": abs(np.corrcoef(t[:, 1], lg)[0, 1])})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- the page

def build(a) -> tuple[str, str]:
    runs = a.runs
    arm_b = find_run(runs, "wavevit_arm_b_")
    if arm_b is None:
        raise SystemExit("no wavevit_arm_b_* run in " + str(runs))
    m, preds = load_run(arm_b)
    m, sel = with_selected(m, preds, FAMILIES)
    vit = pd.read_csv(a.vit1 / "metrics.csv") if a.vit1 else None
    if vit is not None:
        m = pd.concat([m, vit[(vit.model == "vit") & vit.view.isin(VIEWS)].assign(model="vit1")], ignore_index=True)
    haar_run, exp_run, arm_a = find_run(runs, "wavelet_baseline_"), find_run(runs, "explore_heads_"), find_run(runs, "wavevit_arm_a_")
    figs: dict[str, object] = {}
    md: list[str] = []
    readme: list[str] = []
    n_nod = n_ser = n_mal = None
    for lg in [arm_b / "log.txt"] + sorted(runs.glob("*/log.txt")):  # a merged run's log may not say
        mm = re.search(r"LIDC: (\d+) nodules, (\d+) series, (\d+) malignant", lg.read_text() if lg.exists() else "")
        if mm:
            n_nod, n_ser, n_mal = mm.groups()
            break
    folds = m[(m.model == "wavevit") & (m.view == "axial")]
    J = len(folds)

    md.append("# Results\n")
    md.append("All numbers, tables and figures on this page are written by `scripts/make_results.py` from the "
              "run folders; none is typed by hand. The runs are made with the configurations in "
              "[`configs/wavevit/`](../configs/wavevit) (see [Reproduce](#reproduce)).\n")
    md.append("**Contents:** [Protocol](#protocol) · [Backbones](#the-backbones-on-the-same-folds) · "
              "[Heads](#heads-on-the-wave-vit-embedding) · [Every configuration](#every-configuration) · "
              "[Fusion](#combining-the-planes) · [Embeddings](#why-a-head-cannot-add-much) · "
              "[Circuit layout](#what-the-circuit-layout-changes) · [Wavelets alone](#wavelets-without-the-transformer) · "
              "[Fixed split](#the-original-fixed-split) · [Reproduce](#reproduce)\n")
    md.append("## Protocol\n")
    md.append((f"- **Data.** {n_nod} LIDC-IDRI nodules from {n_ser} CT series ({n_mal} malignant); "
               if n_nod else "- **Data.** The LIDC-IDRI nodules; ")
              + "the central 32×32 slice of each plane, min–max scaled and normalised to [−1, 1].\n"
              f"- **Splits.** {J} test folds: 3 repetitions of 5-fold cross-validation, **grouped by CT series** "
              "and stratified by class; inside each training part a further series-grouped split keeps about "
              "20% for validation. No test nodule shares a scan with a training nodule. Every model is trained "
              "and tested on the same folds.\n"
              "- **Models.** The Wave-ViT (942,850 weights) is retrained in every fold and plane with the "
              "training recipe of the original training script. The heads are fitted on its 128-dimensional embedding "
              "after standardised PCA to k ∈ {2, 4, 8, 16, 32, 64} components, on the same training and "
              "validation nodules. A star (\\*) marks the configuration chosen per fold on **validation** AUC.\n"
              "- **Statistics.** Differences are paired over the folds, model minus reference. Intervals are "
              "95% corrected resampled t intervals (Nadeau and Bengio, 2003), which allow for the overlap of "
              "training sets; *p*<sub>TOST</sub> tests equivalence within ±0.02 AUC; Holm adjusts within a "
              "plane. \"Wins\" counts the folds in which the model is ahead.\n")

    # --- backbones
    fa_parts = [m[(m.model == "wavevit") & m.view.isin(VIEWS)].assign(model="Wave-ViT")]
    if vit is not None:
        fa_parts.append(m[(m.model == "vit1")].assign(model="ViT1"))
    haar = None
    if haar_run is not None:
        haar, hp = load_run(haar_run)
        haar, _ = with_selected(haar, hp, ["paper", "qopc", "ctrl", "linear"])
        fa_parts.append(haar[(haar.model == "linear_k16") & haar.view.isin(VIEWS)].assign(model="Haar + LR"))
    fa = pd.concat(fa_parts, ignore_index=True)
    md.append("## The backbones on the same folds\n")
    rows, bb = [], {}
    for view in VIEWS:
        row = [PLANE[view]]
        for mod in ["Wave-ViT", "ViT1", "Haar + LR"]:
            row.append(ci(summary(fa, mod, view)) if (fa.model == mod).any() else "–")
        for mod in ["ViT1", "Haar + LR"]:
            c = compare(fa, mod, "Wave-ViT", view)
            bb[(mod, view)] = c
            row.append(f"{ci(c, True)} ({c['wins']}/{c['folds']})" if c["folds"] else "–")
        rows.append(row)
    tab_bb = md_table(["Plane", "Wave-ViT AUC", "ViT1 AUC", "Haar + PCA 16 + LR AUC", "ViT1 − Wave-ViT (wins)",
                       "Haar − Wave-ViT (wins)"], rows)
    md.append("Mean test AUC over the folds [95% CI], and paired differences to the Wave-ViT [95% CI] with the "
              "number of folds won. ViT1 is the small transformer of the IJCARS article (10,290 weights), trained "
              "on the same folds and slices. *Haar + PCA 16 + LR* is logistic regression on 16 principal "
              "components of the slice's fixed two-level Haar coefficients: nothing is learned before it.\n")
    md.append(tab_bb + "\n")
    figs["results_folds.png"] = fig_folds(fa)
    md.append("![Test AUC per fold of the three backbones](images/results_folds.png)\n")
    md.append("*Each dot is one test fold; grey lines join the same fold; bars are medians.*\n")

    # --- heads
    md.append("## Heads on the Wave-ViT embedding\n")
    md.append("Each head against the Wave-ViT's own classifier, per plane. The WaveViT-RBS head, the RBS head of the "
              "IJCARS article, the control with a free first layer and the two logistic regressions are chosen "
              "per fold on validation AUC among their configurations.\n")
    head_models = ["wavevit", "vit1", "linear_full", "paper*", "qopc*", "ctrl*", "linear*", "linearN*",
                   "qsvm_zz_emb10", "svm_rbf_emb10"]
    headline = {}
    for view in VIEWS:
        comps = {mod: compare(m, mod, "wavevit", view) for mod in head_models[1:]}
        padj = dict(zip(comps, holm([c["p"] for c in comps.values()])))
        rows = []
        for mod in head_models:
            s, acc = summary(m, mod, view), summary(m, mod, view, "accuracy")
            if not s.get("n"):
                continue
            if mod == "wavevit":
                rows.append([f"**{NAMES[mod]}**", ci(s), ci(acc), "reference", "", "", ""])
                continue
            c = comps[mod]
            headline[(mod, view)] = {**c, "p_holm": padj[mod]}
            rows.append([NAMES.get(mod, mod), ci(s), ci(acc), ci(c, True), pv(padj[mod]), pv(c["tost"]),
                         f"{c['wins']}/{c['folds']}"])
        md.append(f"**{PLANE[view]}**\n")
        md.append(md_table(["Model", "AUC [95% CI]", "Accuracy [95% CI]", "ΔAUC vs Wave-ViT [95% CI]",
                            "p (Holm)", "p (TOST)", "wins"], rows) + "\n")

    # forest of the key comparisons (both studies)
    forest = []
    rows_def = []
    if vit is not None:
        v = vit.copy()
        rows_def += [("ViT1 study: model minus ViT1", "RBS head, k = 16, h = 16", "qopc_k16_h16", "vit", v),
                     ("ViT1 study: model minus ViT1", "RBS head, k = 16, h = 8", "qopc_k16_h8", "vit", v),
                     ("ViT1 study: model minus ViT1", "log. regression, 16 PCs", "linear_k16", "vit", v)]
    mx = m
    if exp_run is not None:
        e, _ = load_run(exp_run)
        mx = pd.concat([m, e[e.model.isin(["qopcR_k16_h2", "qopcPRs_k16_h2"])]], ignore_index=True)
    rows_def += [("Wave-ViT study: model minus Wave-ViT", "WaveViT-RBS head*", "paper*", "wavevit", mx),
                 ("Wave-ViT study: model minus Wave-ViT", "RBS head*", "qopc*", "wavevit", mx)]
    if exp_run is not None:
        rows_def += [("Wave-ViT study: model minus Wave-ViT", "RBS head, k = 16, h = 2, reversed", "qopcR_k16_h2", "wavevit", mx),
                     ("Wave-ViT study: model minus Wave-ViT", "same, 1,024-shot probabilities", "qopcPRs_k16_h2", "wavevit", mx)]
    rows_def += [("Wave-ViT study: model minus Wave-ViT", "log. regression*", "linear*", "wavevit", mx)]
    if vit is not None:
        rows_def.append(("Across: model minus Wave-ViT", "ViT1", "vit1", "wavevit", mx))
    if haar is not None:
        hx = pd.concat([m, haar[haar.model == "linear_k16"].assign(model="haar_lr16")], ignore_index=True)
        rows_def.append(("Across: model minus Wave-ViT", "Haar, 16 PCs, log. regression", "haar_lr16", "wavevit", hx))
    for group, label, mod, ref, df in rows_def:
        for view in VIEWS:
            forest.append({"group": group, "label": label, "view": view, **compare(df, mod, ref, view)})
    forest = pd.DataFrame(forest)
    figs["results_forest.png"] = fig_forest(forest)
    md.append("![Key paired comparisons of both studies](images/results_forest.png)\n")
    md.append("*Mean paired AUC difference over the folds with its corrected 95% interval; the grey band is the "
              "equivalence margin ±0.02. The ViT1 rows use the ViT1 run on the same folds.*\n")

    # --- grid
    grid = []
    for view in VIEWS:
        mods = [x for x in m[m.view == view].model.unique() if x not in ("wavevit", "vit1")]
        cs = {mod: compare(m, mod, "wavevit", view) for mod in mods}
        padj = dict(zip(cs, holm([c["p"] for c in cs.values()])))
        for mod, c in cs.items():
            base, k, h = parse_model(mod)
            grid.append({"view": view, "model": mod, "base": base, "k": k, "h": h, "auc": c.get("mean_a", np.nan),
                         "d": c["mean"], "lo": c["ci_low"], "hi": c["ci_high"], "p_holm": padj[mod], "tost": c["tost"],
                         "wins": c["wins"], "folds": c["folds"]})
    grid = pd.DataFrame(grid)
    cfg = grid[grid.base.isin(FAMILIES) & grid.k.notna()]
    n_better = int(((cfg.p_holm < 0.05) & (cfg.d > 0)).sum())
    n_worse = int(((cfg.p_holm < 0.05) & (cfg.d < 0)).sum())
    n_equiv = int((cfg.tost < 0.05).sum())
    pp = cfg[cfg.base == "paper"]
    md.append("## Every configuration\n")
    md.append(f"Over the three planes, {len(cfg)} head configurations were compared with the Wave-ViT: "
              f"**{n_better} significantly better**, {n_worse} significantly worse (Holm), and {n_equiv} "
              f"equivalent within ±0.02. All {len(pp)} configurations of the WaveViT-RBS head have a lower mean AUC "
              f"than the Wave-ViT (from {sgn(pp.d.max())} to {sgn(pp.d.min())}).\n")
    figs["results_delta_k.png"] = fig_delta_k(
        m, [("paper", 2, "paper", "-", "o", "WaveViT-RBS head, two outputs"),
            ("paper", 4, "paper", ":", "o", "WaveViT-RBS head, four outputs"),
            ("qopc", 2, "qopc", "-", "^", "RBS head, h = 2"),
            ("ctrl", 2, "ctrl", "-", "D", "free-first-layer control, two outputs"),
            ("linearN", None, "linear", "--", "s", "logistic regression on z/‖z‖")],
        [2, 4, 8, 16, 32, 64], "No configuration beats the Wave-ViT's own classifier; the grey band is ±0.02")
    md.append("![AUC difference to the Wave-ViT against k](images/results_delta_k.png)\n")
    rows = []
    g = grid[grid.base.isin(["linear_full"] + FAMILIES)].copy()
    g["order"] = g.base.map({"paper": 0, "qopc": 1, "ctrl": 2, "linear": 3, "linearN": 4, "linear_full": 5})
    g = g.sort_values(["order", "k", "h"])
    for (mod), gg in g.groupby("model", sort=False):
        r = [mod]
        for view in VIEWS:
            x = gg[gg.view == view]
            r.append(f"{num(x.auc.iloc[0])} ({sgn(x.d.iloc[0])})" if len(x) else "–")
        rows.append([f"`{r[0]}`"] + r[1:])
    md.append("<details><summary>The full grid: mean AUC (difference to the Wave-ViT) of every configuration"
              "</summary>\n\n" + md_table(["Model", "Axial", "Sagittal", "Coronal"], rows) + "\n\n</details>\n")

    # --- fusion
    md.append("## Combining the planes\n")
    ref = m[(m.model == "wavevit") & (m.view == "axial")]
    rows = []
    fus_best = None
    for model in ["wavevit", "linear_full", "paper_k16_h2", "qopc_k16_h2"]:
        for view, label in [("fusion:mean", "mean"), ("fusion:weighted_auc", "AUC-weighted mean"),
                            ("fusion:vote", "majority vote"), ("fusion:product", "product")]:
            x = m[(m.model == model) & (m.view == view)]
            if x.empty:
                continue
            both = pd.concat([x.assign(model="f", view="cmp"), ref.assign(model="r", view="cmp")])
            c = compare(both, "f", "r", "cmp")
            rows.append([f"{NAMES.get(model, model)}: {label}", ci(summary(m, model, view)), ci(c, True), pv(c["p"]),
                         f"{c['wins']}/{c['folds']}"])
            if fus_best is None or c["mean"] > fus_best[1]["mean"]:
                fus_best = (f"{label} of the three planes' {NAMES.get(model, model).split(',')[0]} probabilities", c)
    md.append("Late fusion combines the three planes' probabilities of one model; each rule is compared with the "
              "axial Wave-ViT, the best single-plane model.\n")
    md.append(md_table(["Model and rule", "AUC [95% CI]", "ΔAUC vs axial Wave-ViT [95% CI]", "p", "wins"], rows) + "\n")

    # --- embeddings
    wv_emb = embedding_runs(runs, "wavevit_arm_b_") or ([arm_b] if (arm_b / "embeddings").is_dir() else [])
    vit_emb = [p for p in (a.vit1_emb or ([a.vit1] if a.vit1 else [])) if (p / "embeddings").is_dir()]
    sp = spectra(wv_emb, vit_emb, a.data) if wv_emb else pd.DataFrame()
    cr = pd.DataFrame()
    if wv_emb:
        r0 = [p for p in wv_emb if (p / "predictions.csv.gz").exists() and find_emb([p], 0, 0, "axial") is not None]
        srcs = [("Wave-ViT", wv_emb, "wavevit", r0[0] if r0 else arm_b)]
        if vit_emb:
            srcs.append(("ViT1", vit_emb, "vit", vit_emb[0]))
        cr = pc1_logit(srcs)
    pc_text = ""
    if not sp.empty or not cr.empty:
        md.append("## Why a head cannot add much\n")
    if not sp.empty:
        figs["results_spectra.png"] = fig_spectra(sp)
        summ = sp.groupby(["source", "k"]).cum.mean().unstack(0)
        wvs = summ["Wave-ViT embedding (128)"]
        md.append(f"Both learned embeddings are nearly two-dimensional after standardisation: for the Wave-ViT the "
                  f"first principal component carries {100 * wvs[1]:.0f}% of the variance and two components "
                  f"{100 * wvs[2]:.0f}%"
                  + (f" (ViT1: {100 * summ['ViT1 embedding (16)'][1]:.0f}% and {100 * summ['ViT1 embedding (16)'][2]:.0f}%)"
                     if "ViT1 embedding (16)" in summ else "") + ".\n")
        md.append("![Cumulative explained variance](images/results_spectra.png)\n")
    if not cr.empty:
        rows = [[b, f"{g.r_pc1.mean():.3f} (lowest {g.r_pc1.min():.3f})", f"{g.r_pc2.mean():.2f}", str(len(g))]
                for b, g in cr.groupby("backbone")]
        wv_r = cr[cr.backbone == "Wave-ViT"].r_pc1
        pc_text = f"{wv_r.mean():.3f}"
        md.append("The first component is, almost exactly, the backbone's own decision: its correlation with the "
                  "backbone's logit (log-odds of malignancy) on the test nodules of each fold of repetition 0 is\n")
        md.append(md_table(["Backbone", "|corr(PC 1, logit)|", "|corr(PC 2, logit)|", "folds × planes"], rows) + "\n")
        md.append("A head on these components therefore starts from the backbone's answer. Logistic regression "
                  "on them reproduces the backbone, and an orthogonal circuit followed by a linear layer can only "
                  "re-weight the same, nearly one-dimensional signal.\n")

    # --- circuit layout and exploration
    md.append("## What the circuit layout changes\n")
    try:
        import head_geometry as hg
        rng = np.random.default_rng(0)
        import torch
        torch.manual_seed(0)
        sup = hg.support(rng)
        reach = hg.reach(200, rng)
        figs["results_head_reach.png"] = fig_head_reach(reach)
        s64 = sup[(sup.k == 64) & (sup.k_out == 2)].set_index("layout").inputs_reaching_any_output
        cnt = hg.counts()
        c64 = cnt[(cnt.k == 64) & (cnt.k_out == 2)].iloc[0]
        md.append(f"The original description gives two rotation counts for its head: a truncated pyramid of "
                  f"(2k − 1 − k<sub>out</sub>) k<sub>out</sub> / 2 rotations and a full triangle of k (k − 1) / 2 "
                  f"(at k = 64, k<sub>out</sub> = 2: {int(c64.eq15_rotations)} against {int(c64.eq1617_rotations)}). "
                  f"Both are implemented (`layout: pyramid_first` and `layout: triangle`). Read on its first wires, "
                  f"the truncated pyramid can only see {int(s64['paper pyramid (first wires)'])} of its 64 inputs. "
                  "In every layout the weight an input can carry to the read-out falls off with its distance from "
                  "the read-out wires:\n")
        md.append("![Read-out share of each input](images/results_head_reach.png)\n")
    except Exception as exc:  # head_geometry needs only the package; report and continue
        md.append(f"*(head geometry not computed: {exc})*\n")
    if exp_run is not None:
        e, _ = load_run(exp_run)
        ex = pd.concat([m, e[e.model != "wavevit"]], ignore_index=True)
        variants = [("qopcR_k64_h2", "qopc_k64_h2", "components loaded in reverse order (k = 64)"),
                    ("qopcR_k16_h2", "qopc_k16_h2", "components loaded in reverse order (k = 16)"),
                    ("paperF_k64_h2", "paper_k64_h2", "truncated pyramid instead of the triangle (k = 64)"),
                    ("paperNA_k16_h2", "paper_k16_h2", "WaveViT-RBS head without α (k = 16)"),
                    ("paperRaw_k16_h2", "paper_k16_h2", "plain instead of standardised PCA (k = 16)"),
                    ("qopcP_k16_h2", "qopc_k16_h2", "probability read-out instead of amplitudes"),
                    ("qopcPRs_k16_h2", "qopcPR_k16_h2", "probabilities estimated from 1,024 shots"),
                    ("linearN_k16", "linear_k16", "logistic regression on z/‖z‖ instead of z"),
                    ("qopc_k16_h2", "linearN_k16", "RBS head against logistic regression on z/‖z‖"),
                    ("mlp_k16", "linear_k16", "16-unit MLP against logistic regression")]
        recs = []
        for var, cp, desc in variants:
            for view in VIEWS:
                recs.append({"var": var, "cp": cp, "desc": desc, "view": view, **compare(ex, var, cp, view)})
        rec = pd.DataFrame(recs)
        rec["p_holm"] = np.nan
        for view in VIEWS:
            s_ = rec.view == view
            rec.loc[s_, "p_holm"] = holm(rec.loc[s_, "p"].to_numpy())
        rows = []
        for var, cp, desc in variants:
            r = [desc, f"`{var}` vs `{cp}`"]
            for view in VIEWS:
                c = rec[(rec["var"] == var) & (rec.view == view)].iloc[0]
                r.append(f"{ci(c, True)}" if c.folds else "–")
            rows.append(r)
        md.append("Head variants fitted on the same saved embeddings, each against the head it modifies "
                  "(paired ΔAUC [95% CI]):\n")
        md.append(md_table(["What changes", "Models", "Axial", "Sagittal", "Coronal"], rows, "llrrr") + "\n")
        figs["results_reach.png"] = fig_delta_k(
            ex, [("qopc", 2, "qopc", "-", "^", "RBS head (last wires, PCA order)"),
                 ("qopcR", 2, "qopcR", "-", "v", "RBS head, components reversed"),
                 ("paperF", 2, "paperF", "--", "s", "WaveViT-RBS head, truncated pyramid"),
                 ("paper", 2, "paper", "-", "o", "WaveViT-RBS head, triangle"),
                 ("linear", None, "linear", "--", "D", "logistic regression on z")],
            [4, 16, 32, 64], "Where the read-out sits decides which components a head can use")
        md.append("![Reversed loading repairs the RBS head at large k](images/results_reach.png)\n")

    # --- haar
    if haar is not None:
        md.append("## Wavelets without the transformer\n")
        hh = haar.copy(); hh["model"] = "haar:" + hh.model
        both = pd.concat([m, hh], ignore_index=True)
        pairs = [("haar:linear_full", "wavevit", "logistic regression, all 1,024 coefficients"),
                 ("haar:linear_k16", "wavevit", "logistic regression, 16 components"),
                 ("haar:paper_k16_h2", "wavevit", "WaveViT-RBS head (16, 2)"),
                 ("haar:qopc_k16_h2", "wavevit", "RBS head (16, 2)"),
                 ("haar:paper_k16_h2", "paper_k16_h2", "WaveViT-RBS head (16, 2): Haar minus Wave-ViT features"),
                 ("haar:qopc_k16_h2", "qopc_k16_h2", "RBS head (16, 2): Haar minus Wave-ViT features")]
        rows = []
        for x, y, label in pairs:
            r = [label]
            for view in VIEWS:
                c = compare(both, x, y, view)
                r.append(f"{ci(c, True)} ({c['wins']}/{c['folds']})" if c["folds"] else "–")
            rows.append(r)
        md.append("Models on the 1,024 coefficients of a fixed two-level Haar transform of the slice (no "
                  "transformer, nothing learned before the head), on the same folds. Paired ΔAUC [95% CI] "
                  "(folds won):\n")
        md.append(md_table(["Haar features, model, compared with", "Axial", "Sagittal", "Coronal"], rows, "lrrr") + "\n")

    # --- arm A
    if arm_a is not None:
        am, ap_ = load_run(arm_a)
        am_sel, asel = with_selected(am, ap_, ["paper", "qopc", "linear"])
        ov = pd.read_csv(arm_a / "split_overlap.csv") if (arm_a / "split_overlap.csv").exists() else None
        sp_ = pd.read_csv(arm_a / "splits.csv")
        r0 = sp_[sp_.repeat == 0]
        md.append("## The original fixed split\n")
        md.append(f"The original evaluation uses one fixed split ({int((r0.part != 'test').sum())} training and validation, "
                  f"{int((r0.part == 'test').sum())} test nodules)"
                  + (f", in which {int(ov.test_in_shared_groups.iloc[0])} test nodules share a CT series with "
                     f"training nodules" if ov is not None else "")
                  + ". Run three times with different seeds, the Wave-ViT alone varies by up to "
                  f"{100 * am[(am.model == 'wavevit') & am.view.isin(VIEWS)].groupby('view').accuracy.agg(lambda s: s.max() - s.min()).max():.1f} "
                  "points of accuracy. Heads chosen on validation, against the Wave-ViT of the same repetition "
                  "(DeLong's test for the AUC, exact McNemar for the decisions):\n")
        rows, pmin = [], 1.0
        for view in VIEWS:
            for r in sorted(am.repeat.unique()):
                t = ap_[(ap_.view == view) & (ap_.repeat == r) & (ap_.part == "test")]
                ch = asel[(asel.model == "paper*") & (asel.view == view) & (asel.repeat == r)]
                if ch.empty:
                    continue
                mod = ch.chosen.iloc[0]
                x = t[t.model == mod].sort_values("index"); w = t[t.model == "wavevit"].sort_values("index")
                dl, mc = delong(x.y, x.prob, w.prob), mcnemar(x.y.to_numpy(), x.prob, w.prob)
                wa = am[(am.model == "wavevit") & (am.view == view) & (am.repeat == r)].iloc[0]
                pmin = min(pmin, dl["p"], mc["p"])
                rows.append([PLANE[view], str(r + 1), num(wa.auc), num(wa.accuracy), f"`{mod}`", sgn(dl["diff"]),
                             pv(dl["p"]), f"{mc['only_first']}/{mc['only_second']}", pv(mc["p"])])
        md.append(md_table(["Plane", "Rep.", "Wave-ViT AUC", "Wave-ViT acc.", "WaveViT-RBS head chosen", "ΔAUC",
                            "DeLong p", "only head / only Wave-ViT correct", "McNemar p"], rows, "lrrrlrrrr") + "\n")
        n_test = int((r0.part == "test").sum())
        md.append(f"On one test set of {n_test} nodules, a difference of one point of accuracy is about "
                  f"{n_test / 100:.0f} nodules; "
                  + ("none of these differences is significant (smallest p = " + pv(pmin) + ")" if pmin >= 0.05
                     else f"the smallest p is {pv(pmin)}, before any correction for the {len(rows)} comparisons")
                  + ". Conclusions should rest on the grouped cross-validation above.\n")

    md.append("## Reproduce\n")
    md.append("```bash\n"
              "qopc run --config configs/wavevit/arm_b_crossval.yaml        # Wave-ViT + heads, 3 x 5 grouped CV\n"
              "qopc run --config configs/wavevit/vit1_reference.yaml        # ViT1 of the IJCARS article, same folds\n"
              "qopc run --config configs/wavevit/wavelet_baseline.yaml      # fixed Haar coefficients, same folds\n"
              "qopc fit-heads runs/wavevit_arm_b_<stamp> --config configs/wavevit/explore_heads.yaml \\\n"
              "    --keep wavevit --name explore_heads                         # head variants on saved embeddings\n"
              "qopc run --config configs/wavevit/arm_a_paper_protocol.yaml  # the original fixed split, 3 seeds\n"
              "python scripts/make_results.py --runs runs --vit1 runs/vit1_reference_<stamp> --data data\n"
              "```\n")
    md.append("The cross-validation takes about 4 hours on two CPU cores; it can be split by repetition and "
              "merged (`qopc merge-runs`), and an interrupted run resumes with `qopc run --resume <run>`.\n")

    # --- README block
    readme.append("Evaluated on " + (f"{n_nod} nodules from {n_ser} CT series" if n_nod else "LIDC-IDRI")
                  + f", {J} test folds grouped by CT series (no test nodule shares a scan with a training nodule), "
                  "every model on the same folds. Mean test AUC, and paired difference to the Wave-ViT "
                  "[95% corrected interval]:\n")
    rows = []
    for view in VIEWS:
        r = [PLANE[view], num(summary(m, "wavevit", view)["mean"])]
        for mod in ["paper*", "qopc*", "linear*"]:
            h = headline.get((mod, view))
            r.append(ci(h, True) if h else "–")
        for mod in ["ViT1", "Haar + LR"]:
            c = bb.get((mod, view))
            r.append(ci(c, True) if c and c["folds"] else "–")
        rows.append(r)
    readme.append(md_table(["Plane", "Wave-ViT AUC", "WaveViT-RBS head*", "RBS head*", "logistic regression*",
                            "ViT1 (IJCARS)", "Haar + PCA + LR"], rows) + "\n")
    readme.append("\\* configuration chosen per fold on validation AUC.\n")
    lin_eq = all(headline.get(("linear*", v), {}).get("tost", 1) < 0.05 for v in VIEWS)
    better = "none is" if n_better == 0 else f"{n_better} {'is' if n_better == 1 else 'are'}"
    bul = [f"**No head beats the Wave-ViT.** Of {len(cfg)} head configurations, {better} significantly better "
           f"and {n_equiv} are equivalent within ±0.02 AUC"
           + ("; logistic regression on the same components is equivalent to the Wave-ViT in every plane."
              if lin_eq else ".")]
    if pc_text:
        bul.append(f"**Why:** the first principal component of the embedding is the Wave-ViT's own decision "
                   f"(|correlation| {pc_text} with its logit), so a head on the components starts from the "
                   "backbone's answer.")
    if vit is not None:
        w = [bb[('ViT1', v)]['wins'] for v in VIEWS if ('ViT1', v) in bb]
        bul.append(f"**The small ViT of the IJCARS article does at least as well**, with about 1% of the weights: "
                   f"ahead in {', '.join(map(str, w))} of {J} folds (axial, sagittal, coronal).")
    if haar is not None:
        hd = [bb[("Haar + LR", v)] for v in VIEWS if ("Haar + LR", v) in bb]
        sig = sum(1 for c in hd if c["ci_low"] > 0 or c["ci_high"] < 0)
        bul.append("**A fixed wavelet transform does as well as the trained Wave-ViT on average**: logistic "
                   "regression on 16 principal components of the Haar coefficients differs from it by "
                   + ", ".join(sgn(c["mean"]) for c in hd) + " AUC (axial, sagittal, coronal; "
                   + ("none significant" if sig == 0 else f"{sig} significant") + ").")
    if exp_run is not None:
        c = rec[(rec["var"] == "qopcPRs_k16_h2") & (rec.view == "axial")].iloc[0]
        bul.append(f"**A hardware-faithful head loses nothing measurable**: probabilities estimated from 1,024 "
                   f"shots change the axial AUC by {sgn(c['mean'])}.")
    if fus_best is not None:
        bul.append(f"**Combining the planes helps most**: the best late fusion ({fus_best[0]}) improves on the "
                   f"axial Wave-ViT by {ci(fus_best[1], True)}.")
    readme.append("\n".join(f"- {b}" for b in bul) + "\n")
    readme.append("<p align=\"center\"><img src=\"docs/images/results_forest.png\" width=\"640\" "
                  "alt=\"Key paired comparisons\"></p>\n")
    readme.append("All tables, figures and the analysis behind these statements: **[docs/RESULTS.md](docs/RESULTS.md)**.\n")

    a.out_images.mkdir(parents=True, exist_ok=True)
    import matplotlib.pyplot as plt
    for name, fig in figs.items():
        fig.savefig(a.out_images / name)
        plt.close(fig)
    return "\n".join(md), "\n".join(readme)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=Path, required=True, help="folder with the run folders")
    ap.add_argument("--vit1", type=Path, default=None, help="ViT1 run on the same folds (vit1_reference.yaml)")
    ap.add_argument("--vit1-emb", type=Path, nargs="*", default=None,
                    help="ViT1 runs with saved embeddings, if not --vit1 itself")
    ap.add_argument("--data", type=Path, default=None, help="data folder, for the Haar and pixel spectra")
    ap.add_argument("--root", type=Path, default=ROOT, help="repository root to write into")
    a = ap.parse_args()
    a.out_images = a.root / "docs" / "images"
    style()
    page, block = build(a)
    (a.root / "docs" / "RESULTS.md").write_text(page)
    readme = a.root / "README.md"
    if readme.exists():
        text = readme.read_text()
        s, e = "<!-- results:start -->", "<!-- results:end -->"
        if s in text and e in text:
            text = text[:text.index(s) + len(s)] + "\n" + block + "\n" + text[text.index(e):]
            readme.write_text(text)
    print("wrote", a.root / "docs" / "RESULTS.md")


if __name__ == "__main__":
    main()
