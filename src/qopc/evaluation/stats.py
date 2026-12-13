r"""Statistics for comparing models evaluated on the same cross-validation folds.

With ``R`` repetitions of ``K``-fold cross-validation, the per-fold differences
:math:`d_1, \dots, d_J` (``J = R K``) between two models are not independent: the
training sets overlap. Nadeau and Bengio (2003) correct the variance of their mean,

.. math::

    \widehat{\operatorname{Var}}(\bar d) = \Big(\frac1J + \frac{n_\text{test}}{n_\text{train}}\Big) s_d^2,

and use a Student-t with ``J - 1`` degrees of freedom. :func:`corrected_ttest`
implements it, :func:`tost` the two one-sided tests of equivalence within a margin
:math:`\pm\delta`, and :func:`holm` the Holm step-down adjustment for many
comparisons. With a single fold (holdout) the correction term is undefined and the
plain paired t-test is used.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

__all__ = ["corrected_ttest", "tost", "holm", "mean_ci"]


def _corrected_se(d: np.ndarray, n_train: float, n_test: float) -> float:
    j = len(d)
    corr = (1.0 / j + n_test / n_train) if j > 1 else 1.0
    return float(np.sqrt(corr * np.var(d, ddof=1))) if j > 1 else float("nan")


def corrected_ttest(d, n_train: float, n_test: float) -> dict:
    """Mean difference, corrected 95% CI and two-sided p-value."""
    d = np.asarray(d, dtype=float)
    d = d[~np.isnan(d)]
    j = len(d)
    if j < 2:
        return {"mean": float(d.mean()) if j else float("nan"), "ci_low": float("nan"),
                "ci_high": float("nan"), "p": float("nan"), "n": j}
    se = _corrected_se(d, n_train, n_test)
    t_crit = stats.t.ppf(0.975, j - 1)
    t = d.mean() / se if se > 0 else np.inf * np.sign(d.mean())
    p = 2 * stats.t.sf(abs(t), j - 1) if np.isfinite(t) else 0.0
    return {"mean": float(d.mean()), "ci_low": float(d.mean() - t_crit * se),
            "ci_high": float(d.mean() + t_crit * se), "p": float(p), "n": j}


def tost(d, margin: float, n_train: float, n_test: float) -> float:
    """p-value of the two one-sided tests that ``|mean difference| < margin``.

    A small p (e.g. < 0.05) supports equivalence within the margin.
    """
    d = np.asarray(d, dtype=float)
    d = d[~np.isnan(d)]
    j = len(d)
    if j < 2:
        return float("nan")
    se = _corrected_se(d, n_train, n_test)
    if se == 0:
        return 0.0 if abs(d.mean()) < margin else 1.0
    p_low = stats.t.sf((d.mean() + margin) / se, j - 1)
    p_high = stats.t.cdf((d.mean() - margin) / se, j - 1)
    return float(max(p_low, p_high))


def holm(pvalues) -> np.ndarray:
    """Holm-adjusted p-values (NaNs are kept as NaN)."""
    p = np.asarray(pvalues, dtype=float)
    out = np.full_like(p, np.nan)
    ok = np.flatnonzero(~np.isnan(p))
    order = ok[np.argsort(p[ok])]
    m = len(order)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        out[i] = running
    return out


def mean_ci(values, n_train: float, n_test: float) -> tuple[float, float, float]:
    """Mean of per-fold values with a corrected 95% CI (same correction as above)."""
    r = corrected_ttest(np.asarray(values) - 0.0, n_train, n_test)
    return r["mean"], r["ci_low"], r["ci_high"]
