r"""Late (decision-level) fusion of the per-plane probabilities.

For one model and one fold, let :math:`p_v` be the test probability of plane ``v``
and :math:`q_v` its validation probability. The rules are:

``mean``
    :math:`\bar p = \frac1V \sum_v p_v`.
``weighted_auc``
    :math:`\sum_v w_v p_v` with :math:`w_v \propto \mathrm{AUC}_v^{\text{val}}` (the
    paper's "weights derived from the validation AUC of each plane").
``vote``
    fraction of planes with :math:`p_v \ge 1/2` (majority vote; ties give 1/2).
``product``
    :math:`\prod_v p_v / (\prod_v p_v + \prod_v (1-p_v))` (independent-evidence rule).
``stacking``
    logistic regression on the validation logits :math:`\operatorname{logit} q_v`,
    applied to the test logits.

Weights and the stacking model use the validation set only; the test set is
touched once, to score the fused prediction.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

__all__ = ["FUSION_RULES", "fuse"]
FUSION_RULES = ("mean", "weighted_auc", "vote", "product", "stacking")


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fuse(rule: str, test_probs: np.ndarray, val_probs: np.ndarray | None = None,
         y_val: np.ndarray | None = None) -> np.ndarray:
    """Fuse per-plane probabilities.

    Args:
        rule: One of :data:`FUSION_RULES`.
        test_probs: ``(N_test, V)`` probabilities, one column per plane.
        val_probs: ``(N_val, V)`` validation probabilities (needed by
            ``weighted_auc`` and ``stacking``).
        y_val: Validation labels.
    """
    p = np.asarray(test_probs, dtype=float)
    if rule == "mean":
        return p.mean(axis=1)
    if rule == "vote":
        return (p >= 0.5).mean(axis=1)
    if rule == "product":
        lp, ln = np.log(np.clip(p, 1e-12, 1)).sum(1), np.log(np.clip(1 - p, 1e-12, 1)).sum(1)
        return 1.0 / (1.0 + np.exp(ln - lp))
    if val_probs is None or y_val is None:
        raise ValueError(f"rule {rule!r} needs validation probabilities and labels")
    q = np.asarray(val_probs, dtype=float)
    if rule == "weighted_auc":
        aucs = np.array([roc_auc_score(y_val, q[:, v]) for v in range(q.shape[1])])
        w = aucs / aucs.sum()
        return p @ w
    if rule == "stacking":
        meta = LogisticRegression(C=1.0, max_iter=1000).fit(_logit(q), y_val)
        return meta.predict_proba(_logit(p))[:, 1]
    raise ValueError(f"unknown fusion rule {rule!r}")
