r"""Quantum-kernel support vector machines (QSVM) and classical SVM baselines.

The article compares its pipeline with a QSVM on 10 image features obtained by PCA or
by the 2-D DCT (its Table 7). This module implements the standard construction:

Features (fitted on the training images of the fold only)
    ``pca``  first ``n`` principal components of the flattened pixels;
    ``dct``  the ``n`` lowest-frequency coefficients of the orthonormal 2-D DCT-II, in
             zig-zag order (the JPEG ordering).
    Features are min-max scaled to ``[0, pi]`` with training extremes (clipped).

Kernels  ``K(x, x') = |<phi(x)|phi(x')>|^2`` (fidelity kernels), simulated exactly
    ``zz``     the ZZ feature map of Havlicek et al. (2019), two repetitions, linear
               entanglement: ``|phi(x)> = (U_Z(x) H^n)^2 |0>``,
               ``U_Z(x) = exp(i sum_i x_i Z_i + i sum_i (pi - x_i)(pi - x_{i+1}) Z_i Z_{i+1})``.
               ``n`` qubits, ``2^n`` amplitudes (1024 for n = 10).
    ``unary``  unary amplitude encoding with the RBS loader of this package:
               ``|phi(x)> = |x / ||x||>`` in the Hamming-weight-one subspace, hence
               ``K(x, x') = (x_hat . x_hat')^2``, a classical polynomial kernel.
    ``angle``  angle encoding, one qubit per feature: ``|phi(x)> = (x)_i RY(x_i)|0>``, hence
               ``K(x, x') = prod_i cos^2((x_i - x'_i) / 2)`` (a product state: no entanglement).
    ``rbf``    classical Gaussian kernel (scikit-learn ``SVC(kernel="rbf", gamma="scale")``).

Training: ``SVC(kernel="precomputed", C)`` for ``C`` in a small grid; ``C`` is chosen by
validation AUC; probabilities come from a one-dimensional logistic calibration of the
decision values on the validation set (Platt scaling without internal cross-validation).
"""
from __future__ import annotations

import time

import numpy as np
from scipy.fft import dctn
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.svm import SVC

__all__ = ["zigzag_indices", "dct_features", "zz_states", "unary_states", "angle_kernel", "fidelity_kernel",
           "fit_svm_family"]


# ----------------------------------------------------------------------------- features
def zigzag_indices(h: int, w: int) -> list[tuple[int, int]]:
    """JPEG zig-zag order of an ``h x w`` grid (low frequencies first)."""
    out = []
    for s in range(h + w - 1):
        diag = [(i, s - i) for i in range(max(0, s - w + 1), min(h, s + 1))]
        out += diag if s % 2 else diag[::-1]
    return out


def dct_features(images: np.ndarray, shape: tuple, n: int) -> np.ndarray:
    """The ``n`` lowest-frequency orthonormal DCT-II coefficients of each image."""
    imgs = images.reshape(len(images), *shape)
    coef = dctn(imgs, type=2, norm="ortho", axes=(1, 2))
    idx = zigzag_indices(*shape)[:n]
    return np.stack([coef[:, i, j] for i, j in idx], axis=1)


class _Scaler:
    """Min-max to ``[0, pi]`` with training extremes, clipped."""

    def fit(self, x):
        self.lo, self.hi = x.min(0), x.max(0)
        return self

    def transform(self, x):
        span = np.where(self.hi > self.lo, self.hi - self.lo, 1.0)
        return np.clip((x - self.lo) / span, 0.0, 1.0) * np.pi


# ----------------------------------------------------------------------------- states
def _walsh_hadamard(psi: np.ndarray, n: int) -> np.ndarray:
    """Apply ``H^{(x)n}`` to a batch of states ``(B, 2^n)`` (fast Walsh-Hadamard transform)."""
    psi = psi.reshape(len(psi), *([2] * n))
    for q in range(n):
        a = np.take(psi, 0, axis=q + 1)
        b = np.take(psi, 1, axis=q + 1)
        psi = np.stack([(a + b), (a - b)], axis=q + 1) / np.sqrt(2.0)
    return psi.reshape(len(psi), 2 ** n)


def _z_signs(n: int) -> np.ndarray:
    """``z[b, i] = (-1)^{b_i}``, wire 0 the most significant bit."""
    b = np.arange(2 ** n)[:, None] >> (n - 1 - np.arange(n))[None, :] & 1
    return 1.0 - 2.0 * b


def zz_states(x: np.ndarray, reps: int = 2) -> np.ndarray:
    """States of the ZZ feature map (linear entanglement), shape ``(B, 2^n)``, complex."""
    bsz, n = x.shape
    z = _z_signs(n)                                        # (2^n, n)
    pair = (np.pi - x[:, :-1]) * (np.pi - x[:, 1:])        # (B, n-1)
    phase = x @ z.T + pair @ (z[:, :-1] * z[:, 1:]).T      # (B, 2^n)
    psi = np.zeros((bsz, 2 ** n), dtype=complex)
    psi[:, 0] = 1.0
    for _ in range(reps):
        psi = _walsh_hadamard(psi, n)
        psi = psi * np.exp(1j * phase)
    return psi


def unary_states(x: np.ndarray) -> np.ndarray:
    """Unary amplitude encoding ``x / ||x||`` (the RBS loader's output), shape ``(B, n)``."""
    nrm = np.linalg.norm(x, axis=1, keepdims=True)
    out = np.where(nrm > 0, x / np.where(nrm > 0, nrm, 1.0), 0.0)
    out[nrm[:, 0] == 0, 0] = 1.0
    return out


def angle_kernel(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Fidelity kernel of the angle encoding ``(x)_i RY(x_i)|0>``: ``prod_i cos^2((a_i - b_i)/2)``."""
    return np.prod(np.cos((a[:, None, :] - b[None, :, :]) / 2.0) ** 2, axis=2)


def fidelity_kernel(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``K_ij = |<a_i|b_j>|^2`` for two batches of states."""
    return np.abs(a.conj() @ b.T) ** 2


# ----------------------------------------------------------------------------- training
def _calibrated(svc, k_val, y_val, k_test):
    dv, dt = svc.decision_function(k_val), svc.decision_function(k_test)
    cal = LogisticRegression(C=1e6, max_iter=1000).fit(dv[:, None], y_val)
    return cal.predict_proba(dv[:, None])[:, 1], cal.predict_proba(dt[:, None])[:, 1]


def fit_svm_family(images: np.ndarray, shape: tuple, y: np.ndarray, split, cfg: dict, seed: int = 0,
                   embeddings: np.ndarray | None = None) -> list[dict]:
    """Fit every (feature, kernel) combination of ``cfg`` on one split; return predictions.

    ``cfg`` keys: ``features`` (``["pca", "dct"]``; ``"emb"`` = PCA of the standardised
    backbone embeddings, which needs ``embeddings``), ``n_components`` (10), ``kernels``
    (``["zz", "unary", "rbf"]``), ``C`` (``[0.1, 1, 10]``), ``zz_reps`` (2).
    """
    n = int(cfg.get("n_components", 10))
    tr, va, te = split.train, split.val, split.test
    out = []
    for feat in cfg.get("features", ["pca", "dct"]):
        if feat == "pca":
            pca = PCA(n_components=n, random_state=seed).fit(images[tr])
            f = pca.transform(images)
        elif feat == "dct":
            f = dct_features(images, shape, n)
        elif feat == "emb":
            if embeddings is None:
                raise ValueError("feature 'emb' needs the backbone embeddings")
            from sklearn.preprocessing import StandardScaler

            sc = StandardScaler().fit(embeddings[tr])
            f = PCA(n_components=n, random_state=seed).fit(sc.transform(embeddings[tr])).transform(sc.transform(embeddings))
        else:
            raise ValueError(f"unknown feature {feat!r}")
        xs = _Scaler().fit(f[tr]).transform(f)
        for kern in cfg.get("kernels", ["zz", "unary", "rbf"]):
            t0 = time.perf_counter()
            if kern not in ("zz", "unary", "angle", "rbf"):
                raise ValueError(f"unknown kernel {kern!r}")
            # bandwidth: the ZZ map sees  b * x  (Shaydulin & Wild); other kernels b = 1
            bands = [float(b) for b in cfg.get("zz_bandwidth", [0.05, 0.1, 0.25, 0.5, 1.0])] if kern == "zz" else [1.0]
            best = None
            for band in bands:
                if kern == "zz":
                    st = zz_states(band * xs, int(cfg.get("zz_reps", 2)))
                elif kern == "unary":
                    st = unary_states(xs)
                if kern in ("zz", "unary"):
                    k_tr, k_va, k_te = (fidelity_kernel(st[tr], st[tr]), fidelity_kernel(st[va], st[tr]),
                                        fidelity_kernel(st[te], st[tr]))
                elif kern == "angle":
                    k_tr, k_va, k_te = (angle_kernel(xs[tr], xs[tr]), angle_kernel(xs[va], xs[tr]),
                                        angle_kernel(xs[te], xs[tr]))
                for c in cfg.get("C", [0.1, 1.0, 10.0]):
                    if kern == "rbf":
                        svc = SVC(C=c, kernel="rbf", gamma="scale").fit(xs[tr], y[tr])
                        kv, kt = xs[va], xs[te]
                    else:
                        svc = SVC(C=c, kernel="precomputed").fit(k_tr, y[tr])
                        kv, kt = k_va, k_te
                    auc = roc_auc_score(y[va], svc.decision_function(kv))
                    if best is None or auc > best[0]:
                        best = (auc, c, svc, kv, kt, band)
            _, c, svc, kv, kt, band = best
            p_val, p_test = _calibrated(svc, kv, y[va], kt)
            secs = time.perf_counter() - t0
            t1 = time.perf_counter()
            svc.decision_function(kt)
            infer = 1000 * (time.perf_counter() - t1) / max(1, len(te))
            name = (f"svm_rbf_{feat}{n}" if kern == "rbf" else f"qsvm_{kern}_{feat}{n}")
            out.append({"name": name, "p_val": p_val, "p_test": p_test, "C": c, "bandwidth": band, "n_components": n,
                        "n_params": int(svc.n_support_.sum()) + 1, "seconds": secs, "infer_ms": infer})
    return out
