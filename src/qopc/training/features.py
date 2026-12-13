r"""From a trained ViT to the inputs of the heads.

1. :func:`extract_embeddings` - the [CLS] vector after the pre-classifier LayerNorm
   for every image (Eq. 1-6 of the paper);
2. :class:`FeaturePipeline` - ``StandardScaler`` then ``PCA(k)``, both fitted on the
   *training* embeddings only and applied unchanged to validation and test.
   With ``k = None`` only the scaler is applied (``linear_full`` baseline).
   ``post="minmax"`` then maps every component to [0, 1] with the training
   minimum and maximum (test values are clipped). The probability read-out needs
   this or a bias wire: squared amplitudes are even functions of the input, so on
   centred PCA scores they cannot tell ``z`` from ``-z``.

The number of fitted constants (scaler means/scales, PCA mean and components) is
reported by :meth:`FeaturePipeline.n_constants`; they are part of the deployed
model even though they are not trained by gradient descent.
"""
from __future__ import annotations

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

__all__ = ["extract_embeddings", "FeaturePipeline"]


@torch.no_grad()
def extract_embeddings(vit, images: torch.Tensor, device="cpu", batch_size: int = 256,
                       use_layernorm: bool = True) -> np.ndarray:
    """[CLS] embeddings of ``images`` (shape ``(N, 1, H, W)``) as a float64 array."""
    vit.eval()
    out = []
    for i in range(0, len(images), batch_size):
        out.append(vit.forward_features(images[i:i + batch_size].to(device), use_layernorm).double().cpu())
    return torch.cat(out).numpy()


class FeaturePipeline:
    """Standardise (or only centre), then optionally project on the first ``k`` principal components.

    ``standardize=False`` gives plain PCA of the centred embeddings, ``W^T (v - mu)``,
    as in Eq. 11 of the Wave-ViT paper.
    """

    def __init__(self, k: int | None, seed: int = 0, post: str = "none", standardize: bool = True) -> None:
        if post not in ("none", "minmax"):
            raise ValueError(f"unknown post-processing {post!r}")
        self.k, self.post, self.standardize = k, post, standardize
        self.scaler = StandardScaler(with_std=standardize)
        self.pca = PCA(n_components=k, random_state=seed) if k else None
        self.lo = self.hi = None

    def fit(self, x: np.ndarray) -> "FeaturePipeline":
        z = self.scaler.fit_transform(x)
        if self.pca is not None:
            z = self.pca.fit_transform(z)
        if self.post == "minmax":
            self.lo, self.hi = z.min(axis=0), z.max(axis=0)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        z = self.scaler.transform(x)
        z = self.pca.transform(z) if self.pca is not None else z
        if self.post == "minmax":
            span = np.where(self.hi > self.lo, self.hi - self.lo, 1.0)
            z = np.clip((z - self.lo) / span, 0.0, 1.0)
        return z

    @property
    def explained_variance(self) -> float:
        return float(self.pca.explained_variance_ratio_.sum()) if self.pca is not None else 1.0

    def n_constants(self, d: int) -> int:
        """Fitted constants: 2d (scaler; d when only centring) + k d + d (PCA) + 2k (min-max, if used)."""
        k = self.k if self.k else d
        return ((2 if self.standardize else 1) * d + ((self.k * d + d) if self.pca is not None else 0)
                + (2 * k if self.post == "minmax" else 0))
