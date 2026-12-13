r"""Unary amplitude encoding with the diagonal RBS loader.

A unit vector :math:`v \in \mathbb{R}^n` is loaded as
:math:`|v\rangle = \sum_w v_w |e_w\rangle` by:

1. an ``X`` gate on wire 0 (state :math:`|e_0\rangle`);
2. the RBS cascade on pairs ``(0,1), (1,2), ..., (n-2, n-1)`` with angles
   :math:`\alpha_1, \dots, \alpha_{n-1}` computed here.

With the RBS convention of :mod:`qopc.quantum.conventions` the cascade produces

.. math::

    v_0 = \cos\alpha_1,\quad
    v_k = \Big(\prod_{m=1}^{k}\sin\alpha_m\Big)\cos\alpha_{k+1}\ (1\le k\le n-2),\quad
    v_{n-1} = \prod_{m=1}^{n-1}\sin\alpha_m,

so the angles are

.. math::

    \alpha_k = \operatorname{atan2}\big(\lVert v_{k:}\rVert, v_{k-1}\big)
    \ (1\le k\le n-2), \qquad
    \alpha_{n-1} = \operatorname{atan2}(v_{n-1}, v_{n-2}).

The first ``n-2`` angles lie in :math:`[0, \pi]` and fix the magnitudes and the
signs of ``v_0 .. v_{n-3}``; the last angle lies in :math:`(-\pi, \pi]` and fixes
the signs of the last two entries. ``atan2`` keeps the formulas valid when a tail
of the vector is zero (the remaining angles are then 0).
"""
from __future__ import annotations

import numpy as np
import torch

__all__ = ["normalize_rows", "loader_angles", "loader_amplitudes"]


def normalize_rows(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Scale each row to unit Euclidean norm (Eq. 8 of the paper).

    Rows with norm below ``eps`` are mapped to the first basis vector, so the
    loader always receives a valid state; such rows carry no information anyway.
    """
    norms = x.norm(dim=-1, keepdim=True)
    safe = torch.where(norms > eps, norms, torch.ones_like(norms))
    out = x / safe
    if torch.any(norms <= eps):
        fallback = torch.zeros_like(x)
        fallback[..., 0] = 1.0
        out = torch.where(norms > eps, out, fallback)
    return out


def loader_angles(v: torch.Tensor) -> torch.Tensor:
    """Angles of the diagonal loader for unit vectors ``v`` of shape (B, n).

    Returns:
        Tensor of shape (B, n - 1). For ``n = 1`` the result is empty.
    """
    if v.ndim != 2:
        raise ValueError(f"expected a (B, n) tensor, got shape {tuple(v.shape)}")
    n = v.shape[1]
    if n == 1:
        return v.new_zeros((v.shape[0], 0))
    # tail[:, k] = || v[:, k:] ||
    sq = v * v
    tail = torch.sqrt(torch.flip(torch.cumsum(torch.flip(sq, [1]), 1), [1]))
    angles = [torch.atan2(tail[:, k], v[:, k - 1]) for k in range(1, n - 1)]
    angles.append(torch.atan2(v[:, n - 1], v[:, n - 2]))
    return torch.stack(angles, dim=1)


def loader_amplitudes(angles: torch.Tensor) -> torch.Tensor:
    """Inverse map: the amplitudes the diagonal loader produces from its angles.

    Used by the tests to check :func:`loader_angles` without any simulator.
    """
    b, m = angles.shape
    n = m + 1
    out = angles.new_zeros((b, n))
    running = angles.new_ones((b,))
    for k in range(m):
        out[:, k] = running * torch.cos(angles[:, k])
        running = running * torch.sin(angles[:, k])
    out[:, n - 1] = running
    return out


def loader_angles_numpy(v: np.ndarray) -> np.ndarray:
    """NumPy convenience wrapper around :func:`loader_angles`."""
    t = torch.as_tensor(np.atleast_2d(v), dtype=torch.float64)
    out = loader_angles(t).numpy()
    return out[0] if np.ndim(v) == 1 else out
