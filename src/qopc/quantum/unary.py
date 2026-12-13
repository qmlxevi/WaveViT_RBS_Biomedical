r"""Backend 1 - the unary-subspace (orthogonal-matrix) simulation.

An RBS circuit preserves the Hamming weight of every basis state, so the
:math:`n`-dimensional subspace spanned by the unary states
:math:`|e_0\rangle, \dots, |e_{n-1}\rangle` is invariant. Restricted to it, each RBS
gate on ``(i, j)`` is the Givens rotation :math:`G_{ij}(\theta)` and the whole circuit
is the orthogonal matrix

.. math::

    U(\theta) = G_{T}(\theta_T) \cdots G_{2}(\theta_2) G_{1}(\theta_1),

with gates in time order. For a loaded unit vector :math:`\hat x` the output
amplitudes on the read-out wires are :math:`y = P\,U(\theta)\,\hat x`, where ``P``
selects the rows of the read-out wires.

This backend never touches the :math:`2^n`-dimensional Hilbert space. It builds
``U`` with one vectorised row update per time step, so a forward pass costs
:math:`O(\text{depth}\cdot n^2 + B\,n\,d)`, independent of the batch size for the
circuit part. Autograd differentiates through the construction; the gradient is
exactly the backpropagation rule of Kerenidis et al. (Eq. 12), written as a matrix
product.
"""
from __future__ import annotations

import torch

from .layouts import Layout

__all__ = ["orthogonal_matrix", "readout_matrix", "unary_forward"]


def orthogonal_matrix(layout: Layout, theta: torch.Tensor) -> torch.Tensor:
    """The ``n x n`` matrix ``U`` of the circuit on the unary subspace.

    Column ``c`` of ``U`` holds the amplitudes obtained when the circuit starts in
    :math:`|e_c\rangle`: ``U[r, c] = <e_r| circuit |e_c>``.

    Args:
        layout: Gate layout (its angle order is used).
        theta: Angles, shape ``(layout.n_angles,)``.

    Returns:
        Orthogonal tensor of shape ``(n, n)`` with the dtype/device of ``theta``.
    """
    if theta.shape != (layout.n_angles,):
        raise ValueError(f"expected {layout.n_angles} angles, got shape {tuple(theta.shape)}")
    n = layout.n_in
    u = torch.eye(n, dtype=theta.dtype, device=theta.device)
    at = 0
    for layer in layout.layers:
        k = len(layer)
        i_idx = torch.tensor([p[0] for p in layer], device=theta.device)
        j_idx = torch.tensor([p[1] for p in layer], device=theta.device)
        c = torch.cos(theta[at:at + k]).unsqueeze(1)
        s = torch.sin(theta[at:at + k]).unsqueeze(1)
        at += k
        ui, uj = u[i_idx], u[j_idx]          # copies (advanced indexing)
        u = u.index_copy(0, i_idx, c * ui - s * uj)   # x_i' = c x_i - s x_j
        u = u.index_copy(0, j_idx, s * ui + c * uj)   # x_j' = s x_i + c x_j
    return u


def readout_matrix(layout: Layout, theta: torch.Tensor) -> torch.Tensor:
    """Rows of :func:`orthogonal_matrix` on the read-out wires: shape ``(d, n)``."""
    u = orthogonal_matrix(layout, theta)
    out = torch.tensor(list(layout.out_wires), device=theta.device)
    return u.index_select(0, out)


def unary_forward(layout: Layout, theta: torch.Tensor, x_unit: torch.Tensor) -> torch.Tensor:
    """Read-out amplitudes ``y = P U(theta) x`` for a batch of unit vectors.

    Args:
        layout: Gate layout.
        theta: Angles, shape ``(n_angles,)``.
        x_unit: Loaded vectors, shape ``(B, n)``; each row should have unit norm.

    Returns:
        Amplitudes on the read-out wires, shape ``(B, d)``.
    """
    w = readout_matrix(layout, theta.to(x_unit.dtype))
    return x_unit @ w.T
