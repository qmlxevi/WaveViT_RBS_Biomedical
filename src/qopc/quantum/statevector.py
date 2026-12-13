r"""Backend 2 - a full statevector simulator in PyTorch, without PennyLane.

This module simulates the circuit on the whole :math:`2^n`-dimensional Hilbert
space, gate by gate, exactly as a quantum simulator does. It exists to make the
step from "quantum circuit" to "orthogonal matrix" explicit and checkable:

* the state is a real tensor of shape ``(B, 2, ..., 2)`` (one axis per wire, wire 0
  first, so flattening gives the usual big-endian basis index); every gate used
  here (X, H, CZ, CNOT, RY, RBS) is real, so complex numbers are never needed;
* a two-qubit gate on wires ``(i, j)`` is applied by moving those two axes last,
  multiplying by the 4x4 matrix, and moving them back - the standard tensor
  contraction of statevector simulators;
* an RBS gate can be applied natively (its 4x4 matrix) or through its hardware
  decomposition :math:`(H\otimes H)\,CZ\,(R_Y(\theta)\otimes R_Y(-\theta))\,CZ\,
  (H\otimes H)`.

The cost is :math:`O(B\,2^n)` per gate, exponential in ``n``; it is meant for
verification (``n <= 16`` fits easily), not for training. The tests check that its
read-out equals :func:`qopc.quantum.unary.unary_forward` to machine precision and
that no amplitude ever leaves the unary subspace.
"""
from __future__ import annotations

import math

import torch

from .conventions import unary_indices
from .layouts import Layout, diagonal_loader_pairs
from .loaders import loader_angles

__all__ = [
    "zero_state",
    "apply_one_qubit",
    "apply_two_qubit",
    "rbs_matrices",
    "ry_matrices",
    "apply_rbs",
    "simulate",
    "unary_amplitudes",
    "hamming_weight_leakage",
]


def zero_state(batch: int, n: int, dtype=torch.float64, device=None) -> torch.Tensor:
    """|0...0> for a batch, shape ``(B, 2, ..., 2)``."""
    psi = torch.zeros((batch,) + (2,) * n, dtype=dtype, device=device)
    psi.view(batch, -1)[:, 0] = 1.0
    return psi


def _batched(gate: torch.Tensor, batch: int, size: int) -> torch.Tensor:
    if gate.ndim == 2:
        return gate.expand(batch, size, size)
    if gate.shape != (batch, size, size):
        raise ValueError(f"gate shape {tuple(gate.shape)} does not match batch {batch}")
    return gate


def apply_one_qubit(psi: torch.Tensor, gate: torch.Tensor, wire: int) -> torch.Tensor:
    """Apply a 2x2 gate (or a batch of them, shape (B, 2, 2)) to ``wire``."""
    b = psi.shape[0]
    moved = psi.movedim(1 + wire, -1)
    shape = moved.shape
    flat = moved.reshape(b, -1, 2)
    g = _batched(gate.to(psi.dtype), b, 2)
    out = torch.einsum("bmk,blk->bml", flat, g)
    return out.reshape(shape).movedim(-1, 1 + wire)


def apply_two_qubit(psi: torch.Tensor, gate: torch.Tensor, i: int, j: int) -> torch.Tensor:
    """Apply a 4x4 gate (or a batch, shape (B, 4, 4)) to wires ``(i, j)``.

    The gate's basis index is ``2 * b_i + b_j``: wire ``i`` is the more significant
    bit of the pair, as in :mod:`qopc.quantum.conventions`.
    """
    if i == j:
        raise ValueError("a two-qubit gate needs two distinct wires")
    b = psi.shape[0]
    moved = psi.movedim((1 + i, 1 + j), (-2, -1))
    shape = moved.shape
    flat = moved.reshape(b, -1, 4)
    g = _batched(gate.to(psi.dtype), b, 4)
    out = torch.einsum("bmk,blk->bml", flat, g)
    return out.reshape(shape).movedim((-2, -1), (1 + i, 1 + j))


def rbs_matrices(theta: torch.Tensor) -> torch.Tensor:
    """RBS matrices for a tensor of angles: shape ``theta.shape + (4, 4)``."""
    c, s = torch.cos(theta), torch.sin(theta)
    one, zero = torch.ones_like(theta), torch.zeros_like(theta)
    rows = [
        torch.stack([one, zero, zero, zero], -1),
        torch.stack([zero, c, s, zero], -1),
        torch.stack([zero, -s, c, zero], -1),
        torch.stack([zero, zero, zero, one], -1),
    ]
    return torch.stack(rows, -2)


def ry_matrices(a: torch.Tensor) -> torch.Tensor:
    """RY(a) = exp(-i a Y/2) for a tensor of angles: shape ``a.shape + (2, 2)``."""
    c, s = torch.cos(a / 2), torch.sin(a / 2)
    return torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2)


_H = torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.float64) / math.sqrt(2.0)
_CZ = torch.diag(torch.tensor([1.0, 1.0, 1.0, -1.0], dtype=torch.float64))
_X = torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.float64)


def apply_rbs(psi: torch.Tensor, theta: torch.Tensor, i: int, j: int, impl: str = "native") -> torch.Tensor:
    """Apply RBS(theta) on ``(i, j)``; ``theta`` is a scalar or a (B,) tensor.

    Args:
        impl: ``"native"`` uses the 4x4 matrix; ``"decomposed"`` applies
            H, H, CZ, RY(theta), RY(-theta), CZ, H, H (Kerenidis et al., Fig. 2).
    """
    if impl == "native":
        return apply_two_qubit(psi, rbs_matrices(theta), i, j)
    if impl == "decomposed":
        h = _H.to(device=psi.device)
        cz = _CZ.to(device=psi.device)
        psi = apply_one_qubit(apply_one_qubit(psi, h, i), h, j)
        psi = apply_two_qubit(psi, cz, i, j)
        psi = apply_one_qubit(psi, ry_matrices(theta), i)
        psi = apply_one_qubit(psi, ry_matrices(-theta), j)
        psi = apply_two_qubit(psi, cz, i, j)
        return apply_one_qubit(apply_one_qubit(psi, h, i), h, j)
    raise ValueError(f"unknown RBS implementation {impl!r}")


def simulate(
    layout: Layout,
    theta: torch.Tensor,
    x_unit: torch.Tensor,
    loader: str = "rbs",
    impl: str = "native",
) -> torch.Tensor:
    """Run loader + RBS network on the full Hilbert space.

    Args:
        layout: Gate layout of the trainable network.
        theta: Trainable angles, shape ``(n_angles,)``.
        x_unit: Unit vectors to load, shape ``(B, n)``.
        loader: ``"rbs"`` - X on wire 0 then the diagonal RBS cascade (hardware
            loader); ``"ideal"`` - write the unary state directly (state
            preparation as an oracle).
        impl: RBS implementation, ``"native"`` or ``"decomposed"``.

    Returns:
        Final state, shape ``(B, 2**n)``.
    """
    n = layout.n_in
    b = x_unit.shape[0]
    dtype = torch.float64 if x_unit.dtype == torch.float64 else torch.float32
    psi = zero_state(b, n, dtype=dtype, device=x_unit.device)
    if loader == "ideal":
        flat = psi.view(b, -1).clone()
        flat[:, 0] = 0.0
        flat[:, unary_indices(range(n), n)] = x_unit.to(dtype)
        psi = flat.view((b,) + (2,) * n)
    elif loader == "rbs":
        psi = apply_one_qubit(psi, _X.to(device=psi.device), 0)
        alphas = loader_angles(x_unit.to(dtype))
        for k, (i, j) in enumerate(diagonal_loader_pairs(n)):
            psi = apply_rbs(psi, alphas[:, k], i, j, impl)
    else:
        raise ValueError(f"unknown loader {loader!r}")
    th = theta.to(dtype)
    for a, (i, j) in enumerate(layout.pairs()):
        psi = apply_rbs(psi, th[a], i, j, impl)
    return psi.reshape(b, -1)


def unary_amplitudes(state: torch.Tensor, wires, n: int) -> torch.Tensor:
    """Amplitudes of the unary basis states of ``wires``: shape ``(B, len(wires))``."""
    return state[:, unary_indices(list(wires), n)]


def hamming_weight_leakage(state: torch.Tensor, n: int) -> torch.Tensor:
    """Probability mass outside the unary subspace, per sample (should be ~0)."""
    inside = unary_amplitudes(state, range(n), n).pow(2).sum(dim=1)
    total = state.pow(2).sum(dim=1)
    return total - inside
