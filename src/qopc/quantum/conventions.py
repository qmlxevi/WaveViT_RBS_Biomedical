r"""Conventions shared by every backend: gate matrices, wire ordering, angle mapping.

Everything in :mod:`qopc.quantum` follows the conventions fixed here, and the test
suite checks each statement numerically (derivations in ``docs/METHOD.md``).

Wire ordering
-------------
Wire 0 is the most significant bit of the computational-basis index, as in
PennyLane. On ``n`` wires the *unary* basis state :math:`|e_w\rangle`, which has a
single 1 on wire ``w``, is therefore the basis state number :math:`2^{\,n-1-w}`.

RBS gate
--------
On two wires ``(i, j)`` with ``i`` the more significant one, in the basis
:math:`|00\rangle, |01\rangle, |10\rangle, |11\rangle`,

.. math::

    \mathrm{RBS}(\theta) =
    \begin{pmatrix}
    1 & 0 & 0 & 0\\
    0 & \cos\theta & \sin\theta & 0\\
    0 & -\sin\theta & \cos\theta & 0\\
    0 & 0 & 0 & 1
    \end{pmatrix},

which is Eq. (1) of Kerenidis, Landman and Mathur (arXiv:2106.07198). The state
:math:`|10\rangle` carries the excitation on wire ``i`` and :math:`|01\rangle` on
wire ``j``. Writing :math:`x_i, x_j` for these two amplitudes, the gate acts as the
Givens rotation

.. math::

    \begin{pmatrix} x_i' \\ x_j' \end{pmatrix} =
    \begin{pmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{pmatrix}
    \begin{pmatrix} x_i \\ x_j \end{pmatrix}.

Equivalences checked in ``tests/test_quantum.py``:

* ``RBS(theta) == qml.SingleExcitation(-2 * theta, wires=[i, j])``;
* ``RBS(theta) == (H x H) CZ (RY(theta) x RY(-theta)) CZ (H x H)`` (Fig. 2 of
  Kerenidis et al.), with ``RY(a) = exp(-i a Y / 2)``;
* ``RBS(theta) == H_i CNOT_ij H_j RY_i(theta) RY_j(-theta) H_j CNOT_ij H_i``.

Some libraries (for example eigenkit) use the opposite sign of ``theta``; a model
trained there is loaded here by negating its angles.
"""
from __future__ import annotations

import math

import numpy as np

__all__ = [
    "givens_2x2",
    "rbs_4x4",
    "unary_index",
    "unary_indices",
    "pennylane_single_excitation_angle",
    "HADAMARD",
    "CZ",
    "CNOT",
    "ry",
]


def givens_2x2(theta: float) -> np.ndarray:
    """The 2x2 rotation an RBS gate applies to the amplitudes ``(x_i, x_j)``.

    Args:
        theta: The gate angle in radians.

    Returns:
        ``[[cos, -sin], [sin, cos]]`` as a float64 array.
    """
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def rbs_4x4(theta: float) -> np.ndarray:
    """The 4x4 matrix of RBS(theta) in the basis |00>, |01>, |10>, |11>.

    The first wire of the pair is the more significant bit.
    """
    c, s = math.cos(theta), math.sin(theta)
    return np.array(
        [[1, 0, 0, 0], [0, c, s, 0], [0, -s, c, 0], [0, 0, 0, 1]], dtype=np.float64
    )


def unary_index(wire: int, n_wires: int) -> int:
    """Index of the unary basis state with a single 1 on ``wire`` (wire 0 = MSB)."""
    if not 0 <= wire < n_wires:
        raise ValueError(f"wire {wire} is outside 0..{n_wires - 1}")
    return 1 << (n_wires - 1 - wire)


def unary_indices(wires, n_wires: int) -> list[int]:
    """Indices of the unary basis states of several wires, in the given order."""
    return [unary_index(w, n_wires) for w in wires]


def pennylane_single_excitation_angle(theta):
    """Angle of ``qml.SingleExcitation`` that equals ``RBS(theta)``: ``-2 * theta``.

    Works on floats, NumPy arrays and torch tensors alike.
    """
    return -2 * theta


# Single- and two-qubit gates used by the hardware decompositions (real matrices).
HADAMARD = np.array([[1, 1], [1, -1]], dtype=np.float64) / math.sqrt(2.0)
CZ = np.diag([1.0, 1.0, 1.0, -1.0])
CNOT = np.array(
    [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=np.float64
)


def ry(a: float) -> np.ndarray:
    """RY(a) = exp(-i a Y / 2) = [[cos(a/2), -sin(a/2)], [sin(a/2), cos(a/2)]]."""
    c, s = math.cos(a / 2.0), math.sin(a / 2.0)
    return np.array([[c, -s], [s, c]], dtype=np.float64)
