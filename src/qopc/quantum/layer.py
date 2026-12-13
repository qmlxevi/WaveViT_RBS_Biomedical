r"""The quantum orthogonal pyramidal circuit (QOPC) as a PyTorch layer.

:class:`QOPCLayer` maps a batch of feature vectors :math:`x \in \mathbb{R}^n` to
read-out features on ``d`` wires:

.. math::

    \hat x = x / \lVert x\rVert_2 \quad\text{(Eq. 8)},\qquad
    y = P\,U(\theta)\,\hat x \quad\text{(Eq. 9)},

and returns either the signed amplitudes ``y`` (``readout="amplitude"``, the
paper's Eq. 10 input) or the measurement probabilities :math:`p = y^{\odot 2}`
(``readout="probability"``), optionally estimated from a finite number of shots at
evaluation time.

The same layer runs on three interchangeable simulators, selected by ``backend``:

``"unary"``
    the orthogonal matrix on the unary subspace (fast; use it for training);
``"statevector"``
    the full :math:`2^n` statevector in PyTorch, no PennyLane (verification);
``"pennylane"``
    the PennyLane QNode (verification, drawing, shot sampling).

Angles trained with one backend can be loaded into a layer with another backend
(see :meth:`QOPCLayer.with_backend`); the tests show the outputs agree.
"""
from __future__ import annotations

import math

import torch
from torch import nn

from .layouts import Layout, make_layout
from .loaders import normalize_rows
from .statevector import simulate, unary_amplitudes
from .unary import orthogonal_matrix

__all__ = ["QOPCLayer", "sample_unary_probabilities"]

BACKENDS = ("unary", "statevector", "pennylane")
READOUTS = ("amplitude", "probability")


def sample_unary_probabilities(
    p_all: torch.Tensor, out_wires, shots: int, generator: torch.Generator | None = None
) -> torch.Tensor:
    """Estimate read-out probabilities from ``shots`` measurements per input.

    Each shot of a unary state finds the single excitation on wire ``w`` with
    probability ``p_all[:, w]``. Counts follow a multinomial law; the estimate of
    ``p_w`` is ``count_w / shots``, unbiased with variance ``p_w (1 - p_w) / shots``.

    Args:
        p_all: Probabilities on *all* ``n`` wires, shape ``(B, n)``; rows sum to 1.
        out_wires: Wires to return.
        shots: Number of shots per input (> 0).
        generator: Optional random generator for reproducibility.
    """
    probs = p_all.clamp_min(0)
    probs = probs / probs.sum(dim=1, keepdim=True)
    draws = torch.multinomial(probs, shots, replacement=True, generator=generator)
    counts = torch.zeros_like(probs).scatter_add_(1, draws, torch.ones_like(draws, dtype=probs.dtype))
    return counts[:, list(out_wires)] / shots


class QOPCLayer(nn.Module):
    """Quantum orthogonal pyramidal circuit with selectable simulator and read-out.

    Args:
        n_in: Number of input features (= qubits).
        n_out: Number of read-out wires ``d`` (``1 <= d <= n_in``).
        layout: ``"pyramid"`` (default) or ``"butterfly"``.
        backend: ``"unary"``, ``"statevector"`` or ``"pennylane"``.
        readout: ``"amplitude"`` or ``"probability"``.
        normalize: Apply Eq. 8. Mandatory for the statevector and PennyLane backends,
            which must load a valid quantum state.
        shots: If set, probabilities are estimated from this many shots when the
            layer is in eval mode (training always uses exact values).
        init: ``"uniform"`` (angles in [-pi, pi]) or ``"small"`` (N(0, 0.1^2)).
        rbs_impl, loader, device_name: forwarded to the simulator backends.
    """

    def __init__(
        self,
        n_in: int,
        n_out: int,
        layout: str = "pyramid",
        backend: str = "unary",
        readout: str = "amplitude",
        normalize: bool = True,
        shots: int | None = None,
        init: str = "uniform",
        rbs_impl: str = "native",
        loader: str = "rbs",
        device_name: str = "default.qubit",
    ) -> None:
        super().__init__()
        if backend not in BACKENDS:
            raise ValueError(f"backend must be one of {BACKENDS}")
        if readout not in READOUTS:
            raise ValueError(f"readout must be one of {READOUTS}")
        if not normalize and backend != "unary":
            raise ValueError("only the unary backend can skip normalisation (a state must have norm 1)")
        if shots is not None and readout == "amplitude":
            raise ValueError("shots only make sense with readout='probability'")
        self.layout: Layout = make_layout(layout, n_in, n_out)
        self.layout_name, self.backend, self.readout = layout, backend, readout
        self.normalize, self.shots = normalize, shots
        self.rbs_impl, self.loader, self.device_name = rbs_impl, loader, device_name
        if init == "uniform":
            theta = (torch.rand(self.layout.n_angles) * 2 - 1) * math.pi
        elif init == "small":
            theta = torch.randn(self.layout.n_angles) * 0.1
        else:
            raise ValueError(f"unknown init {init!r}")
        self.theta = nn.Parameter(theta)
        self._pl = None
        self.generator: torch.Generator | None = None

    # ------------------------------------------------------------------ helpers
    @property
    def n_in(self) -> int:
        return self.layout.n_in

    @property
    def n_out(self) -> int:
        return self.layout.n_out

    def extra_repr(self) -> str:
        return (f"layout={self.layout.name}, angles={self.layout.n_angles}, depth={self.layout.depth}, "
                f"backend={self.backend}, readout={self.readout}, normalize={self.normalize}, shots={self.shots}")

    def with_backend(self, backend: str, **kwargs) -> "QOPCLayer":
        """A copy of this layer (same angles) running on another simulator."""
        params = dict(layout=self.layout_name, backend=backend, readout=self.readout,
                      normalize=self.normalize, shots=self.shots, rbs_impl=self.rbs_impl,
                      loader=self.loader, device_name=self.device_name)
        params.update(kwargs)
        other = QOPCLayer(self.n_in, self.n_out, **params)
        with torch.no_grad():
            other.theta.copy_(self.theta)
        return other

    def matrix(self) -> torch.Tensor:
        """The full ``n x n`` orthogonal matrix of the network (unary subspace)."""
        return orthogonal_matrix(self.layout, self.theta)

    def _pennylane(self):
        if self._pl is None:
            from .pennylane_backend import PennyLaneCircuit

            self._pl = PennyLaneCircuit(self.layout, readout=self.readout,
                                        shots=self.shots if not self.training else None,
                                        rbs_impl=self.rbs_impl, loader=self.loader,
                                        device_name=self.device_name)
        return self._pl

    def train(self, mode: bool = True):  # rebuild the QNode when shots policy changes
        self._pl = None
        return super().train(mode)

    # ------------------------------------------------------------------ forward
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_unit = normalize_rows(x) if self.normalize else x
        sampling = self.shots is not None and not self.training
        if self.backend == "pennylane":
            out = self._pennylane()(self.theta, x_unit)
            return out.to(x.dtype)
        if self.backend == "statevector":
            dtype = torch.float64
            state = simulate(self.layout, self.theta.to(dtype), x_unit.to(dtype), loader=self.loader,
                             impl=self.rbs_impl)
            y_all = unary_amplitudes(state, range(self.n_in), self.n_in)
        else:
            y_all = x_unit @ orthogonal_matrix(self.layout, self.theta.to(x_unit.dtype)).T
        out_idx = list(self.layout.out_wires)
        if self.readout == "amplitude":
            return y_all[:, out_idx].to(x.dtype)
        p_all = y_all.pow(2)
        if sampling:
            with torch.no_grad():
                return sample_unary_probabilities(p_all, out_idx, self.shots, self.generator).to(x.dtype)
        return p_all[:, out_idx].to(x.dtype)
