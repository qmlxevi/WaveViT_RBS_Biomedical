r"""Backend 3 - the circuit written in PennyLane.

The circuit is the one a quantum computer would run:

1. ``qml.PauliX(0)`` puts the excitation on wire 0;
2. the diagonal loader applies RBS gates with data-dependent angles
   (:func:`qopc.quantum.loaders.loader_angles`) on ``(0,1), (1,2), ...``;
3. the trainable pyramid applies RBS gates in the order of the layout;
4. the read-out is either the exact state (``qml.state()``, simulator only) or the
   computational-basis probabilities (``qml.probs``), exact or sampled with a
   finite number of shots.

RBS gates are expressed in one of three equivalent ways (see
:mod:`qopc.quantum.conventions`): the custom operation :class:`RBS` (default, it
draws as "RBS"), ``qml.SingleExcitation(-2 theta)``, or the hardware decomposition
H, CZ, RY. Data angles carry a batch dimension and use PennyLane parameter
broadcasting, so one QNode call evaluates a whole batch.

PennyLane is imported lazily, so the rest of the package works without it.
"""
from __future__ import annotations

from functools import lru_cache

import torch

from .conventions import unary_indices
from .layouts import Layout, diagonal_loader_pairs
from .loaders import loader_angles

__all__ = ["PennyLaneCircuit", "rbs_operation_class", "draw_circuit"]


@lru_cache(maxsize=1)
def rbs_operation_class():
    """Create (once) the PennyLane ``RBS`` operation class.

    Its matrix is :func:`qopc.quantum.conventions.rbs_4x4`, it supports parameter
    broadcasting, and it decomposes into ``SingleExcitation(-2 theta)`` so that
    devices and gradient transforms without a native RBS can still run it.
    """
    import pennylane as qml

    class RBS(qml.operation.Operation):
        r"""Reconfigurable beam splitter RBS(theta) on two wires."""

        num_wires = 2
        num_params = 1
        ndim_params = (0,)
        grad_method = None  # differentiate through the decomposition

        @staticmethod
        def compute_matrix(theta):  # pylint: disable=arguments-differ
            c, s = qml.math.cos(theta), qml.math.sin(theta)
            one, zero = qml.math.ones_like(c), qml.math.zeros_like(c)
            rows = [
                qml.math.stack([one, zero, zero, zero], axis=-1),
                qml.math.stack([zero, c, s, zero], axis=-1),
                qml.math.stack([zero, -s, c, zero], axis=-1),
                qml.math.stack([zero, zero, zero, one], axis=-1),
            ]
            return qml.math.stack(rows, axis=-2)

        @staticmethod
        def compute_decomposition(theta, wires):  # pylint: disable=arguments-differ
            return [qml.SingleExcitation(-2 * theta, wires=wires)]

        def adjoint(self):
            return RBS(-self.parameters[0], wires=self.wires)

        def label(self, decimals=None, base_label=None, cache=None):
            return super().label(decimals=decimals, base_label=base_label or "RBS", cache=cache)

    return RBS


def _apply_rbs(theta, wires, impl: str) -> None:
    import pennylane as qml

    i, j = wires
    if impl == "native":
        rbs_operation_class()(theta, wires=[i, j])
    elif impl == "single_excitation":
        qml.SingleExcitation(-2 * theta, wires=[i, j])
    elif impl == "decomposed":
        qml.Hadamard(i)
        qml.Hadamard(j)
        qml.CZ(wires=[i, j])
        qml.RY(theta, wires=i)
        qml.RY(-theta, wires=j)
        qml.CZ(wires=[i, j])
        qml.Hadamard(i)
        qml.Hadamard(j)
    else:
        raise ValueError(f"unknown RBS implementation {impl!r}")


class PennyLaneCircuit:
    """Loader + RBS network as a PennyLane QNode, returning read-out features.

    Args:
        layout: Gate layout of the trainable network.
        readout: ``"amplitude"`` (signed amplitudes from ``qml.state()``; exact
            simulation only) or ``"probability"`` (``qml.probs`` on the unary states
            of the read-out wires; exact or sampled).
        shots: ``None`` for exact results, or the number of shots per input.
        rbs_impl: ``"native"``, ``"single_excitation"`` or ``"decomposed"``.
        loader: ``"rbs"`` (hardware loader) or ``"ideal"`` (``qml.StatePrep``).
        device_name: PennyLane device, e.g. ``"default.qubit"`` or ``"lightning.qubit"``.
        diff_method: Differentiation method; ``"backprop"`` for exact training on
            ``default.qubit``, ``"parameter-shift"`` for hardware-style gradients.
    """

    def __init__(
        self,
        layout: Layout,
        readout: str = "amplitude",
        shots: int | None = None,
        rbs_impl: str = "native",
        loader: str = "rbs",
        device_name: str = "default.qubit",
        diff_method: str | None = None,
    ) -> None:
        import pennylane as qml

        if readout not in ("amplitude", "probability"):
            raise ValueError(f"unknown readout {readout!r}")
        if readout == "amplitude" and shots:
            raise ValueError("signed amplitudes are not observable with shots; use readout='probability'")
        self.layout, self.readout, self.shots = layout, readout, shots
        self.rbs_impl, self.loader = rbs_impl, loader
        n = layout.n_in
        self.n = n
        self._out_idx = unary_indices(list(layout.out_wires), n)
        if diff_method is None:
            diff_method = "backprop" if not shots and device_name == "default.qubit" else "parameter-shift"
        dev = qml.device(device_name, wires=n)
        loader_pairs = diagonal_loader_pairs(n)
        net_pairs = layout.pairs()

        def circuit(data, theta):
            if loader == "ideal":
                qml.StatePrep(data, wires=range(n), normalize=False)
            else:
                qml.PauliX(wires=0)
                for k, pair in enumerate(loader_pairs):
                    _apply_rbs(data[..., k], pair, rbs_impl)
            for a, pair in enumerate(net_pairs):
                _apply_rbs(theta[a], pair, rbs_impl)
            if readout == "amplitude":
                return qml.state()
            return qml.probs(wires=range(n))

        qnode = qml.QNode(circuit, dev, interface="torch", diff_method=diff_method)
        if shots:
            qnode = qml.set_shots(qnode, shots=shots)
        self.qnode = qnode

    def _data(self, x_unit: torch.Tensor) -> torch.Tensor:
        if self.loader == "ideal":
            full = x_unit.new_zeros((x_unit.shape[0], 2 ** self.n))
            full[:, unary_indices(range(self.n), self.n)] = x_unit
            return full
        return loader_angles(x_unit)

    def full_output(self, theta: torch.Tensor, x_unit: torch.Tensor) -> torch.Tensor:
        """Raw QNode output: the state ``(B, 2**n)`` or the probabilities ``(B, 2**n)``."""
        x = x_unit.to(torch.float64)
        out = self.qnode(self._data(x), theta.to(torch.float64))
        if out.ndim == 1:  # PennyLane drops the batch axis for B = 1
            out = out.unsqueeze(0)
        return out

    def __call__(self, theta: torch.Tensor, x_unit: torch.Tensor) -> torch.Tensor:
        """Read-out features on the output wires, shape ``(B, d)``, float64."""
        out = self.full_output(theta, x_unit)
        feats = out[:, self._out_idx]
        if self.readout == "amplitude":
            feats = torch.real(feats)
        return feats.to(torch.float64)


def draw_circuit(layout: Layout, path: str, x=None, theta=None, rbs_impl: str = "native") -> None:
    """Save a PennyLane drawing (matplotlib) of loader + network to ``path``."""
    import matplotlib

    matplotlib.use("Agg")
    import pennylane as qml

    n = layout.n_in
    x = torch.ones(1, n, dtype=torch.float64) / n ** 0.5 if x is None else x
    theta = torch.zeros(layout.n_angles, dtype=torch.float64) if theta is None else theta
    dev = qml.device("default.qubit", wires=n)

    @qml.qnode(dev)
    def circuit():
        qml.PauliX(wires=0)
        for k, pair in enumerate(diagonal_loader_pairs(n)):
            _apply_rbs(float(loader_angles(x)[0, k]), pair, rbs_impl)
        qml.Barrier(wires=range(n))
        for a, pair in enumerate(layout.pairs()):
            _apply_rbs(float(theta[a]), pair, rbs_impl)
        return qml.probs(wires=list(layout.out_wires))

    fig, _ = qml.draw_mpl(circuit, decimals=None, style="pennylane")()
    fig.savefig(path, bbox_inches="tight")
