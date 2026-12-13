"""Quantum orthogonal pyramidal circuits: conventions, layouts, loaders and simulators.

Public entry points:

* :class:`qopc.quantum.layer.QOPCLayer` - the circuit as a ``torch.nn.Module``;
* :func:`qopc.quantum.layouts.pyramid` - gate layouts;
* :func:`qopc.quantum.unary.orthogonal_matrix` - backend 1 (unary subspace);
* :func:`qopc.quantum.statevector.simulate` - backend 2 (full statevector, no PennyLane);
* :class:`qopc.quantum.pennylane_backend.PennyLaneCircuit` - backend 3 (PennyLane).
"""
from .layer import QOPCLayer, sample_unary_probabilities
from .layouts import Layout, butterfly, make_layout, pyramid, stiefel_dimension
from .loaders import loader_amplitudes, loader_angles, normalize_rows
from .statevector import hamming_weight_leakage, simulate, unary_amplitudes
from .unary import orthogonal_matrix, readout_matrix, unary_forward

__all__ = [
    "QOPCLayer",
    "sample_unary_probabilities",
    "Layout",
    "butterfly",
    "make_layout",
    "pyramid",
    "stiefel_dimension",
    "loader_amplitudes",
    "loader_angles",
    "normalize_rows",
    "hamming_weight_leakage",
    "simulate",
    "unary_amplitudes",
    "orthogonal_matrix",
    "readout_matrix",
    "unary_forward",
]
