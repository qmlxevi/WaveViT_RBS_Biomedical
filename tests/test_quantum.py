"""Tests of the quantum core: the mathematical statements of docs/METHOD.md are checked here."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from qopc.quantum import conventions as cv
from qopc.quantum.layouts import butterfly, pyramid, stiefel_dimension
from qopc.quantum.loaders import loader_amplitudes, loader_angles, normalize_rows
from qopc.quantum.statevector import hamming_weight_leakage, simulate, unary_amplitudes
from qopc.quantum.unary import orthogonal_matrix, readout_matrix, unary_forward
from qopc.quantum.layer import QOPCLayer

CONFIGS = [(16, 16), (16, 8), (16, 4), (16, 2), (8, 8), (8, 4), (8, 2), (4, 4), (4, 2), (2, 2)]


@pytest.fixture(autouse=True, scope="module")
def float64_default():
    """All tests in this module run in float64; the default is restored afterwards."""
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def rand_unit(b, n, seed=0):
    g = torch.Generator().manual_seed(seed)
    return normalize_rows(torch.randn(b, n, generator=g))


# ----------------------------------------------------------------------------- gates
@pytest.mark.parametrize("theta", [0.0, 0.3, -1.1, 2.7])
def test_rbs_decompositions(theta):
    H, I2 = cv.HADAMARD, np.eye(2)
    rbs = cv.rbs_4x4(theta)
    hh = np.kron(H, H)
    assert np.allclose(hh @ cv.CZ @ np.kron(cv.ry(theta), cv.ry(-theta)) @ cv.CZ @ hh, rbs)
    hi, hj = np.kron(H, I2), np.kron(I2, H)
    assert np.allclose(hi @ cv.CNOT @ hj @ np.kron(cv.ry(theta), cv.ry(-theta)) @ hj @ cv.CNOT @ hi, rbs)
    # real orthogonal, identity on |00> and |11>
    assert np.allclose(rbs @ rbs.T, np.eye(4))
    assert rbs[0, 0] == 1 and rbs[3, 3] == 1


@pytest.mark.parametrize("theta", [0.3, -1.1])
def test_rbs_equals_pennylane_single_excitation(theta):
    qml = pytest.importorskip("pennylane")
    m = qml.matrix(qml.SingleExcitation(cv.pennylane_single_excitation_angle(theta), wires=[0, 1]))
    assert np.allclose(m, cv.rbs_4x4(theta))
    from qopc.quantum.pennylane_backend import rbs_operation_class
    rbs = rbs_operation_class()
    assert np.allclose(qml.matrix(rbs(theta, wires=[0, 1])), cv.rbs_4x4(theta))


def test_rbs_on_unary_pair_is_givens():
    theta = 0.7
    rbs = cv.rbs_4x4(theta)
    x_i, x_j = 0.6, -0.8                       # amplitude on |10> (wire i) and |01> (wire j)
    state = np.array([0.0, x_j, x_i, 0.0])
    out = rbs @ state
    assert np.allclose([out[2], out[1]], cv.givens_2x2(theta) @ np.array([x_i, x_j]))


# ----------------------------------------------------------------------------- layouts
@pytest.mark.parametrize("n,d", CONFIGS)
def test_pyramid_counts_and_depth(n, d):
    lay = pyramid(n, d)
    assert lay.n_angles == (2 * n - 1 - d) * d // 2 == stiefel_dimension(n, d)
    expected_depth = 2 * n - 3 if d >= n - 1 else n + d - 2
    assert lay.depth == max(expected_depth, 1)
    assert lay.out_wires == tuple(range(n - d, n))
    assert all(j == i + 1 for i, j in lay.pairs())


def test_square_pyramid_matches_reference_order():
    # eigenkit / Cherrat et al. Fig. 7: layer t holds (i,i+1), i = t mod 2, i <= min(t, 2n-4-t)
    for n in (3, 4, 5, 8):
        ref = tuple(tuple((i, i + 1) for i in range(t % 2, min(t, 2 * n - 4 - t) + 1, 2)) for t in range(2 * n - 3))
        assert pyramid(n).layers == ref


def _jacobian_rank(layout, seed=0):
    g = torch.Generator().manual_seed(seed)
    th = (torch.rand(layout.n_angles, generator=g) * 2 - 1) * math.pi
    jac = torch.autograd.functional.jacobian(lambda t: readout_matrix(layout, t).reshape(-1), th)
    return int(torch.linalg.matrix_rank(jac)), readout_matrix(layout, th)


@pytest.mark.parametrize("n,d", CONFIGS)
def test_truncated_pyramid_is_onto_stiefel(n, d):
    rank, w = _jacobian_rank(pyramid(n, d))
    assert rank == stiefel_dimension(n, d)
    assert torch.allclose(w @ w.T, torch.eye(d), atol=1e-12)
    assert int((w.abs().sum(0) > 1e-12).sum()) == n            # every input reaches the output


def test_butterfly_counts():
    lay = butterfly(8)
    assert lay.n_angles == 12 and lay.depth == 3


# ----------------------------------------------------------------------------- loader
@pytest.mark.parametrize("n", [2, 3, 4, 8, 16])
def test_loader_roundtrip(n):
    v = rand_unit(64, n, seed=n)
    v[0] = 0.0
    v[0, -1] = -1.0                                             # only the last entry, negative
    v[1] = 0.0
    v[1, 0] = 1.0                                               # tail of zeros
    v = normalize_rows(v)
    assert torch.allclose(loader_amplitudes(loader_angles(v)), v, atol=1e-12)


def test_loader_on_statevector():
    from qopc.quantum.layouts import Layout
    n = 6
    v = rand_unit(8, n)
    empty = Layout(n, (), tuple(range(n)))
    state = simulate(empty, torch.zeros(0), v, loader="rbs")
    assert torch.allclose(unary_amplitudes(state, range(n), n), v, atol=1e-12)


# ----------------------------------------------------------------------------- backends
@pytest.mark.parametrize("n,d", [(8, 8), (8, 4), (8, 2), (6, 3), (4, 2)])
@pytest.mark.parametrize("impl", ["native", "decomposed"])
def test_statevector_equals_unary(n, d, impl):
    lay = pyramid(n, d)
    th = (torch.rand(lay.n_angles) * 2 - 1) * math.pi
    x = rand_unit(16, n, seed=1)
    state = simulate(lay, th, x, loader="rbs", impl=impl)
    assert torch.all(hamming_weight_leakage(state, n).abs() < 1e-12)
    y_sv = unary_amplitudes(state, lay.out_wires, n)
    assert torch.allclose(y_sv, unary_forward(lay, th, x), atol=1e-12)


def test_unary_matrix_is_orthogonal_and_columns_are_circuit_outputs():
    lay = pyramid(5)
    th = torch.randn(lay.n_angles)
    u = orthogonal_matrix(lay, th)
    assert torch.allclose(u @ u.T, torch.eye(5), atol=1e-12)
    assert torch.isclose(torch.det(u), torch.tensor(1.0))
    e = torch.eye(5)
    state = simulate(lay, th, e, loader="ideal")
    assert torch.allclose(unary_amplitudes(state, range(5), 5), e @ u.T, atol=1e-12)


@pytest.mark.parametrize("n,d", [(4, 4), (4, 2), (6, 3)])
@pytest.mark.parametrize("impl", ["native", "single_excitation", "decomposed"])
def test_pennylane_equals_unary(n, d, impl):
    pytest.importorskip("pennylane")
    from qopc.quantum.pennylane_backend import PennyLaneCircuit
    lay = pyramid(n, d)
    th = (torch.rand(lay.n_angles) * 2 - 1) * math.pi
    x = rand_unit(5, n, seed=2)
    amp = PennyLaneCircuit(lay, readout="amplitude", rbs_impl=impl)(th, x)
    assert torch.allclose(amp, unary_forward(lay, th, x), atol=1e-10)
    prob = PennyLaneCircuit(lay, readout="probability", rbs_impl=impl)(th, x)
    assert torch.allclose(prob, unary_forward(lay, th, x) ** 2, atol=1e-10)


def test_gradients_agree_across_backends():
    pytest.importorskip("pennylane")
    n, d = 4, 2
    x = rand_unit(6, n, seed=3)
    base = QOPCLayer(n, d, backend="unary", readout="probability")
    grads = []
    for backend in ("unary", "statevector", "pennylane"):
        layer = base.with_backend(backend).double()
        out = layer(x).pow(3).sum()
        (g,) = torch.autograd.grad(out, layer.theta)
        grads.append(g)
    assert torch.allclose(grads[0], grads[1], atol=1e-10)
    assert torch.allclose(grads[0], grads[2], atol=1e-8)


def test_shots_estimator_is_unbiased():
    torch.manual_seed(0)
    layer = QOPCLayer(4, 2, readout="probability", shots=20000).eval()
    x = rand_unit(3, 4)
    exact = layer.train()(x).detach()
    layer.eval()
    est = torch.stack([layer(x) for _ in range(5)]).mean(0)
    assert torch.allclose(est, exact, atol=0.01)


def test_amplitude_head_is_affine_in_unit_input():
    from qopc.models.heads import QOPCHead
    head = QOPCHead(8, 4, readout="amplitude").double()
    x = rand_unit(200, 8)
    with torch.no_grad():
        logits = head(x)
    a = torch.cat([x, torch.ones(200, 1)], 1)
    sol = torch.linalg.lstsq(a, logits).solution
    assert torch.allclose(a @ sol, logits, atol=1e-10)
