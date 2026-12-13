"""Plane extraction, preprocessing, dataset loaders, QSVM kernels and embedding fusion."""
import numpy as np
import pytest

from qopc.data.views import PLANE_TRANSPOSE, plane_slice, view_image
from qopc.models.qsvm import dct_features, fidelity_kernel, unary_states, zigzag_indices, zz_states


@pytest.fixture(scope="module")
def cube():
    # distinct values everywhere, so any wrong axis or index is detected
    return np.random.default_rng(0).permutation(32 ** 3).reshape(32, 32, 32).astype(np.int64)


def test_plane_slices_written_out(cube):
    assert np.array_equal(plane_slice(cube, "axial"), cube[16, :, :])
    assert np.array_equal(plane_slice(cube, "sagittal"), cube[:, 16, :])
    assert np.array_equal(plane_slice(cube, "coronal"), cube[:, :, 16])
    assert PLANE_TRANSPOSE == {"axial": (0, 1, 2), "sagittal": (1, 0, 2), "coronal": (2, 0, 1)}


_CUTS = {"axial": lambda v: v[16, :, :], "sagittal": lambda v: v[:, 16, :], "coronal": lambda v: v[:, :, 16]}


@pytest.mark.parametrize("view", ["axial", "sagittal", "coronal", "axial+sagittal", "axial+coronal",
                                  "sagittal+coronal", "axial+sagittal+coronal"])
def test_view_images_written_out(cube, view):
    """Cuts side by side, min-max over the whole image, then (x - 0.5) / 0.5."""
    img = np.concatenate([_CUTS[p](cube)[0:32, 0:32] for p in view.split("+")], axis=1).astype(np.float32)
    img = (img - img.min()) / (img.max() - img.min() + 1e-8)
    assert np.array_equal(view_image(cube, view, 32, "minmax_image"), img)
    assert np.array_equal(view_image(cube, view, 32, "minmax_image", normalize=(0.5, 0.5)), (img - 0.5) / 0.5)


def test_divide255_keeps_density():
    a = np.full((32, 32, 32), 100, dtype=np.int64)
    b = np.full((32, 32, 32), 200, dtype=np.int64)
    a[16, 0, 0] = b[16, 0, 0] = 0
    ia, ib = view_image(a, "axial", 32, "divide255"), view_image(b, "axial", 32, "divide255")
    assert ib.mean() > ia.mean()                                    # densities stay comparable
    ma, mb = view_image(a, "axial", 32, "minmax_image"), view_image(b, "axial", 32, "minmax_image")
    assert np.allclose(ma, mb)                                       # min-max erases the difference


def test_zigzag_and_dct():
    assert zigzag_indices(3, 3) == [(0, 0), (0, 1), (1, 0), (2, 0), (1, 1), (0, 2), (1, 2), (2, 1), (2, 2)]
    img = np.ones((1, 8 * 8))
    f = dct_features(img, (8, 8), 3)
    assert np.isclose(f[0, 0], 8.0) and np.allclose(f[0, 1:], 0.0)   # constant image: DC only


def test_unary_kernel_is_squared_cosine_and_equals_statevector():
    import torch
    from qopc.quantum.layouts import pyramid
    from qopc.quantum.statevector import simulate, unary_amplitudes

    rng = np.random.default_rng(1)
    x = rng.uniform(0, np.pi, (6, 5))
    k = fidelity_kernel(unary_states(x), unary_states(x))
    xh = x / np.linalg.norm(x, axis=1, keepdims=True)
    assert np.allclose(k, (xh @ xh.T) ** 2)
    lay = pyramid(5, 5)
    psi = simulate(lay, torch.zeros(lay.n_angles, dtype=torch.float64),
                   torch.tensor(xh, dtype=torch.float64), loader="rbs")   # loader only (identity pyramid)
    full = psi.numpy()
    assert np.allclose(np.abs(full @ full.T) ** 2, k, atol=1e-12)
    assert np.allclose(unary_amplitudes(psi, range(5), 5).numpy(), xh, atol=1e-12)


def test_zz_feature_map_matches_pennylane():
    qml = pytest.importorskip("pennylane")
    rng = np.random.default_rng(2)
    x = rng.uniform(0, np.pi, (3, 3))
    dev = qml.device("default.qubit", wires=3)

    @qml.qnode(dev)
    def circ(v):
        for _ in range(2):
            for w in range(3):
                qml.Hadamard(w)
            for w in range(3):
                qml.RZ(-2 * v[w], wires=w)                    # exp(i v Z)
            for w in range(2):
                qml.IsingZZ(-2 * (np.pi - v[w]) * (np.pi - v[w + 1]), wires=[w, w + 1])
        return qml.state()

    ours = zz_states(x)
    ref = np.stack([circ(v) for v in x])
    assert np.allclose(fidelity_kernel(ours, ours), fidelity_kernel(ref, ref), atol=1e-12)
    k = fidelity_kernel(ours, ours)
    assert np.allclose(np.diag(k), 1.0) and np.min(np.linalg.eigvalsh(k)) > -1e-10


def test_embedding_fusion_expands_on_concatenated_dim():
    from qopc.pipeline.experiment import expand_heads

    specs = expand_heads([{"name": "linear_full", "type": "linear", "pca": False},
                          {"name": "qopc", "type": "qopc", "k": [16], "h": [16]}], embed_dim=48)
    assert [s["name"] for s in specs] == ["linear_full", "qopc_k16_h16"]


def test_table_folder_loader_and_binarisation(tmp_path):
    """A generic dataset: CSV + PNG images of different sizes, groups, multi-class labels."""
    from PIL import Image

    from qopc.data import load_dataset

    rng = np.random.default_rng(0)
    rows = []
    (tmp_path / "img").mkdir()
    for i in range(12):
        size = 40 if i % 2 else 48
        Image.fromarray(rng.integers(0, 255, (size, size), dtype=np.uint8)).save(tmp_path / "img" / f"s{i}.png")
        rows.append(f"s{i}.png,{i % 3},p{i // 2}")
    (tmp_path / "labels.csv").write_text("file,label,patient\n" + "\n".join(rows))
    cfg = {"type": "folder", "root": str(tmp_path), "table": "labels.csv", "files_dir": "img",
           "group_col": "patient", "resize_to": 32, "positive_labels": [2], "keep_labels": [0, 2]}
    s = load_dataset(cfg)
    assert s.kind == "image" and s.data.shape == (8, 32, 32)
    assert set(np.unique(s.y)) == {0, 1} and s.y.sum() == 4
    assert s.images("image", 32).shape == (8, 1, 32, 32)
    with pytest.raises(ValueError):
        load_dataset({**cfg, "positive_labels": None, "keep_labels": None})     # three classes


def test_lidc_paths_found_from_repository_layout(tmp_path, monkeypatch):
    """data/infoNodul681.xlsx + data/cubes_selected/ (repository) and ../cubes_selected (sub-folder)."""
    from qopc.data.datasets import make_synthetic_lidc, load_lidc_folder

    make_synthetic_lidc(tmp_path / "data", n=20, n_patients=10)
    monkeypatch.chdir(tmp_path)
    assert len(load_lidc_folder("data", "metadata.csv")) == 20
    sub = tmp_path / "data" / "code"
    sub.mkdir()
    monkeypatch.chdir(sub)                                           # running from a sub-folder
    assert len(load_lidc_folder("missing", "metadata.csv")) == 20
