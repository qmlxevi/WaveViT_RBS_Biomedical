"""Tests of data handling, splits, heads, fusion, statistics and a full smoke run."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from qopc.data import check_split, load_lidc_folder, make_splits, make_synthetic_lidc
from qopc.data.views import central_slice, fit_size, scale_intensity, view_image
from qopc.evaluation import corrected_ttest, fuse, holm, tost
from qopc.models import LinearHead, MLPHead, QOPCHead, ViT, count_parameters
from qopc.pipeline import expand_heads, load_config, run_experiment
from qopc.training import FeaturePipeline


def test_vit_presets_match_article():
    assert count_parameters(ViT.from_preset("vit1")) == 10290
    assert count_parameters(ViT.from_preset("vit2")) == 18130
    vit = ViT.from_preset("vit1", image_width=96)
    assert vit(torch.zeros(2, 1, 32, 96)).shape == (2, 2)
    assert vit.forward_features(torch.zeros(2, 1, 32, 96)).shape == (2, 16)


def test_head_parameter_counts():
    for k, h in [(2, 2), (8, 8), (16, 2), (16, 16)]:
        assert count_parameters(QOPCHead(k, h)) == (2 * k - 1 - h) * h // 2 + 2 * h + 2
    assert count_parameters(LinearHead(8)) == 18
    assert count_parameters(MLPHead(8, 16)) == 8 * 16 + 16 + 16 * 2 + 2


def test_views_and_intensity():
    cube = np.arange(32 ** 3).reshape(32, 32, 32) % 256
    assert np.array_equal(central_slice(cube, "axial"), cube[16])
    assert np.array_equal(central_slice(cube, "sagittal"), cube[:, 16, :])
    assert np.array_equal(central_slice(cube, "coronal"), cube[:, :, 16])
    assert view_image(cube, "axial+sagittal+coronal", 32, "divide255").shape == (32, 96)
    assert fit_size(np.ones((28, 28)), 32).sum() == 28 * 28
    assert scale_intensity(np.array([-2000.0, 600.0]), "window").tolist() == [0.0, 1.0]


def test_grouped_splits_have_no_leakage():
    rng = np.random.default_rng(0)
    groups = rng.integers(0, 60, 200)
    y = rng.integers(0, 2, 200)
    for mode in ("grouped_cv", "grouped_holdout"):
        for s in make_splits(y, groups, mode=mode, n_splits=5, n_repeats=2):
            check_split(s, groups)
            assert len(s.train) + len(s.val) + len(s.test) <= 200


def test_feature_pipeline_minmax_and_constants():
    x = np.random.default_rng(1).normal(size=(50, 16))
    fp = FeaturePipeline(4, post="minmax").fit(x)
    z = fp.transform(x)
    assert z.shape == (50, 4) and z.min() >= 0 and z.max() <= 1
    assert fp.n_constants(16) == 2 * 16 + 4 * 16 + 16 + 8


def test_fusion_rules():
    p = np.array([[0.9, 0.8, 0.2], [0.1, 0.3, 0.6]])
    q = np.array([[0.8, 0.7, 0.4], [0.2, 0.1, 0.6], [0.7, 0.6, 0.5], [0.3, 0.4, 0.5]])
    yv = np.array([1, 0, 1, 0])
    assert np.allclose(fuse("mean", p), p.mean(1))
    assert np.allclose(fuse("vote", p), [2 / 3, 1 / 3])
    assert fuse("product", p)[0] > 0.9
    w = fuse("weighted_auc", p, q, yv)
    assert w.shape == (2,) and np.all((0 <= w) & (w <= 1))
    assert fuse("stacking", p, q, yv).shape == (2,)


def test_statistics():
    d = np.array([0.01, 0.02, -0.01, 0.0, 0.015, 0.005])
    r = corrected_ttest(d, n_train=400, n_test=100)
    assert r["ci_low"] < r["mean"] < r["ci_high"]
    assert 0 <= tost(d, 0.05, 400, 100) <= 1
    adj = holm([0.01, 0.04, 0.03])
    assert np.allclose(adj, [0.03, 0.06, 0.06])


def test_expand_heads_skips_invalid():
    specs = expand_heads([{"name": "q", "type": "qopc", "k": [4, 32], "h": [2, 8]},
                          {"name": "lin", "type": "linear", "pca": False},
                          {"name": "qraw", "type": "qopc", "pca": False, "h": [2, 32]}], embed_dim=16)
    assert [s["name"] for s in specs] == ["q_k4_h2", "lin", "qraw_h2"]
    assert specs[-1]["k"] is None and specs[-1]["h"] == 2


def test_lidc_loader_groups(tmp_path):
    root = make_synthetic_lidc(tmp_path / "syn", n=30, n_patients=10)
    s = load_lidc_folder(root, "metadata.csv")
    assert len(s) == 30 and len(set(s.groups)) <= 10
    assert s.resolved_intensity() == "divide255"
    assert s.images("axial").shape == (30, 1, 32, 32)


@pytest.mark.slow
def test_full_smoke_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = load_config(None, {
        "experiment": {"name": "t", "output_dir": "runs", "device": "cpu"},
        "data": {"type": "synthetic", "root": "syn", "n": 90, "n_patients": 50},
        "splits": {"n_splits": 3, "n_repeats": 1},
        "vit": {"training": {"max_epochs": 2, "patience": 2}},
        "heads": {"training": {"max_epochs": 5, "patience": 3},
                  "models": [{"name": "linear_full", "type": "linear", "pca": False},
                             {"name": "qopc", "type": "qopc", "k": [4], "h": [2]}]}})
    run = run_experiment(cfg)
    m = pd.read_csv(run / "metrics.csv")
    assert set(m["model"]) == {"vit", "linear_full", "qopc_k4_h2"}
    assert any(v.startswith("fusion:") for v in m["view"])
    assert (run / "report" / "summary.md").exists()
    assert (run / "embeddings" / "axial.npz").exists()
