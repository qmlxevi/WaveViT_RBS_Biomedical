"""Wave-ViT backbone, Haar features, the paper's head and its control, the training recipe,
the fixed-column split and a Wave-ViT smoke run."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
import torch

from qopc.data import check_split, make_splits, shared_groups
from qopc.models import (HaarFeatures, MLPBNHead, PaperHead, QOPCHead, WaveViT, backbone_spec, build_backbone,
                         build_head, count_parameters, haar_dwt, haar_idwt, paper_layout)
from qopc.models.qsvm import angle_kernel, fidelity_kernel, fit_svm_family
from qopc.pipeline import expand_heads, load_config, run_experiment
from qopc.quantum.unary import readout_matrix
from qopc.training import FitConfig, fit


# ----------------------------------------------------------------------------- Haar transform
def test_haar_is_orthonormal_and_invertible():
    x = torch.randn(4, 3, 8, 6, dtype=torch.float64)
    bands = haar_dwt(x)
    assert torch.allclose(haar_idwt(*bands), x, atol=1e-12)
    energy = sum(b.pow(2).sum() for b in bands)
    assert torch.allclose(energy, x.pow(2).sum())
    with pytest.raises(ValueError):
        haar_dwt(torch.zeros(1, 1, 5, 4))


def test_haar_features_keep_the_norm():
    x = torch.randn(5, 1, 32, 32, dtype=torch.float64)
    f = HaarFeatures(levels=2).forward_features(x)
    assert f.shape == (5, 1024)
    assert torch.allclose(f.norm(dim=1), x.flatten(1).norm(dim=1))


# ----------------------------------------------------------------------------- Wave-ViT
@pytest.mark.parametrize("preset,expected", [("wavevit", 942_850), ("wavevit_axial", 1_280_690),
                                             ("wavevit_sagittal", 1_945_666), ("wavevit_coronal", 1_074_434),
                                             ("wavevit_universal", 1_095_794)])
def test_wavevit_parameter_counts(preset, expected):
    """The script's counts minus its two unused LayerNorms (384 or 576/768 parameters)."""
    assert count_parameters(WaveViT.from_preset(preset)) == expected


@pytest.mark.parametrize("block", ["script", "paper"])
def test_wavevit_shapes(block):
    m = WaveViT.from_preset("wavevit", block=block).eval()
    x = torch.randn(3, 1, 32, 32)
    assert m(x).shape == (3, 2)
    assert m.forward_features(x).shape == (3, 128)
    assert m.feature_map(x).shape == (3, 128, 8, 8)
    wide = WaveViT.from_preset("wavevit", image_width=96, block=block)
    assert wide(torch.randn(2, 1, 32, 96)).shape == (2, 2)
    with pytest.raises(ValueError):
        WaveViT.from_preset("wavevit", image_width=36)


def test_backbone_registry_and_fallback():
    assert build_backbone({"type": "wavevit", "preset": "wavevit"}, 32, 32).embed_dim == 128
    assert build_backbone({"type": "haar", "levels": 2}, 32, 32).embed_dim == 1024
    assert build_backbone({"type": "vit", "preset": "vit1"}, 32, 32).cfg.embed_dim == 16
    spec = backbone_spec({"vit": {"preset": "vit2", "training": {"lr": 1e-3}}})
    assert spec == {"type": "vit", "name": "vit", "preset": "vit2", "overrides": {}, "training": {"lr": 1e-3}}
    spec = backbone_spec({"backbone": {"type": "wavevit", "preset": "wavevit"}, "vit": {"training": {"lr": 2e-4}}})
    assert spec["name"] == "wavevit" and spec["training"] == {"lr": 2e-4}


# ----------------------------------------------------------------------------- the paper's head
@pytest.mark.parametrize("k,k_out", [(2, 2), (4, 2), (8, 4), (16, 2), (32, 4), (64, 2)])
def test_paper_head_counts(k, k_out):
    eq15 = (2 * k - 1 - k_out) * k_out // 2
    extra = k_out + 2 * k_out + 2 * k_out + 2              # alpha, BatchNorm, Linear(k_out -> 2)
    assert count_parameters(PaperHead(k, k_out, layout="pyramid_first")) == eq15 + extra
    assert count_parameters(PaperHead(k, k_out, layout="triangle")) == k * (k - 1) // 2 + extra


def test_paper_head_light_cone():
    """Read on its first wires, the truncated pyramid sees only min(k, 2 k_out) inputs."""
    torch.manual_seed(0)
    for k, k_out in [(16, 2), (16, 4), (64, 2)]:
        for layout, reach in [("pyramid_first", min(k, 2 * k_out)), ("triangle", k)]:
            lay = paper_layout(k, k_out, layout)
            # structural support: unreachable entries are exact zeros; reachable ones can be tiny
            # (products of many sines in the full triangle), so test != 0, not a threshold
            w = readout_matrix(lay, 0.2 + torch.rand(lay.n_angles, dtype=torch.float64))
            assert int((w != 0).any(dim=0).sum()) == reach


def test_paper_head_alpha_is_absorbed_by_batchnorm():
    torch.manual_seed(1)
    head = PaperHead(8, 4, dropout=0.0).double().train()
    z = torch.randn(64, 8, dtype=torch.float64)
    head.bn.eps = 1e-12
    base = head(z)
    with torch.no_grad():
        head.alpha.copy_(torch.tensor([3.0, 0.2, 7.5, 1.3], dtype=torch.float64))
    assert torch.allclose(head(z), base, atol=1e-8)


def test_qopc_head_reverse_loads_features_backwards():
    torch.manual_seed(2)
    plain, rev = QOPCHead(6, 2), QOPCHead(6, 2, reverse=True)
    rev.load_state_dict(plain.state_dict())
    z = torch.randn(5, 6)
    assert torch.allclose(rev(z), plain(z.flip(1)))
    assert isinstance(build_head({"type": "qopc", "h": 2, "reverse": True}, 6), QOPCHead)


def test_paper_head_expansion_pads_zeros():
    head = PaperHead(2, 4)
    y = head.rotated(torch.randn(5, 2))
    assert y.shape == (5, 4) and torch.all(y[:, 2:] == 0)


def test_heads_build_and_expand():
    assert isinstance(build_head({"type": "paper", "h": 4, "layout": "triangle"}, 8), PaperHead)
    ctrl = build_head({"type": "mlp_bn", "h": 2}, 8)
    assert isinstance(ctrl, MLPBNHead) and ctrl(torch.randn(6, 8)).shape == (6, 2)
    specs = expand_heads([{"name": "paper", "type": "paper", "k": [2, 4], "h": [2, 4], "allow_expand": True},
                          {"name": "qopc", "type": "qopc", "k": [2], "h": [2, 4]}], 128)
    assert [s["name"] for s in specs] == ["paper_k2_h2", "paper_k2_h4", "paper_k4_h2", "paper_k4_h4", "qopc_k2_h2"]


# ----------------------------------------------------------------------------- training recipe and splits
def test_fit_with_the_scripts_recipe():
    torch.manual_seed(0)
    x = torch.randn(120, 4)
    y = (x[:, 0] > 0).long()
    head = build_head({"type": "linear"}, 4)
    cfg = FitConfig(lr=1e-2, weight_decay=1e-5, batch_size=32, max_epochs=40, patience=3, select_on="accuracy",
                    optimizer="adam", scheduler="plateau", warmup=5, stop_on="loss")
    res = fit(head, x[:80], y[:80], x[80:], y[80:], cfg)
    assert res.best_score > 0.8 and res.epochs_run >= 6
    assert {"val_loss", "val_accuracy", "val_auc"} <= set(res.history[0])


def test_column_split_reproduces_the_scripts_partition():
    official = np.array(["train"] * 476 + ["test"] * 205)
    y = np.arange(681) % 2
    groups = np.arange(681) % 300                           # groups that span the train/test boundary
    splits = list(make_splits(y, groups, mode="column", n_repeats=3, val_fraction=0.2, seed=42, official=official))
    assert [(len(s.train), len(s.val), len(s.test)) for s in splits] == [(381, 95, 205)] * 3
    assert len({tuple(s.val) for s in splits}) == 3        # a new validation draw per repetition
    check_split(splits[0], groups, check_groups=False)
    assert shared_groups(splits[0], groups)["shared_groups"] >= 1
    with pytest.raises(AssertionError):
        check_split(splits[0], groups)


def test_qsvm_on_embeddings():
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(60, 32))
    y = (emb[:, 0] > 0).astype(int)
    sp = next(make_splits(y, np.arange(60), mode="grouped_holdout", test_fraction=0.25, val_fraction=0.25))
    res = fit_svm_family(np.zeros((60, 16)), (4, 4), y, sp, {"features": ["emb"], "kernels": ["unary", "angle", "rbf"],
                                                              "n_components": 4, "C": [1.0]}, embeddings=emb)
    assert [r["name"] for r in res] == ["qsvm_unary_emb4", "qsvm_angle_emb4", "svm_rbf_emb4"]


def test_angle_kernel_is_the_fidelity_of_product_states():
    rng = np.random.default_rng(3)
    a, b = rng.uniform(0, np.pi, (4, 3)), rng.uniform(0, np.pi, (5, 3))

    def states(x):  # (x)_i RY(x_i)|0>, wire 0 the most significant qubit
        out = np.ones((len(x), 1))
        for i in range(x.shape[1]):
            q = np.stack([np.cos(x[:, i] / 2), np.sin(x[:, i] / 2)], axis=1)
            out = (out[:, :, None] * q[:, None, :]).reshape(len(x), -1)
        return out

    assert np.allclose(angle_kernel(a, b), fidelity_kernel(states(a), states(b)))


# ----------------------------------------------------------------------------- smoke runs
def _smoke_cfg(backbone, reference, heads):
    return load_config(None, {
        "experiment": {"name": "t", "output_dir": "runs", "device": "cpu"},
        "data": {"type": "synthetic", "root": "syn", "n": 90, "n_patients": 50},
        "splits": {"n_splits": 3, "n_repeats": 1},
        "backbone": {**backbone, "training": {"max_epochs": 2, "patience": 2, "optimizer": "adam",
                                              "scheduler": "plateau", "select_on": "accuracy", "stop_on": "loss"}},
        "heads": {"training": {"max_epochs": 4, "patience": 3}, "models": heads},
        "statistics": {"reference": reference}})


def test_wavevit_smoke_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    tiny = {"dims": [8, 16], "depths": [1, 1], "heads": [2, 2], "expansion": [2, 2]}
    cfg = _smoke_cfg({"type": "wavevit", "preset": "wavevit", "overrides": tiny}, "wavevit",
                     [{"name": "linear_full", "type": "linear", "pca": False},
                      {"name": "paper", "type": "paper", "k": [4], "h": [2, 4], "allow_expand": True},
                      {"name": "ctrl", "type": "mlp_bn", "k": [4], "h": [2]}])
    run = run_experiment(cfg)
    m = pd.read_csv(run / "metrics.csv")
    assert {"wavevit", "linear_full", "paper_k4_h2", "paper_k4_h4", "ctrl_k4_h2"} <= set(m["model"])
    assert (run / "split_overlap.csv").exists() and (run / "report" / "summary.md").exists()


def test_haar_backbone_smoke_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = _smoke_cfg({"type": "haar", "levels": 2}, "linear_full",
                     [{"name": "linear_full", "type": "linear", "pca": False},
                      {"name": "linear", "type": "linear", "k": [4]}])
    run = run_experiment(cfg)
    m = pd.read_csv(run / "metrics.csv")
    assert "haar" not in set(m["model"]) and {"linear_full", "linear_k4"} <= set(m["model"])


def test_interrupted_run_resumes_to_the_same_result(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    heads = [{"name": "linear", "type": "linear", "k": [4]}, {"name": "paper", "type": "paper", "k": [4], "h": [2]}]
    run = run_experiment(_smoke_cfg({"type": "haar", "levels": 2}, "linear_k4", heads))
    full_m = pd.read_csv(run / "metrics.csv")
    full_p = pd.read_csv(run / "predictions.csv.gz")
    # simulate an interruption after the first split: drop what the later splits wrote
    for f in (run / "checkpoints").iterdir():
        if not f.name.startswith("r0f0"):
            f.unlink()
    (run / "predictions.csv.gz").unlink()
    kept = (run / "checkpoints" / "r0f0_metrics.csv").stat().st_mtime_ns
    cfg = load_config(str(run / "config_resolved.yaml"))
    cfg["experiment"]["resume"] = str(run)
    assert run_experiment(cfg) == run
    keys = ["repeat", "fold", "view", "model"]
    a = full_m.sort_values(keys).reset_index(drop=True)
    b = pd.read_csv(run / "metrics.csv").sort_values(keys).reset_index(drop=True)
    assert np.allclose(a["auc"], b["auc"]) and np.allclose(a["accuracy"], b["accuracy"])
    assert len(pd.read_csv(run / "predictions.csv.gz")) == len(full_p)
    assert (run / "checkpoints" / "r0f0_metrics.csv").stat().st_mtime_ns == kept   # restored, not recomputed


def test_split_runs_merge_and_heads_reuse(tmp_path, monkeypatch):
    """Two runs on different repetitions merge into one; new heads fit on their saved embeddings."""
    from qopc.pipeline import fit_heads_on_saved, merge_runs

    monkeypatch.chdir(tmp_path)
    tiny = {"dims": [8, 16], "depths": [1, 1], "heads": [2, 2], "expansion": [2, 2]}
    heads = [{"name": "linear_full", "type": "linear", "pca": False}]
    runs = []
    for rep in ([0], [1]):
        cfg = _smoke_cfg({"type": "wavevit", "preset": "wavevit", "overrides": tiny}, "wavevit", heads)
        cfg["splits"].update({"n_repeats": 2, "repeats": rep})
        cfg["artifacts"]["save_embeddings"] = "all"
        cfg["experiment"]["name"] = f"part{rep[0]}"
        runs.append(run_experiment(cfg))
    merged = merge_runs(runs, "runs", name="merged", reference="wavevit")
    m = pd.read_csv(merged / "metrics.csv")
    planes = ~m["view"].str.startswith("fusion:")
    assert sorted(m["repeat"].unique()) == [0, 1] and (planes & (m["model"] == "wavevit")).sum() == 2 * 3 * 3
    new = load_config(None, {"heads": {"training": {"max_epochs": 3, "patience": 2},
                                       "models": [{"name": "paper", "type": "paper", "k": [4], "h": [2]}]},
                             "statistics": {"reference": "wavevit"}})
    out = fit_heads_on_saved(runs, new, "runs", name="reuse", keep_models=("wavevit",))
    m2 = pd.read_csv(out / "metrics.csv")
    planes2 = ~m2["view"].str.startswith("fusion:")
    assert (planes2 & (m2["model"] == "paper_k4_h2")).sum() == 18 and (planes2 & (m2["model"] == "wavevit")).sum() == 18
    assert any(v.startswith("fusion:") for v in m2["view"])
