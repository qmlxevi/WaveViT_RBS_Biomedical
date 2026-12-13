r"""Experiment configuration: YAML files merged over documented defaults.

A configuration has the sections below (see ``configs/*.yaml`` for complete
examples and ``docs/CONFIG.md`` for every key).

``experiment``  name, output folder, seed, device (``auto``/``cpu``/``cuda``).
``data``        dataset type (``lidc``/``medmnist``/``synthetic``) and its options.
``views``       planes or composite views, e.g. ``[axial, sagittal, coronal]``.
``splits``      split mode, folds, repetitions, validation fraction.
``vit``         backbone preset and its training settings.
``heads``       head training settings and the list of head families to evaluate.
``fusion``      late-fusion rules and the models to fuse.
``statistics``  reference model and equivalence margins.
``artifacts``   what to save besides predictions and metrics.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

__all__ = ["DEFAULTS", "load_config", "deep_merge"]

DEFAULTS: dict[str, Any] = {
    "experiment": {"name": "experiment", "output_dir": "runs", "seed": 42, "device": "auto", "threads": None},
    "data": {"type": "lidc", "root": "data", "metadata": "infoNodul681.xlsx", "cubes_dir": "cubes_selected",
             "intensity": "auto", "window": [-1000, 600], "image_size": 32, "quality_only": False,
             "plane_axes": {"axial": 0, "sagittal": 1, "coronal": 2}, "slice_index": None,
             "normalize": None, "crop": "topleft"},
    "views": ["axial", "sagittal", "coronal"],
    "splits": {"mode": "grouped_cv", "n_splits": 5, "n_repeats": 1, "val_fraction": 0.15,
               "test_fraction": 0.147, "check_groups": True},
    "backbone": None,
    "vit": {"preset": "vit1", "overrides": {},
            "training": {"lr": 3.0e-4, "weight_decay": 0.01, "eps": 1.0e-8, "batch_size": 16,
                         "max_epochs": 50, "patience": 15, "select_on": "loss"}},
    "features": {"use_layernorm": True},
    "heads": {
        "training": {"lr": 1.0e-2, "weight_decay": 1.0e-3, "eps": 1.0e-8, "batch_size": 32,
                     "max_epochs": 300, "patience": 30, "select_on": "loss"},
        "models": [
            {"name": "linear_full", "type": "linear", "pca": False},
            {"name": "linear", "type": "linear", "k": [2, 4, 8, 16]},
            {"name": "qopc", "type": "qopc", "readout": "amplitude", "k": [2, 4, 8, 16], "h": [2, 4, 8, 16]},
            {"name": "qopcP", "type": "qopc", "readout": "probability", "features": "minmax",
             "k": [4, 8, 16], "h": [2, 4, 8]},
            {"name": "mlp", "type": "mlp", "hidden": 16, "k": [4, 8, 16]},
        ],
    },
    "fusion": {"rules": ["mean", "weighted_auc", "vote", "product", "stacking"],
               "views": ["axial", "sagittal", "coronal"], "models": "all"},
    "statistics": {"reference": "vit", "margins": {"auc": 0.02, "accuracy": 0.02}},
    "artifacts": {"save_embeddings": "first_fold", "save_models": False},
}


def deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge ``override`` into a copy of ``base`` (lists are replaced)."""
    out = copy.deepcopy(base)
    for key, val in (override or {}).items():
        if isinstance(val, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], val)
        else:
            out[key] = copy.deepcopy(val)
    return out


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> dict:
    """Read a YAML file, merge it over :data:`DEFAULTS`, then apply ``overrides``.

    Relative data and output paths are resolved against the *current working
    directory*; run the commands from the repository root, where ``data/`` holds
    ``infoNodul681.xlsx`` and ``cubes_selected/``.
    """
    cfg = copy.deepcopy(DEFAULTS)
    base_dir = Path.cwd()
    if path is not None:
        path = Path(path)
        with open(path, encoding="utf-8") as fh:
            cfg = deep_merge(cfg, yaml.safe_load(fh) or {})
    cfg = deep_merge(cfg, overrides or {})
    for key in ("root", "path"):
        val = cfg["data"].get(key)
        if val and not Path(val).is_absolute():
            cfg["data"][key] = str((base_dir / val).resolve())
    out = Path(cfg["experiment"]["output_dir"])
    if not out.is_absolute():
        cfg["experiment"]["output_dir"] = str((base_dir / out).resolve())
    return cfg
