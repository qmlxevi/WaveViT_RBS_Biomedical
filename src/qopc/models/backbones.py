r"""Backbone registry: the image model whose embedding feeds the heads.

A backbone is an ``nn.Module`` with

* ``forward_features(x, use_layernorm=True)`` -> embedding of shape ``(B, embed_dim)``;
* ``embed_dim`` (property or config field);
* ``trainable`` (class attribute): ``True`` when it is trained on each split and has
  its own classifier (``forward`` returns logits), ``False`` for a fixed transform.

Configuration (``backbone`` section)::

    backbone: {type: wavevit, preset: wavevit, overrides: {block: script}}
    backbone: {type: vit, preset: vit1}
    backbone: {type: haar, levels: 2}

Older configurations without a ``backbone`` section use the ``vit`` section, so every
ViT configuration of version 2 runs unchanged.
"""
from __future__ import annotations

from typing import Any

import torch.nn as nn

from .vit import ViT
from .wavevit import HaarFeatures, WaveViT

__all__ = ["BACKBONES", "build_backbone", "backbone_spec", "embed_dim_of"]

BACKBONES = ("vit", "wavevit", "haar")


def backbone_spec(cfg: dict) -> dict:
    """The ``backbone`` section of ``cfg``, or one built from the ``vit`` section."""
    bb = cfg.get("backbone")
    if bb:
        out = {"name": bb.get("name", bb["type"]), **bb}
        out.setdefault("training", cfg.get("vit", {}).get("training", {}))
        return out
    v = cfg.get("vit", {})
    return {"type": "vit", "name": "vit", "preset": v.get("preset", "vit1"), "overrides": v.get("overrides", {}),
            "training": v.get("training", {})}


def build_backbone(spec: dict[str, Any], image_height: int, image_width: int) -> nn.Module:
    """Instantiate the backbone described by ``spec`` for images of the given size."""
    kind = spec["type"]
    over = dict(spec.get("overrides") or {})
    if kind == "vit":
        return ViT.from_preset(spec.get("preset", "vit1"), image_height=image_height, image_width=image_width, **over)
    if kind == "wavevit":
        return WaveViT.from_preset(spec.get("preset", "wavevit"), image_height=image_height, image_width=image_width,
                                   **over)
    if kind == "haar":
        return HaarFeatures(image_height, image_width, levels=int(spec.get("levels", 2)))
    raise ValueError(f"unknown backbone type {kind!r}; choose one of {BACKBONES}")


def embed_dim_of(model: nn.Module) -> int:
    """Embedding length of a backbone (ViT keeps it in its config)."""
    if hasattr(model, "embed_dim"):
        return int(model.embed_dim)
    return int(model.cfg.embed_dim)
