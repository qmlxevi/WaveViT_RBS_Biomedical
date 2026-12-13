r"""A small Vision Transformer whose [CLS] embedding feeds the quantum head.

Architecture (pre-norm transformer, Dosovitskiy et al. 2021):

* patch embedding: a ``P x P`` convolution with stride ``P`` maps a ``1 x H x W``
  image to ``(H/P)(W/P)`` tokens of dimension ``D``; a learnable [CLS] token and
  learnable position embeddings are added. The number of patches is computed from
  the actual image size, so composite (multi-view) images of width ``2W`` or ``3W``
  work without changes;
* ``L`` blocks of ``x <- x + MHSA(LN(x))`` and ``x <- x + MLP(LN(x))``;
* head: ``LN`` then ``Linear(D, 2)`` on the [CLS] token.

``forward_features`` returns the [CLS] vector after the head's LayerNorm, the
embedding the paper uses. The ViT's own head is therefore a linear classifier on
exactly the vector that the quantum head receives (after PCA).

Presets (``D = 16``, ``P = 8``, 32 x 32 input, 16 patches):

====== ====== ===== ===== ==========
preset layers heads MLP   parameters
====== ====== ===== ===== ==========
vit1   4      1     32    10,290
vit2   8      4     28    18,130
====== ====== ===== ===== ==========
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import torch
from torch import nn

__all__ = ["ViTConfig", "ViT", "VIT_PRESETS"]


@dataclass
class ViTConfig:
    """Hyper-parameters of the backbone."""

    image_height: int = 32
    image_width: int = 32
    in_channels: int = 1
    patch_size: int = 8
    embed_dim: int = 16
    depth: int = 4
    heads: int = 1
    mlp_size: int = 32
    dropout: float = 0.25
    attn_dropout: float = 0.25
    num_classes: int = 2


VIT_PRESETS: dict[str, dict] = {
    "vit1": dict(depth=4, heads=1, mlp_size=32),
    "vit2": dict(depth=8, heads=4, mlp_size=28),
}


class _Block(nn.Module):
    def __init__(self, dim: int, heads: int, mlp: int, drop: float, attn_drop: float) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=attn_drop, batch_first=True)
        self.ln2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, mlp), nn.GELU(), nn.Dropout(drop), nn.Linear(mlp, dim), nn.Dropout(drop))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        return x + self.mlp(self.ln2(x))


class ViT(nn.Module):
    """Vision Transformer with a [CLS] token; see the module docstring."""

    def __init__(self, cfg: ViTConfig) -> None:
        super().__init__()
        if cfg.image_height % cfg.patch_size or cfg.image_width % cfg.patch_size:
            raise ValueError("image size must be a multiple of the patch size")
        self.cfg = cfg
        n_patches = (cfg.image_height // cfg.patch_size) * (cfg.image_width // cfg.patch_size)
        d = cfg.embed_dim
        self.patch = nn.Conv2d(cfg.in_channels, d, kernel_size=cfg.patch_size, stride=cfg.patch_size)
        self.cls = nn.Parameter(torch.randn(1, 1, d))
        self.pos = nn.Parameter(torch.randn(1, n_patches + 1, d))
        self.blocks = nn.Sequential(*[_Block(d, cfg.heads, cfg.mlp_size, cfg.dropout, cfg.attn_dropout)
                                      for _ in range(cfg.depth)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, cfg.num_classes)

    @classmethod
    def from_preset(cls, preset: str, **overrides) -> "ViT":
        """Build a preset (``vit1``, ``vit2``) with optional overrides."""
        if preset not in VIT_PRESETS:
            raise ValueError(f"unknown preset {preset!r}; choose one of {sorted(VIT_PRESETS)}")
        params = {**VIT_PRESETS[preset], **overrides}
        return cls(ViTConfig(**params))

    def _tokens(self, x: torch.Tensor) -> torch.Tensor:
        t = self.patch(x).flatten(2).transpose(1, 2)            # (B, N, D)
        cls = self.cls.expand(t.shape[0], -1, -1)
        return self.blocks(torch.cat([cls, t], dim=1) + self.pos)

    def forward_features(self, x: torch.Tensor, use_layernorm: bool = True) -> torch.Tensor:
        """[CLS] embedding, after the head's LayerNorm if ``use_layernorm``."""
        cls = self._tokens(x)[:, 0]
        return self.norm(cls) if use_layernorm else cls

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x, use_layernorm=True))

    def config_dict(self) -> dict:
        return asdict(self.cfg)
