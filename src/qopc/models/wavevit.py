r"""Wavelet Vision Transformer (Wave-ViT) backbone for 32 x 32 CT slices.

The design follows Yao et al., *Wave-ViT: Unifying Wavelet and Transformers for Visual
Representation Learning* (ECCV 2022), in the small two-stage form used for the lung
nodules:

1. **Patch embedding**: a ``2 x 2`` convolution with stride 2 maps the ``1 x H x W``
   image to a ``D_1 x H/2 x W/2`` feature map.
2. **Stages** of wavelet blocks. Between two stages a LayerNorm and a ``2 x 2``
   convolution with stride 2 halve the resolution and widen the channels.
3. **Embedding**: the global average of the last feature map, a vector of length
   ``D_last`` (128 for the default configuration). The backbone's own classifier is a
   dropout and a linear layer on that vector.

Wavelet attention (:class:`WaveletAttention`)
---------------------------------------------
For an input ``X`` of shape ``C x H x W``:

* queries come from every position of ``X``: ``Q = X W_Q`` (``H W`` tokens);
* a ``1 x 1`` convolution reduces ``X`` to ``C/4`` channels, the orthonormal Haar
  DWT splits it into the sub-bands LL, LH, HL, HH (each ``C/4 x H/2 x W/2``), and a
  ``3 x 3`` convolution mixes the concatenated ``C`` channels;
* keys and values come from that wavelet map: ``K = F W_K``, ``V = F W_V``
  (``H W / 4`` tokens), so attention costs a quarter of full attention;
* the inverse DWT of the mixed map, followed by a ``3 x 3`` convolution, gives a
  ``C/4``-channel reconstruction at full resolution;
* the attention output and the reconstruction are concatenated and projected back
  to ``C`` channels.

Block variants
--------------
``block="script"`` (default) computes, exactly as the authors' training script,

    Y = LN(Attn(X)),   X_out = LN(Y + FFN(Y)) + X

``block="paper"`` computes the post-norm residual block of the paper's Eqs. 8-9,

    X_hat = LN(X + Attn(X)),   X_out = LN(X_hat + FFN(X_hat))

Parameter count
---------------
The script also creates two LayerNorms that its forward pass never uses (in the patch
embedding and before the pooling). They are left out here, so the default model has
942,850 parameters, 384 fewer than the script reports (943,234). With the same
weights the two models compute the same function.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["haar_dwt", "haar_idwt", "WaveletAttention", "WaveViTConfig", "WaveViT", "WAVEVIT_PRESETS",
           "HaarFeatures"]


# ----------------------------------------------------------------------------- Haar transform
def haar_dwt(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    r"""One level of the orthonormal 2-D Haar transform of ``x`` (shape ``B x C x H x W``).

    With ``a, b`` the top-left/top-right and ``c, d`` the bottom-left/bottom-right pixels
    of each ``2 x 2`` block: ``LL = (a+b+c+d)/2``, ``LH = (a-b+c-d)/2``,
    ``HL = (a+b-c-d)/2``, ``HH = (a-b-c+d)/2``. The ``4 x 4`` matrix of this map is
    orthogonal, so the transform preserves the Euclidean norm.
    """
    if x.shape[-2] % 2 or x.shape[-1] % 2:
        raise ValueError("haar_dwt needs even spatial dimensions")
    a, b = x[..., 0::2, 0::2], x[..., 0::2, 1::2]
    c, d = x[..., 1::2, 0::2], x[..., 1::2, 1::2]
    return (a + b + c + d) / 2, (a - b + c - d) / 2, (a + b - c - d) / 2, (a - b - c + d) / 2


def haar_idwt(ll: torch.Tensor, lh: torch.Tensor, hl: torch.Tensor, hh: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`haar_dwt` (exact: the transform is orthogonal)."""
    b, c, h, w = ll.shape
    x = ll.new_zeros(b, c, 2 * h, 2 * w)
    x[..., 0::2, 0::2] = (ll + lh + hl + hh) / 2
    x[..., 0::2, 1::2] = (ll - lh + hl - hh) / 2
    x[..., 1::2, 0::2] = (ll + lh - hl - hh) / 2
    x[..., 1::2, 1::2] = (ll - lh - hl + hh) / 2
    return x


# ----------------------------------------------------------------------------- layers
class WaveletAttention(nn.Module):
    """Multi-head attention with queries at full resolution and keys/values from the DWT."""

    def __init__(self, dim: int, heads: int, attn_drop: float = 0.0, proj_drop: float = 0.0) -> None:
        super().__init__()
        if dim % 4 or dim % heads:
            raise ValueError("dim must be divisible by 4 and by the number of heads")
        self.dim, self.heads, self.head_dim = dim, heads, dim // heads
        self.reduce = nn.Conv2d(dim, dim // 4, kernel_size=1)
        self.conv_local = nn.Conv2d(dim, dim, kernel_size=3, padding=1)
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim + dim // 4, dim)
        self.idwt_conv = nn.Conv2d(dim // 4, dim // 4, kernel_size=3, padding=1)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        nh, hd = self.heads, self.head_dim
        local = self.conv_local(torch.cat(haar_dwt(self.reduce(x)), dim=1))        # C x H/2 x W/2
        q = self.q_proj(x.flatten(2).transpose(1, 2))                               # B x HW x C
        q = q.reshape(b, h, w, nh, hd).permute(0, 3, 1, 2, 4).flatten(2, 3)         # B x nh x HW x hd
        kv_in = local.flatten(2).transpose(1, 2)                                    # B x HW/4 x C
        k = self.k_proj(kv_in).reshape(b, h // 2, w // 2, nh, hd).permute(0, 3, 1, 2, 4).flatten(2, 3)
        v = self.v_proj(kv_in).reshape(b, h // 2, w // 2, nh, hd).permute(0, 3, 1, 2, 4).flatten(2, 3)
        attn = self.attn_drop(F.softmax((q @ k.transpose(-2, -1)) / math.sqrt(hd), dim=-1))
        out = (attn @ v).reshape(b, nh, h, w, hd).permute(0, 2, 3, 1, 4).reshape(b, h, w, c).permute(0, 3, 1, 2)
        rec = self.idwt_conv(haar_idwt(*torch.chunk(local, 4, dim=1)))              # C/4 x H x W
        fused = torch.cat([out, rec], dim=1).flatten(2).transpose(1, 2)
        y = self.proj_drop(self.out_proj(fused))
        return y.transpose(1, 2).reshape(b, c, h, w)


class _FeedForward(nn.Module):
    def __init__(self, dim: int, hidden: int, drop: float) -> None:
        super().__init__()
        self.fc1, self.act, self.fc2, self.drop = nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim), nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.fc2(self.drop(self.act(self.fc1(x)))))


class WaveViTBlock(nn.Module):
    """Wavelet attention + feed-forward network; ``variant`` ``"script"`` or ``"paper"``."""

    def __init__(self, dim: int, heads: int, expansion: int, drop: float, variant: str = "script") -> None:
        super().__init__()
        if variant not in ("script", "paper"):
            raise ValueError(f"unknown block variant {variant!r}")
        self.variant = variant
        self.attn = WaveletAttention(dim, heads, attn_drop=drop, proj_drop=drop)
        self.norm1 = nn.LayerNorm(dim)
        self.ffn = _FeedForward(dim, dim * expansion, drop)
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        tokens = lambda t: t.flatten(2).transpose(1, 2)          # noqa: E731  B x HW x C
        grid = lambda t: t.transpose(1, 2).reshape(b, c, h, w)    # noqa: E731
        if self.variant == "script":
            y = self.norm1(tokens(self.attn(x)))
            y = self.norm2(y + self.ffn(y))
            return grid(y) + x
        xh = self.norm1(tokens(x + self.attn(x)))
        return grid(self.norm2(xh + self.ffn(xh)))


# ----------------------------------------------------------------------------- model
@dataclass
class WaveViTConfig:
    """Architecture of a :class:`WaveViT` (defaults: Section III of the paper)."""

    image_height: int = 32
    image_width: int = 32
    in_channels: int = 1
    patch_size: int = 2
    dims: list = field(default_factory=lambda: [64, 128])
    depths: list = field(default_factory=lambda: [2, 2])
    heads: list = field(default_factory=lambda: [4, 8])
    expansion: list = field(default_factory=lambda: [4, 4])
    dropout: float = 0.1
    block: str = "script"
    final_norm: bool = False
    num_classes: int = 2


#: Section III of the paper (``wavevit``) and the per-plane settings of the training script.
WAVEVIT_PRESETS: dict[str, dict] = {
    "wavevit": dict(dims=[64, 128], depths=[2, 2], heads=[4, 8], expansion=[4, 4], dropout=0.1),
    "wavevit_axial": dict(dims=[96, 192], depths=[1, 1], heads=[2, 4], expansion=[6, 6], dropout=0.2),
    "wavevit_sagittal": dict(dims=[128, 256], depths=[1, 1], heads=[4, 8], expansion=[4, 4], dropout=0.1),
    "wavevit_coronal": dict(dims=[64, 128], depths=[2, 2], heads=[4, 8], expansion=[4, 6], dropout=0.2),
    "wavevit_universal": dict(dims=[96, 192], depths=[1, 1], heads=[4, 8], expansion=[4, 4], dropout=0.15),
}


class WaveViT(nn.Module):
    """Two-or-more-stage Wave-ViT; ``forward_features`` returns the pooled embedding."""

    trainable = True

    def __init__(self, cfg: WaveViTConfig) -> None:
        super().__init__()
        n_st = len(cfg.dims)
        if not (len(cfg.depths) == len(cfg.heads) == len(cfg.expansion) == n_st):
            raise ValueError("dims, depths, heads and expansion need one entry per stage")
        if cfg.image_height % (cfg.patch_size * 2 ** n_st) or cfg.image_width % (cfg.patch_size * 2 ** n_st):
            raise ValueError("image size must be divisible by patch_size * 2**n_stages (the DWT halves it)")
        self.cfg = cfg
        self.patch_embed = nn.Conv2d(cfg.in_channels, cfg.dims[0], kernel_size=cfg.patch_size, stride=cfg.patch_size)
        self.stages = nn.ModuleList([
            nn.ModuleList([WaveViTBlock(cfg.dims[s], cfg.heads[s], cfg.expansion[s], cfg.dropout, cfg.block)
                           for _ in range(cfg.depths[s])]) for s in range(n_st)])
        self.downsample = nn.ModuleList([
            nn.ModuleDict({"norm": nn.LayerNorm(cfg.dims[s]),
                           "conv": nn.Conv2d(cfg.dims[s], cfg.dims[s + 1], kernel_size=2, stride=2)})
            for s in range(n_st - 1)])
        self.norm = nn.LayerNorm(cfg.dims[-1]) if cfg.final_norm else None
        self.dropout = nn.Dropout(cfg.dropout)
        self.head = nn.Linear(cfg.dims[-1], cfg.num_classes)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    @classmethod
    def from_preset(cls, preset: str = "wavevit", **overrides) -> "WaveViT":
        """Build a preset of :data:`WAVEVIT_PRESETS` with optional overrides."""
        if preset not in WAVEVIT_PRESETS:
            raise ValueError(f"unknown preset {preset!r}; choose one of {sorted(WAVEVIT_PRESETS)}")
        return cls(WaveViTConfig(**{**WAVEVIT_PRESETS[preset], **overrides}))

    @property
    def embed_dim(self) -> int:
        return int(self.cfg.dims[-1])

    def feature_map(self, x: torch.Tensor) -> torch.Tensor:
        """Last feature map, shape ``B x D_last x H/(2^S P) x W/(2^S P)``."""
        x = self.patch_embed(x)
        for s, blocks in enumerate(self.stages):
            if s > 0:
                ds = self.downsample[s - 1]
                b, c, h, w = x.shape
                x = ds["norm"](x.flatten(2).transpose(1, 2)).transpose(1, 2).reshape(b, c, h, w)
                x = ds["conv"](x)
            for blk in blocks:
                x = blk(x)
        return x

    def forward_features(self, x: torch.Tensor, use_layernorm: bool = True) -> torch.Tensor:
        """Global-average-pooled embedding (Eq. 10); LayerNorm only if ``final_norm``."""
        v = self.feature_map(x).mean(dim=(2, 3))
        return self.norm(v) if (self.norm is not None and use_layernorm) else v

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.dropout(self.forward_features(x)))

    def config_dict(self) -> dict:
        return asdict(self.cfg)


class HaarFeatures(nn.Module):
    """Untrained wavelet baseline: all coefficients of an ``L``-level orthonormal Haar transform.

    For a ``32 x 32`` image and ``levels=2`` the embedding has 1,024 entries: the
    three detail bands of level 1 (``3 x 16 x 16``), those of level 2 (``3 x 8 x 8``)
    and the approximation ``LL_2`` (``8 x 8``). The map is orthogonal, so it only
    re-expresses the pixels; it is used to measure what the transformer adds.
    """

    trainable = False

    def __init__(self, image_height: int = 32, image_width: int = 32, levels: int = 2, **_: object) -> None:
        super().__init__()
        if image_height % 2 ** levels or image_width % 2 ** levels:
            raise ValueError("image size must be divisible by 2**levels")
        self.levels = levels
        self._dim = image_height * image_width

    @property
    def embed_dim(self) -> int:
        return self._dim

    def forward_features(self, x: torch.Tensor, use_layernorm: bool = True) -> torch.Tensor:
        parts, ll = [], x
        for _ in range(self.levels):
            ll, lh, hl, hh = haar_dwt(ll)
            parts += [lh.flatten(1), hl.flatten(1), hh.flatten(1)]
        return torch.cat(parts + [ll.flatten(1)], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:       # pragma: no cover - not a classifier
        raise RuntimeError("HaarFeatures has no classifier; use forward_features")
