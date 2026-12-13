r"""Classification heads that sit on top of (PCA-reduced) ViT embeddings.

All heads map a batch of ``k`` features to 2 logits, so they are interchangeable in
the training loop and in the experiment configuration.

``QOPCHead`` - the paper's model (Eqs. 8-11)
    :math:`z \mapsto \hat z = z/\lVert z\rVert \mapsto y = P U(\theta)\hat z
    \mapsto \text{logits} = W f(y) + b`, with ``f(y) = y`` (amplitude read-out) or
    ``f(y) = y^2`` (probability read-out). Parameters: ``(2k-1-h)h/2`` angles plus
    ``2h + 2`` in the linear layer.

``LinearHead`` - logistic regression on the same features, the classical reference
    head (with amplitude read-out and ``h = k``, ``QOPCHead`` on unit-normalised inputs
    spans the same functions).

``MLPHead`` - a one-hidden-layer perceptron *without* normalisation in the hidden
    layer (a LayerNorm on a 2-unit hidden layer collapses it to one bit).

``PaperHead`` - the Wave-ViT paper's head (Eqs. 13-22)
    :math:`z \mapsto \hat z \mapsto y = (R(\theta)\hat z)_{1..k_{out}} \mapsto
    \alpha\odot y \mapsto \mathrm{BN} \mapsto \mathrm{ReLU} \mapsto
    \mathrm{dropout} \mapsto W(\cdot) + b`, with angles initialised in
    :math:`[-\pi/4, \pi/4]`. ``layout="triangle"`` applies the full set of
    ``k(k-1)/2`` rotations of Eqs. 16-17; ``layout="pyramid_first"`` applies the
    truncated pyramid with the Eq. 15 count and reads its *first* outputs (only the
    first ``min(k, 2 k_out)`` inputs then reach them). For ``k_out > k`` the missing
    outputs are zeros.

``MLPBNHead`` - the same pipeline without the orthogonality constraint: a free
    ``k -> k_out`` linear layer in place of ``alpha * P R(theta)`` (the control that
    tells what the rotations add).
"""
from __future__ import annotations

from typing import Any

import torch
from torch import nn

from ..quantum.layer import QOPCLayer
from ..quantum.layouts import Layout, pyramid
from ..quantum.loaders import normalize_rows
from ..quantum.unary import unary_forward

__all__ = ["QOPCHead", "LinearHead", "MLPHead", "PaperHead", "MLPBNHead", "paper_layout", "build_head",
           "count_parameters"]


def count_parameters(module: nn.Module) -> int:
    """Number of trainable scalar parameters."""
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


class QOPCHead(nn.Module):
    """PCA scores -> unit vector -> RBS pyramid (k -> h) -> linear (h -> 2).

    Args:
        k: Number of input features (qubits).
        h: Number of read-out wires.
        readout: ``"amplitude"`` (paper) or ``"probability"`` (measurable).
        backend: Simulator used in the forward pass (``"unary"`` for training).
        layout: Gate layout name.
        shots: Shots per input at evaluation time (probability read-out only).
        append_norm: Also give the linear layer ``log(1 + ||z||)``, the information
            Eq. 8 removes. Off by default.
        bias_wire: Append a constant feature 1 before loading (``k + 1`` qubits).
            With probability read-out this restores the linear terms that
            squaring removes: ``(u . [z; c])^2`` contains ``2 c u_c (u_z . z)``.
        init: Angle initialisation (``"uniform"`` or ``"small"``).
        reverse: Load the features in reverse order. The pyramid reads its *last* wires,
            and the weight an input can carry to them shrinks with its distance from them
            (a product of sines); reversing puts the first principal components, which
            carry most of the variance, next to the read-out.
    """

    def __init__(self, k: int, h: int, readout: str = "amplitude", backend: str = "unary",
                 layout: str = "pyramid", shots: int | None = None, append_norm: bool = False,
                 init: str = "uniform", bias_wire: bool = False, reverse: bool = False,
                 **layer_kwargs: Any) -> None:
        super().__init__()
        self.bias_wire = bias_wire
        self.reverse = reverse
        self.circuit = QOPCLayer(k + int(bias_wire), h, layout=layout, backend=backend, readout=readout,
                                 normalize=True, shots=shots, init=init, **layer_kwargs)
        self.append_norm = append_norm
        self.linear = nn.Linear(h + int(append_norm), 2)

    def features(self, z: torch.Tensor) -> torch.Tensor:
        """Read-out features fed to the linear layer."""
        if self.reverse:
            z = z.flip(1)
        f = self.circuit(torch.cat([z, torch.ones_like(z[:, :1])], 1) if self.bias_wire else z)
        if self.append_norm:
            f = torch.cat([f, torch.log1p(z.norm(dim=1, keepdim=True))], dim=1)
        return f

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.linear(self.features(z))


class LinearHead(nn.Module):
    """Logistic regression on ``k`` features; optionally on unit-normalised inputs."""

    def __init__(self, k: int, normalize: bool = False) -> None:
        super().__init__()
        self.normalize = normalize
        self.linear = nn.Linear(k, 2)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.linear(normalize_rows(z) if self.normalize else z)


class MLPHead(nn.Module):
    """``k -> hidden -> 2`` with GELU and dropout, no normalisation layer."""

    def __init__(self, k: int, hidden: int = 16, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(k, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 2))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


def paper_layout(k: int, k_out: int, layout: str = "triangle") -> Layout:
    """Rotation layout of :class:`PaperHead`, read out on the first ``min(k, k_out)`` wires.

    ``"triangle"``: the ``k(k-1)/2`` rotations of Eqs. 16-17. Rotation ``(l, i)`` acts on
    coordinates ``(i, i+1)``; scheduling it at time ``2l + i`` puts rotations on disjoint
    pairs in the same layer without changing the product.
    ``"pyramid_first"``: the ``(2k-1-d)d/2`` rotations of the truncated pyramid (Eq. 15,
    ``d = min(k, k_out)``) with the first ``d`` coordinates read out.
    """
    d = min(k, k_out)
    if layout == "triangle":
        base = pyramid(k, k)
    elif layout == "pyramid_first":
        base = pyramid(k, d)
    else:
        raise ValueError(f"unknown paper layout {layout!r}")
    return Layout(k, base.layers, tuple(range(d)), name=f"{layout}({k}->{d})")


class PaperHead(nn.Module):
    """The Wave-ViT paper's quantum head, Eqs. 13-22 (see the module docstring)."""

    def __init__(self, k: int, k_out: int = 2, layout: str = "triangle", dropout: float = 0.1,
                 use_alpha: bool = True, init_range: float = torch.pi / 4) -> None:
        super().__init__()
        self.k, self.k_out = k, k_out
        self.layout = paper_layout(k, k_out, layout)
        self.theta = nn.Parameter(torch.empty(self.layout.n_angles).uniform_(-init_range, init_range))
        self.alpha = nn.Parameter(torch.ones(k_out)) if use_alpha else None
        self.bn = nn.BatchNorm1d(k_out)
        self.drop = nn.Dropout(dropout)
        self.linear = nn.Linear(k_out, 2)

    def rotated(self, z: torch.Tensor) -> torch.Tensor:
        """``y`` of Eq. 18 before the scale: the first ``k_out`` rotated coordinates."""
        y = unary_forward(self.layout, self.theta, normalize_rows(z))
        if self.k_out > y.shape[1]:
            y = torch.cat([y, y.new_zeros(y.shape[0], self.k_out - y.shape[1])], dim=1)
        return y

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        y = self.rotated(z)
        if self.alpha is not None:
            y = self.alpha * y
        return self.linear(self.drop(torch.relu(self.bn(y))))


class MLPBNHead(nn.Module):
    """``normalise -> Linear(k, k_out) -> BN -> ReLU -> dropout -> Linear(k_out, 2)``."""

    def __init__(self, k: int, k_out: int = 2, dropout: float = 0.1, normalize: bool = True) -> None:
        super().__init__()
        self.normalize = normalize
        self.net = nn.Sequential(nn.Linear(k, k_out), nn.BatchNorm1d(k_out), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(k_out, 2))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(normalize_rows(z) if self.normalize else z)


def build_head(spec: dict[str, Any], k: int) -> nn.Module:
    """Instantiate a head from a configuration entry.

    ``spec["type"]`` is ``"qopc"``, ``"linear"``, ``"mlp"``, ``"paper"`` or ``"mlp_bn"``;
    the other keys are constructor arguments (``h`` is the number of outputs: read-out
    wires for QOPC, ``k_out`` for the paper head and its control).
    """
    kind = spec["type"]
    kwargs = {key: val for key, val in spec.items()
              if key not in ("type", "k", "name", "pca", "features", "allow_expand", "standardize")}
    if kind in ("paper", "mlp_bn"):
        if "h" in kwargs:
            kwargs["k_out"] = kwargs.pop("h")
        return (PaperHead if kind == "paper" else MLPBNHead)(k, **kwargs)
    if kind == "qopc":
        return QOPCHead(k, **kwargs)
    if kind == "linear":
        return LinearHead(k, **kwargs)
    if kind == "mlp":
        return MLPHead(k, **kwargs)
    raise ValueError(f"unknown head type {kind!r}")
