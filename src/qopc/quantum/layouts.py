r"""Gate layouts: which pairs of wires each time step of RBS gates acts on.

A :class:`Layout` is pure data. The three backends (unary matrix, full statevector,
PennyLane) all read the same layout, so they agree on the order of the gates and
of the angles by construction.

Pyramid (Kerenidis et al., Landman et al.)
------------------------------------------
For ``n`` inputs and ``d <= n`` outputs, the layout is made of the first ``d``
*diagonals* of the triangular (Reck) network. Diagonal ``l`` (``l = 0 .. d-1``)
holds the nearest-neighbour gates ``(i, i+1)`` for ``i = 0 .. n-2-l``. Gate
``(i, i+1)`` of diagonal ``l`` runs at time step ``t = i + 2 l``; gates that share a
time step act on disjoint pairs and commute.

* number of gates (angles): ``(2n - 1 - d) d / 2``, the dimension of the Stiefel
  manifold of ``d x n`` matrices with orthonormal rows;
* depth: ``2n - 3`` for ``d = n`` (the square pyramid) and ``n + d - 2`` for
  ``d < n - 1``;
* output wires: the *last* ``d`` wires ``n-d .. n-1``.

With this read-out the map from angles to the ``d x n`` read-out matrix is onto the
Stiefel manifold, and every output depends on every input (see ``docs/METHOD.md``).

Butterfly (Cherrat et al., Quantum 8, 1265)
-------------------------------------------
Provided for comparison: ``(n/2) log2 n`` gates, depth ``log2 n``, gates between
distant wires. It does not reach all of ``SO(n)``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

__all__ = [
    "Layout",
    "pyramid",
    "butterfly",
    "diagonal_loader_pairs",
    "stiefel_dimension",
    "make_layout",
]

Pair = tuple[int, int]


@dataclass(frozen=True)
class Layout:
    """A circuit of RBS gates on ``n_in`` wires read out on ``out_wires``.

    Attributes:
        n_in: Number of wires (= number of input features = number of qubits).
        layers: Gate pairs per time step. Pairs inside a layer are disjoint.
        out_wires: Wires whose amplitudes are read out, in output order.
        name: Human-readable label.
    """

    n_in: int
    layers: tuple[tuple[Pair, ...], ...]
    out_wires: tuple[int, ...]
    name: str = "custom"

    def __post_init__(self) -> None:
        for t, layer in enumerate(self.layers):
            used: set[int] = set()
            for i, j in layer:
                if not 0 <= i < j < self.n_in:
                    raise ValueError(f"layer {t}: invalid pair {(i, j)} for n={self.n_in}")
                if i in used or j in used:
                    raise ValueError(f"layer {t}: pair {(i, j)} reuses a wire")
                used.update((i, j))
        if len(set(self.out_wires)) != len(self.out_wires):
            raise ValueError("out_wires contains duplicates")
        if any(not 0 <= w < self.n_in for w in self.out_wires):
            raise ValueError("out_wires outside the register")

    @property
    def n_out(self) -> int:
        """Number of read-out wires."""
        return len(self.out_wires)

    @property
    def n_angles(self) -> int:
        """Number of RBS gates, i.e. of trainable angles."""
        return sum(len(layer) for layer in self.layers)

    @property
    def depth(self) -> int:
        """Number of time steps."""
        return len(self.layers)

    def pairs(self) -> list[Pair]:
        """All gate pairs in the order of the angles (time step by time step)."""
        return [p for layer in self.layers for p in layer]

    def __iter__(self) -> Iterator[Pair]:
        return iter(self.pairs())


def stiefel_dimension(n: int, d: int) -> int:
    """Dimension of the Stiefel manifold V_d(R^n): ``n d - d (d + 1) / 2``."""
    return n * d - d * (d + 1) // 2


def _check(n: int, d: int) -> None:
    if n < 2:
        raise ValueError(f"need at least 2 wires, got n={n}")
    if not 1 <= d <= n:
        raise ValueError(f"need 1 <= d <= n, got d={d}, n={n}")


def _pyramid_layers(n: int, d: int) -> tuple[tuple[Pair, ...], ...]:
    """Time-step layers of the first ``d`` diagonals of the triangular network."""
    gates: dict[int, list[Pair]] = {}
    for diag in range(d):
        for i in range(0, n - 1 - diag):
            gates.setdefault(i + 2 * diag, []).append((i, i + 1))
    return tuple(tuple(sorted(gates[t])) for t in sorted(gates))


def pyramid(n: int, d: int | None = None) -> Layout:
    """The (truncated) pyramid of Kerenidis et al. read out on the last ``d`` wires.

    Args:
        n: Number of input wires (qubits).
        d: Number of outputs; defaults to ``n`` (square pyramid, all of SO(n)).

    Returns:
        A :class:`Layout` with ``(2n - 1 - d) d / 2`` angles.
    """
    d = n if d is None else d
    _check(n, d)
    layers = _pyramid_layers(n, d)
    return Layout(n, layers, tuple(range(n - d, n)), name=f"pyramid({n}->{d})")


def butterfly(n: int, d: int | None = None) -> Layout:
    """Butterfly layout (Cherrat et al., Fig. 8); ``n`` must be a power of two.

    Level ``l`` pairs wire ``i`` with ``i XOR 2**l``. Read-out on the last ``d`` wires.
    """
    d = n if d is None else d
    _check(n, d)
    if n & (n - 1):
        raise ValueError(f"butterfly needs a power-of-two width, got n={n}")
    layers = []
    level = 1
    while level < n:
        layers.append(tuple((i, i | level) for i in range(n) if not i & level))
        level <<= 1
    return Layout(n, tuple(layers), tuple(range(n - d, n)), name=f"butterfly({n}->{d})")


def diagonal_loader_pairs(n: int) -> list[Pair]:
    """Gate pairs of the diagonal (linear-depth) unary loader: (0,1), (1,2), ..."""
    if n < 1:
        raise ValueError("n must be positive")
    return [(k, k + 1) for k in range(n - 1)]


def make_layout(name: str, n: int, d: int | None = None) -> Layout:
    """Build a layout by name: ``pyramid`` or ``butterfly``."""
    factories = {
        "pyramid": pyramid,
        "butterfly": butterfly,
    }
    if name not in factories:
        raise ValueError(f"unknown layout {name!r}; choose one of {sorted(factories)}")
    return factories[name](n, d)
