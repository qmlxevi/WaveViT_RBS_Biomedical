r"""Patient-grouped, class-stratified splits.

Every split keeps all samples of a group (patient / CT series) on the same side,
and keeps the class ratio close to that of the whole set.

``grouped_cv`` (default)
    ``n_repeats`` x ``n_splits``-fold :class:`~sklearn.model_selection.StratifiedGroupKFold`
    for the test sets; inside each training part, a further grouped, stratified
    split carves out a validation set (``val_fraction``) used for early stopping,
    model selection and fusion weights. The test fold is used once, for the final
    numbers only.

``grouped_holdout``
    ``n_repeats`` random grouped/stratified train/val/test partitions with the given
    fractions - the paper's 481/100/100 protocol (``test_fraction=0.147``), but
    without patient leakage.

``official``
    The dataset's own train/val/test split (MedMNIST); repeats change only seeds.

``column``
    A fixed train/test column of the metadata (LIDC: ``use``, 476/205). Validation is a
    random ``val_fraction`` of the training rows, drawn by sample for each repetition,
    as in the Wave-ViT paper's script. This reproduces that protocol, including its
    weakness: nodules of one CT series can sit on both sides. Run it with
    ``splits.check_groups: false``; the overlap is logged for every split.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

__all__ = ["Split", "make_splits", "check_split", "shared_groups"]


@dataclass(frozen=True)
class Split:
    """Index arrays of one repetition/fold."""

    repeat: int
    fold: int
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray


def _carve(y, groups, idx, fraction, seed) -> tuple[np.ndarray, np.ndarray]:
    """Split ``idx`` into (rest, part) with ``part`` ~ ``fraction`` of it, grouped & stratified."""
    n_splits = max(2, int(round(1.0 / fraction)))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    rest, part = next(sgkf.split(np.zeros(len(idx)), y[idx], groups[idx]))
    return idx[rest], idx[part]


def make_splits(y: np.ndarray, groups: np.ndarray, mode: str = "grouped_cv", n_splits: int = 5,
                n_repeats: int = 1, val_fraction: float = 0.15, test_fraction: float = 0.147,
                seed: int = 42, official: np.ndarray | None = None) -> Iterator[Split]:
    """Yield :class:`Split` objects according to ``mode`` (see module docstring)."""
    y, groups = np.asarray(y), np.asarray(groups)
    all_idx = np.arange(len(y))
    for r in range(n_repeats):
        s = seed + 1000 * r
        if mode == "grouped_cv":
            sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=s)
            for f, (trval, test) in enumerate(sgkf.split(all_idx, y, groups)):
                train, val = _carve(y, groups, all_idx[trval], val_fraction / (1 - 1 / n_splits), s + f)
                yield Split(r, f, np.sort(train), np.sort(val), np.sort(test))
        elif mode == "grouped_holdout":
            trval, test = _carve(y, groups, all_idx, test_fraction, s)
            train, val = _carve(y, groups, trval, val_fraction / (1 - test_fraction), s + 1)
            yield Split(r, 0, np.sort(train), np.sort(val), np.sort(test))
        elif mode == "column":
            # a fixed train/test column (LIDC: ``use``); validation is a random share of the
            # training rows, drawn per repetition (as torch's random_split in the original script)
            if official is None:
                raise ValueError("mode 'column' needs a train/test column (data.official_split)")
            train_all, test = np.flatnonzero(official == "train"), np.flatnonzero(official == "test")
            if np.any(official == "val"):
                train, val = train_all, np.flatnonzero(official == "val")
            else:
                rng = np.random.default_rng(s)
                n_val = int(val_fraction * len(train_all))
                perm = rng.permutation(train_all)
                val, train = perm[:n_val], perm[n_val:]
            yield Split(r, 0, np.sort(train), np.sort(val), np.sort(test))
        elif mode == "official":
            if official is None:
                raise ValueError("mode 'official' needs the dataset's official split")
            yield Split(r, 0, np.flatnonzero(official == "train"), np.flatnonzero(official == "val"),
                        np.flatnonzero(official == "test"))
        else:
            raise ValueError(f"unknown split mode {mode!r}")


def shared_groups(split: Split, groups: np.ndarray) -> dict:
    """Number of groups and of test samples whose group also occurs in train or val."""
    tr = set(groups[split.train]) | set(groups[split.val])
    te = groups[split.test]
    return {"shared_groups": int(len(set(te) & tr)), "test_in_shared_groups": int(sum(g in tr for g in te))}


def check_split(split: Split, groups: np.ndarray, check_groups: bool = True) -> None:
    """Raise if any index (and, with ``check_groups``, any group) appears in two parts."""
    parts = {"train": split.train, "val": split.val, "test": split.test}
    names = list(parts)
    for a in range(3):
        for b in range(a + 1, 3):
            pa, pb = parts[names[a]], parts[names[b]]
            if np.intersect1d(pa, pb).size:
                raise AssertionError(f"indices shared between {names[a]} and {names[b]}")
            if check_groups and np.intersect1d(groups[pa], groups[pb]).size:
                raise AssertionError(f"groups shared between {names[a]} and {names[b]}")
