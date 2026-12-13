r"""Dataset loaders. Every loader returns a :class:`SampleSet`.

* :func:`load_lidc_folder` - the authors' layout: ``infoNodul681.xlsx`` (or ``.csv``)
  next to ``cubes_selected/<idop>.npy`` (32^3 cubes). Labels come from the ``malign``
  column; patient groups from the CT series UID inside ``id`` (``<UID>_nod<k>``), so
  nodules of the same scan never end up on both sides of a split.
* :func:`load_medmnist_npz` - any *binary* MedMNIST file (e.g. ``nodulemnist3d.npz``,
  which is derived from LIDC-IDRI, or ``pneumoniamnist.npz``), downloaded from
  Zenodo (https://zenodo.org/records/10519652) or with the ``medmnist`` package.
  MedMNIST ships no patient identifiers, so each sample is its own group.
* :func:`make_synthetic_lidc` - a synthetic folder with the LIDC layout (cubes with a
  bright blob whose size depends on the label, and per-patient texture), used by
  the tests and the smoke configuration.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .views import detect_intensity_mode, view_image

__all__ = ["SampleSet", "load_lidc_folder", "load_medmnist_npz", "make_synthetic_lidc", "load_dataset"]
log = logging.getLogger(__name__)


@dataclass
class SampleSet:
    """Raw samples plus labels and grouping.

    Attributes:
        data: ``(N, D, H, W)`` volumes (``kind="volume"``) or ``(N, H, W)`` images.
        y: Binary labels, shape ``(N,)``.
        groups: Group id per sample (patient / series); splits keep groups together.
        ids: Sample identifiers.
        kind: ``"volume"`` or ``"image"``.
        intensity: Intensity mode used to build the views.
        official_split: Optional ``"train"/"val"/"test"`` label per sample.
    """

    data: np.ndarray
    y: np.ndarray
    groups: np.ndarray
    ids: np.ndarray
    kind: str
    intensity: str = "auto"
    plane_axes: dict | None = None
    window: tuple = (-1000.0, 600.0)
    official_split: np.ndarray | None = None
    info: dict = field(default_factory=dict)
    slice_index: int | None = 16
    normalize: tuple | None = None
    crop: str = "topleft"

    def __len__(self) -> int:
        return len(self.y)

    def resolved_intensity(self) -> str:
        if self.intensity != "auto":
            return self.intensity
        return detect_intensity_mode(self.data[: min(32, len(self.data))])

    def images(self, view: str, size: int = 32) -> np.ndarray:
        """All samples rendered for ``view``: float32 array ``(N, 1, H, W)``."""
        if self.kind == "image" and view != "image":
            raise ValueError("2-D datasets only have the view 'image'")
        mode = self.resolved_intensity()
        imgs = [view_image(v, view, size, mode, self.plane_axes, self.window, self.slice_index,
                           self.normalize, self.crop) for v in self.data]
        return np.stack(imgs)[:, None].astype(np.float32)


def resolve_path(name: str | Path, bases: list[Path], what: str) -> Path:
    """First existing ``base / name`` (or ``name`` itself if absolute or existing).

    Searching the data root first, then the working directory and its parent, accepts
    both a layout with everything in ``data/`` and one where the command runs from a
    sub-folder (table in the working directory, cubes in ``../cubes_selected``).
    """
    name = Path(name)
    candidates = [name] if name.is_absolute() else [b / name for b in bases]
    for c in candidates:
        if c.exists():
            return c.resolve()
    raise FileNotFoundError(f"{what} {str(name)!r} not found; looked in: " + ", ".join(str(c) for c in candidates))


def _read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in (".xlsx", ".xls"):
        return pd.read_excel(path)
    return pd.read_csv(path)


def load_lidc_folder(root: str | Path, metadata: str = "infoNodul681.xlsx", cubes_dir: str = "cubes_selected",
                     intensity: str = "auto", plane_axes: dict | None = None, window=(-1000.0, 600.0),
                     quality_only: bool = False) -> SampleSet:
    """Load the LIDC-IDRI nodule folder used in the article.

    Args:
        root: Folder that contains the metadata table and the cubes folder.
        metadata: Metadata file name (``.xlsx`` or ``.csv``) with columns
            ``id``, ``malign``, ``idop`` (and optionally ``lois``).
        cubes_dir: Sub-folder with ``<idop>.npy`` files.
        intensity: See :mod:`qopc.data.views`.
        plane_axes: Mapping plane -> cube axis.
        quality_only: Keep only rows with ``lois == True`` (quality flag of the table).
    """
    root = Path(root)
    bases = [root, Path.cwd(), Path.cwd().parent]
    meta_path = resolve_path(metadata, bases, "metadata table")
    cube_root = resolve_path(cubes_dir, bases, "cube folder")
    log.info("metadata: %s | cubes: %s", meta_path, cube_root)
    table = _read_table(meta_path)
    if quality_only and "lois" in table:
        table = table[table["lois"].astype(bool)].reset_index(drop=True)
    cubes = []
    for name in table["idop"]:
        cube = np.load(cube_root / f"{name}.npy", allow_pickle=False)
        cubes.append(cube)
    data = np.stack(cubes)
    groups = table["id"].astype(str).str.replace(r"_nod\d+$", "", regex=True).to_numpy()
    official = table["use"].astype(str).str.lower().str.strip().to_numpy() if "use" in table else None
    s = SampleSet(data=data, y=table["malign"].astype(int).to_numpy(), groups=groups,
                  ids=table["idop"].astype(str).to_numpy(), kind="volume", intensity=intensity,
                  plane_axes=plane_axes, window=tuple(window), official_split=official,
                  info={"source": str(root), "metadata": str(meta_path), "cubes": str(cube_root),
                        "n_groups": int(pd.Series(groups).nunique())})
    log.info("LIDC: %d nodules, %d series, %d malignant, cube shape %s, intensity=%s",
             len(s), s.info["n_groups"], int(s.y.sum()), data.shape[1:], s.resolved_intensity())
    return s


def load_medmnist_npz(path: str | Path, intensity: str = "auto", plane_axes: dict | None = None) -> SampleSet:
    """Load a MedMNIST ``.npz`` (2-D or 3-D), merging its official splits.

    Labels are returned as stored; multi-class tasks must be made binary with
    ``data.positive_labels`` (and optionally ``data.keep_labels``), see :func:`load_dataset`.
    """
    with np.load(path) as f:
        parts = [(sp, f[f"{sp}_images"], f[f"{sp}_labels"]) for sp in ("train", "val", "test") if f"{sp}_images" in f]
    data = np.concatenate([p[1] for p in parts])
    y = np.concatenate([p[2].reshape(len(p[2]), -1)[:, 0] for p in parts]).astype(int)
    split = np.concatenate([[p[0]] * len(p[1]) for p in parts])
    if data.ndim == 5:          # (N, D, H, W, C) colour volumes are not supported
        raise ValueError("multi-channel 3-D data are not supported")
    if data.ndim == 4 and data.shape[-1] in (3,):  # RGB images -> grey
        data = data.mean(-1)
    kind = "volume" if data.ndim == 4 else "image"
    ids = np.array([f"{sp}_{i}" for i, sp in enumerate(split)])
    s = SampleSet(data=data, y=y, groups=ids.copy(), ids=ids, kind=kind, intensity=intensity,
                  plane_axes=plane_axes, official_split=split, info={"source": str(path)})
    log.info("MedMNIST %s: %d samples (%s), %d positive", Path(path).name, len(s), kind, int(y.sum()))
    return s


IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


def _read_array(path: Path) -> np.ndarray:
    """One sample from disk: ``.npy``, ``.npz`` (first array), an image file (grey) or NIfTI."""
    name = path.name.lower()
    if name.endswith(".npy"):
        return np.load(path, allow_pickle=False)
    if name.endswith(".npz"):
        with np.load(path, allow_pickle=False) as f:
            return f[f.files[0]]
    if name.endswith(IMAGE_SUFFIXES):
        from PIL import Image

        return np.asarray(Image.open(path).convert("L"))
    if name.endswith((".nii", ".nii.gz")):
        try:
            import nibabel as nib
        except ImportError as e:                       # pragma: no cover - optional dependency
            raise ImportError("reading NIfTI files needs `pip install nibabel`") from e
        return np.asarray(nib.load(str(path)).get_fdata())
    raise ValueError(f"unsupported file type: {path}")


def _resize(a: np.ndarray, size: int) -> np.ndarray:
    """Linear resampling of a 2-D image to ``size x size`` or a 3-D volume to ``size^3``."""
    from scipy.ndimage import zoom

    return zoom(a.astype(np.float32), [size / s for s in a.shape], order=1)


def load_table_folder(root: str | Path, table: str, files_dir: str = ".", file_col: str = "file",
                      label_col: str = "label", group_col: str | None = None, id_col: str | None = None,
                      suffix: str = "", resize_to: int | None = None, intensity: str = "auto",
                      plane_axes: dict | None = None, window=(-1000.0, 600.0)) -> SampleSet:
    """Any dataset described by a table: one row per sample, one file per sample.

    ``table`` (CSV or Excel) needs a column with the file name (``file_col``, relative to
    ``files_dir``; ``suffix`` is appended if given) and one with the label (``label_col``).
    ``group_col`` names the patient (or subject) of each sample: samples of one group are
    never split between training and test; without it every sample is its own group.
    Files may be 2-D images (PNG, JPEG, TIFF, ``.npy``) or 3-D volumes (``.npy``, NIfTI);
    all samples must have the same shape unless ``resize_to`` is set.
    """
    root = Path(root)
    meta_path = resolve_path(table, [root, Path.cwd()], "table")
    tab = _read_table(meta_path)
    for c in [file_col, label_col] + [c for c in (group_col, id_col) if c]:
        if c not in tab.columns:
            raise KeyError(f"column {c!r} not in {meta_path.name}; columns: {list(tab.columns)}")
    fdir = resolve_path(files_dir, [root, Path.cwd()], "file folder")
    arrays = []
    for f in tab[file_col].astype(str):
        a = _read_array(fdir / (f + suffix))
        if a.ndim == 3 and a.shape[-1] in (3, 4) and a.shape[0] > 4:     # H x W x C image
            a = a[..., :3].mean(-1)
        arrays.append(_resize(a, resize_to) if resize_to else a)
    shapes = {a.shape for a in arrays}
    if len(shapes) > 1:
        raise ValueError(f"samples have different shapes {sorted(shapes)[:4]}...; set data.resize_to")
    data = np.stack(arrays)
    ids = tab[id_col].astype(str).to_numpy() if id_col else tab[file_col].astype(str).to_numpy()
    groups = tab[group_col].astype(str).to_numpy() if group_col else ids.copy()
    y = tab[label_col].to_numpy()
    kind = "volume" if data.ndim == 4 else "image"
    s = SampleSet(data=data, y=y, groups=groups, ids=ids, kind=kind, intensity=intensity, plane_axes=plane_axes,
                  window=tuple(window), info={"source": str(root), "metadata": str(meta_path), "files": str(fdir),
                                              "n_groups": int(pd.Series(groups).nunique())})
    log.info("table folder %s: %d samples (%s %s), %d groups", meta_path.name, len(s), kind, data.shape[1:],
             s.info["n_groups"])
    return s


def binarize(s: SampleSet, positive_labels=None, keep_labels=None) -> SampleSet:
    """Make the task binary: keep only ``keep_labels`` (if given), then label 1 = ``positive_labels``.

    Without ``positive_labels`` the labels must already be 0/1 (or two values, mapped to 0/1 in
    sorted order).
    """
    y = np.asarray(s.y)
    if keep_labels is not None:
        m = np.isin(y.astype(str), [str(v) for v in keep_labels])
        for attr in ("data", "y", "groups", "ids"):
            setattr(s, attr, np.asarray(getattr(s, attr))[m])
        if s.official_split is not None:
            s.official_split = s.official_split[m]
        y = np.asarray(s.y)
    if positive_labels is not None:
        s.y = np.isin(y.astype(str), [str(v) for v in positive_labels]).astype(int)
    else:
        vals = sorted(np.unique(y).tolist(), key=str)
        if len(vals) != 2:
            raise ValueError(f"the task has {len(vals)} classes {vals[:10]}; set data.positive_labels "
                             "(and optionally data.keep_labels) to define a binary task")
        s.y = (y.astype(str) == str(vals[1])).astype(int) if set(map(str, vals)) != {"0", "1"} else y.astype(int)
    if len(np.unique(s.y)) != 2:
        raise ValueError("after binarisation only one class is left")
    return s


def make_synthetic_lidc(out_dir: str | Path, n: int = 240, n_patients: int = 150, size: int = 32,
                        seed: int = 0, csv: bool = True) -> Path:
    """Write a synthetic folder with the LIDC layout and return its path.

    Each patient has a background texture level; each nodule is a 3-D Gaussian blob
    whose radius grows with malignancy, on top of noise. Several nodules share a
    patient, which makes patient-grouped splitting matter.
    """
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    (out / "cubes_selected").mkdir(parents=True, exist_ok=True)
    patient = rng.integers(0, n_patients, size=n)
    level = rng.normal(60, 12, size=n_patients)
    z, yy, x = np.mgrid[:size, :size, :size]
    rows = []
    for k in range(n):
        p = patient[k]
        malign = int(rng.random() < 0.5)
        r = max(1.5, rng.normal(3.5 + 2.0 * malign, 1.2))
        c = size / 2 + rng.normal(0, 1, 3)
        blob = np.exp(-((z - c[0]) ** 2 / (1.4 * r) ** 2 + (yy - c[1]) ** 2 / r ** 2 + (x - c[2]) ** 2 / r ** 2) / 2)
        cube = level[p] + 150 * blob + rng.normal(0, 18, (size, size, size))
        cube = np.clip(np.round(cube), 0, 255).astype(np.int64)
        name = f"syn{k:04d}"
        np.save(out / "cubes_selected" / f"{name}.npy", cube)
        rows.append({"id": f"SERIES{p:04d}_nod{k}", "malign": malign, "idop": name, "lois": True})
    table = pd.DataFrame(rows)
    meta = out / ("metadata.csv" if csv else "metadata.xlsx")
    table.to_csv(meta, index=False) if csv else table.to_excel(meta, index=False)
    return out


def load_dataset(cfg: dict) -> SampleSet:
    """Load the dataset described by the ``data`` section of a configuration."""
    kind = cfg.get("type", "lidc")
    common = dict(intensity=cfg.get("intensity", "auto"), plane_axes=cfg.get("plane_axes"))
    if kind == "lidc":
        s = load_lidc_folder(cfg["root"], cfg.get("metadata", "infoNodul681.xlsx"),
                             cfg.get("cubes_dir", "cubes_selected"), window=tuple(cfg.get("window", (-1000, 600))),
                             quality_only=cfg.get("quality_only", False), **common)
    elif kind == "medmnist":
        s = load_medmnist_npz(cfg["path"], **common)
        if cfg.get("resize_to"):
            s.data = np.stack([_resize(a, int(cfg["resize_to"])) for a in s.data])
    elif kind == "folder":
        s = load_table_folder(cfg["root"], cfg["table"], cfg.get("files_dir", "."), cfg.get("file_col", "file"),
                              cfg.get("label_col", "label"), cfg.get("group_col"), cfg.get("id_col"),
                              cfg.get("suffix", ""), cfg.get("resize_to"), window=tuple(cfg.get("window", (-1000, 600))),
                              **common)
    elif kind == "synthetic":
        root = make_synthetic_lidc(cfg.get("root", "data_synthetic"), n=cfg.get("n", 240),
                                   n_patients=cfg.get("n_patients", 150), seed=cfg.get("seed", 0))
        s = load_lidc_folder(root, "metadata.csv", **common)
    else:
        raise ValueError(f"unknown data type {kind!r}")
    s = binarize(s, cfg.get("positive_labels"), cfg.get("keep_labels"))
    s.slice_index = cfg.get("slice_index")          # None: the centre of the cut axis (16 for 32^3)
    norm = cfg.get("normalize")
    s.normalize = tuple(norm) if norm else None
    s.crop = cfg.get("crop", "topleft")
    return s
