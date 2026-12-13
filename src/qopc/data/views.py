r"""From 3-D cubes to the 2-D images the ViT sees: planes, composite views, intensity.

Planes
------
:func:`plane_slice` transposes the cube so that the cut axis comes first and takes
the central index::

    cube = np.transpose(cube, PLANE_TRANSPOSE[plane])  # axial (0,1,2), sagittal (1,0,2), coronal (2,0,1)
    slice_2d = cube[16, :, :]                           # 16 = the centre of a 32^3 cube

Written out on the cube ``V[a0, a1, a2]``:

* axial    = ``V[16, :, :]``  (rows: axis 1, columns: axis 2)
* sagittal = ``V[:, 16, :]``  (rows: axis 0, columns: axis 2)
* coronal  = ``V[:, :, 16]``  (rows: axis 0, columns: axis 1)

``qopc inspect-data`` draws the three cuts with these expressions.

Composite (early-fusion) views
------------------------------
``"axial+sagittal"`` places the two slices side by side (32 x 64) and
``"axial+sagittal+coronal"`` gives 32 x 96 (concatenation along the columns).

Intensity
---------
``"divide255"``    divide by 255 (cubes already windowed to 8 bits); keeps absolute density.
``"window"``       clip to ``[lo, hi]`` (e.g. HU -1000..600) and map to [0, 1].
``"minmax_image"`` ``(x - min) / (max - min + 1e-8)`` over the whole (possibly composite)
                   image; used by the article's pipeline.
``"minmax"``       the same, but each plane of a composite separately.
``"none"``         leave as is.
``"auto"``         ``divide255`` for integer data in [0, 255], ``window`` for HU data, ``none`` for [0, 1].

After scaling, ``normalize=(mean, std)`` applies ``(x - mean) / std``; the article's
pipeline uses ``(0.5, 0.5)``, i.e. ``transforms.Normalize(mean=[0.5], std=[0.5])``.
"""
from __future__ import annotations

import numpy as np

__all__ = ["PLANES", "PLANE_TRANSPOSE", "DEFAULT_PLANE_AXES", "plane_slice", "central_slice", "fit_size",
           "scale_intensity", "detect_intensity_mode", "view_image", "parse_view", "transpose_from_axes"]

PLANES = ("axial", "sagittal", "coronal")
#: Transposition that brings the cut axis of each plane first.
PLANE_TRANSPOSE = {"axial": (0, 1, 2), "sagittal": (1, 0, 2), "coronal": (2, 0, 1)}
#: The cube axis perpendicular to each plane (first entry of the transposition).
DEFAULT_PLANE_AXES = {p: t[0] for p, t in PLANE_TRANSPOSE.items()}


def transpose_from_axes(plane_axes: dict | None) -> dict:
    """Transpositions from a ``plane -> axis`` mapping: axis ``a`` first, the others in order.

    ``{axial: 0, sagittal: 1, coronal: 2}`` gives exactly ``PLANE_TRANSPOSE``.
    """
    if not plane_axes:
        return dict(PLANE_TRANSPOSE)
    out = {}
    for p, a in plane_axes.items():
        if isinstance(a, (list, tuple)):
            out[p] = tuple(int(v) for v in a)
        else:
            out[p] = (int(a),) + tuple(i for i in range(3) if i != int(a))
    return out


def parse_view(view: str) -> list[str]:
    """``"axial+sagittal"`` -> ``["axial", "sagittal"]``; validates plane names."""
    planes = [p.strip() for p in view.split("+")]
    for p in planes:
        if p not in PLANES:
            raise ValueError(f"unknown plane {p!r} in view {view!r}; planes are {PLANES}")
    return planes


def plane_slice(cube: np.ndarray, plane: str, slice_index: int | None = 16,
                transpose: dict | None = None) -> np.ndarray:
    """``np.transpose(cube, T[plane])[slice_index, :, :]``.

    ``slice_index=None`` takes the centre ``shape // 2`` of the cut axis (16 for 32^3).
    """
    t = (transpose or PLANE_TRANSPOSE)[plane]
    c = np.transpose(cube, t)
    idx = c.shape[0] // 2 if slice_index is None else int(slice_index)
    return c[idx, :, :]


def central_slice(cube: np.ndarray, plane: str, plane_axes: dict | None = None,
                  index: int | None = None) -> np.ndarray:
    """Backward-compatible alias of :func:`plane_slice` taking a ``plane -> axis`` mapping."""
    return plane_slice(cube, plane, index, transpose_from_axes(plane_axes))


def fit_size(img: np.ndarray, size: int, crop: str = "topleft") -> np.ndarray:
    """Crop or zero-pad a 2-D image to ``size x size``.

    ``crop="topleft"`` keeps ``img[0:size, 0:size]``; ``"center"``
    crops the centre. Smaller images are zero-padded symmetrically. For 32^3 cubes and
    ``size=32`` both are the identity.
    """
    h, w = img.shape
    if h >= size and w >= size:
        if crop == "topleft":
            return img[0:size, 0:size]
        sh, sw = (h - size) // 2, (w - size) // 2
        return img[sh:sh + size, sw:sw + size]
    out = np.zeros((size, size), dtype=img.dtype)
    sh, sw = max(0, (h - size) // 2), max(0, (w - size) // 2)
    part = img[sh:sh + min(h, size), sw:sw + min(w, size)]
    dh, dw = (size - part.shape[0]) // 2, (size - part.shape[1]) // 2
    out[dh:dh + part.shape[0], dw:dw + part.shape[1]] = part
    return out


def detect_intensity_mode(sample: np.ndarray) -> str:
    """Guess the intensity convention of a dataset from a sample of its values."""
    lo, hi = float(np.min(sample)), float(np.max(sample))
    if lo < -100:
        return "window"
    if lo >= 0 and hi <= 1.0:
        return "none"
    if lo >= 0 and hi <= 255 and np.allclose(sample, np.round(sample)):
        return "divide255"
    return "minmax_image"


def _minmax(x: np.ndarray) -> np.ndarray:
    """``(x - min) / (max - min + 1e-8)``."""
    return (x - x.min()) / (x.max() - x.min() + 1e-8)


def scale_intensity(img: np.ndarray, mode: str, lo: float = -1000.0, hi: float = 600.0) -> np.ndarray:
    """Map raw intensities to [0, 1] according to ``mode`` (see module docstring)."""
    x = img.astype(np.float32)
    if mode == "divide255":
        return x / 255.0
    if mode == "window":
        return (np.clip(x, lo, hi) - lo) / (hi - lo)
    if mode in ("minmax", "minmax_image"):
        return _minmax(x)
    if mode == "none":
        return x
    raise ValueError(f"unknown intensity mode {mode!r}")


def view_image(volume_or_image: np.ndarray, view: str, size: int, intensity: str,
               plane_axes: dict | None = None, window=(-1000.0, 600.0), slice_index: int | None = 16,
               normalize=None, crop: str = "topleft", transpose: dict | None = None) -> np.ndarray:
    """Build the 2-D input of one sample for ``view``: shape ``(size, size * m)``.

    For 2-D datasets pass the image itself and ``view="image"``.
    """
    t = transpose or transpose_from_axes(plane_axes)
    if view == "image":
        parts = [fit_size(volume_or_image, size, crop)]
    else:
        parts = [fit_size(plane_slice(volume_or_image, p, slice_index, t), size, crop) for p in parse_view(view)]
    if intensity == "minmax_image":                      # scale after stitching
        img = scale_intensity(np.concatenate(parts, axis=1), intensity, *window)
    else:
        img = np.concatenate([scale_intensity(p, intensity, *window) for p in parts], axis=1)
    if normalize is not None:
        mean, std = normalize
        img = (img - float(mean)) / float(std)
    return img.astype(np.float32)
