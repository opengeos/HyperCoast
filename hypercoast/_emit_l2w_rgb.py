# SPDX-FileCopyrightText: 2026 Bingqing Liu
# SPDX-License-Identifier: CC-BY-4.0
# Adapted from bingqing-liu/Coastal-Water-Quality (06fe425).

"""Display ACOLITE EMIT water products over same-scene TOA RGB.

Regridding and alpha blending here are for the figures only; neither changes
the native Rrs or the retrievals in the NetCDF and NumPy outputs.
"""

import re
from pathlib import Path

import numpy as np


def _values(variable):
    return np.ma.filled(variable[:].astype(np.float32), np.nan)


def _geo(ds):
    return _values(ds["lat"]), _values(ds["lon"])


def _check_grid(expected, actual, name):
    if any(
        a.shape != b.shape or not np.allclose(a, b, rtol=0, atol=1e-6, equal_nan=True)
        for a, b in zip(expected, actual, strict=True)
    ):
        raise ValueError(f"{name} does not match the native L2W geolocation grid.")


def _band(ds, prefix, target, *, limits=None):
    candidates = []
    for k in ds.variables:
        m = re.fullmatch(rf"{prefix}_(\d+(?:\.\d+)?)", k)
        if m and (limits is None or limits[0] <= float(m[1]) <= limits[1]):
            candidates.append((float(m[1]), k))
    if not candidates:
        raise ValueError(f"No {prefix} spectral bands found.")
    return min(candidates, key=lambda pair: abs(pair[0] - target))


def netcdf4_dataset():
    """Return ``netCDF4.Dataset``, with a clear error when it is missing.

    Returns:
        type: The ``netCDF4.Dataset`` class.

    Raises:
        ImportError: If netCDF4 (part of the ``legacy`` extra) is missing.
    """
    try:
        from netCDF4 import Dataset
    except ImportError as error:
        raise ImportError(
            "Reading an L2W file by path needs netCDF4 "
            "(pip install 'hypercoast[legacy]'). Or pass the Dataset from "
            "hypercoast.read_emit_l2w() instead."
        ) from error
    return Dataset


def rrs_preview_band(ds, wavelength):
    """Find the nearest native Rrs band within the preview wavelength range."""
    if not np.isfinite(wavelength) or not 400 <= wavelength <= 900:
        raise ValueError("Choose a preview wavelength between 400 and 900 nm.")
    return _band(ds, "Rrs", wavelength, limits=(400, 900))


def _rgb_path(l2w, rgb_source):
    if rgb_source is not None:
        return Path(rgb_source)
    l2w = Path(l2w)
    prefix = l2w.stem.removesuffix("_L2W")
    for product in ("L1R", "L2R"):
        candidate = l2w.with_name(f"{prefix}_{product}.nc")
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "Pass the matching ACOLITE L1R or L2R NetCDF as rgb_source."
    )


def rgb_on_l2w(l2w, rgb_source=None):
    """Read stretched EMIT TOA RGB (664/552/470 nm nominal) on the L2W grid.

    Returns an RGBA image as uint8 in native row/column order, with alpha zero
    outside the source scene. Fails on mismatched geolocation instead of
    silently overlaying an unrelated or misaligned RGB.
    """
    # Find the sibling first, so a missing one is reported before netCDF4.
    rgb_path = _rgb_path(l2w, rgb_source)
    Dataset = netcdf4_dataset()

    with Dataset(l2w) as ds:
        geo = _geo(ds)
        date = getattr(ds, "isodate", None)
    with Dataset(rgb_path) as ds:
        if date and getattr(ds, "isodate", date) != date:
            raise ValueError("RGB and L2W refer to different scenes.")
        _check_grid(geo, _geo(ds), "RGB source")
        rgb = np.stack(
            [_values(ds[_band(ds, "rhot", nm)[1]]) for nm in (665, 550, 470)], axis=-1
        )
    valid = np.isfinite(rgb).all(axis=-1) & np.isfinite(geo[0]) & np.isfinite(geo[1])
    if not valid.any():
        raise ValueError("The matching EMIT RGB has no finite pixels.")
    low = np.percentile(rgb[valid], 2, axis=0)
    high = np.percentile(rgb[valid], 98, axis=0)
    scaled = np.clip((rgb - low) / np.maximum(high - low, 1e-6), 0, 1) ** 0.85
    rgba = np.zeros((*valid.shape, 4), dtype=np.uint8)
    rgba[valid, :3] = np.round(scaled[valid] * 255).astype(np.uint8)
    rgba[valid, 3] = 255
    return rgba
