# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: HyperCoast contributors
"""Optional land/water filtering of native-grid water-quality retrievals."""

import os
from numbers import Integral

import numpy as np
import xarray as xr

__all__ = ["apply_water_mask"]


def _swath_coordinates(dataset):
    """Return matching longitude and latitude arrays on a two-dimensional swath."""
    for lon_name, lat_name in (("longitude", "latitude"), ("lon", "lat")):
        if lon_name in dataset and lat_name in dataset:
            lon, lat = dataset[lon_name], dataset[lat_name]
            if lon.ndim != 2 or lon.dims != lat.dims or min(lon.shape) < 2:
                raise ValueError(
                    "Expected matched 2-D native swath latitude/longitude."
                )
            return lon, lat
    raise ValueError("Expected longitude/latitude or lon/lat in the retrieval dataset.")


def _wrapped_gradient(values, axis):
    """Return a central-difference gradient with steps wrapped into [-180, 180).

    Each neighbor difference is wrapped before averaging, so a longitude step
    across the antimeridian stays small regardless of the branch each row or
    column happens to be on.

    Args:
        values (numpy.ndarray): Two-dimensional longitudes in degrees.
        axis (int): Axis along which to differentiate.

    Returns:
        numpy.ndarray: Gradient with the same shape as ``values``.
    """
    step = np.diff(values, axis=axis)
    step = (step + 180) % 360 - 180
    first = np.take(step, [0], axis=axis)
    last = np.take(step, [-1], axis=axis)
    central = (
        np.take(step, range(step.shape[axis] - 1), axis=axis)
        + np.take(step, range(1, step.shape[axis]), axis=axis)
    ) / 2
    return np.concatenate([first, central, last], axis=axis)


def _raster_fraction(lon, lat, mask_path, water_value, land_value, samples):
    """Estimate mapped water coverage by subpixel sampling without resampling retrievals.

    Args:
        lon (xarray.DataArray): Two-dimensional swath longitudes in degrees.
        lat (xarray.DataArray): Two-dimensional swath latitudes in degrees.
        mask_path (str or os.PathLike): Categorical EPSG:4326 GeoTIFF.
        water_value (int): Raster value classified as water.
        land_value (int): Raster value classified as land.
        samples (int): Samples per direction within each swath footprint.

    Returns:
        xarray.DataArray: Water fraction on the swath grid, NaN where any sample
        falls outside the raster or on an invalid or unclassified mask pixel.
    """
    try:
        import rasterio
        from rasterio.windows import Window
    except ImportError as exc:
        raise ImportError(
            "GeoTIFF mask input requires the HyperCoast legacy extra. "
            "An aligned xarray water-fraction array does not."
        ) from exc

    x = np.asarray(lon, dtype="float64")
    y = np.asarray(lat, dtype="float64")
    # Wrapped neighbor steps stay small across the antimeridian.
    dyx = _wrapped_gradient(x, 0)
    dxx = _wrapped_gradient(x, 1)
    dyy, dxy = np.gradient(y)
    known_geo = np.isfinite(x) & np.isfinite(y)
    good_neighbors = known_geo.copy()
    good_neighbors[1:] &= known_geo[:-1]
    good_neighbors[:-1] &= known_geo[1:]
    good_neighbors[:, 1:] &= known_geo[:, :-1]
    good_neighbors[:, :-1] &= known_geo[:, 1:]
    fraction = np.full(x.shape, np.nan, dtype="float32")
    offsets = (np.arange(samples) + 0.5) / samples - 0.5
    di, dj = (a.ravel()[:, None, None] for a in np.meshgrid(offsets, offsets))
    with rasterio.open(mask_path) as source:
        transform = source.transform
        if (
            source.crs is None
            or source.crs.to_epsg() != 4326
            or transform.b != 0
            or transform.d != 0
            or transform.a <= 0
            or transform.e >= 0
        ):
            raise ValueError("Mask must be a north-up EPSG:4326 categorical GeoTIFF.")
        if source.nodata in (water_value, land_value):
            raise ValueError(
                "Raster NoData must differ from the water and land classes."
            )
        west = source.bounds.left
        for r in range(0, x.shape[0], 32):
            for c in range(0, x.shape[1], 64):
                s = (slice(r, r + 32), slice(c, c + 64))
                possible = good_neighbors[s]
                if not possible.any():
                    continue
                # Sample positions for every offset pair: (samples**2, rows, cols).
                sample_x = x[s] + dxx[s] * di + dyx[s] * dj
                sample_y = y[s] + dxy[s] * di + dyy[s] * dj
                # Bring sample longitudes into the raster's longitude frame.
                sample_x = west + (sample_x - west) % 360
                col = (sample_x - transform.c) / transform.a
                row = (sample_y - transform.f) / transform.e
                inside = (
                    possible
                    & (col >= 0)
                    & (col < source.width)
                    & (row >= 0)
                    & (row < source.height)
                )
                if not inside.any():
                    continue
                col = np.where(inside, col, 0).astype(np.intp)
                row = np.where(inside, row, 0).astype(np.intp)
                # A block straddling the antimeridian on a global raster has
                # samples at both ends; read each side separately rather than
                # one window spanning the whole raster width.
                groups = [inside]
                span = int(col[inside].max()) - int(col[inside].min())
                if span > source.width // 2:
                    half = col < source.width // 2
                    groups = [inside & half, inside & ~half]
                data = np.zeros(col.shape, dtype=source.dtypes[0])
                ok = np.zeros(col.shape, dtype=bool)
                for group in groups:
                    if not group.any():
                        continue
                    col0, col1 = int(col[group].min()), int(col[group].max()) + 1
                    row0, row1 = int(row[group].min()), int(row[group].max()) + 1
                    window = Window(col0, row0, col1 - col0, row1 - row0)
                    block = source.read(1, window=window)
                    valid = source.read_masks(1, window=window) > 0
                    iy, ix = row[group] - row0, col[group] - col0
                    data[group] = block[iy, ix]
                    ok[group] = valid[iy, ix]
                wet = (ok & (data == water_value)).sum(axis=0)
                known = (ok & ((data == water_value) | (data == land_value))).sum(
                    axis=0
                )
                fraction[s] = np.where(known == samples**2, wet / samples**2, np.nan)
    return xr.DataArray(fraction, dims=lon.dims, coords=lon.coords)


def apply_water_mask(
    retrievals,
    mask,
    *,
    min_water_fraction=0.5,
    variables=("chla", "tss", "acdom"),
    water_value=0,
    land_value=1,
    samples=9,
):
    """Apply an optional mapped-water filter after retrieval, before plot or export.

    Args:
        retrievals (xarray.Dataset): Water-quality products on their native grid.
            A GeoTIFF mask also requires matching two-dimensional geolocation.
        mask (xarray.DataArray or path-like): Aligned water fractions in [0, 1],
            or a north-up categorical EPSG:4326 GeoTIFF, e.g. a Kindermann tile.
            Use an aligned fraction array for grids or map projections not supported
            by the GeoTIFF path. No map download is performed.
        min_water_fraction (float): Keep cells at or above this mapped-water
            fraction. 0.5 is an example threshold, not a calibrated setting.
        variables (tuple[str]): Names of the retrieval layers to filter.
        water_value (int): Raster value classified as water. Kindermann uses 0.
        land_value (int): Raster value classified as land. Kindermann uses 1.
        samples (int): Samples per direction within each local swath footprint,
            not a resampling of the output. Increase for sensitivity checks.

    Returns:
        xarray.Dataset: A new dataset with filtered retrievals and a water_fraction
        layer. Original spatial coordinates are retained. Existing missing retrievals
        remain missing. Unknown mask coverage remains NaN, including in the fraction.

    Raises:
        TypeError: ``retrievals`` is not a Dataset, or ``mask`` is neither a
            DataArray nor a path.
        ValueError: The threshold, class values, geolocation, or alignment are invalid.
        KeyError: A requested water-quality variable is absent.
        ImportError: Raster input requires rasterio (the HyperCoast legacy extra).
    """
    if not isinstance(retrievals, xr.Dataset):
        raise TypeError("retrievals must be an xarray.Dataset")
    if not 0 <= min_water_fraction <= 1:
        raise ValueError("min_water_fraction must be between 0 and 1")
    if isinstance(variables, str):
        variables = (variables,)
    variables = tuple(variables)
    if not variables:
        raise ValueError("Select at least one retrieval variable to mask.")
    if "water_fraction" in retrievals:
        raise ValueError(
            "retrievals already has a water_fraction layer; it may already be "
            "masked. Drop it first to apply a new mask."
        )
    template = retrievals[variables[0]]
    if template.ndim != 2 or any(
        retrievals[k].dims != template.dims for k in variables
    ):
        raise ValueError("Requested retrievals must share one two-dimensional grid.")
    if isinstance(mask, xr.DataArray):
        if set(mask.dims) != set(template.dims):
            raise ValueError(
                "Water fractions and retrievals must share the same dimensions."
            )
        fraction = mask.transpose(*template.dims)
        xr.align(template, fraction, join="exact")
        for key in ("longitude", "latitude", "lon", "lat"):
            if key in retrievals.coords:
                if key not in fraction.coords or not fraction[key].equals(
                    retrievals[key]
                ):
                    raise ValueError(
                        f"Aligned fractions must carry matching {key} coordinates."
                    )
        outside = ((fraction < 0) | (fraction > 1)).any()
        if bool(outside.compute()):
            raise ValueError("Water fractions must be between 0 and 1, or missing.")
    elif isinstance(mask, (str, os.PathLike)):
        if (
            water_value == land_value
            or not isinstance(samples, Integral)
            or samples < 2
        ):
            raise ValueError(
                "Use distinct raster classes and at least two samples per axis."
            )
        lon, lat = _swath_coordinates(retrievals)
        if lon.dims != template.dims:
            raise ValueError("Geolocation dimensions must match the retrieval grid.")
        fraction = _raster_fraction(lon, lat, mask, water_value, land_value, samples)
    else:
        raise TypeError(
            "mask must be an aligned xarray.DataArray of water fractions or a "
            f"path to a GeoTIFF, not {type(mask).__name__}."
        )
    valid_water = fraction.notnull() & (fraction >= min_water_fraction)
    result = retrievals.copy(deep=False)
    for k in variables:
        result[k] = retrievals[k].where(valid_water).assign_attrs(retrievals[k].attrs)
    result["water_fraction"] = fraction.assign_attrs(
        long_name="Mapped water fraction in native retrieval footprint",
        units="1",
        minimum_water_fraction=min_water_fraction,
    )
    return result
