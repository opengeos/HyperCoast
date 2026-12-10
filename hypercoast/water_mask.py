# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: HyperCoast contributors
"""Optional land/water filtering of native-grid water-quality retrievals."""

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


def _raster_fraction(lon, lat, mask_path, water_value, land_value, samples):
    """Estimate mapped water coverage by subpixel sampling without resampling retrievals."""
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
    # Local steps remain small across the antimeridian.
    unwrapped = np.rad2deg(np.unwrap(np.deg2rad(np.nan_to_num(x)), axis=1))
    dyx, dxx = np.gradient(unwrapped)
    dyx = (dyx + 180) % 360 - 180
    dxx = (dxx + 180) % 360 - 180
    dyy, dxy = np.gradient(y)
    known_geo = np.isfinite(x) & np.isfinite(y)
    good_neighbors = known_geo.copy()
    good_neighbors[1:] &= known_geo[:-1]
    good_neighbors[:-1] &= known_geo[1:]
    good_neighbors[:, 1:] &= known_geo[:, :-1]
    good_neighbors[:, :-1] &= known_geo[:, 1:]
    fraction = np.full(x.shape, np.nan, dtype="float32")
    offsets = (np.arange(samples) + 0.5) / samples - 0.5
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
        west, south, east, north = source.bounds
        for r in range(0, x.shape[0], 32):
            for c in range(0, x.shape[1], 64):
                s = (slice(r, r + 32), slice(c, c + 64))
                xx, yy = x[s], y[s]
                mx = (np.abs(dxx[s]) + np.abs(dyx[s])) / 2
                my = (np.abs(dxy[s]) + np.abs(dyy[s])) / 2
                possible = (
                    good_neighbors[s]
                    & (xx + mx >= west)
                    & (xx - mx <= east)
                    & (yy + my >= south)
                    & (yy - my <= north)
                )
                if not possible.any():
                    continue
                x0 = max(west, float(np.min((xx - mx)[possible])))
                x1 = min(east, float(np.max((xx + mx)[possible])))
                y0 = max(south, float(np.min((yy - my)[possible])))
                y1 = min(north, float(np.max((yy + my)[possible])))
                a = max(0, int(np.floor((x0 - transform.c) / transform.a)))
                b = min(source.width, int(np.ceil((x1 - transform.c) / transform.a)))
                l = max(0, int(np.floor((y1 - transform.f) / transform.e)))
                h = min(source.height, int(np.ceil((y0 - transform.f) / transform.e)))
                if b <= a or h <= l:
                    continue
                block = source.read(1, window=Window(a, l, b - a, h - l))
                wet = np.zeros(xx.shape, dtype="uint32")
                known = np.zeros_like(wet)
                for i in offsets:
                    for j in offsets:
                        px = (
                            xx + dxx[s] * i + dyx[s] * j - transform.c
                        ) / transform.a - a
                        py = (
                            yy + dxy[s] * i + dyy[s] * j - transform.f
                        ) / transform.e - l
                        ok = (
                            possible
                            & (px >= 0)
                            & (px < b - a)
                            & (py >= 0)
                            & (py < h - l)
                        )
                        ix = np.where(ok, px, 0).astype(np.intp)
                        iy = np.where(ok, py, 0).astype(np.intp)
                        data = block[iy, ix]
                        wet += ok & (data == water_value)
                        known += ok & ((data == water_value) | (data == land_value))
                fraction[s] = np.where(known == samples**2, wet / (samples**2), np.nan)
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
    if not variables or "water_fraction" in retrievals:
        raise ValueError(
            "Select retrieval variables and reserve the water_fraction name."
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
            if key in retrievals.coords and retrievals[key].ndim == 2:
                if key not in fraction.coords or not fraction[key].equals(
                    retrievals[key]
                ):
                    raise ValueError(
                        f"Aligned fractions must carry matching {key} coordinates."
                    )
        outside = ((fraction < 0) | (fraction > 1)).any()
        if bool(outside.compute()):
            raise ValueError("Water fractions must be between 0 and 1, or missing.")
    else:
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
