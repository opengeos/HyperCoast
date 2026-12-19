# SPDX-FileCopyrightText: 2026 Bingqing Liu
#
# SPDX-License-Identifier: MIT
"""Align and plot Level-2A RGB from a selected EMIT and Sentinel-2 pair."""

import math
from pathlib import Path
from tempfile import TemporaryDirectory

from .emit import emit_to_image, read_emit
from .msi_l2a import read_msi_l2a

_S2_RGB = ("B04", "B03", "B02")


def _read_s2_rgb(source, bbox):
    """Read Sentinel-2 L2A RGB reflectance clipped to ``bbox`` in EPSG:3857.

    Args:
        source: Local extracted SAFE directory or 3-band float GeoTIFF.
        bbox: Validated WGS84 west, south, east, north tuple.

    Returns:
        xarray.DataArray: Three-band RGB reflectance reprojected to EPSG:3857.

    Raises:
        ValueError: If ``source`` is not a valid reflectance product or does
            not overlap ``bbox``.
    """
    import numpy as np
    import rasterio
    import rioxarray
    from affine import Affine
    from rioxarray.exceptions import NoDataInBounds

    source = Path(source)
    if source.is_file():
        with rasterio.open(source) as check:
            if (
                check.count != 3
                or not check.crs
                or any(np.dtype(t).kind != "f" for t in check.dtypes)
            ):
                raise ValueError(
                    "Supply an extracted Sentinel-2 L2A SAFE or a georeferenced "
                    "three-band floating-point reflectance GeoTIFF in RGB order."
                )
        with rioxarray.open_rasterio(source, masked=True) as rgb:
            try:
                rgb = rgb.rio.clip_box(*bbox, crs="EPSG:4326").load()
            except NoDataInBounds as exc:
                raise ValueError(
                    "Sentinel-2 source does not overlap the requested bbox."
                ) from exc
    else:
        bands = list(_S2_RGB)
        with read_msi_l2a(source, bands=bands, bounds=bbox, backend="legacy") as ds:
            rgb = ds[bands].to_array(dim="band").rio.write_crs(ds.attrs["crs"])
            rgb = rgb.rio.write_transform(Affine(*ds.attrs["transform"])).load()
    rgb = rgb.rio.write_nodata(np.nan)
    return rgb if rgb.rio.crs.to_epsg() == 3857 else rgb.rio.reproject("EPSG:3857")


def _display_rgba(rgb, vmin, vmax):
    """Scale a 3-band reflectance DataArray into an RGBA display array.

    Args:
        rgb: Three-band ``xarray.DataArray`` with shape ``(3, y, x)``.
        vmin: Lower linear reflectance stretch bound.
        vmax: Upper linear reflectance stretch bound.

    Returns:
        numpy.ndarray: Float array of shape ``(y, x, 4)`` in ``[0, 1]`` where
        alpha is 0 for pixels with any non-finite band.
    """
    import numpy as np

    values = np.moveaxis(rgb.values, 0, -1)
    scaled = np.clip((values - vmin) / (vmax - vmin), 0, 1)
    return np.dstack((np.nan_to_num(scaled), np.isfinite(values).all(axis=2)))


def plot_emit_s2_rgb(
    emit_file,
    s2_source,
    bbox,
    *,
    wavelengths=(680, 550, 420),
    vmin=0.0,
    vmax=0.2,
    return_rgb=False,
):
    """Compare Level-2A EMIT and Sentinel-2 on one georeferenced display grid.

    Args:
        emit_file: Local EMIT L2A surface reflectance NetCDF.
        s2_source: Local extracted Sentinel-2 L2A SAFE, or an already prepared
            georeferenced three-band floating-point surface reflectance
            GeoTIFF in red, green, blue order. Do not pass a browse image or DN.
        bbox: West, south, east, north in WGS84.
        wavelengths: Three EMIT wavelengths in RGB order, in nm. Uses nearest
            bands. Sentinel-2 uses B04, B03, and B02.
        vmin, vmax: Shared linear reflectance display limits.
        return_rgb: Also return the aligned EMIT and Sentinel-2 DataArrays,
            for example to use them in an interactive map.

    Returns:
        Matplotlib Figure, or (Figure, EMIT RGB, Sentinel-2 RGB) if requested.
        The EMIT resampling is for visualization only, not fusion or an
        increase in EMIT's native spatial resolution.

    Raises:
        ValueError: If ``wavelengths``, ``vmin``/``vmax``, ``bbox``, or the
            Sentinel-2 source are invalid.
    """
    import matplotlib.pyplot as plt
    import rioxarray
    from rasterio.warp import Resampling

    if len(wavelengths) != 3:
        raise ValueError("Choose exactly three EMIT wavelengths in RGB order.")
    if not (math.isfinite(vmin) and math.isfinite(vmax) and vmin < vmax):
        raise ValueError("Set finite display limits with vmin less than vmax.")

    try:
        bbox = tuple(float(v) for v in bbox)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "bbox must be a finite WGS84 west, south, east, north box."
        ) from exc
    if (
        len(bbox) != 4
        or not all(math.isfinite(v) for v in bbox)
        or not (-180 <= bbox[0] < bbox[2] <= 180 and -90 <= bbox[1] < bbox[3] <= 90)
    ):
        raise ValueError("bbox must be a finite WGS84 west, south, east, north box.")

    s2_rgb = _read_s2_rgb(s2_source, bbox)
    with TemporaryDirectory(prefix="hypercoast-emit-rgb-") as directory:
        tif = Path(directory) / "emit-rgb.tif"
        with read_emit(
            emit_file, wavelengths=list(wavelengths), backend="legacy"
        ) as dataset:
            emit_to_image(
                dataset,
                output=str(tif),
                backend="legacy",
            )
        with rioxarray.open_rasterio(tif, masked=True) as rgb:
            emit_rgb = rgb.rio.reproject_match(
                s2_rgb, resampling=Resampling.bilinear
            ).load()

    left, bottom, right, top = s2_rgb.rio.bounds()
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
    for ax, rgb, title in zip(
        axes, (emit_rgb, s2_rgb), ("EMIT Level-2A", "Sentinel-2 MSI Level-2A")
    ):
        ax.imshow(_display_rgba(rgb, vmin, vmax), extent=(left, right, bottom, top))
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
    if return_rgb:
        return fig, emit_rgb, s2_rgb
    return fig
