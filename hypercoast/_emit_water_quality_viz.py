# SPDX-FileCopyrightText: 2026 Bingqing Liu
# SPDX-License-Identifier: CC-BY-4.0

"""Static visualizations for ACOLITE EMIT water-quality retrievals."""

import warnings
from pathlib import Path

import numpy as np
import xarray as xr


def _same_grid(left, right):
    def has_coordinate(source, key):
        return key in (
            source.variables if isinstance(source, xr.Dataset) else source.coords
        )

    def same_values(a, b):
        # Compare values on the same dim order, so a transposed copy matches.
        if set(a.dims) != set(b.dims):
            return False
        return a.equals(b.transpose(*a.dims))

    return all(
        has_coordinate(left, c)
        and has_coordinate(right, c)
        and same_values(left[c].variable, right[c].variable)
        for c in ("lat", "lon")
    )


_DEFAULT_LIMITS = {
    # Display ranges used by the upstream Coastal-Water-Quality figures.
    "chla": (0, 30),
    "tss": (0, 30),
    "acdom": (0.21275, 0.8),
}


def _rgb_bands(source):
    """Prefer the historical triplet, otherwise use distinct visible channels."""
    historical = ["rhos_664", "rhos_552", "rhos_470"]
    if all(band in source for band in historical):
        return historical
    from ._emit_l2w_rgb import _band

    # Nonoverlapping channel windows exclude nonvisible substitutes.
    channels = ((665, (600, 700)), (560, (520, 590)), (490, (440, 510)))
    try:
        return [
            _band(source, "rhos", target, limits=limits)[1]
            for target, limits in channels
        ]
    except ValueError:
        return None


def _cell_edges(centers, axis):
    """Infer shared cell edges from centers, extrapolating the outer half pixel."""
    values = np.moveaxis(centers, axis, 0)
    edges = np.empty((values.shape[0] + 1, *values.shape[1:]), dtype=float)
    edges[1:-1] = (values[1:] + values[:-1]) / 2
    edges[0] = (3 * values[0] - values[1]) / 2
    edges[-1] = (3 * values[-1] - values[-2]) / 2
    return np.moveaxis(edges, 0, axis)


def _fill_centers(values):
    """Extrapolate missing centers that border a located center.

    Each missing center next to a finite one (in any of the 8 directions) is
    set to the mean of the linear extrapolations ``2 * a - b`` from every
    direction whose two nearest centers ``a`` and ``b`` are finite. Passes
    repeat over the filled centers until every center bordering a located one
    is filled (a notch or a hole next to the swath edge can need several), or
    nothing more can be filled. Each pass is local and exact on an affine
    grid, and only centers bordering located ones shape a visible cell.

    Args:
        values: 2-D array of cell centers with NaN where geolocation is missing.

    Returns:
        numpy.ndarray: A copy with the bordering missing centers filled.
    """
    filled = np.array(values, dtype=float)
    rows, cols = filled.shape
    located = np.pad(np.isfinite(filled), 1)
    needed = np.zeros(filled.shape, dtype=bool)
    for di in range(3):
        for dj in range(3):
            needed |= located[di : di + rows, dj : dj + cols]
    while (needed & ~np.isfinite(filled)).any():
        padded = np.pad(filled, 2, constant_values=np.nan)

        def shifted(di, dj):
            return padded[2 + di : 2 + di + rows, 2 + dj : 2 + dj + cols]

        total = np.zeros_like(filled)
        count = np.zeros(filled.shape, dtype=int)
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                if di or dj:
                    estimate = 2 * shifted(di, dj) - shifted(2 * di, 2 * dj)
                    usable = np.isfinite(estimate)
                    total[usable] += estimate[usable]
                    count += usable
        fill = ~np.isfinite(filled) & (count > 0)
        if not fill.any():
            break
        filled[fill] = total[fill] / count[fill]
    return filled


def _geographic_mesh(lat, lon):
    """Return cell corners plus a mask of cells with complete geolocation."""
    lat, lon = np.asarray(lat, dtype=float), np.asarray(lon, dtype=float)
    if lat.ndim != 2 or lat.shape != lon.shape or min(lat.shape) < 2:
        raise ValueError(
            "Geographic plotting requires matching 2-D lat/lon grids of at least 2 x 2."
        )
    valid = np.isfinite(lat) & np.isfinite(lon) & (np.abs(lat) <= 90)
    if not valid.any():
        raise ValueError("No valid EMIT geolocation to plot.")
    # Use continuous longitude around the scene so a dateline crossing does
    # not create a polygon that wraps across the world.
    origin = lon[valid][0]
    lon = (lon - origin + 180) % 360 - 180 + origin
    # Fill missing centers that border the swath before deriving edges, so
    # a hole in the geolocation omits only its own cell rather than every
    # cell that shares a corner with it.
    x, y = (
        _cell_edges(_cell_edges(_fill_centers(np.where(valid, values, np.nan)), 1), 0)
        for values in (lon, lat)
    )
    corners = np.isfinite(x) & np.isfinite(y)
    cells = (
        valid
        & corners[:-1, :-1]
        & corners[1:, :-1]
        & corners[:-1, 1:]
        & corners[1:, 1:]
    )
    if not cells.any():
        raise ValueError("No EMIT cells have enough valid geolocation to plot.")
    # Matplotlib does not accept non-finite mesh coordinates. These
    # placeholders are never used by a visible cell.
    x = np.where(corners, x, x[corners][0])
    y = np.where(corners, y, y[corners][0])
    return x, y, cells


def viz_emit_water_quality(
    chla, tss, acdom, *, l2w=None, figsize=(14, 5), limits=None, georeferenced=False
):
    """Plot three EMIT retrievals side by side on their shared native swath.

    Args:
        chla: Chlorophyll-a DataArray (mg m^-3) with 2-D lat/lon coordinates.
        tss: Total suspended solids DataArray (g m^-3) on the same grid.
        acdom: CDOM absorption at 440 nm DataArray (m^-1) on the same grid.
        l2w: Optional ACOLITE L2W path. If its matching L2R file exists,
            use its rhos red, green and blue bands as a display background.
            Prefer 664/552/470 nm when all are present; otherwise select the
            nearest available bands within distinct visible RGB ranges.
        figsize: Figure width and height in inches.
        limits: Optional dict overriding the color limits, keyed by "chla",
            "tss" or "acdom", each a (vmin, vmax) pair. Defaults are
            (0, 30), (0, 30) and (0.21275, 0.8).
        georeferenced: Plot on longitude and latitude axes using the native
            swath coordinates instead of row and column positions. This is a
            static figure, does not require a basemap, and does not regrid the
            retrievals. Cells without geolocation are transparent. A scene
            that crosses the antimeridian keeps continuous longitudes, which
            can run past +/-180.

    Returns:
        The Matplotlib Figure. This function does not change retrieval values.
    """
    import matplotlib.pyplot as plt

    limits = {**_DEFAULT_LIMITS, **(limits or {})}
    layers = (
        (chla, "Chlorophyll-a", "mg m⁻³", *limits["chla"]),
        (tss, "Total suspended solids", "g m⁻³", *limits["tss"]),
        (acdom, "CDOM absorption at 440 nm", "m⁻¹", *limits["acdom"]),
    )
    if not all(
        _same_grid(chla, layer) and set(layer.dims) == set(chla.dims)
        for layer, *_ in layers
    ):
        raise ValueError("All retrievals must share the same EMIT geolocation grid.")
    grid_dims = chla["lat"].dims

    rgb = None
    if l2w is not None:
        l2w = Path(l2w)
        l2r = l2w.with_name(l2w.name.replace("_L2W.nc", "_L2R.nc"))
        if l2r == l2w:
            warnings.warn(
                f"Skipping RGB: {l2w.name} is not named like an ACOLITE *_L2W.nc file.",
                stacklevel=2,
            )
        elif l2r.is_file():
            with xr.open_dataset(l2r) as source:
                bands = _rgb_bands(source)
                if bands is not None and _same_grid(chla, source):
                    values = source[bands].to_array().transpose(*grid_dims, "variable")
                    # Leave pixels without finite reflectance transparent;
                    # test before clipping, which would map +/-inf into range.
                    alpha = np.isfinite(values.values).all(axis=-1, keepdims=True)
                    rgb = np.clip(values.values / 0.15, 0, 1)
                    rgb = np.concatenate(
                        [np.nan_to_num(rgb), alpha.astype(rgb.dtype)], axis=-1
                    )
                else:
                    warnings.warn(
                        "Skipping RGB: L2R does not have matching geolocation or rhos bands.",
                        stacklevel=2,
                    )

    if georeferenced:
        lat = chla["lat"].transpose(*grid_dims)
        lon = chla["lon"].transpose(*grid_dims)
        x, y, located = _geographic_mesh(lat, lon)
        used = np.zeros(x.shape, dtype=bool)
        for di in (0, 1):
            for dj in (0, 1):
                used[di : di + located.shape[0], dj : dj + located.shape[1]] |= located
        x_limits = (x[used].min(), x[used].max())
        y_limits = (y[used].min(), y[used].max())

    fig, axes = plt.subplots(
        1,
        3,
        figsize=figsize,
        constrained_layout=True,
        sharex=georeferenced,
        sharey=georeferenced,
    )
    for i, (ax, (layer, title, units, low, high)) in enumerate(
        zip(axes, layers, strict=True)
    ):
        values = layer.transpose(*grid_dims)
        render = dict(
            cmap="jet", vmin=low, vmax=high, alpha=0.85 if rgb is not None else 1
        )
        if georeferenced:
            if rgb is not None:
                colors = rgb.copy()
                colors[~located, 3] = 0
                background = ax.pcolormesh(
                    x,
                    y,
                    np.zeros(located.shape),
                    shading="flat",
                    rasterized=True,
                )
                background.set_array(None)
                background.set_facecolors(colors.reshape(-1, 4))
            displayed = np.ma.masked_where(
                ~located, np.ma.masked_invalid(values.values)
            )
            m = ax.pcolormesh(
                x, y, displayed, shading="flat", rasterized=True, **render
            )
            # Padding corners outside the swath must not widen the frame.
            ax.set_xlim(*x_limits)
            ax.set_ylim(*y_limits)
            ax.set_xlabel("Longitude (°)")
            if i == 0:
                ax.set_ylabel("Latitude (°)")
        else:
            if rgb is not None:
                ax.imshow(rgb)
            m = ax.imshow(values, **render)
            ax.set_axis_off()
        ax.set_title(title)
        fig.colorbar(m, ax=ax, label=units, shrink=0.75)
    return fig
