# SPDX-FileCopyrightText: 2026 Bingqing Liu
#
# SPDX-License-Identifier: MIT

"""Plot native PACE water-quality predictions with optional SFREFL context."""

import numpy as np

_RGB_TARGETS = (665, 550, 450)


def _wrap_lon(lon):
    """Normalize longitudes to the [-180, 180) range.

    Args:
        lon: Array of longitudes in degrees, in either -180..180 or 0..360.

    Returns:
        A float array of longitudes in [-180, 180).
    """
    lon = np.asarray(lon, dtype=float)
    return np.where(np.isfinite(lon), (lon + 180.0) % 360.0 - 180.0, np.nan)


def _read_rgb(path, backend=None):
    """Read red, green and blue surface reflectance from a PACE L2 SFREFL file.

    The file is opened with :func:`hypercoast.read_pace`, so the active
    HyperCoast I/O backend (``terrio`` or ``legacy``) is honored.

    Args:
        path: Local NASA PACE OCI L2 SFREFL NetCDF file.
        backend: Optional I/O backend (``"terrio"`` or ``"legacy"``). Defaults
            to the active HyperCoast backend.

    Returns:
        A ``(lon, lat, rgb)`` tuple of float arrays; ``rgb`` has shape
        ``(lines, pixels, 3)`` with NaN for missing values.

    Raises:
        ValueError: If the file has no ``rhos`` reflectance or lacks bands
            within 10 nm of 665, 550 and 450 nm.
    """
    from .pace import read_pace

    def array(values):
        return np.ma.filled(np.ma.asarray(values, dtype=np.float32), np.nan)

    dataset = read_pace(path, backend=backend)
    if "rhos" in dataset.data_vars:
        rhos = dataset["rhos"]
        if "wavelength" not in rhos.coords:
            raise ValueError("No wavelength coordinate for SFREFL rhos.")
        wave = np.asarray(rhos["wavelength"].values, dtype=float)
        indices = [int(np.nanargmin(np.abs(wave - t))) for t in _RGB_TARGETS]
        chosen = wave[indices]
        rgb = np.stack(
            [array(rhos.isel(wavelength=i).values) for i in indices], axis=-1
        )
    else:
        names = {
            int(name[5:]): name
            for name in dataset.data_vars
            if name.startswith("rhos_") and name[5:].isdigit()
        }
        if not names:
            raise ValueError("Expected NASA PACE L2 SFREFL surface reflectance (rhos).")
        chosen = [min(names, key=lambda v: abs(v - t)) for t in _RGB_TARGETS]
        rgb = np.stack([array(dataset[names[w]].values) for w in chosen], axis=-1)
    if np.any(np.abs(np.asarray(chosen, dtype=float) - _RGB_TARGETS) > 10):
        raise ValueError("SFREFL is missing suitable red, green, or blue wavelengths.")
    lon = _wrap_lon(array(dataset["longitude"].values))
    lat = array(dataset["latitude"].values).astype(float)
    return lon, lat, rgb


def _display_grid(lon, lat, values, query, lon_scale, bounds):
    """Nearest-neighbor resample swath values onto a regular display grid.

    Args:
        lon: 2D swath longitudes.
        lat: 2D swath latitudes.
        values: Swath values with the same leading 2D shape as ``lon``.
        query: ``(n, 2)`` array of scaled-longitude, latitude query points.
        lon_scale: Factor applied to longitudes so distances are isotropic.
        bounds: ``(west, east, south, north)`` display window in degrees.

    Returns:
        An array of shape ``(n, *values.shape[2:])`` with NaN where no swath
        pixel lies within 1.25 median pixel spacings of a query point.

    Raises:
        ValueError: If ``lon``, ``lat`` and ``values`` shapes disagree.
    """
    from scipy.spatial import cKDTree

    if lon.shape != lat.shape or lon.shape != values.shape[:2]:
        raise ValueError("Data and navigation must have the same swath shape.")
    west, east, south, north = bounds
    valid = np.isfinite(lon) & np.isfinite(lat)
    spacings = np.concatenate(
        [
            np.hypot(
                ((np.diff(lon, axis=i) + 180.0) % 360.0 - 180.0) * lon_scale,
                np.diff(lat, axis=i),
            ).ravel()
            for i in (0, 1)
        ]
    )
    spacings = spacings[np.isfinite(spacings) & (spacings > 0)]
    radius = 1.25 * np.median(spacings) if spacings.size else 0.0
    valid &= (
        (lon >= west - radius / lon_scale)
        & (lon <= east + radius / lon_scale)
        & (lat >= south - radius)
        & (lat <= north + radius)
    )
    output = np.full((query.shape[0], *values.shape[2:]), np.nan)
    if valid.any():
        points = np.column_stack((lon[valid] * lon_scale, lat[valid]))
        distances, indices = cKDTree(points).query(query)
        inside = distances <= radius
        # Geolocated pixels whose values are NaN stay in the tree, so a query
        # whose nearest pixel is NaN stays NaN and masks remain visible.
        flat = values.reshape(-1, *values.shape[2:])
        output[inside] = flat[np.flatnonzero(valid)[indices[inside]]]
    return output


def viz_pace_water_quality(
    chla,
    tss,
    acdom,
    *,
    sfrefl=None,
    bounds=None,
    figsize=(14, 5),
    cmap="jet",
    vmin=(0, 0, 0),
    vmax=(30, 30, 1),
    backend=None,
):
    """Plot Chl-a, TSS, and aCDOM(440) over optional same-overpass SFREFL RGB.

    Args:
        chla: Chlorophyll-a DataArray from :func:`hypercoast.predict_pace_chla`
            (or :func:`hypercoast.predict_pace_water_quality`), with 2D
            ``longitude`` and ``latitude`` coordinates.
        tss: Total suspended solids DataArray on the same native grid.
        acdom: CDOM absorption at 440 nm DataArray on the same native grid.
        sfrefl: Optional local NASA L2 SFREFL NetCDF from the same overpass,
            drawn as a true-color background.
        bounds: Optional ``(west, east, south, north)`` in degrees. Defaults to
            the extent of the predictions. Use a regional window that does not
            cross the antimeridian, with each value in -180..180 (or 0..360,
            which is wrapped to -180..180). Data longitudes in 0..360 are
            normalized to -180..180.
        figsize: Matplotlib figure size.
        cmap: Retrieval colormap. Missing retrievals are always transparent.
        vmin: Lower color limits for (Chl-a, TSS, aCDOM), or one value for
            all three.
        vmax: Upper color limits for (Chl-a, TSS, aCDOM), or one value for
            all three, in mg m⁻³, g m⁻³
            and m⁻¹. Values above saturate.
        backend: Optional I/O backend (``"terrio"`` or ``"legacy"``) used to
            read ``sfrefl``. Defaults to the active HyperCoast backend.

    Returns:
        A Matplotlib figure. Only the display is resampled; inputs and their
        masks are unchanged.

    Raises:
        ValueError: If the predictions do not share one grid, have no valid
            geolocation, the bounds are invalid, or ``sfrefl`` has no usable
            RGB pixels in the bounds.
    """
    import matplotlib.pyplot as plt

    vmin = tuple(np.broadcast_to(vmin, 3))
    vmax = tuple(np.broadcast_to(vmax, 3))
    for layer in (chla, tss, acdom):
        if (
            "longitude" not in layer.coords
            or "latitude" not in layer.coords
            or layer.longitude.ndim != 2
            or layer.latitude.ndim != 2
        ):
            raise ValueError(
                "Each prediction needs 2D longitude and latitude coordinates."
            )
    for layer in (tss, acdom):
        if (
            layer.dims != chla.dims
            or not layer.longitude.equals(chla.longitude)
            or not layer.latitude.equals(chla.latitude)
        ):
            raise ValueError("All predictions must use the same native PACE AOP grid.")
    lon = _wrap_lon(chla.longitude.values)
    lat = np.asarray(chla.latitude.values, dtype=float)
    valid = np.isfinite(lon) & np.isfinite(lat)
    if not valid.any():
        raise ValueError("No valid geolocation in the PACE predictions.")
    if bounds is None:
        bounds = (
            lon[valid].min(),
            lon[valid].max(),
            lat[valid].min(),
            lat[valid].max(),
        )
        if bounds[0] == bounds[1] or bounds[2] == bounds[3]:
            raise ValueError(
                "The predictions span a single row or column; pass explicit bounds."
            )
        if bounds[1] - bounds[0] >= 180:
            raise ValueError(
                "The predictions span 180 degrees of longitude or cross the "
                "antimeridian; pass explicit regional bounds."
            )
    west, east, south, north = (float(b) for b in bounds)
    if west >= 180:
        west -= 360
    if east > 180:
        east -= 360
    if not (
        -180 <= west < east <= 180 and east - west < 180 and -90 <= south < north <= 90
    ):
        raise ValueError("Provide valid regional bounds not crossing the antimeridian.")
    bounds = (west, east, south, north)
    scale = np.cos(np.deg2rad((south + north) / 2))
    nx = 650
    ny = max(32, min(900, round(nx * (north - south) / ((east - west) * scale))))
    x = west + (np.arange(nx) + 0.5) * (east - west) / nx
    y = south + (np.arange(ny) + 0.5) * (north - south) / ny
    xx, yy = np.meshgrid(x * scale, y)
    query = np.column_stack((xx.ravel(), yy.ravel()))

    background = None
    if sfrefl is not None:
        slon, slat, rgb = _read_rgb(sfrefl, backend=backend)
        image = _display_grid(slon, slat, rgb, query, scale, bounds).reshape(ny, nx, 3)
        usable = np.isfinite(image).all(axis=-1)
        if not usable.any():
            raise ValueError("SFREFL has no usable RGB pixels in these bounds.")
        low, high = np.percentile(image[usable], (1, 97.5))
        colors = np.where(usable[..., None], image, low)
        colors = np.clip((colors - low) / max(high - low, 0.001), 0, 1) ** 0.75
        background = np.dstack((colors, usable.astype(float)))
    values = np.stack([p.values for p in (chla, tss, acdom)], axis=-1)
    projected = _display_grid(lon, lat, values, query, scale, bounds).reshape(ny, nx, 3)

    colormap = plt.get_cmap(cmap)
    colormap = colormap.with_extremes(
        bad=(0, 0, 0, 0), under=colormap(0.0), over=colormap(1.0)
    )
    fig, axes = plt.subplots(1, 3, figsize=figsize, layout="constrained", sharey=True)
    labels = (
        ("Chlorophyll-a", "mg m⁻³"),
        ("Total suspended solids", "g m⁻³"),
        ("CDOM absorption at 440 nm", "m⁻¹"),
    )
    for i, (ax, (title, units)) in enumerate(zip(axes, labels)):
        if background is not None:
            ax.imshow(
                background, extent=bounds, origin="lower", interpolation="nearest"
            )
        artist = ax.imshow(
            projected[..., i],
            extent=bounds,
            origin="lower",
            interpolation="nearest",
            cmap=colormap,
            vmin=vmin[i],
            vmax=vmax[i],
            alpha=0.82 if background is not None else 1.0,
        )
        ax.set(title=title, xlabel="Longitude", aspect=1 / scale)
        fig.colorbar(artist, ax=ax, orientation="horizontal", label=units, shrink=0.85)
    axes[0].set_ylabel("Latitude")
    return fig
