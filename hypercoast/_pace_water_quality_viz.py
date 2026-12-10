# SPDX-FileCopyrightText: 2026 Bingqing Liu
#
# SPDX-License-Identifier: MIT

"""Plot native PACE water-quality predictions with optional SFREFL context."""

import numpy as np


def _read_rgb(path):
    from netCDF4 import Dataset

    def array(variable):
        return np.ma.asarray(variable, dtype=np.float32).filled(np.nan)

    with Dataset(path) as data:
        nav = data.groups["navigation_data"]
        geo = data.groups["geophysical_data"]
        targets = (665, 550, 450)
        if "rhos" in geo.variables:
            var = geo["rhos"]
            dim = var.dimensions[-1]
            bands = data.groups["sensor_band_parameters"]
            candidates = [
                v for group in (bands, data, geo)
                for v in group.variables.values()
                if v.dimensions == (dim,) and ("wavelength" in v.name or v.name == dim)
            ]
            if not candidates:
                raise ValueError("No wavelength coordinate for SFREFL rhos.")
            wave = array(candidates[0][:])
            indices = [int(np.nanargmin(abs(wave - target))) for target in targets]
            chosen = wave[indices]
            rgb = np.stack([array(var[:, :, i]) for i in indices], axis=-1)
        else:
            names = {
                int(name[5:]): name
                for name in geo.variables
                if name.startswith("rhos_") and name[5:].isdigit()
            }
            if not names:
                raise ValueError("Expected NASA PACE L2 SFREFL surface reflectance (rhos).")
            chosen = [min(names, key=lambda value: abs(value - t)) for t in targets]
            rgb = np.stack([array(geo[names[w]][:]) for w in chosen], axis=-1)
        if np.any(abs(np.asarray(chosen) - targets) > 10):
            raise ValueError("SFREFL is missing suitable red, green, or blue wavelengths.")
        return array(nav["longitude"][:]), array(nav["latitude"][:]), rgb


def _display_grid(lon, lat, values, query, lon_scale, bounds):
    from scipy.spatial import cKDTree

    if lon.shape != lat.shape or lon.shape != values.shape[:2]:
        raise ValueError("Data and navigation must have the same swath shape.")
    west, east, south, north = bounds
    valid = np.isfinite(lon) & np.isfinite(lat)
    spacings = np.concatenate([
        np.hypot(np.diff(lon, axis=i) * lon_scale, np.diff(lat, axis=i)).ravel()
        for i in (0, 1)
    ])
    spacings = spacings[np.isfinite(spacings) & (spacings > 0)]
    radius = 1.25 * np.median(spacings) if spacings.size else 0.0
    valid &= (
        (lon >= west - radius / lon_scale) & (lon <= east + radius / lon_scale)
        & (lat >= south - radius) & (lat <= north + radius)
    )
    output = np.full((query.shape[0], *values.shape[2:]), np.nan)
    if valid.any():
        points = np.column_stack((lon[valid] * lon_scale, lat[valid]))
        distances, indices = cKDTree(points).query(query)
        inside = distances <= radius
        # Include geolocated NaN source pixels in the index to preserve holes.
        output[inside] = values[valid][indices[inside]]
    return output


def viz_pace_water_quality(
    chla, tss, acdom, *, sfrefl=None, bounds=None, figsize=(14, 5), cmap="jet"
):
    """Plot Chl-a, TSS, and aCDOM(440) over optional same-overpass SFREFL RGB.

    Args:
        chla, tss, acdom: DataArrays from the HyperCoast PACE prediction functions.
        sfrefl: Optional local NASA L2 SFREFL NetCDF from the same overpass.
        bounds: Optional (west, east, south, north) in degrees. Use a regional
            window that does not cross the antimeridian.
        figsize: Matplotlib figure size.
        cmap: Retrieval colormap.

    Returns:
        A Matplotlib figure. Only the display is resampled; inputs and their
        masks are unchanged.
    """
    import matplotlib.pyplot as plt

    lon = chla.longitude.values
    lat = chla.latitude.values
    for layer in (tss, acdom):
        if (layer.dims != chla.dims
            or not layer.longitude.equals(chla.longitude)
            or not layer.latitude.equals(chla.latitude)):
            raise ValueError("All predictions must use the same native PACE AOP grid.")
    valid = np.isfinite(lon) & np.isfinite(lat)
    if not valid.any():
        raise ValueError("No valid geolocation in the PACE predictions.")
    if bounds is None:
        bounds = (lon[valid].min(), lon[valid].max(), lat[valid].min(), lat[valid].max())
    west, east, south, north = bounds
    if not (-180 <= west < east <= 180 and east - west < 180 and -90 <= south < north <= 90):
        raise ValueError("Provide valid regional bounds not crossing the antimeridian.")
    scale = np.cos(np.deg2rad((south + north) / 2))
    nx = 650
    ny = max(32, min(900, round(nx * (north - south) / ((east - west) * scale))))
    x = west + (np.arange(nx) + 0.5) * (east - west) / nx
    y = south + (np.arange(ny) + 0.5) * (north - south) / ny
    xx, yy = np.meshgrid(x * scale, y)
    query = np.column_stack((xx.ravel(), yy.ravel()))

    background = None
    if sfrefl is not None:
        slon, slat, rgb = _read_rgb(sfrefl)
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

    fig, axes = plt.subplots(1, 3, figsize=figsize, layout="constrained", sharey=True)
    labels = (
        ("Chlorophyll-a", "mg m⁻³", 30),
        ("Total suspended solids", "g m⁻³", 30),
        ("CDOM absorption at 440 nm", "m⁻¹", 1),
    )
    for i, (ax, (title, units, high)) in enumerate(zip(axes, labels)):
        if background is not None:
            ax.imshow(background, extent=bounds, origin="lower", interpolation="nearest")
        artist = ax.imshow(
            projected[..., i], extent=bounds, origin="lower", interpolation="nearest",
            cmap=cmap, vmin=0, vmax=high, alpha=0.82 if background is not None else 1.0,
        )
        ax.set(title=title, xlabel="Longitude", aspect=1 / scale)
        fig.colorbar(artist, ax=ax, orientation="horizontal", label=units, shrink=0.85)
    axes[0].set_ylabel("Latitude")
    return fig
