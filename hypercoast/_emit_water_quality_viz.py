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


def viz_emit_water_quality(chla, tss, acdom, *, l2w=None, figsize=(14, 5), limits=None):
    """Plot three EMIT retrievals side by side on their shared native swath.

    Args:
        chla: Chlorophyll-a DataArray (mg m^-3) with 2-D lat/lon coordinates.
        tss: Total suspended solids DataArray (g m^-3) on the same grid.
        acdom: CDOM absorption at 440 nm DataArray (m^-1) on the same grid.
        l2w: Optional ACOLITE L2W path. If its matching L2R file exists,
            use its rhos red, green and blue bands as a display background.
        figsize: Figure width and height in inches.
        limits: Optional dict overriding the color limits, keyed by "chla",
            "tss" or "acdom", each a (vmin, vmax) pair. Defaults are
            (0, 30), (0, 30) and (0.21275, 0.8).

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
                bands = ["rhos_664", "rhos_552", "rhos_470"]
                if _same_grid(chla, source) and all(b in source for b in bands):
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

    fig, axes = plt.subplots(1, 3, figsize=figsize, constrained_layout=True)
    for ax, (layer, title, units, low, high) in zip(axes, layers, strict=True):
        if rgb is not None:
            ax.imshow(rgb)
        m = ax.imshow(
            layer.transpose(*grid_dims),
            cmap="jet",
            vmin=low,
            vmax=high,
            alpha=0.85 if rgb is not None else 1,
        )
        ax.set_title(title)
        ax.set_axis_off()
        fig.colorbar(m, ax=ax, label=units, shrink=0.75)
    return fig
