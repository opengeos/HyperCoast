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

    return all(
        has_coordinate(left, c)
        and has_coordinate(right, c)
        and left[c].variable.equals(right[c].variable)
        for c in ("lat", "lon")
    )


def viz_emit_water_quality(chla, tss, acdom, *, l2w=None, figsize=(14, 5)):
    """Plot three EMIT retrievals side by side on their shared native swath.

    Args:
        chla, tss, acdom: DataArrays from the three EMIT prediction functions.
        l2w: Optional ACOLITE L2W path. If its matching L2R file exists,
            use its rhos red, green and blue bands as a display background.
        figsize: Figure width and height in inches.

    Returns:
        The Matplotlib Figure. This function does not change retrieval values.
    """
    import matplotlib.pyplot as plt

    layers = (
        (chla, "Chlorophyll-a", "mg m⁻³", 0, 30),
        (tss, "Total suspended solids", "g m⁻³", 0, 30),
        (acdom, "CDOM absorption at 440 nm", "m⁻¹", 0.21275, 0.8),
    )
    if not all(_same_grid(chla, layer) for layer, *_ in layers):
        raise ValueError("All retrievals must share the same EMIT geolocation grid.")

    rgb = None
    if l2w is not None:
        l2w = Path(l2w)
        l2r = l2w.with_name(l2w.name.replace("_L2W.nc", "_L2R.nc"))
        if l2r != l2w and l2r.is_file():
            with xr.open_dataset(l2r) as source:
                bands = ["rhos_664", "rhos_552", "rhos_470"]
                if _same_grid(chla, source) and all(b in source for b in bands):
                    values = source[bands].to_array().transpose("y", "x", "variable")
                    rgb = np.clip(values.values / 0.15, 0, 1)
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
            layer.transpose("y", "x"),
            cmap="jet",
            vmin=low,
            vmax=high,
            alpha=0.85 if rgb is not None else 1,
        )
        ax.set_title(title)
        ax.set_axis_off()
        fig.colorbar(m, ax=ax, label=units, shrink=0.75)
    return fig
