# SPDX-FileCopyrightText: 2026 Bingqing Liu
#
# SPDX-License-Identifier: MIT

import matplotlib
import numpy as np
import pytest
import xarray as xr

from hypercoast import viz_pace_water_quality
from hypercoast._pace_water_quality_viz import _display_grid

matplotlib.use("Agg")


def _layers():
    lon, lat = np.meshgrid([-90.01, -90, -89.99], [29.99, 30, 30.01])
    chla = xr.DataArray(
        [[1.0, 2, 3], [4, np.nan, 6], [7, 8, 9]],
        dims=("scan", "pixel"),
        coords={
            "longitude": (("scan", "pixel"), lon),
            "latitude": (("scan", "pixel"), lat),
        },
    )
    return chla, chla * 2, chla / 10


def test_display_nearest_preserves_mask_and_swath_edges():
    layer, _, _ = _layers()
    coords = np.array([[-90, 30], [-89.99, 30], [-89.95, 30]])
    result = _display_grid(
        layer.longitude.values,
        layer.latitude.values,
        layer.values,
        coords,
        1,
        (-91, -89, 29, 31),
    )
    np.testing.assert_allclose(result, [np.nan, 6, np.nan], equal_nan=True)


def test_no_rgb_and_no_input_mutation():
    import matplotlib.pyplot as plt

    layers = _layers()
    original = [x.copy(deep=True) for x in layers]
    figure = viz_pace_water_quality(*layers)
    try:
        assert len(figure.axes) == 6
        assert all(len(ax.images) == 1 for ax in figure.axes[:3])
        assert all(np.ma.getmaskarray(ax.images[0].get_array()).any() for ax in figure.axes[:3])
        for before, after in zip(original, layers):
            xr.testing.assert_identical(before, after)
    finally:
        plt.close(figure)


def test_reject_mismatched_prediction_navigation():
    chla, tss, acdom = _layers()
    tss = tss.assign_coords(longitude=tss.longitude + 0.002)
    with pytest.raises(ValueError, match="same native PACE AOP grid"):
        viz_pace_water_quality(chla, tss, acdom)
