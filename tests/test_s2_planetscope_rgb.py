# SPDX-FileCopyrightText: 2026 Bingqing Liu
#
# SPDX-License-Identifier: MIT

"""Regression test for aligned paired reflectance RGB."""

import numpy as np
import pytest
import xarray as xr

pytest.importorskip("rioxarray")
plt = pytest.importorskip("matplotlib.pyplot")

from hypercoast import plot_s2_planetscope_rgb


def test_rgb_alignment_and_shared_stretch():
    """Both panels cover the same bounds with an equal linear stretch."""
    msi = (
        xr.DataArray(
            np.broadcast_to(np.array([0.02, 0.05, 0.1])[:, None, None], (3, 10, 10)),
            dims=("band", "y", "x"),
            coords={
                "band": ["B02", "B03", "B04"],
                "y": np.linspace(1, 0, 10),
                "x": np.linspace(0, 1, 10),
            },
        )
        .rio.write_crs("EPSG:4326")
        .rio.write_nodata(np.nan)
    )
    planet = msi.assign_coords(band=["blue", "green", "red"])
    fig = plot_s2_planetscope_rgb(msi, planet, (0.1, 0.1, 0.9, 0.9))
    try:
        a, b = (ax.images[0] for ax in fig.axes)
        assert a.get_extent() == b.get_extent()
        np.testing.assert_allclose(a.get_array(), b.get_array())
        np.testing.assert_allclose(a.get_array()[100, 100], [0.5, 0.25, 0.1, 1])
    finally:
        plt.close(fig)
