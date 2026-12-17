# SPDX-FileCopyrightText: 2026 Bingqing Liu
#
# SPDX-License-Identifier: MIT

"""Tests for the native MSI Level-2A Spectral tool."""

import numpy as np
import pytest
import xarray as xr

pytest.importorskip("rioxarray")
pytest.importorskip("leafmap")
pytest.importorskip("bqplot")

from affine import Affine
from rasterio.warp import transform

from hypercoast import Map


def test_msi_spectral_tool_samples_calibrated_dataset():
    """Dispatch real map click callbacks and verify non-RGB and missing bands."""
    affine = Affine(20, 0, 410000, 0, -20, 4500000)
    x, y = [410010, 410030], [4499990, 4499970]
    ds = xr.Dataset(
        {
            band: (("y", "x"), np.array([[val, val + 0.1], [val, val]]))
            for band, val in {
                "B02": 0.02,
                "B03": 0.03,
                "B04": 0.04,
                "B08": 0.6,
                "B8A": -0.01,
                "B11": np.nan,
            }.items()
        },
        coords={"x": x, "y": y},
        attrs={"crs": "EPSG:32610", "transform": tuple(affine)[:6]},
    )
    ds["B02"][1, 1] = np.nan
    m = Map()
    m.add_msi_l2a(ds, zoom_to_layer=False)
    assert m.cog_layer_dict["Sentinel-2 MSI"]["layer"].url.startswith("data:image/png;")
    m.add("spectral")
    try:
        for px, py in [(x[0], y[0]), (x[1], y[0]), (x[1], y[1]), (x[1] + 200, y[0])]:
            lon, lat = transform(ds.attrs["crs"], "EPSG:4326", [px], [py])
            m._interaction_callbacks(type="click", coordinates=(lat[0], lon[0]))
        samples = m._spectral_data
        np.testing.assert_array_equal(
            samples["wavelength"], [490, 560, 665, 842, 865, 1610]
        )
        first, second = [value for key, value in samples.items() if key != "wavelength"]
        np.testing.assert_allclose(first, [0.02, 0.03, 0.04, 0.6, -0.01, np.nan])
        np.testing.assert_allclose(second, [0.12, 0.13, 0.14, 0.7, 0.09, np.nan])
        assert len(m._plot_markers) == 2
    finally:
        m.close()
