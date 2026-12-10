# SPDX-FileCopyrightText: 2026 Bingqing Liu
# SPDX-License-Identifier: MIT

"""Tests for extracting ACOLITE EMIT L2W spectra at a coordinate."""

import numpy as np
import pytest
import xarray as xr

import hypercoast


@pytest.fixture
def swath():
    return xr.Dataset(
        {"Rrs": (("wavelength", "y", "x"), [[[np.nan, 0.01]], [[np.nan, -0.001]]])},
        coords={
            "wavelength": [442, 559],
            "lat": (("y", "x"), [[0.0, 0.0]]),
            "lon": (("y", "x"), [[179.9999, -179.9999]]),
        },
    )


def test_nearest_pixel_crosses_dateline(swath):
    data = hypercoast.extract_emit_l2w(swath, 0, 180.0001)
    assert data.dims == ("wavelength",)
    np.testing.assert_array_equal(data.wavelength, [442, 559])
    np.testing.assert_allclose(data, [0.01, -0.001])
    assert float(data.distance_m) < 0.01


def test_masked_pixel_is_not_replaced(swath):
    data = hypercoast.extract_emit_l2w(swath, 0, 179.9999)
    assert np.isnan(data).all()


def test_outside_and_invalid_coordinates(swath):
    with pytest.raises(ValueError, match="pixel center"):
        hypercoast.extract_emit_l2w(swath, 10, 170)
    with pytest.raises(ValueError, match="latitude"):
        hypercoast.extract_emit_l2w(swath, np.nan, 0)


def test_uses_reader_spatial_dims(swath):
    swath = swath.rename({"y": "rows", "x": "cols"})
    data = hypercoast.extract_emit_l2w(swath, 0, 180.0001)
    np.testing.assert_allclose(data, [0.01, -0.001])


def test_missing_geolocation_raises_value_error(swath):
    with pytest.raises(ValueError, match="geolocation"):
        hypercoast.extract_emit_l2w(swath.drop_vars("lat"), 0, 180)


def test_rrs_off_the_geolocation_grid_raises(swath):
    swath = swath.assign(Rrs=swath.Rrs.rename({"y": "a", "x": "b"}))
    with pytest.raises(ValueError, match="Rrs grid"):
        hypercoast.extract_emit_l2w(swath, 0, 180)
