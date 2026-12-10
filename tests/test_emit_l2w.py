# SPDX-FileCopyrightText: 2026 Bingqing Liu
# SPDX-License-Identifier: MIT

"""Tests for ACOLITE EMIT water reflectance reading."""

import numpy as np
import pytest
import xarray as xr

import hypercoast


@pytest.fixture
def l2w(tmp_path):
    p = tmp_path / "emit_L2W.nc"
    arr = np.array([[0.01, np.nan], [0.02, 0.03]], dtype=np.float32)
    grid = ("y", "x")
    xr.Dataset(
        {
            "Rrs_559": (grid, arr),
            "Rrs_440": (grid, arr * 2),
            "rhos_559": (grid, arr * 3),
            "lat": (grid, [[28, 28], [29, 29]]),
            "lon": (grid, [[-95, -94], [-95, -94]]),
        }
    ).to_netcdf(p)
    return p


def test_reader_preserves_values_coordinates_and_nodata(l2w):
    with hypercoast.read_emit_l2w(l2w) as actual, xr.open_dataset(l2w) as original:
        assert actual.Rrs.dims == ("y", "x", "wavelength")
        assert actual.Rrs.attrs["units"] == "sr^-1"
        assert actual.Rrs.chunks is not None
        assert list(actual.wavelength.values) == [440, 559]
        np.testing.assert_array_equal(actual.Rrs.sel(wavelength=559), original.Rrs_559)
        np.testing.assert_array_equal(actual.lat, original.lat)
        np.testing.assert_array_equal(actual.lon, original.lon)


def test_wavelength_selection(l2w):
    with hypercoast.read_emit_l2w(l2w, [559, 440]) as ds:
        assert list(ds.wavelength.values) == [559, 440]
    with hypercoast.read_emit_l2w(l2w, 550, method="nearest") as ds:
        assert list(ds.wavelength.values) == [559]
    with pytest.raises(ValueError, match="not available"):
        hypercoast.read_emit_l2w(l2w, 550)


def test_rejects_non_l2w(tmp_path):
    p = tmp_path / "not_L2W.nc"
    xr.Dataset({"reflectance": (("y", "x"), [[1.0]])}).to_netcdf(p)
    with pytest.raises(ValueError, match="Expected ACOLITE EMIT L2W"):
        hypercoast.read_emit_l2w(p)
