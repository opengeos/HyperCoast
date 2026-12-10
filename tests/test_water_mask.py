# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: HyperCoast contributors

import numpy as np
import pytest
import xarray as xr

from hypercoast.water_mask import apply_water_mask


def test_fraction_filter_preserves_input_and_unknowns():
    """Keep valid original values; never fill unknown or missing data."""
    source = xr.Dataset(
        {"chla": (("y", "x"), [[3.0, 4.0], [np.nan, 1.0]])},
        coords={"y": [0, 1], "x": [0, 1]},
    )
    source.chla.attrs["units"] = "mg m-3"
    frac = xr.DataArray(
        [[0.5, np.nan], [1.0, 0.49]], dims=source.chla.dims, coords=source.coords
    )
    masked = apply_water_mask(source, frac, variables=("chla",))
    np.testing.assert_array_equal(masked.chla, [[3.0, np.nan], [np.nan, np.nan]])
    assert masked.chla.attrs == source.chla.attrs
    assert np.isfinite(source.chla).sum() == 3
    assert np.isnan(masked.water_fraction[0, 1])
    with pytest.raises(ValueError):
        apply_water_mask(source, frac.assign_coords(x=[1, 2]), variables=("chla",))


def test_categorical_swath_mask(tmp_path):
    """Sample a categorical mask on matching two-dimensional geolocation."""
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin

    path = tmp_path / "mask.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        count=1,
        width=4,
        height=4,
        dtype="uint8",
        crs="EPSG:4326",
        nodata=255,
        transform=from_origin(0, 4, 1, 1),
    ) as mask:
        mask.write(np.array([[0, 0, 1, 1]] * 4, dtype="uint8"), 1)
    fields = ("scan", "pixel")
    original = xr.Dataset(
        {"chla": (fields, np.ones((2, 2)))},
        coords={
            "longitude": (fields, [[1.0, 3.0], [1.0, 3.0]]),
            "latitude": (fields, [[3.0, 3.0], [1.0, 1.0]]),
        },
    )
    masked = apply_water_mask(original, path, variables=("chla",))
    np.testing.assert_array_equal(masked.water_fraction, [[1.0, 0.0], [1.0, 0.0]])
    np.testing.assert_array_equal(masked.chla, [[1.0, np.nan], [1.0, np.nan]])
