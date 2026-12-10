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


def _write_mask(path, data, transform, nodata=255, valid=None):
    """Write a single-band uint8 EPSG:4326 mask, with an optional validity mask."""
    rasterio = pytest.importorskip("rasterio")
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        count=1,
        width=data.shape[1],
        height=data.shape[0],
        dtype="uint8",
        crs="EPSG:4326",
        nodata=nodata,
        transform=transform,
    ) as dst:
        dst.write(data.astype("uint8"), 1)
        if valid is not None:
            dst.write_mask(valid.astype("uint8") * 255)


def test_rejects_non_path_mask():
    """A Dataset or ndarray mask raises TypeError instead of reaching rasterio."""
    source = xr.Dataset({"chla": (("y", "x"), np.ones((2, 2)))})
    for bad in (source, np.ones((2, 2))):
        with pytest.raises(TypeError):
            apply_water_mask(source, bad, variables=("chla",))


def test_rejects_conflicting_1d_coordinates():
    """Matching indexes but different 1-D longitude coordinates raise."""
    source = xr.Dataset(
        {"chla": (("y", "x"), np.ones((2, 2)))},
        coords={"y": [0, 1], "x": [0, 1], "lon": ("x", [10.0, 11.0])},
    )
    frac = xr.DataArray(
        [[1.0, 0.0], [1.0, 0.0]],
        dims=("y", "x"),
        coords={"y": [0, 1], "x": [0, 1], "lon": ("x", [20.0, 21.0])},
    )
    with pytest.raises(ValueError):
        apply_water_mask(source, frac, variables=("chla",))


def test_antimeridian_branches_and_wrapping(tmp_path):
    """Footprints across the antimeridian sample the raster on the right branch."""
    pytest.importorskip("rasterio")
    from rasterio.transform import from_origin

    fields = ("scan", "pixel")
    # Rows on different longitude branches; raster only covers [-180, -178].
    path = tmp_path / "east.tif"
    _write_mask(path, np.zeros((400, 200)), from_origin(-180, 4, 0.01, 0.01))
    swath = xr.Dataset(
        {"chla": (fields, np.ones((3, 3)))},
        coords={
            "longitude": (
                fields,
                [
                    [179.8, -179.9, -179.6],
                    [-179.9, -179.6, -179.3],
                    [-179.6, -179.3, -179.0],
                ],
            ),
            "latitude": (fields, [[3.0] * 3, [2.0] * 3, [1.0] * 3]),
        },
    )
    masked = apply_water_mask(swath, path, variables=("chla",))
    assert masked.water_fraction[1, 1] == 1.0

    # Samples beyond +180 wrap onto a global raster.
    path = tmp_path / "global.tif"
    _write_mask(path, np.zeros((180, 360)), from_origin(-180, 90, 1, 1))
    swath = xr.Dataset(
        {"chla": (fields, np.ones((2, 2)))},
        coords={
            "longitude": (fields, [[179.95, -179.85], [179.95, -179.85]]),
            "latitude": (fields, [[1.0, 1.0], [0.0, 0.0]]),
        },
    )
    masked = apply_water_mask(swath, path, variables=("chla",))
    np.testing.assert_array_equal(masked.water_fraction, np.ones((2, 2)))


def test_raster_validity_mask_is_honored(tmp_path):
    """Pixels invalid in the GDAL mask are unknown even when their value is water."""
    pytest.importorskip("rasterio")
    from rasterio.transform import from_origin

    path = tmp_path / "masked.tif"
    valid = np.ones((4, 4), dtype=bool)
    valid[:, 2:] = False
    _write_mask(
        path, np.zeros((4, 4)), from_origin(0, 4, 1, 1), nodata=None, valid=valid
    )
    fields = ("scan", "pixel")
    swath = xr.Dataset(
        {"chla": (fields, np.ones((2, 2)))},
        coords={
            "longitude": (fields, [[1.0, 3.0], [1.0, 3.0]]),
            "latitude": (fields, [[3.0, 3.0], [1.0, 1.0]]),
        },
    )
    masked = apply_water_mask(swath, path, variables=("chla",))
    np.testing.assert_array_equal(masked.water_fraction, [[1.0, np.nan], [1.0, np.nan]])
    np.testing.assert_array_equal(masked.chla, [[1.0, np.nan], [1.0, np.nan]])
