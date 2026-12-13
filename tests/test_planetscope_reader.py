# SPDX-FileCopyrightText: 2026 Bingqing Liu
#
# SPDX-License-Identifier: MIT

"""PlanetScope SR reader tests on synthetic GeoTIFFs."""

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from hypercoast.planetscope_reader import read_planetscope_sr


def make_pair(tmp_path, count=8, offset=0):
    image = tmp_path / "reflectance.tif"
    udm = tmp_path / "udm2.tif"
    bands = np.empty((count, 2, 2), dtype=np.uint16)
    bands[:] = (1000 * (np.arange(count) + 1)).reshape(-1, 1, 1)
    bands[0, 1, 0] = 0
    quality = np.zeros((8, 2, 2), dtype=np.uint8)
    quality[0, 0, 0] = 1
    quality[5, 0, 1] = 1
    quality[6] = 82
    quality[7, 1, 1] = 1
    for path, data, x, nodata in [
        (image, bands, 100, 0),
        (udm, quality, 100 + offset, None),
    ]:
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            width=2,
            height=2,
            count=data.shape[0],
            dtype=data.dtype,
            nodata=nodata,
            crs="EPSG:32617",
            transform=from_origin(x, 200, 3, 3),
        ) as dst:
            dst.write(data)
    return image, udm


def test_native_grid_and_reflectance(tmp_path):
    paths = make_pair(tmp_path)
    ds = read_planetscope_sr(*paths)
    assert ds.reflectance.dims == ("band", "y", "x")
    assert tuple(ds.band.values) == (
        "coastal_blue",
        "blue",
        "green_i",
        "green",
        "yellow",
        "red",
        "red_edge",
        "nir",
    )
    assert ds.sizes["band"] == 8
    assert ds.x.values.tolist() == [101.5, 104.5]
    assert ds.y.values.tolist() == [198.5, 195.5]
    assert ds.attrs["transform"] == (3, 0, 100, 0, -3, 200)
    np.testing.assert_allclose(ds.reflectance[:, 0, 0], np.arange(1, 9) / 10, rtol=1e-6)
    assert ds.reflectance.sel(band="coastal_blue")[0, 0] == pytest.approx(0.1)
    assert ds.reflectance.sel(band="nir")[0, 0] == pytest.approx(0.8)
    assert np.all(np.isnan(ds.reflectance[:, 0, 1]))
    assert np.all(np.isnan(ds.reflectance[:, 1, :]))
    assert ds.udm2_confidence[0, 0] == 82
    relaxed = read_planetscope_sr(*paths, mask="observed")
    np.testing.assert_allclose(
        relaxed.reflectance[:, 0, 1], np.arange(1, 9) / 10, rtol=1e-6
    )
    assert not relaxed.clear[0, 1]


def test_rejects_four_band_source(tmp_path):
    with pytest.raises(ValueError, match="Expected 8 SR bands"):
        read_planetscope_sr(*make_pair(tmp_path, count=4))


def test_rejects_misaligned_source(tmp_path):
    with pytest.raises(ValueError, match="same georeferenced grid"):
        read_planetscope_sr(*make_pair(tmp_path, offset=3))


def test_crop_reads_same_values_and_affine_window(tmp_path):
    from rasterio.warp import transform_bounds

    paths = make_pair(tmp_path)
    full = read_planetscope_sr(*paths, mask="observed")
    # Interior envelope of the last column and first row, away from boundaries.
    bounds = transform_bounds("EPSG:32617", "EPSG:4326", 103.5, 197.5, 105.5, 199.5)
    cropped = read_planetscope_sr(*paths, mask="observed", bounds=bounds)
    assert cropped.sizes["x"] == cropped.sizes["y"] == 1
    assert cropped.x.item() == full.x.values[1]
    assert cropped.y.item() == full.y.values[0]
    assert cropped.attrs["transform"] == (3, 0, 103, 0, -3, 200)
    np.testing.assert_allclose(cropped.reflectance[:, 0, 0], full.reflectance[:, 0, 1])
    assert cropped.udm2_confidence.item() == full.udm2_confidence[0, 1]
    with pytest.raises(ValueError, match="do not intersect"):
        read_planetscope_sr(*paths, bounds=(0, 10, 1, 11))
