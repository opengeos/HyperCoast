# SPDX-FileCopyrightText: 2026 Bingqing Liu
#
# SPDX-License-Identifier: MIT

"""PlanetScope SR reader tests on synthetic GeoTIFFs."""

import subprocess
import sys

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from hypercoast.io_backend import has_terrio
from hypercoast.planetscope_reader import read_planetscope_sr

BACKENDS = ["legacy"] + (["terrio"] if has_terrio() else [])
needs_terrio = pytest.mark.skipif(not has_terrio(), reason="terrio is not installed")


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


@pytest.mark.parametrize("backend", BACKENDS)
def test_native_grid_and_reflectance(tmp_path, backend):
    paths = make_pair(tmp_path)
    ds = read_planetscope_sr(*paths, backend=backend)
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
    assert ds.attrs["io_backend"] == backend
    np.testing.assert_allclose(ds.reflectance[:, 0, 0], np.arange(1, 9) / 10, rtol=1e-6)
    assert ds.reflectance.sel(band="coastal_blue")[0, 0] == pytest.approx(0.1)
    assert ds.reflectance.sel(band="nir")[0, 0] == pytest.approx(0.8)
    assert np.all(np.isnan(ds.reflectance[:, 0, 1]))
    assert np.all(np.isnan(ds.reflectance[:, 1, :]))
    assert ds.udm2_confidence[0, 0] == 82
    relaxed = read_planetscope_sr(*paths, backend=backend, mask="observed")
    np.testing.assert_allclose(
        relaxed.reflectance[:, 0, 1], np.arange(1, 9) / 10, rtol=1e-6
    )
    assert not relaxed.clear[0, 1]


@pytest.mark.parametrize("backend", BACKENDS)
def test_rejects_four_band_source(tmp_path, backend):
    with pytest.raises(ValueError, match="Expected 8 SR bands"):
        read_planetscope_sr(*make_pair(tmp_path, count=4), backend=backend)


@pytest.mark.parametrize("backend", BACKENDS)
def test_rejects_misaligned_source(tmp_path, backend):
    with pytest.raises(ValueError, match="same georeferenced grid"):
        read_planetscope_sr(*make_pair(tmp_path, offset=3), backend=backend)


@pytest.mark.parametrize("backend", BACKENDS)
def test_crop_reads_same_values_and_affine_window(tmp_path, backend):
    from rasterio.warp import transform_bounds

    paths = make_pair(tmp_path)
    full = read_planetscope_sr(*paths, backend=backend, mask="observed")
    # Interior envelope of the last column and first row, away from boundaries.
    bounds = transform_bounds("EPSG:32617", "EPSG:4326", 103.5, 197.5, 105.5, 199.5)
    cropped = read_planetscope_sr(
        *paths, backend=backend, mask="observed", bounds=bounds
    )
    assert cropped.sizes["x"] == cropped.sizes["y"] == 1
    assert cropped.x.item() == full.x.values[1]
    assert cropped.y.item() == full.y.values[0]
    assert cropped.attrs["transform"] == (3, 0, 103, 0, -3, 200)
    np.testing.assert_allclose(cropped.reflectance[:, 0, 0], full.reflectance[:, 0, 1])
    assert cropped.udm2_confidence.item() == full.udm2_confidence[0, 1]
    with pytest.raises(ValueError, match="do not intersect"):
        read_planetscope_sr(*paths, backend=backend, bounds=(0, 10, 1, 11))


def _scene(tmp_path, nodata=0, internal_mask=False):
    """Write a larger random SR and UDM2 pair, optionally with a dataset mask."""
    rng = np.random.default_rng(7)
    height, width = 60, 80
    bands = rng.integers(1, 12000, (8, height, width), dtype=np.uint16)
    bands[:, :3, :] = 0
    bands[4, 20, 30] = 0
    quality = rng.integers(0, 2, (8, height, width), dtype=np.uint8)
    quality[6] = rng.integers(0, 100, (height, width))
    quality[7] = rng.integers(0, 4, (height, width))
    paths = tmp_path / "sr.tif", tmp_path / "udm2.tif"
    for path, data, value in [(paths[0], bands, nodata), (paths[1], quality, None)]:
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            width=width,
            height=height,
            count=8,
            dtype=data.dtype,
            nodata=value,
            crs="EPSG:32617",
            transform=from_origin(359000.5, 3090000.25, 3, 3),
        ) as dst:
            dst.write(data)
            if internal_mask and path == paths[0]:
                valid = np.full((height, width), 255, dtype=np.uint8)
                valid[:, :4] = 0
                dst.write_mask(valid)
    return paths


@needs_terrio
@pytest.mark.parametrize("mask", ["clear", "observed"])
@pytest.mark.parametrize("crop", [False, True])
def test_backends_match(tmp_path, mask, crop):
    """terrio and rasterio give identical datasets, cropped or not."""
    from rasterio.warp import transform_bounds

    paths = _scene(tmp_path)
    bounds = None
    if crop:
        bounds = transform_bounds(
            "EPSG:32617", "EPSG:4326", 359030, 3090000.25 - 150, 359150, 3090000
        )
    legacy = read_planetscope_sr(*paths, mask=mask, bounds=bounds, backend="legacy")
    terrio = read_planetscope_sr(*paths, mask=mask, bounds=bounds, backend="terrio")
    assert legacy.sizes == terrio.sizes
    if crop:
        assert legacy.sizes["x"] < 80 and legacy.sizes["y"] < 60
    for name in legacy.data_vars:
        np.testing.assert_array_equal(legacy[name], terrio[name])
    np.testing.assert_array_equal(legacy.x, terrio.x)
    np.testing.assert_array_equal(legacy.y, terrio.y)
    assert legacy.spatial_ref.attrs == terrio.spatial_ref.attrs
    for key in ("crs", "transform", "mask_mode"):
        assert legacy.attrs[key] == terrio.attrs[key]


@pytest.mark.parametrize("backend", BACKENDS)
def test_internal_mask_marks_pixels_unobserved(tmp_path, backend):
    """An internal dataset mask without a nodata tag still masks pixels."""
    paths = _scene(tmp_path, nodata=None, internal_mask=True)
    ds = read_planetscope_sr(*paths, mask="observed", backend=backend)
    assert not ds.observed[:, :4].any()
    # Without a nodata tag, zero DNs count as observed; only blackfill masks.
    blackfill = (ds.udm2_unusable[:, 4:] & 1) == 1
    np.testing.assert_array_equal(ds.observed[:, 4:], ~blackfill)


@needs_terrio
def test_terrio_reads_without_rasterio(tmp_path):
    """The terrio backend works when rasterio cannot be imported."""
    sr, udm2 = _scene(tmp_path)
    code = f"""
import builtins
real_import = builtins.__import__
def guarded(name, *args, **kwargs):
    if name.split(".")[0] == "rasterio":
        raise ImportError("rasterio blocked")
    return real_import(name, *args, **kwargs)
builtins.__import__ = guarded
from hypercoast.planetscope_reader import read_planetscope_sr
ds = read_planetscope_sr({str(sr)!r}, {str(udm2)!r}, bounds=(-83.0, 27.5, -82.0, 28.5), backend="terrio")
assert ds.reflectance.shape[0] == 8
print("OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120
    )
    assert proc.returncode == 0, proc.stderr
    assert "OK" in proc.stdout


@needs_terrio
def test_explicit_mask_overrides_nodata(tmp_path):
    """Both backends let an explicit mask keep a pixel that equals nodata."""
    paths = _scene(tmp_path, nodata=0, internal_mask=True)
    legacy = read_planetscope_sr(*paths, mask="observed", backend="legacy")
    terrio = read_planetscope_sr(*paths, mask="observed", backend="terrio")
    np.testing.assert_array_equal(legacy.observed, terrio.observed)
    np.testing.assert_array_equal(legacy.reflectance, terrio.reflectance)
    # Zero-filled rows stay observed where the explicit mask marks them valid.
    blackfill = (legacy.udm2_unusable[:3, 4:] & 1) == 1
    np.testing.assert_array_equal(legacy.observed[:3, 4:], ~blackfill)
    assert not legacy.observed[:, :4].any()
