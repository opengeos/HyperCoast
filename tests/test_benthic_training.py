# SPDX-FileCopyrightText: 2026 Bingqing Liu
#
# SPDX-License-Identifier: MIT

"""Exercise the package API without remote imagery."""

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
pytest.importorskip("sklearn")

import hypercoast as hc


def _fixture(tmp_path, name, array, *, nodata=None, shifted=False):
    """Write a sample to an aligned or deliberately shifted raster grid."""
    arr = np.atleast_3d(array).transpose(2, 0, 1)
    transform = rasterio.transform.from_origin(123 + shifted, 45, 0.01, 0.01)
    path = tmp_path / name
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=arr.shape[1],
        width=arr.shape[2],
        count=arr.shape[0],
        dtype=arr.dtype,
        nodata=nodata,
        crs="EPSG:4326",
        transform=transform,
    ) as dst:
        dst.write(arr)
    return path


def test_mapping_and_grid(tmp_path):
    """Keep reference labels unchanged, exclude nodata and preserve the grid."""
    y, x = np.indices((24, 24))
    image = _fixture(tmp_path, "image.tif", np.stack((x, y), axis=-1))
    label = np.full(x.shape, 255, dtype="uint8")
    label[2:14, 2:8] = 7
    label[2:14, 13:19] = 9
    label[15:20, :] = 5
    labels = _fixture(tmp_path, "labels.tif", label, nodata=255)
    mask = np.ones(x.shape, dtype="uint8")
    mask[2, 2] = 0
    mask_path = _fixture(tmp_path, "mask.tif", mask)
    out = tmp_path / "result.tif"
    run = hc.train_benthic_labels(
        image,
        labels,
        out,
        valid_mask=mask_path,
        class_map={7: 3, 9: 11, 255: 10},
    )
    assert run["training_pixels"] == {3: 71, 11: 72}
    with rasterio.open(image) as src, rasterio.open(out) as dst:
        assert (dst.shape, dst.crs, dst.transform) == (
            src.shape,
            src.crs,
            src.transform,
        )
        assert set(np.unique(dst.read(1))) == {3, 11, 255}
        assert dst.read(1)[2, 2] == dst.nodata
    with rasterio.open(labels) as src:
        np.testing.assert_array_equal(src.read(1), label)
    with pytest.raises(FileExistsError):
        hc.train_benthic_labels(image, labels, out)


def test_invalid_labels(tmp_path):
    """Fail explicitly for wrong grids, missing nodata, and one class."""
    z = np.zeros((8, 8), dtype="uint8")
    image = _fixture(tmp_path, "img.tif", z)
    shifted = _fixture(tmp_path, "shift.tif", z, nodata=255, shifted=True)
    missing = _fixture(tmp_path, "missing.tif", z)
    one = _fixture(tmp_path, "one.tif", z, nodata=255)
    out = tmp_path / "out.tif"
    for path, reason in [
        (shifted, "image grid"),
        (missing, "nodata"),
        (one, "two classes"),
    ]:
        with pytest.raises(ValueError, match=reason):
            hc.train_benthic_labels(image, path, out)
    assert not out.exists()


def test_numpy_class_map_and_auto_groups(tmp_path):
    """Accept NumPy integer codes and compare classifiers on group folds."""
    y, x = np.indices((24, 24))
    image = _fixture(tmp_path, "image.tif", np.stack((x, y), axis=-1))
    label = np.full(x.shape, 255, dtype="uint8")
    label[:, :12] = 1
    label[:, 12:] = 2
    labels = _fixture(tmp_path, "labels.tif", label, nodata=255)
    group = (y // 6 + 1).astype("int32")
    groups = _fixture(tmp_path, "groups.tif", group)
    run = hc.train_benthic_labels(
        image,
        labels,
        tmp_path / "out.tif",
        class_map={np.uint8(1): np.int64(0), np.uint8(2): np.int64(1)},
        groups=groups,
        classifier="auto",
    )
    assert run["training_pixels"] == {0: 288, 1: 288}
    assert set(run["group_scores"]) == {"random_forest", "extra_trees"}
    assert run["classifier"] in run["group_scores"]
    with pytest.raises(ValueError, match="class_map"):
        hc.train_benthic_labels(
            image, labels, tmp_path / "bad.tif", class_map={True: 1, 2: 0}
        )
    assert not (tmp_path / "bad.tif").exists()


def test_nodata_excluded_despite_internal_mask(tmp_path):
    """Exclude declared nodata even when an internal mask marks it valid."""
    y, x = np.indices((16, 16))
    image = _fixture(tmp_path, "image.tif", np.stack((x, y), axis=-1))
    label = np.zeros(x.shape, dtype="uint8")
    label[:4, :8] = 1
    label[:4, 8:] = 2
    path = tmp_path / "labels.tif"
    with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True):
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            height=16,
            width=16,
            count=1,
            dtype="uint8",
            nodata=0,
            crs="EPSG:4326",
            transform=rasterio.transform.from_origin(123, 45, 0.01, 0.01),
        ) as dst:
            dst.write(label, 1)
            dst.write_mask(np.full(label.shape, 255, dtype="uint8"))
    run = hc.train_benthic_labels(image, path, tmp_path / "out.tif")
    assert run["training_pixels"] == {1: 32, 2: 32}
