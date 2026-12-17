from pathlib import Path

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
from rasterio.transform import from_origin  # noqa: E402

import hypercoast  # noqa: E402


def _write(path, arr, res, *, x=600000, crs="EPSG:32616"):
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        count=arr.shape[0],
        width=arr.shape[2],
        height=arr.shape[1],
        dtype=arr.dtype,
        crs=crs,
        transform=from_origin(x, 3300000, res, res),
        nodata=-9999,
    ) as f:
        f.write(arr)
        f.set_band_description(1, "492.1 nm")
        f.set_band_unit(1, "1")
        f.update_tags(1, wavelength_nm="492.1", STATISTICS_MINIMUM="0")


@pytest.mark.parametrize("ratio", [2, 3])
def test_fusion_edges_halo_coverage_and_metadata(tmp_path, ratio):
    low = np.arange(30, dtype=np.float32).reshape(2, 3, 5)
    high = np.ones((3, 3 * ratio, 5 * ratio), np.float32)
    low[1, 0, 0] = -9999
    high[1, -1, -1] = np.inf
    l, h, out = (tmp_path / n for n in ("low.tif", "high.tif", "out.tif"))
    _write(l, low, 60)
    _write(h, high, 60 / ratio)

    def pred(a, b):
        assert a.shape == (2, 4, 4)
        assert b.shape == (3, 4 * ratio, 4 * ratio)
        return a.repeat(ratio, axis=1).repeat(ratio, axis=2) + b[:1]

    returned = hypercoast.fuse_aligned_rasters(l, h, out, pred, tile_size=2, halo=1)
    expected = low.repeat(ratio, axis=1).repeat(ratio, axis=2) + 1
    expected[:, :ratio, :ratio] = np.nan
    expected[:, -1, -1] = np.nan
    assert returned == Path(out)
    with rasterio.open(out) as f, rasterio.open(h) as high_file:
        assert f.bounds == high_file.bounds
        assert f.transform == high_file.transform and f.crs == high_file.crs
        np.testing.assert_allclose(f.read(), expected, equal_nan=True)
        assert f.descriptions[0] == "492.1 nm" and f.units[0] == "1"
        assert f.tags(1)["wavelength_nm"] == "492.1"
        assert "STATISTICS_MINIMUM" not in f.tags(1)


def test_reject_shifted_grid(tmp_path):
    l, h, out = (tmp_path / n for n in ("low.tif", "high.tif", "out.tif"))
    _write(l, np.ones((1, 2, 2), np.float32), 60)
    _write(h, np.ones((1, 6, 6), np.float32), 20, x=600001)
    with pytest.raises(ValueError, match="share bounds"):
        hypercoast.fuse_aligned_rasters(l, h, out, lambda a, b: b)
    assert not out.exists()


def test_invalid_core_skipped_and_bad_callback_is_atomic(tmp_path):
    l, h, out = (tmp_path / n for n in ("low.tif", "high.tif", "out.tif"))
    _write(l, np.ones((1, 1, 2), np.float32), 60)
    a = np.ones((1, 3, 6), np.float32)
    a[:, :, :3] = -9999
    _write(h, a, 20)
    calls = []

    def pred(a, b):
        calls.append(1)
        return b

    hypercoast.fuse_aligned_rasters(l, h, out, pred, tile_size=1)
    assert calls == [1]
    before = out.read_bytes()
    with pytest.raises(FileExistsError):
        hypercoast.fuse_aligned_rasters(l, h, out, pred)
    with pytest.raises(ValueError, match="predictor must return"):
        hypercoast.fuse_aligned_rasters(
            l, h, out, lambda a, b: "invalid", tile_size=1, overwrite=True
        )
    assert out.read_bytes() == before
    assert set(tmp_path.iterdir()) == {l, h, out}


def test_dataset_mask_is_respected(tmp_path):
    l, h, out = (tmp_path / n for n in ("low.tif", "high.tif", "out.tif"))
    _write(l, np.ones((1, 1, 1), np.float32), 60)
    _write(h, np.ones((1, 3, 3), np.float32), 20)
    with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True), rasterio.open(h, "r+") as f:
        keep = np.full((3, 3), 255, np.uint8)
        keep[1, 1] = 0
        f.write_mask(keep)
    hypercoast.fuse_aligned_rasters(
        l, h, out, lambda a, b: np.ones_like(b), tile_size=1
    )
    with rasterio.open(out) as f:
        assert np.isfinite(f.read()).sum() == 8
        assert not f.read_masks(1)[1, 1]


def test_publish_without_hard_links_and_with_umask_mode(tmp_path, monkeypatch):
    import os
    import stat

    l, h, out = (tmp_path / n for n in ("low.tif", "high.tif", "out.tif"))
    _write(l, np.ones((1, 1, 1), np.float32), 60)
    _write(h, np.ones((1, 3, 3), np.float32), 20)

    def no_link(src, dst):
        raise OSError("hard links not supported")

    monkeypatch.setattr(os, "link", no_link)
    hypercoast.fuse_aligned_rasters(l, h, out, lambda a, b: np.ones_like(b))
    assert out.exists()
    assert set(tmp_path.iterdir()) == {l, h, out}
    with pytest.raises(FileExistsError):
        hypercoast.fuse_aligned_rasters(l, h, out, lambda a, b: np.ones_like(b))
    if os.name == "posix":
        umask = os.umask(0)
        os.umask(umask)
        assert stat.S_IMODE(out.stat().st_mode) == 0o666 & ~umask


def test_fallback_does_not_replace_file_created_during_publish(tmp_path, monkeypatch):
    import os

    l, h, out = (tmp_path / n for n in ("low.tif", "high.tif", "out.tif"))
    _write(l, np.ones((1, 1, 1), np.float32), 60)
    _write(h, np.ones((1, 3, 3), np.float32), 20)

    def racing_link(src, dst):
        Path(dst).write_bytes(b"other writer")
        raise OSError("hard links not supported")

    monkeypatch.setattr(os, "link", racing_link)
    with pytest.raises(FileExistsError):
        hypercoast.fuse_aligned_rasters(l, h, out, lambda a, b: np.ones_like(b))
    assert out.read_bytes() == b"other writer"
    assert set(tmp_path.iterdir()) == {l, h, out}


def test_output_blocks_align_with_write_windows(tmp_path):
    l, h, out = (tmp_path / n for n in ("low.tif", "high.tif", "out.tif"))
    _write(l, np.ones((1, 4, 4), np.float32), 60)
    _write(h, np.ones((1, 12, 12), np.float32), 20)
    hypercoast.fuse_aligned_rasters(
        l, h, out, lambda a, b: np.ones_like(b), tile_size=32
    )
    with rasterio.open(out) as f:
        assert f.block_shapes[0] == (32, 32)
