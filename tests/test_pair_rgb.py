# SPDX-FileCopyrightText: 2026 Bingqing Liu
#
# SPDX-License-Identifier: MIT

from contextlib import nullcontext

import numpy as np
import pytest

from hypercoast import pair_rgb

rasterio = pytest.importorskip("rasterio")
pytest.importorskip("rioxarray")
plt = pytest.importorskip("matplotlib.pyplot")


def test_rgb_alignment_extent_scale_and_nodata(tmp_path, monkeypatch):
    from rasterio.transform import from_origin

    s2 = tmp_path / "s2-rgb.tif"
    bbox = (-96.55, 28.35, -96.245, 28.59)
    gt = from_origin(-96.55, 28.59, 0.0305, 0.024)
    profile = dict(
        width=10,
        height=10,
        count=3,
        dtype="float32",
        crs="EPSG:4326",
        transform=gt,
        nodata=np.nan,
        driver="GTiff",
    )
    with rasterio.open(s2, "w", **profile) as dst:
        dst.write(np.full((3, 10, 10), 0.1, dtype="float32"))
    monkeypatch.setattr(pair_rgb, "read_emit", lambda *a, **kw: nullcontext(object()))

    def export(dataset, *, output, **kw):
        with rasterio.open(output, "w", **profile) as dst:
            pixels = np.full((3, 10, 10), 0.2, dtype="float32")
            pixels[:, :3, :3] = np.nan
            dst.write(pixels)

    monkeypatch.setattr(pair_rgb, "emit_to_image", export)
    fig, emit, msi = pair_rgb.plot_emit_s2_rgb("example.nc", s2, bbox, return_rgb=True)
    assert emit.shape == msi.shape
    assert emit.rio.crs == msi.rio.crs
    assert np.allclose(tuple(emit.rio.transform()), tuple(msi.rio.transform()))
    left, right = (ax.images[0] for ax in fig.axes)
    assert left.get_extent() == right.get_extent()
    assert np.isclose(left.get_array()[0, 0, 3], 0)
    assert np.isclose(right.get_array()[4, 4, 0], 0.5)
    plt.close(fig)


def test_invalid_l2_rgb_visualization_settings():
    with pytest.raises(ValueError, match="exactly three"):
        pair_rgb.plot_emit_s2_rgb("x", "y", (0, 0, 1, 1), wavelengths=(600,))
    with pytest.raises(ValueError, match="display limits"):
        pair_rgb.plot_emit_s2_rgb("x", "y", (0, 0, 1, 1), vmax=0)
    with pytest.raises(ValueError, match="bbox"):
        pair_rgb.plot_emit_s2_rgb("x", "y", (10, 0, 5, 1))


def test_emit_to_image_not_passed_wavelengths_twice(tmp_path, monkeypatch):
    from rasterio.transform import from_origin

    s2 = tmp_path / "s2-rgb.tif"
    bbox = (-96.55, 28.35, -96.245, 28.59)
    gt = from_origin(-96.55, 28.59, 0.0305, 0.024)
    profile = dict(
        width=4,
        height=4,
        count=3,
        dtype="float32",
        crs="EPSG:4326",
        transform=gt,
        nodata=np.nan,
        driver="GTiff",
    )
    with rasterio.open(s2, "w", **profile) as dst:
        dst.write(np.full((3, 4, 4), 0.1, dtype="float32"))

    monkeypatch.setattr(pair_rgb, "read_emit", lambda *a, **kw: nullcontext(object()))
    seen_kwargs = {}

    def export(dataset, *, output, **kw):
        seen_kwargs.update(kw)
        with rasterio.open(output, "w", **profile) as dst:
            dst.write(np.full((3, 4, 4), 0.1, dtype="float32"))

    monkeypatch.setattr(pair_rgb, "emit_to_image", export)
    fig = pair_rgb.plot_emit_s2_rgb("example.nc", s2, bbox, wavelengths=(680, 680, 420))
    assert "wavelengths" not in seen_kwargs
    plt.close(fig)


def test_emit_xarray_selects_wavelengths_before_ortho(tmp_path, monkeypatch):
    import xarray as xr

    from hypercoast import emit

    pytest.importorskip("h5netcdf")

    path = tmp_path / "EMIT_L2A_RFL_001_synthetic.nc"
    wavelengths = np.linspace(400.0, 2400.0, 20, dtype=np.float32)
    rfl = np.arange(2 * 2 * 20, dtype=np.float32).reshape(2, 2, 20) / 1000.0
    root = xr.Dataset(
        {"reflectance": (("downtrack", "crosstrack", "bands"), rfl)},
        attrs={
            "geotransform": [-96.55, 0.01, 0.0, 28.59, 0.0, -0.01],
            "spatial_ref": "EPSG:4326",
        },
    )
    loc = xr.Dataset(
        {
            "lat": (
                ("downtrack", "crosstrack"),
                np.array([[28.585, 28.585], [28.575, 28.575]]),
            ),
            "lon": (
                ("downtrack", "crosstrack"),
                np.array([[-96.545, -96.535], [-96.545, -96.535]]),
            ),
            "elev": (("downtrack", "crosstrack"), np.zeros((2, 2), dtype=np.float32)),
            "glt_x": (
                ("ortho_y", "ortho_x"),
                np.array([[1, 2], [1, 2]], dtype=np.int32),
            ),
            "glt_y": (
                ("ortho_y", "ortho_x"),
                np.array([[1, 1], [2, 2]], dtype=np.int32),
            ),
        }
    )
    sbp = xr.Dataset({"wavelengths": (("bands",), wavelengths)})
    root.to_netcdf(path, engine="h5netcdf")
    loc.to_netcdf(path, engine="h5netcdf", group="location", mode="a")
    sbp.to_netcdf(path, engine="h5netcdf", group="sensor_band_parameters", mode="a")

    ortho_band_counts = []
    real_ortho = emit.ortho_xr

    def spy_ortho(ds, *args, **kwargs):
        ortho_band_counts.append(ds["reflectance"].sizes["wavelengths"])
        return real_ortho(ds, *args, **kwargs)

    monkeypatch.setattr(emit, "ortho_xr", spy_ortho)
    out = emit.emit_xarray(
        path, ortho=True, wavelengths=[680, 680, 420], backend="legacy"
    )
    assert ortho_band_counts == [3]
    assert out["reflectance"].shape == (2, 2, 3)
