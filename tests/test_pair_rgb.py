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
