"""Tests for generating an offline GeoTIFF annotator."""

import json
from importlib.resources import files
from unittest.mock import patch

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
pytest.importorskip("PIL")
from rasterio.transform import from_origin

import hypercoast


def _raster(path, crs="EPSG:4326"):
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        count=3,
        dtype="uint8",
        width=24,
        height=20,
        transform=from_origin(-124, 41, 0.001, 0.001),
        crs=crs,
    ) as dst:
        dst.write(np.broadcast_to(np.arange(24, dtype="uint8"), (3, 20, 24)))
    return path


def test_offline_geotiff_annotator(tmp_path):
    source = _raster(tmp_path / "scene.tif")
    assert files("hypercoast").joinpath("annotator_template.html").is_file()
    with patch("hypercoast.annotation.webbrowser.open") as browser:
        page = hypercoast.open_geotiff_annotator(
            source, rgb_bands=(1, 2, 3), scene_date="2024-10-06"
        )
        browser.assert_called_once_with(page.as_uri(), new=2)
    text = page.read_text(encoding="utf-8")
    data, _ = json.JSONDecoder().raw_decode(text[text.index('{"scene":') :])
    scene = data["scene"]
    assert scene["date"] == "2024-10-06"
    assert scene["g"][0][0] == [-124, 41]
    assert scene["g"][-1][-1] == pytest.approx([-123.976, 40.98])
    assert scene["url"].startswith("data:image/png;base64,")
    assert "class_code" in text and "FeatureCollection" in text
    assert (
        hypercoast.open_geotiff_annotator(
            source,
            rgb_bands=[1, 2, 3],
            scene_date="2024-10-06",
            open_browser=False,
        )
        == page
    )
    with pytest.raises(FileExistsError, match="different scene"):
        hypercoast.open_geotiff_annotator(
            source, output=page, scene_date="2024-10-07", open_browser=False
        )


def test_unreferenced_raster_rejected(tmp_path):
    source = _raster(tmp_path / "unreferenced.tif", crs=None)
    with pytest.raises(ValueError, match="CRS"):
        hypercoast.open_geotiff_annotator(source, open_browser=False)
