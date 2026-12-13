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


def test_numpy_band_indexes_and_overwrite(tmp_path):
    source = _raster(tmp_path / "scene.tif")
    bands = tuple(np.int64(i) for i in (3, 2, 1))
    page = hypercoast.open_geotiff_annotator(
        source, rgb_bands=bands, open_browser=False
    )
    with pytest.raises(ValueError, match="RGB band"):
        hypercoast.open_geotiff_annotator(
            source, rgb_bands=(True, 2, 1), open_browser=False
        )
    # A truncated page from an interrupted write is regenerated, not reused.
    text = page.read_text(encoding="utf-8")
    page.write_text(text[:500], encoding="utf-8")
    again = hypercoast.open_geotiff_annotator(
        source, rgb_bands=bands, open_browser=False
    )
    assert again == page and page.read_text(encoding="utf-8") == text
    assert (
        hypercoast.open_geotiff_annotator(
            source, rgb_bands=bands, open_browser=False, overwrite=True
        )
        == page
    )
    assert not list(tmp_path.glob("*.tmp"))


def test_placeholders_substituted_once(tmp_path):
    source = _raster(tmp_path / "x__DATA__.tif")
    page = hypercoast.open_geotiff_annotator(source, open_browser=False)
    text = page.read_text(encoding="utf-8")
    assert text.count('{"scene":') == 1
    assert "x__DATA__.tif" in text


def test_concurrent_creation_not_replaced(tmp_path):
    from hypercoast import _make_annotator

    source = _raster(tmp_path / "scene.tif")
    output = tmp_path / "page.html"
    real = _make_annotator.render_annotator

    def render_and_race(*args, **kwargs):
        output.write_text("someone else's page", encoding="utf-8")
        return real(*args, **kwargs)

    with patch.object(_make_annotator, "render_annotator", render_and_race):
        with pytest.raises(FileExistsError, match="Another process"):
            hypercoast.open_geotiff_annotator(source, output=output, open_browser=False)
    assert output.read_text(encoding="utf-8") == "someone else's page"
    assert not list(tmp_path.glob("*.tmp"))


def test_race_without_hard_links(tmp_path):
    from hypercoast import _make_annotator

    source = _raster(tmp_path / "scene.tif")
    output = tmp_path / "page.html"
    real = _make_annotator.render_annotator

    def render_and_race(*args, **kwargs):
        output.write_text("someone else's page", encoding="utf-8")
        return real(*args, **kwargs)

    with (
        patch.object(_make_annotator, "render_annotator", render_and_race),
        patch("hypercoast.annotation.os.link", side_effect=PermissionError),
        pytest.raises(FileExistsError),
    ):
        hypercoast.open_geotiff_annotator(source, output=output, open_browser=False)
    assert output.read_text(encoding="utf-8") == "someone else's page"


def test_no_hard_links_still_publishes(tmp_path):
    source = _raster(tmp_path / "scene.tif")
    with patch("hypercoast.annotation.os.link", side_effect=PermissionError):
        page = hypercoast.open_geotiff_annotator(source, open_browser=False)
    assert page.read_text(encoding="utf-8").rstrip().endswith("</html>")
    assert not list(tmp_path.glob("*.tmp"))


def test_source_product_preserves_scene_key(tmp_path):
    source = _raster(tmp_path / "scene.tif")
    baseline = hypercoast.open_geotiff_annotator(
        source, scene_date="2024-10-06", open_browser=False
    )
    named = hypercoast.open_geotiff_annotator(
        source,
        scene_date="2024-10-06",
        source_product="S2A_MSIL2A_20241006T191251",
        open_browser=False,
    )
    assert named != baseline
    old_html = baseline.read_text(encoding="utf-8")
    new_html = named.read_text(encoding="utf-8")
    assert (
        old_html.split("const SCENE='", 1)[1][:20]
        == new_html.split("const SCENE='", 1)[1][:20]
    )
    assert "const SOURCE_PRODUCT=null;" in old_html
    assert 'const SOURCE_PRODUCT="S2A_MSIL2A_20241006T191251";' in new_html
    with pytest.raises(ValueError, match="scene identifier"):
        hypercoast.open_geotiff_annotator(source, source_product="../wrong")


def test_named_export_browser_logic(tmp_path):
    import re
    import shutil
    import subprocess

    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is needed for the isolated browser JavaScript test.")
    source = _raster(tmp_path / "scene.tif")
    page = hypercoast.open_geotiff_annotator(
        source, source_product="EMIT_L2A_RFL_002_20241015T205926", open_browser=False
    ).read_text(encoding="utf-8")
    config = re.search(r"^const SOURCE_PRODUCT=.*$", page, re.MULTILINE).group()
    start = page.index("async function save(){")
    end = page.index("c.addEventListener('wheel'", start)
    js = config + "\n" + page[start:end] + """
const assert=require('node:assert/strict');
const SCENE='original-grid', R={g:true,date:'2024-10-15'};
const collection=()=>({type:'FeatureCollection',features:[{properties:{scene_key:SCENE}}]});
let blob,filename,downloads=0;
const setMsg=()=>{};
const document={createElement:()=>({click(){downloads++;filename=this.download;}})};
const window={showSaveFilePicker:async opt=>{
 filename=opt.suggestedName;
 return {name:filename,createWritable:async()=>({write:async v=>blob=v,close:async()=>{}})};
}};
(async()=>{
 await save();
 assert.equal(filename,SOURCE_PRODUCT+'_polygon_labels.geojson');
 const data=JSON.parse(await blob.text());
 assert.equal(data.source_product,SOURCE_PRODUCT);
 assert.equal(data.scene_date,R.date);
 assert.equal(data.features[0].properties.scene_key,SCENE);
 assert.equal(data.features[0].properties.source_product,SOURCE_PRODUCT);
 assert.equal(downloads,0);
 window.showSaveFilePicker=async()=>{throw {name:'AbortError'}};
 await save();
 assert.equal(downloads,0);
 window.showSaveFilePicker=undefined;
 await save();
 assert.equal(filename,SOURCE_PRODUCT+'_polygon_labels.geojson');
 assert.equal(downloads,1);
 window.showSaveFilePicker=async()=>{throw {name:'TypeError'}};
 await save();
 assert.equal(downloads,2);
})().catch(err=>{console.error(err);process.exitCode=1;});
"""
    subprocess.run([node, "-e", js], check=True, timeout=15)
