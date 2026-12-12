# annotation module

`open_geotiff_annotator()` writes a self-contained HTML page for drawing classed polygons on a georeferenced GeoTIFF and exporting them as WGS84 GeoJSON. The page runs locally in the browser; no imagery is uploaded and the source raster is not changed.

The annotator reads the raster with rasterio and Pillow, so it needs the legacy I/O dependencies:

```bash
pip install "hypercoast[legacy]"
```

```python
import hypercoast as hc

hc.open_geotiff_annotator("scene.tif", rgb_bands=(3, 2, 1), scene_date="2024-10-06")
```

The page starts with three built-in classes for seagrass mapping: Seagrass (code 1), Confirmed non-seagrass (code 0) and Unsure (code 255). Add any other classes in the page; custom classes get codes 2 to 254 and are kept in the browser's local storage.

Exported features carry `display_vertices` together with the page's `scene_key` and `display_size`, so a label file can only be imported back into a page built from the same scene and preview.

::: hypercoast.annotation
