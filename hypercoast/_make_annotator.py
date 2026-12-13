"""Build an offline polygon annotator from one local image."""

import base64
import hashlib
import html
import io
import json
import math
import re
from pathlib import Path

import numpy as np

TEMPLATE = Path(__file__).with_name("annotator_template.html")
_PLACEHOLDER = re.compile(r"__(SUBTITLE|OPTIONS|KEY|DATA|SOURCE_PRODUCT)__")


def geogrid(crs, affine, width, height):
    """Build a WGS84 lookup grid that the browser interpolates bilinearly.

    The raster footprint is split into ``cells x cells`` cells and the cell
    corners are projected to EPSG:4326. Three control points inside every cell
    are then projected exactly and compared with the bilinear estimate. The
    grid starts at 16 cells and doubles up to 128 until the largest error is
    below 0.15 m, well under the pixel size of the supported sensors.

    Args:
        crs: The raster CRS.
        affine: The raster's affine pixel-to-CRS transform.
        width: Raster width in pixels.
        height: Raster height in pixels.

    Returns:
        tuple: ``(cells, grid, error)``, where ``grid[row][col]`` is a
        ``(lon, lat)`` corner and ``error`` is the largest control error in
        metres.

    Raises:
        ValueError: If no grid up to 128 cells reaches the tolerance, which
            happens for very wide scenes or ones crossing the dateline.
    """
    from rasterio.warp import transform

    def to_lonlat(fractions):
        xy = [affine * (u * width, v * height) for u, v in fractions]
        x, y = transform(crs, "EPSG:4326", *zip(*xy))
        return list(zip(x, y))

    for cells in (16, 32, 64, 128):
        corners = to_lonlat(
            (i / cells, j / cells) for j in range(cells + 1) for i in range(cells + 1)
        )
        grid = [
            corners[j * (cells + 1) : (j + 1) * (cells + 1)] for j in range(cells + 1)
        ]
        samples = [
            (i, j, fx, fy)
            for i in range(cells)
            for j in range(cells)
            for fx, fy in ((0.5, 0.5), (0.25, 0.75), (0.75, 0.25))
        ]
        control = to_lonlat(
            ((i + fx) / cells, (j + fy) / cells) for i, j, fx, fy in samples
        )
        errors = []
        for (i, j, fx, fy), true in zip(samples, control):
            estimate = [
                (1 - fy) * ((1 - fx) * grid[j][i][k] + fx * grid[j][i + 1][k])
                + fy * ((1 - fx) * grid[j + 1][i][k] + fx * grid[j + 1][i + 1][k])
                for k in (0, 1)
            ]
            errors.append(
                math.hypot(
                    (true[0] - estimate[0]) * 111320 * math.cos(math.radians(true[1])),
                    (true[1] - estimate[1]) * 111320,
                )
            )
        error = max(errors)
        # max() can skip a NaN depending on order, so check every error.
        if all(math.isfinite(e) for e in errors) and error < 0.15:
            return cells, grid, error
    raise ValueError(
        "This image is too wide or crosses the dateline; crop it to a local area first."
    )


def read_image(path, bands, max_size):
    """Read a stretched RGB preview and the georeferencing grid of a GeoTIFF.

    The caller (``open_geotiff_annotator``) has already checked the file
    extension, CRS, transform and any explicit band indexes.

    Args:
        path: Path to the GeoTIFF.
        bands: One-based red, green and blue band indexes, or None to pick
            them from the colour interpretation (or a 1- or 3-band layout).
        max_size: Largest preview side in pixels.

    Returns:
        tuple: ``(preview, width, height, cells, grid, error)``: the PIL RGB
        preview, the source raster size, and the output of ``geogrid``.

    Raises:
        ValueError: If ``bands`` is None and no RGB bands can be inferred.
    """
    import rasterio
    from PIL import Image
    from rasterio.enums import Resampling

    with rasterio.open(path) as src:
        width, height = src.width, src.height
        factor = min(1, max_size / max(width, height))
        out_w, out_h = max(1, round(width * factor)), max(1, round(height * factor))
        if bands is None:
            names = [c.name for c in src.colorinterp]
            if all(x in names for x in ("red", "green", "blue")):
                bands = [names.index(x) + 1 for x in ("red", "green", "blue")]
            elif src.count == 1:
                bands = [1, 1, 1]
            elif src.count == 3:
                bands = [1, 2, 3]
            else:
                raise ValueError(
                    "For a multiband image pass its one-based red, green and blue "
                    "band indexes as rgb_bands."
                )
        data = src.read(
            list(bands),
            out_shape=(3, out_h, out_w),
            masked=True,
            resampling=Resampling.nearest,
        )
        if data.dtype == np.uint8:
            rgb = data.filled(0)
        else:
            rgb = np.zeros(data.shape, dtype=np.uint8)
            for i, channel in enumerate(data):
                values = channel.compressed().astype(float)
                values = values[np.isfinite(values)]
                if values.size:
                    lo, hi = np.percentile(values, (2, 98))
                    if hi > lo:
                        rgb[i] = np.nan_to_num(
                            np.clip(
                                (channel.astype(float).filled(np.nan) - lo) / (hi - lo),
                                0,
                                1,
                            )
                            * 255
                        ).astype(np.uint8)
        preview = Image.fromarray(np.moveaxis(rgb, 0, -1))
        cells, grid, error = geogrid(src.crs, src.transform, width, height)
        return preview, width, height, cells, grid, error


def render_annotator(
    image, *, bands=None, scene_date=None, source_product=None, fingerprint
):
    """Render the offline editor without modifying the source raster.

    Args:
        image: Path to the GeoTIFF.
        bands: One-based red, green and blue band indexes, or None.
        scene_date: Optional YYYY-MM-DD acquisition date.
        source_product: Optional original product identifier for GeoJSON export.
        fingerprint: Identifier written into the page header so a later call
            can recognise a page built from the same inputs.

    Returns:
        str: The self-contained HTML page.
    """
    im, width, height, n, grid, error = read_image(image, bands, 3600)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    png = buf.getvalue()
    item = {
        "name": image.name,
        "date": scene_date,
        "sx": 0,
        "sy": 0,
        "w": im.width,
        "h": im.height,
        "pixelScale": [width / im.width, height / im.height],
        "n": n,
        "g": grid,
        "url": "data:image/png;base64," + base64.b64encode(png).decode("ascii"),
    }
    payload = json.dumps({"scene": item}, separators=(",", ":"), allow_nan=False)
    payload = payload.replace("<", "\\u003c")
    values = {
        "SUBTITLE": "Local-only · " + html.escape(image.name) + " · Geographic GeoJSON",
        "OPTIONS": '<option value="scene">'
        + html.escape(scene_date or image.name)
        + "</option>",
        "KEY": hashlib.sha256(png + payload.encode()).hexdigest()[:20],
        "DATA": payload,
        # Keep export metadata out of the stored-label scene key.
        "SOURCE_PRODUCT": json.dumps(source_product).replace("<", "\\u003c"),
    }
    # One pass, so text inserted for one placeholder is never re-scanned.
    page = _PLACEHOLDER.sub(
        lambda m: values[m.group(1)], TEMPLATE.read_text(encoding="utf-8")
    )
    tag = f"<!-- hypercoast-annotator:{fingerprint} -->"
    return page.replace("<!doctype html>", "<!doctype html>\n" + tag, 1)
