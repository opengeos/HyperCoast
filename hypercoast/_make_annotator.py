"""Build an offline polygon annotator from one local image."""

import base64
import hashlib
import html
import io
import json
import math
from pathlib import Path

import numpy as np


def geogrid(crs, affine, source_w, source_h):
    from rasterio.warp import transform

    def points(uv):
        xy = [affine * (u * source_w, v * source_h) for u, v in uv]
        x, y = transform(crs, "EPSG:4326", *zip(*xy))
        return list(zip(x, y))

    for n in (16, 32, 64, 128):
        g = points((i / n, j / n) for j in range(n + 1) for i in range(n + 1))
        grid = [g[j * (n + 1) : (j + 1) * (n + 1)] for j in range(n + 1)]
        samples = [
            (i, j, f, h)
            for i in range(n)
            for j in range(n)
            for f, h in ((0.5, 0.5), (0.25, 0.75), (0.75, 0.25))
        ]
        control = points(((i + f) / n, (j + h) / n) for i, j, f, h in samples)
        errors = []
        for (i, j, f, h), true in zip(samples, control):
            v = [
                (1 - h) * ((1 - f) * grid[j][i][k] + f * grid[j][i + 1][k])
                + h * ((1 - f) * grid[j + 1][i][k] + f * grid[j + 1][i + 1][k])
                for k in (0, 1)
            ]
            errors.append(
                math.hypot(
                    (true[0] - v[0]) * 111320 * math.cos(math.radians(true[1])),
                    (true[1] - v[1]) * 111320,
                )
            )
        error = max(errors)
        if math.isfinite(error) and error < 0.15:
            return n, grid, error
    raise ValueError(
        "This image is too wide or crosses the dateline; crop it to a local area first."
    )


def read_image(p, bands, max_size):
    from PIL import Image

    scale = lambda w, h: min(1, max_size / max(w, h))
    if p.suffix.lower() in (".tif", ".tiff"):
        import rasterio
        from rasterio.enums import Resampling

        with rasterio.open(p) as d:
            w, h = d.width, d.height
            s = scale(w, h)
            W, H = max(1, round(w * s)), max(1, round(h * s))
            if bands is None:
                names = [c.name for c in d.colorinterp]
                if all(x in names for x in ("red", "green", "blue")):
                    bands = [names.index(x) + 1 for x in ("red", "green", "blue")]
                elif d.count == 1:
                    bands = [1, 1, 1]
                elif d.count == 3:
                    bands = [1, 2, 3]
                else:
                    raise ValueError(
                        "For a multiband image supply its 1-based red, green and blue indexes with --bands."
                    )
            if max(bands) > d.count or min(bands) < 1:
                raise ValueError("Band index outside the raster.")
            a = d.read(
                bands, out_shape=(3, H, W), masked=True, resampling=Resampling.nearest
            )
            if a.dtype == np.uint8:
                rgb = a.filled(0)
            else:
                rgb = np.zeros(a.shape, dtype=np.uint8)
                for i, channel in enumerate(a):
                    v = channel.compressed().astype(float)
                    v = v[np.isfinite(v)]
                    if v.size:
                        lo, hi = np.percentile(v, (2, 98))
                        if hi > lo:
                            rgb[i] = np.nan_to_num(
                                np.clip(
                                    (channel.astype(float).filled(np.nan) - lo)
                                    / (hi - lo),
                                    0,
                                    1,
                                )
                                * 255
                            ).astype(np.uint8)
            im = Image.fromarray(np.moveaxis(rgb, 0, -1))
            n, g, error = (
                geogrid(d.crs, d.transform, w, h)
                if d.crs is not None and not d.transform.is_identity
                else (0, None, None)
            )
            return im, w, h, n, g, error

    raise ValueError("Provide a GeoTIFF file ending in .tif or .tiff.")


def render_annotator(image, *, bands=None, scene_date=None, fingerprint):
    """Render the offline editor without modifying the source raster."""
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
    page = (
        Path(__file__).with_name("annotator_template.html").read_text(encoding="utf-8")
    )
    page = (
        page.replace(
            "__SUBTITLE__",
            "Local-only · " + html.escape(image.name) + " · Geographic GeoJSON",
        )
        .replace(
            "__OPTIONS__",
            '<option value="scene">'
            + html.escape(scene_date or image.name)
            + "</option>",
        )
        .replace("__KEY__", hashlib.sha256(png + payload.encode()).hexdigest()[:20])
        .replace("__DATA__", payload)
    )
    tag = f"<!-- hypercoast-annotator:{fingerprint} -->"
    return page.replace("<!doctype html>", "<!doctype html>\n" + tag, 1)
