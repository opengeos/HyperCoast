"""Open a sensor-independent GeoTIFF polygon editor in a local browser."""

import webbrowser
from datetime import date
from hashlib import sha256
from pathlib import Path


def open_geotiff_annotator(
    image, *, rgb_bands=None, scene_date=None, output=None, open_browser=True
):
    """Open a local GeoTIFF editor that exports WGS84 GeoJSON polygons.

    Args:
        image: Path to a georeferenced GeoTIFF. The source raster is not changed.
        rgb_bands: Optional one-based red, green, and blue band indexes.
        scene_date: Optional acquisition date as a YYYY-MM-DD string.
        output: Optional destination HTML path. Defaults to a sibling file.
        open_browser: Whether to open the resulting file in the default browser.

    Returns:
        pathlib.Path: The local, self-contained HTML file. No data are uploaded.

    The display uses a stretched RGB preview; coordinates are computed from
    the source raster grid and CRS. Install hypercoast[legacy] to enable this.
    """
    try:
        import rasterio
        from PIL import Image  # noqa: F401
    except ImportError as error:
        raise ImportError(
            "Install hypercoast[legacy] to open the GeoTIFF annotator."
        ) from error

    from ._make_annotator import render_annotator

    image = Path(image).expanduser().resolve(strict=True)
    if image.suffix.lower() not in {".tif", ".tiff"}:
        raise ValueError("Provide a GeoTIFF file ending in .tif or .tiff.")
    if scene_date is not None and (
        not isinstance(scene_date, str)
        or date.fromisoformat(scene_date).isoformat() != scene_date
    ):
        raise ValueError("Use a YYYY-MM-DD acquisition date.")
    with rasterio.open(image) as raster:
        if raster.driver != "GTiff" or not raster.crs or raster.transform.is_identity:
            raise ValueError("Provide a GeoTIFF with a CRS and affine transform.")
        if rgb_bands is not None and (
            len(rgb_bands) != 3
            or any(type(i) is not int or not 1 <= i <= raster.count for i in rgb_bands)
        ):
            raise ValueError("Specify three valid, one-based RGB band indexes.")
    rgb_bands = tuple(rgb_bands) if rgb_bands is not None else None
    stat = image.stat()
    key = repr((image, stat.st_size, stat.st_mtime_ns, rgb_bands, scene_date))
    fingerprint = sha256(key.encode()).hexdigest()[:16]
    default = image.with_name(f"{image.stem}_{fingerprint}_annotator.html")
    page = Path(output).expanduser().resolve() if output is not None else default
    if page.suffix.lower() != ".html":
        raise ValueError("Choose a separate .html output.")
    if page.exists():
        with page.open(encoding="utf-8", errors="replace") as previous:
            head = previous.read(160)
        if f"<!-- hypercoast-annotator:{fingerprint} -->" not in head:
            raise FileExistsError(
                "The output belongs to a different scene or settings; choose a new HTML path."
            )
    else:
        html = render_annotator(
            image, bands=rgb_bands, scene_date=scene_date, fingerprint=fingerprint
        )
        with page.open("x", encoding="utf-8") as stream:
            stream.write(html)
    if open_browser:
        webbrowser.open(page.as_uri(), new=2)
    return page
