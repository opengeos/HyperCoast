"""Open a sensor-independent GeoTIFF polygon editor in a local browser."""

import operator
import os
import re
import tempfile
import webbrowser
from datetime import date
from hashlib import sha256
from pathlib import Path


def _band_index(value):
    """Return ``value`` as a Python int, rejecting bools and non-integers.

    Args:
        value: A candidate band index, such as an int or a NumPy integer.

    Returns:
        int: The band index.

    Raises:
        TypeError: If ``value`` is a bool or not an integer.
    """
    if isinstance(value, bool):
        raise TypeError("Band indexes must be integers.")
    return operator.index(value)


def open_geotiff_annotator(
    image,
    *,
    rgb_bands=None,
    scene_date=None,
    source_product=None,
    output=None,
    open_browser=True,
    overwrite=False,
):
    """Open a local GeoTIFF editor that exports WGS84 GeoJSON polygons.

    The display uses a stretched RGB preview; coordinates are computed from
    the source raster grid and CRS. Install hypercoast[legacy] to enable this.

    Args:
        image: Path to a georeferenced GeoTIFF. The source raster is not changed.
        rgb_bands: Optional one-based red, green, and blue band indexes.
        scene_date: Optional acquisition date as a YYYY-MM-DD string.
        source_product: Optional original scene identifier (no extension).
            GeoJSON exports include this identifier and suggest
            `<source_product>_polygon_labels.geojson` in supported browsers'
            Save As dialog. Other browsers download with the same filename.
        output: Optional destination HTML path. Defaults to a sibling file.
        open_browser: Whether to open the resulting file in the default browser.
        overwrite: Whether to regenerate the page even when a matching one
            already exists.

    Returns:
        pathlib.Path: The local, self-contained HTML file. No data are uploaded.

    Raises:
        ImportError: If rasterio or Pillow is not installed.
        FileNotFoundError: If ``image`` does not exist.
        ValueError: If the image is not a georeferenced GeoTIFF, or the band
            indexes, date or output path are invalid.
        FileExistsError: If ``output`` already holds a page built from other
            inputs and ``overwrite`` is False.
    """
    try:
        import rasterio
        from PIL import Image  # noqa: F401
    except ImportError as error:
        raise ImportError(
            "Install hypercoast[legacy] to open the GeoTIFF annotator."
        ) from error

    from . import __version__, _make_annotator
    from ._make_annotator import TEMPLATE, render_annotator

    image = Path(image).expanduser().resolve(strict=True)
    if image.suffix.lower() not in {".tif", ".tiff"}:
        raise ValueError("Provide a GeoTIFF file ending in .tif or .tiff.")
    if scene_date is not None and (
        not isinstance(scene_date, str)
        or date.fromisoformat(scene_date).isoformat() != scene_date
    ):
        raise ValueError("Use a YYYY-MM-DD acquisition date.")
    if source_product is not None and (
        not isinstance(source_product, str)
        or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,159}", source_product) is None
    ):
        raise ValueError(
            "Use an original scene identifier (up to 160 letters, digits, "
            "underscores or hyphens), without a file extension."
        )
    with rasterio.open(image) as raster:
        if raster.driver != "GTiff" or not raster.crs or raster.transform.is_identity:
            raise ValueError("Provide a GeoTIFF with a CRS and affine transform.")
        if rgb_bands is not None:
            try:
                rgb_bands = tuple(_band_index(i) for i in rgb_bands)
            except TypeError:
                rgb_bands = ()
            if len(rgb_bands) != 3 or not all(
                1 <= i <= raster.count for i in rgb_bands
            ):
                raise ValueError("Specify three valid, one-based RGB band indexes.")
    stat = image.stat()
    # Hash the template and the renderer so code changes invalidate cached pages.
    template = sha256(
        TEMPLATE.read_bytes() + Path(_make_annotator.__file__).read_bytes()
    ).hexdigest()
    key = repr(
        (
            image,
            stat.st_size,
            stat.st_mtime_ns,
            rgb_bands,
            scene_date,
            source_product,
            __version__,
            template,
        )
    )
    fingerprint = sha256(key.encode()).hexdigest()[:16]
    default = image.with_name(f"{image.stem}_{fingerprint}_annotator.html")
    page = Path(output).expanduser().resolve() if output is not None else default
    if page.suffix.lower() != ".html":
        raise ValueError("Choose a separate .html output.")
    marker = f"<!-- hypercoast-annotator:{fingerprint} -->"
    # Replace an existing file only if asked to, or if it is our own truncated page.
    replace = overwrite
    if page.exists() and not overwrite:
        with page.open(encoding="utf-8", errors="replace") as previous:
            text = previous.read()
        if marker not in text[:160]:
            raise FileExistsError(
                "The output belongs to a different scene or settings; choose a new "
                "HTML path or pass overwrite=True."
            )
        if text.rstrip().endswith("</html>"):
            if open_browser:
                webbrowser.open(page.as_uri(), new=2)
            return page
        replace = True
    html = render_annotator(
        image,
        bands=rgb_bands,
        scene_date=scene_date,
        source_product=source_product,
        fingerprint=fingerprint,
    )
    # Write to a temporary sibling first so an interrupted write never leaves
    # a partial page at the final path.
    fd, tmp = tempfile.mkstemp(
        prefix=f".{page.stem}-", suffix=".html.tmp", dir=page.parent
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(html)
        if replace:
            os.replace(tmp, page)
        else:
            # Publish without replacing a page another caller created
            # meanwhile: hard-linking fails if the path already exists.
            try:
                os.link(tmp, page)
            except FileExistsError:
                raise FileExistsError(
                    "Another process created the output; call again to reuse it."
                ) from None
            except OSError:
                # No hard links here: create the page exclusively instead, and
                # remove it again if the write fails part-way.
                with page.open("x", encoding="utf-8") as stream:
                    try:
                        stream.write(html)
                    except BaseException:
                        stream.close()
                        page.unlink(missing_ok=True)
                        raise
    finally:
        Path(tmp).unlink(missing_ok=True)
    if open_browser:
        webbrowser.open(page.as_uri(), new=2)
    return page
