# SPDX-FileCopyrightText: 2026 Bingqing Liu
#
# SPDX-License-Identifier: MIT

"""Read original Sentinel-2 MSI Level-2A SAFE surface reflectance."""

from contextlib import contextmanager
from math import ceil, floor
from pathlib import Path

import numpy as np

_MSI_BAND_IDS = (
    "B01",
    "B02",
    "B03",
    "B04",
    "B05",
    "B06",
    "B07",
    "B08",
    "B8A",
    "B09",
    "B10",
    "B11",
    "B12",
)
_MSI_L2A_RESOLUTION = {
    **dict.fromkeys(("B02", "B03", "B04", "B08"), 10),
    **dict.fromkeys(("B05", "B06", "B07", "B8A", "B11", "B12"), 20),
    **dict.fromkeys(("B01", "B09"), 60),
}


# Nominal MSI band centers (nm), for plotting discrete bands from either platform.
_MSI_L2A_WAVELENGTHS = {
    "B01": 443,
    "B02": 490,
    "B03": 560,
    "B04": 665,
    "B05": 705,
    "B06": 740,
    "B07": 783,
    "B08": 842,
    "B8A": 865,
    "B09": 945,
    "B11": 1610,
    "B12": 2190,
}


def _msi_l2a_transform(dataset):
    """Derive a validated north-up Affine transform matching Dataset coordinates.

    Args:
        dataset: An xarray.Dataset with ``x`` and ``y`` coordinates plus
            ``crs`` and ``transform`` attributes.

    Returns:
        affine.Affine: Pixel-edge transform aligned with ``dataset``'s current
        ``x`` and ``y`` coordinates.

    Raises:
        ValueError: If CRS, transform, or regular ``x``/``y`` coordinates are
            missing, rotated, or invalid.
    """
    from affine import Affine

    if not {"crs", "transform"}.issubset(dataset.attrs):
        raise ValueError("Dataset must define 'crs' and 'transform' attributes.")
    if "x" not in dataset.coords or "y" not in dataset.coords:
        raise ValueError("Dataset must define 'x' and 'y' coordinates.")
    x = np.asarray(dataset.coords["x"].values, dtype=float)
    y = np.asarray(dataset.coords["y"].values, dtype=float)
    if x.ndim != 1 or y.ndim != 1 or x.size == 0 or y.size == 0:
        raise ValueError("Dataset 'x' and 'y' coordinates must be non-empty 1D arrays.")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("Dataset 'x' and 'y' coordinates must be finite.")

    try:
        raw_transform = tuple(float(v) for v in dataset.attrs["transform"])
        if len(raw_transform) < 6:
            raise ValueError
        attr_affine = Affine(*raw_transform[:6])
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "Dataset 'transform' attribute must have 6 finite values."
        ) from exc

    if (
        not np.isfinite(tuple(attr_affine)[:6]).all()
        or attr_affine.b != 0
        or attr_affine.d != 0
        or attr_affine.a == 0
        or attr_affine.e == 0
    ):
        raise ValueError("Dataset 'transform' must be a finite, unrotated Affine.")

    if x.size >= 2:
        x_diffs = np.diff(x)
        dx = float(x_diffs[0])
        if dx == 0 or not np.allclose(x_diffs, dx, rtol=1e-5, atol=1e-6):
            raise ValueError("Dataset 'x' coordinates must be regularly spaced.")
    else:
        dx = float(attr_affine.a)

    if y.size >= 2:
        y_diffs = np.diff(y)
        dy = float(y_diffs[0])
        if dy == 0 or not np.allclose(y_diffs, dy, rtol=1e-5, atol=1e-6):
            raise ValueError("Dataset 'y' coordinates must be regularly spaced.")
    else:
        dy = float(attr_affine.e)

    return Affine(dx, 0.0, float(x[0]) - 0.5 * dx, 0.0, dy, float(y[0]) - 0.5 * dy)


def _pick_msi_l2a(dataset, bands, lat, lon, *, grid_transform=None):
    """Return calibrated samples from the containing pixel, not the display RGB.

    Args:
        dataset: Georeferenced Sentinel-2 MSI Level-2A Dataset.
        bands: Sequence of band names to sample.
        lat: Click latitude in WGS84 degrees.
        lon: Click longitude in WGS84 degrees.
        grid_transform: Optional prevalidated ``affine.Affine`` matching
            ``dataset``'s coordinates.

    Returns:
        Tuple of ``((pixel_lat, pixel_lon), values)`` or ``None`` if the click
        falls outside the valid domain or RGB pixels are non-finite.
    """
    from rasterio._err import CPLE_BaseError
    from rasterio.errors import RasterioError
    from rasterio.transform import rowcol
    from rasterio.warp import transform

    if not np.isfinite([lat, lon]).all() or not (
        -90 <= lat <= 90 and -180 <= lon <= 180
    ):
        return None
    crs = dataset.attrs["crs"]
    try:
        xs, ys = transform("EPSG:4326", crs, [lon], [lat])
    except (RasterioError, CPLE_BaseError, ValueError):
        return None
    if not np.isfinite([xs[0], ys[0]]).all():
        return None
    affine = (
        grid_transform if grid_transform is not None else _msi_l2a_transform(dataset)
    )
    row, col = rowcol(affine, xs[0], ys[0])
    if not (0 <= row < dataset.sizes["y"] and 0 <= col < dataset.sizes["x"]):
        return None
    pixel = dataset.isel(y=row, x=col)
    if not all(np.isfinite(pixel[band].item()) for band in ("B04", "B03", "B02")):
        return None
    values = np.array([pixel[band].item() for band in bands])
    try:
        lons, lats = transform(crs, "EPSG:4326", [pixel.x.item()], [pixel.y.item()])
    except (RasterioError, CPLE_BaseError, ValueError):
        return None
    if not np.isfinite([lats[0], lons[0]]).all():
        return None
    return (lats[0], lons[0]), values


def _msi_l2a_calibration(metadata, bands):
    """Read original SAFE radiometric metadata without assuming a modern offset."""
    from math import isfinite
    from xml.etree import ElementTree

    # SAFE metadata is UTF-8. Disallow DTD declarations and entities before
    # parsing; SAFE radiometric metadata never requires either.
    xml = metadata.read_text(encoding="utf-8-sig")
    if "<!DOCTYPE" in xml or "<!ENTITY" in xml:
        raise ValueError(
            "DTD declarations and entities are not allowed in SAFE metadata."
        )
    root = ElementTree.fromstring(xml)  # nosec B314
    for node in root.iter():
        node.tag = node.tag.rsplit("}", 1)[-1]
    quant_text = root.findtext(".//BOA_QUANTIFICATION_VALUE")
    baseline = root.findtext(".//PROCESSING_BASELINE")
    try:
        quant = float(quant_text)
        baseline_number = float(baseline)
    except (TypeError, ValueError) as error:
        raise ValueError(
            "SAFE must describe BOA quantification and processing baseline."
        ) from error
    if not isfinite(quant) or quant <= 0 or not isfinite(baseline_number):
        raise ValueError("Invalid SAFE BOA quantification or processing baseline.")

    offsets = {}
    for node in root.findall(".//BOA_ADD_OFFSET"):
        try:
            index = int(node.attrib["band_id"])
            if index < 0:
                raise IndexError
            band = _MSI_BAND_IDS[index]
            offset = float(node.text)
            if not isfinite(offset) or band in offsets:
                raise ValueError
        except (KeyError, IndexError, TypeError, ValueError) as error:
            raise ValueError(
                "Invalid or duplicate BOA_ADD_OFFSET in SAFE metadata."
            ) from error
        offsets[band] = offset
    if (offsets or baseline_number >= 4.0) and any(b not in offsets for b in bands):
        raise ValueError("SAFE metadata is missing BOA_ADD_OFFSET for requested bands.")

    special_values = {0, 65535}
    for node in root.findall(".//Special_Values"):
        label = node.findtext("SPECIAL_VALUE_TEXT", "").upper()
        if label in {"NODATA", "NO_DATA", "SATURATED", "SATURATION"}:
            try:
                special_values.add(int(node.findtext("SPECIAL_VALUE_INDEX")))
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid SPECIAL_VALUE_INDEX for {label} in SAFE metadata."
                ) from error
    return quant, {b: offsets.get(b, 0.0) for b in bands}, baseline, special_values


class _NativeBand:
    """Backend-neutral view of one native SAFE JPEG2000 band.

    Args:
        path: Path to the band's JPEG2000 file.
        count: Number of bands in the file.
        dtype: NumPy dtype name of the stored samples.
        scale: Declared band scale factor.
        offset: Declared band offset.
        crs: CRS as an authority string such as ``"EPSG:32610"``, or WKT.
        crs_wkt: CRS as WKT.
        transform: GDAL geotransform ``(x0, dx, rx, y0, ry, dy)``.
        width: Raster width in pixels.
        height: Raster height in pixels.
        reader: Callable ``reader(col_off, row_off, width, height)`` that
            returns ``(dn, valid)`` arrays for that window.
    """

    def __init__(
        self,
        path,
        count,
        dtype,
        scale,
        offset,
        crs,
        crs_wkt,
        transform,
        width,
        height,
        reader,
    ):
        """Store the band description and its window reader."""
        self.path = path
        self.count = count
        self.dtype = dtype
        self.scale = scale
        self.offset = offset
        self.crs = crs
        self.crs_wkt = crs_wkt
        self.transform = tuple(float(v) for v in transform)
        self.width = width
        self.height = height
        self.read = reader


@contextmanager
def _open_band_legacy(path):
    """Open a native band with rasterio.

    Args:
        path: Path to the band's JPEG2000 file.

    Yields:
        _NativeBand: The band description and window reader.
    """
    try:
        import rasterio
    except ImportError as error:
        raise ImportError(
            "The legacy backend reads SAFE JPEG2000 files with rasterio "
            "(hypercoast[legacy])."
        ) from error
    from rasterio.windows import Window

    with rasterio.open(path) as src:

        def reader(col_off, row_off, width, height):
            """Read raw DNs and the dataset mask for one window."""
            window = Window(col_off, row_off, width, height)
            dn = src.read(1, window=window)
            # read_masks covers declared nodata and internal or sidecar masks.
            valid = src.read_masks(1, window=window) > 0
            return dn, valid

        crs = src.crs
        yield _NativeBand(
            path,
            src.count,
            src.dtypes[0],
            src.scales[0],
            src.offsets[0],
            None if crs is None else crs.to_string(),
            None if crs is None else crs.to_wkt(),
            src.transform.to_gdal(),
            src.width,
            src.height,
            reader,
        )


@contextmanager
def _open_band_terrio(path):
    """Open a native band with terrio.

    Args:
        path: Path to the band's JPEG2000 file.

    Yields:
        _NativeBand: The band description and window reader.
    """
    import terrio

    # terrio rasters hold no file handle that needs closing.
    src = terrio.open_raster(str(path), lazy=True)
    meta = (src.band_metadata or [{}])[0]
    scale, offset = meta.get("scale"), meta.get("offset")

    def reader(col_off, row_off, width, height):
        """Read raw DNs and the dataset mask for one window."""
        window = (col_off, row_off, width, height)
        dn = src.read(1, window=window)
        mask = src.read_mask(window=window)
        if mask is not None:
            # As in GDAL, an explicit dataset mask takes precedence over nodata.
            return dn, np.asarray(mask) > 0
        valid = np.ones(dn.shape, dtype=bool)
        if src.nodata is not None:
            valid &= dn != src.nodata
        return dn, valid

    yield _NativeBand(
        path,
        src.count,
        src.dtype,
        1.0 if scale is None else float(scale),
        0.0 if offset is None else float(offset),
        src.crs,
        src.crs_wkt,
        src.transform,
        src.width,
        src.height,
        reader,
    )


def _terrio_reports_scale():
    """Return whether the installed terrio reports band scale and offset.

    terrio reports declared band scale and offset from 0.12.0 on. Older
    releases would let calibrated (non-raw) bands pass the raw-DN check.

    Returns:
        bool: True for terrio 0.12.0 or newer.
    """
    import re
    from importlib.metadata import version

    numbers = [int(n) for n in re.findall(r"\d+", version("terrio"))[:2]]
    return tuple(numbers + [0] * (2 - len(numbers))) >= (0, 12)


def _transform_bounds(bounds, crs, backend):
    """Transform a WGS84 box to ``crs`` by densifying its edges.

    Both backends transform the same 21 points per edge, so they produce the
    same projected box.

    Args:
        bounds: WGS84 ``(west, south, east, north)``.
        crs: Destination CRS string or WKT.
        backend: ``"terrio"`` or ``"legacy"``.

    Returns:
        tuple: ``(min_x, min_y, max_x, max_y)`` in ``crs`` units.
    """
    west, south, east, north = bounds
    steps = np.linspace(0.0, 1.0, 21)
    xs = np.concatenate(
        [
            west + (east - west) * steps,
            np.full(21, east),
            east - (east - west) * steps,
            np.full(21, west),
        ]
    )
    ys = np.concatenate(
        [
            np.full(21, south),
            south + (north - south) * steps,
            np.full(21, north),
            north - (north - south) * steps,
        ]
    )
    if backend == "terrio":
        import terrio

        px, py = terrio.transform_points(xs, ys, "EPSG:4326", crs)
    else:
        from rasterio.warp import transform

        px, py = transform("EPSG:4326", crs, xs.tolist(), ys.tolist())
    px, py = np.asarray(px, dtype=float), np.asarray(py, dtype=float)
    if not (np.isfinite(px).all() and np.isfinite(py).all()):
        raise ValueError("bounds cannot be transformed to the raster CRS.")
    return float(px.min()), float(py.min()), float(px.max()), float(py.max())


def _covering_window(box, origin, resolution, width, height):
    """Snap a projected box outward to the pixel edges of a north-up grid.

    Args:
        box: Projected ``(min_x, min_y, max_x, max_y)``.
        origin: Grid ``(x0, y0)`` of the upper-left corner.
        resolution: Square pixel size.
        width: Grid width in pixels.
        height: Grid height in pixels.

    Returns:
        tuple: ``(col_off, row_off, width, height)`` in pixels.

    Raises:
        ValueError: If the box does not intersect the grid.
    """
    min_x, min_y, max_x, max_y = box
    x0, y0 = origin
    left = max(0, floor((min_x - x0) / resolution))
    right = min(width, ceil((max_x - x0) / resolution))
    top = max(0, floor((y0 - max_y) / resolution))
    bottom = min(height, ceil((y0 - min_y) / resolution))
    if right <= left or bottom <= top:
        raise ValueError("Requested bounds do not intersect the SAFE granule.")
    return left, top, right - left, bottom - top


def _nearest_indices(offset, size, target, native):
    """Map target pixel centers to native pixel indices on a shared origin.

    Pure integer arithmetic, so upsampling repeats each native sample and
    downsampling picks the native pixel under each target pixel center.

    Args:
        offset: First target pixel index along the axis.
        size: Number of target pixels.
        target: Target pixel size in meters.
        native: Native pixel size in meters.

    Returns:
        numpy.ndarray: Native pixel indices, one per target pixel.
    """
    centers = 2 * (offset + np.arange(size, dtype=np.int64)) + 1
    return (centers * target) // (2 * native)


def _select_granule(root, granule):
    """Return the single granule directory to read.

    Args:
        root: SAFE directory.
        granule: Exact granule directory name, or None.

    Returns:
        pathlib.Path: The granule directory.

    Raises:
        FileNotFoundError: If the SAFE has no granule with image data.
        ValueError: If ``granule`` does not match or is needed to choose one.
    """
    available = sorted(
        p.name for p in (root / "GRANULE").glob("*") if (p / "IMG_DATA").is_dir()
    )
    if not available:
        raise FileNotFoundError(f"No granule with IMG_DATA under {root / 'GRANULE'}")
    if granule is None:
        if len(available) != 1:
            raise ValueError(
                f"The SAFE has several granules; pass granule= one of {available}."
            )
        return root / "GRANULE" / available[0]
    if granule not in available:
        raise ValueError(f"Granule {granule!r} not found; available: {available}.")
    return root / "GRANULE" / granule


def read_msi_l2a(
    safe: str | Path,
    bands: list[str] | tuple[str, ...] | str = ("B02", "B03", "B04", "B08"),
    *,
    granule: str | None = None,
    target_resolution: int | None = None,
    bounds: tuple[float, float, float, float] | None = None,
    backend: str | None = None,
):
    """Read calibrated surface reflectance from an extracted Sentinel-2 L2A SAFE.

    Values are dimensionless BOA reflectance, not ACOLITE water-leaving Rrs.
    Apply the original SAFE formula (DN + band offset) / quantification value
    exactly once. Special values become NaN; valid negative BOA values are kept.
    The reader eagerly loads the selected bands and does not mask clouds or
    land or read harmonized COGs.

    Args:
        safe: Extracted L2A .SAFE directory containing MTD_MSIL2A.xml.
        bands: Native MSI band names, for example B02, B08 or B8A. B08 is a
            10 m band; B8A is a separate 20 m band. B10 is not in L2A.
        granule: Exact granule directory name if the SAFE has multiple tiles.
        target_resolution: Explicit common output pixel size (10, 20 or
            60 m). By default mixed native grids are rejected. If supplied,
            nearest-neighbor regridding preserves source samples and does
            not add spatial detail to coarser bands.
        bounds: Optional WGS84 bounding box (west, south, east, north).
            Reads only the intersecting granule portion, snapped outwards
            to the selected grid's pixel edges. Dateline-crossing bounds
            are not supported.
        backend: ``"terrio"`` or ``"legacy"`` (rasterio). Defaults to the
            active HyperCoast I/O backend (see ``set_io_backend``).

    Returns:
        xarray.Dataset: Float32 bands with projected meter x/y pixel-center
        coordinates, CRS and affine transform, and per-band native resolution
        and calibration provenance. Invalid pixels are NaN.

    Raises:
        FileNotFoundError: If original SAFE metadata, a granule or a requested
            native band is missing.
        ValueError: If calibration, granule selection, or grids are ambiguous.
    """
    import xarray as xr

    from .io_backend import resolve_backend

    if bounds is not None:
        if len(bounds) != 4 or not np.isfinite(bounds).all():
            raise ValueError("bounds must be a finite WGS84 west/south/east/north box.")
        west, south, east, north = bounds
        if not (-180 <= west < east <= 180 and -90 <= south < north <= 90):
            raise ValueError("bounds must be a WGS84 west/south/east/north box.")

    root = Path(safe).expanduser()
    metadata = root / "MTD_MSIL2A.xml"
    if not metadata.is_file():
        raise FileNotFoundError(f"Expected original Level-2A SAFE metadata: {metadata}")
    bands = (bands,) if isinstance(bands, str) else tuple(bands)
    if (
        not bands
        or len(set(bands)) != len(bands)
        or any(band not in _MSI_L2A_RESOLUTION for band in bands)
    ):
        raise ValueError(
            "Choose distinct native Sentinel-2 L2A bands (B08 and B8A are separate)."
        )
    resolutions = {_MSI_L2A_RESOLUTION[b] for b in bands}
    if target_resolution is None:
        if len(resolutions) != 1:
            raise ValueError(
                "Mixed native resolutions require an explicit target_resolution."
            )
        target_resolution = resolutions.pop()
    if (
        not isinstance(target_resolution, (int, np.integer))
        or isinstance(target_resolution, (bool, np.bool_))
        or target_resolution not in (10, 20, 60)
    ):
        raise ValueError("target_resolution must be the integer 10, 20 or 60 meters.")
    target_resolution = int(target_resolution)
    backend = resolve_backend(backend)
    if backend == "terrio" and not _terrio_reports_scale():
        raise ImportError(
            "Reading SAFE bands with the terrio backend requires terrio>=0.12.0; "
            "upgrade terrio or pass backend='legacy'."
        )
    open_band = _open_band_terrio if backend == "terrio" else _open_band_legacy
    tile = _select_granule(root, granule)
    quant, offsets, baseline, special = _msi_l2a_calibration(metadata, bands)
    special = np.array(sorted(special))

    values = {}
    crs = crs_wkt = footprint = None
    col_off = row_off = 0
    shape = None
    for band in bands:
        native = _MSI_L2A_RESOLUTION[band]
        folder = tile / "IMG_DATA" / f"R{native}m"
        assets = sorted(folder.glob(f"*_{band}_{native}m.jp2"))
        if not assets:
            raise FileNotFoundError(f"Missing native {band} ({native} m) in {folder}")
        if len(assets) != 1:
            raise ValueError(f"Multiple candidate native files for {band} in {folder}")
        with open_band(assets[0]) as src:
            x0, dx, rx, y0, ry, dy = src.transform
            if (
                src.count != 1
                or not np.issubdtype(np.dtype(src.dtype), np.unsignedinteger)
                or src.scale != 1.0
                or src.offset != 0.0
                or src.crs_wkt is None
                or not src.crs_wkt.lstrip().startswith(("PROJCS", "PROJCRS"))
                or (dx, rx, ry, dy) != (native, 0, 0, -native)
            ):
                raise ValueError(
                    f"Expected raw unsigned DNs on the native {native} m grid: {assets[0]}"
                )
            band_footprint = (x0, y0, src.width * native, src.height * native)
            if footprint is None:
                crs, crs_wkt, footprint = src.crs, src.crs_wkt, band_footprint
                ny, rem_y = divmod(src.height * native, target_resolution)
                nx, rem_x = divmod(src.width * native, target_resolution)
                if rem_x or rem_y:
                    raise ValueError(
                        "The native footprint is not divisible by target_resolution."
                    )
                shape = (int(ny), int(nx))
                if bounds is not None:
                    box = _transform_bounds(bounds, crs_wkt, backend)
                    col_off, row_off, width, height = _covering_window(
                        box, (x0, y0), target_resolution, shape[1], shape[0]
                    )
                    shape = (height, width)
            elif src.crs_wkt != crs_wkt or band_footprint != footprint:
                raise ValueError(
                    "SAFE bands must have the same CRS and tile footprint."
                )
            rows = _nearest_indices(row_off, shape[0], target_resolution, native)
            cols = _nearest_indices(col_off, shape[1], target_resolution, native)
            r0, c0 = int(rows[0]), int(cols[0])
            dn, valid = src.read(c0, r0, int(cols[-1]) - c0 + 1, int(rows[-1]) - r0 + 1)
            index = np.ix_(rows - r0, cols - c0)
            dn, valid = dn[index], valid[index]
            valid &= ~np.isin(dn, special)
            reflectance = (dn.astype(np.float32) + np.float32(offsets[band])) / (
                np.float32(quant)
            )
            reflectance[~valid] = np.nan
        values[band] = (
            ("y", "x"),
            reflectance.astype(np.float32, copy=False),
            {
                "units": "1",
                "long_name": f"{band} surface reflectance",
                "native_resolution_m": native,
                "safe_boa_dn_offset": offsets[band],
                "safe_boa_quantification_value": quant,
                "grid_mapping": "spatial_ref",
            },
        )

    x0 = footprint[0] + col_off * target_resolution
    y0 = footprint[1] - row_off * target_resolution
    transform = (x0, float(target_resolution), 0.0, y0, 0.0, -float(target_resolution))
    dataset = xr.Dataset(
        values,
        coords={
            "x": (
                "x",
                x0 + (np.arange(shape[1]) + 0.5) * target_resolution,
                {"standard_name": "projection_x_coordinate", "units": "m"},
            ),
            "y": (
                "y",
                y0 - (np.arange(shape[0]) + 0.5) * target_resolution,
                {"standard_name": "projection_y_coordinate", "units": "m"},
            ),
            "spatial_ref": (
                (),
                0,
                {
                    "spatial_ref": crs_wkt,
                    "crs_wkt": crs_wkt,
                    "GeoTransform": " ".join(map(str, transform)),
                },
            ),
        },
        attrs={
            "source_product": root.name,
            "granule": tile.name,
            "processing_baseline": baseline,
            "crs": crs,
            # Affine order (a, b, c, d, e, f), as rasterio's Affine reports it.
            "transform": (
                transform[1],
                transform[2],
                transform[0],
                transform[4],
                transform[5],
                transform[3],
            ),
            "resolution_m": target_resolution,
            "resampling": (
                "nearest"
                if any(_MSI_L2A_RESOLUTION[b] != target_resolution for b in bands)
                else "native"
            ),
            "reflectance": "bottom-of-atmosphere surface reflectance (not Rrs)",
            "io_backend": backend,
        },
    )
    for band in bands:
        dataset[band].encoding["_FillValue"] = np.float32(np.nan)
    return dataset
