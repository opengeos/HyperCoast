# SPDX-FileCopyrightText: 2026 Bingqing Liu
#
# SPDX-License-Identifier: MIT

"""Read original Sentinel-2 MSI Level-2A SAFE surface reflectance."""

from pathlib import Path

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


def read_msi_l2a(
    safe: str | Path,
    bands: list[str] | tuple[str, ...] | str = ("B02", "B03", "B04", "B08"),
    *,
    granule: str | None = None,
    target_resolution: int | None = None,
    bounds: tuple[float, float, float, float] | None = None,
):
    """Read calibrated surface reflectance from an extracted Sentinel-2 L2A SAFE.

    Values are dimensionless BOA reflectance, not ACOLITE water-leaving Rrs.
    Apply the original SAFE formula (DN + band offset) / quantification value
    exactly once. Special values become NaN; valid negative BOA values are kept.
    This reader requires rasterio (hypercoast[legacy]), eagerly loads the
    selected bands, and does not mask clouds or land or read harmonized COGs.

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

    Returns:
        xarray.Dataset: Float32 bands with projected meter x/y pixel-center
        coordinates, CRS and affine transform, and per-band native resolution
        and calibration provenance. Invalid pixels are NaN.

    Raises:
        FileNotFoundError: If original SAFE metadata or a requested native
            band is missing.
        ValueError: If calibration, granule selection, or grids are ambiguous.
    """
    from math import ceil, floor

    import numpy as np
    import xarray as xr

    try:
        import rasterio
    except ImportError as error:
        raise ImportError(
            "Reading native SAFE JPEG2000 files requires rasterio (hypercoast[legacy])."
        ) from error
    from rasterio.enums import Resampling
    from rasterio.transform import Affine, array_bounds
    from rasterio.warp import reproject, transform_bounds
    from rasterio.windows import Window, from_bounds

    def covering_window(box, transform, width, height):
        """Snap a projected box outward to valid pixel edges."""
        window = from_bounds(*box, transform=transform)
        left = max(0, floor(window.col_off))
        top = max(0, floor(window.row_off))
        right = min(width, ceil(window.col_off + window.width))
        bottom = min(height, ceil(window.row_off + window.height))
        if right <= left or bottom <= top:
            raise ValueError("Requested bounds do not intersect the SAFE granule.")
        return Window(left, top, right - left, bottom - top)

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
    candidates = [
        p
        for p in (root / "GRANULE").glob("*")
        if (p / "IMG_DATA").is_dir() and (granule is None or p.name == granule)
    ]
    if len(candidates) != 1:
        raise ValueError("Select one SAFE granule by its exact directory name.")
    tile = candidates[0]
    quant, offsets, baseline, special = _msi_l2a_calibration(metadata, bands)
    values = {}
    transform = crs = footprint = shape = output_bounds = None
    for band in bands:
        native = _MSI_L2A_RESOLUTION[band]
        folder = tile / "IMG_DATA" / f"R{native}m"
        assets = list(folder.glob(f"*_{band}_{native}m.jp2"))
        if not assets:
            raise FileNotFoundError(f"Missing native {band} ({native} m) in {folder}")
        if len(assets) != 1:
            raise ValueError(f"Multiple candidate native files for {band} in {folder}")
        with rasterio.open(assets[0]) as src:
            a = src.transform
            if (
                src.count != 1
                or not np.issubdtype(src.dtypes[0], np.unsignedinteger)
                or src.scales != (1.0,)
                or src.offsets != (0.0,)
                or src.crs is None
                or not src.crs.is_projected
                or (a.a, a.b, a.d, a.e) != (native, 0, 0, -native)
            ):
                raise ValueError(
                    f"Expected raw unsigned DNs on the native {native} m grid: {assets[0]}"
                )
            if transform is None:
                crs = src.crs
                footprint = tuple(src.bounds)
                ny, dy = divmod(src.height * native, target_resolution)
                nx, dx = divmod(src.width * native, target_resolution)
                if dx or dy:
                    raise ValueError(
                        "The native footprint is not divisible by target_resolution."
                    )
                shape = (int(ny), int(nx))
                transform = Affine(
                    target_resolution, 0, a.c, 0, -target_resolution, a.f
                )
                if bounds is not None:
                    local_bounds = transform_bounds("EPSG:4326", crs, *bounds)
                    window = covering_window(
                        local_bounds, transform, shape[1], shape[0]
                    )
                    transform *= Affine.translation(window.col_off, window.row_off)
                    shape = (window.height, window.width)
                    output_bounds = array_bounds(*shape, transform)
            elif src.crs != crs or tuple(src.bounds) != footprint:
                raise ValueError(
                    "SAFE bands must have the same CRS and tile footprint."
                )
            window = (
                covering_window(output_bounds, a, src.width, src.height)
                if output_bounds is not None
                else None
            )
            dn = src.read(1, window=window, masked=True)
            if window is not None:
                a = src.window_transform(window)
            valid = ~np.ma.getmaskarray(dn) & ~np.isin(dn.data, tuple(special))
            reflectance = (dn.data.astype(np.float32) + offsets[band]) / quant
            reflectance[~valid] = np.nan
            if a != transform:
                aligned = np.full(shape, np.nan, dtype=np.float32)
                reproject(
                    reflectance,
                    aligned,
                    src_transform=a,
                    src_crs=crs,
                    src_nodata=np.nan,
                    dst_transform=transform,
                    dst_crs=crs,
                    dst_nodata=np.nan,
                    resampling=Resampling.nearest,
                )
                reflectance = aligned
        values[band] = (
            ("y", "x"),
            reflectance,
            {
                "units": "1",
                "long_name": f"{band} surface reflectance",
                "native_resolution_m": native,
                "safe_boa_dn_offset": offsets[band],
                "safe_boa_quantification_value": quant,
                "grid_mapping": "spatial_ref",
            },
        )

    dataset = xr.Dataset(
        values,
        coords={
            "x": (
                "x",
                transform.c + (np.arange(shape[1]) + 0.5) * transform.a,
                {"standard_name": "projection_x_coordinate", "units": "m"},
            ),
            "y": (
                "y",
                transform.f + (np.arange(shape[0]) + 0.5) * transform.e,
                {"standard_name": "projection_y_coordinate", "units": "m"},
            ),
            "spatial_ref": (
                (),
                0,
                {
                    "spatial_ref": crs.to_wkt(),
                    "crs_wkt": crs.to_wkt(),
                    "GeoTransform": " ".join(map(str, transform.to_gdal())),
                },
            ),
        },
        attrs={
            "source_product": root.name,
            "granule": tile.name,
            "processing_baseline": baseline,
            "crs": crs.to_string(),
            "transform": tuple(transform)[:6],
            "resolution_m": target_resolution,
            "resampling": (
                "nearest"
                if any(_MSI_L2A_RESOLUTION[b] != target_resolution for b in bands)
                else "native"
            ),
            "reflectance": "bottom-of-atmosphere surface reflectance (not Rrs)",
        },
    )
    for band in bands:
        dataset[band].encoding["_FillValue"] = np.float32(np.nan)
    return dataset
