# SPDX-FileCopyrightText: 2026 Bingqing Liu
#
# SPDX-License-Identifier: MIT

"""Read a paired PlanetScope ortho surface reflectance and UDM2 scene."""

from contextlib import contextmanager
from math import ceil, floor, isfinite

import numpy as np

_BANDS = (
    "coastal_blue",
    "blue",
    "green_i",
    "green",
    "yellow",
    "red",
    "red_edge",
    "nir",
)


class _Scene:
    """Backend-neutral view of one GeoTIFF.

    Attributes:
        driver: GDAL-style driver name, such as ``"GTiff"``.
        count: Number of bands.
        dtypes: NumPy dtype name of every band.
        crs: Value compared to test that two files share a CRS.
        crs_wkt: CRS as WKT, or None without a CRS.
        transform: GDAL geotransform ``(c, a, b, f, d, e)``.
        width: Width in pixels.
        height: Height in pixels.
        read: ``read(bands, window)`` returning raw values; ``bands`` is an
            int, a list of 1-based bands or None for all.
        valid: ``valid(window, data)`` returning a ``(rows, cols)`` boolean
            array that is True where every band holds data; ``data`` is the
            window's raw values from ``read(None, window)``.
    """

    def __init__(
        self, driver, count, dtypes, crs, crs_wkt, transform, width, height, read, valid
    ):
        """Store the scene description and its readers.

        Args:
            driver: Driver name.
            count: Number of bands.
            dtypes: Band dtype names.
            crs: CRS comparison key.
            crs_wkt: CRS WKT or None.
            transform: GDAL geotransform.
            width: Width in pixels.
            height: Height in pixels.
            read: Window reader for raw band values.
            valid: Window reader for all-band validity.
        """
        self.driver = driver
        self.count = count
        self.dtypes = list(dtypes)
        self.crs = crs
        self.crs_wkt = crs_wkt
        self.transform = tuple(float(v) for v in transform)
        self.width = width
        self.height = height
        self.read = read
        self.valid = valid


@contextmanager
def _open_legacy(path):
    """Open a GeoTIFF with rasterio.

    Args:
        path: Path to the GeoTIFF.

    Yields:
        _Scene: The scene description and readers.
    """
    try:
        import rasterio
    except ImportError as error:
        raise ImportError(
            "The legacy backend reads PlanetScope GeoTIFFs with rasterio "
            "(hypercoast[legacy])."
        ) from error
    from rasterio.windows import Window

    with rasterio.open(path) as src:

        def _window(window):
            return None if window is None else Window(*window)

        def read(bands, window):
            """Read raw band values for one window."""
            return src.read(bands, window=_window(window))

        def valid(window, data):
            """Return pixels valid in every band (nodata and internal masks)."""
            return (src.read_masks(window=_window(window)) != 0).all(axis=0)

        crs = src.crs
        yield _Scene(
            src.driver,
            src.count,
            src.dtypes,
            crs,
            None if not crs else crs.to_wkt(),
            src.transform.to_gdal(),
            src.width,
            src.height,
            read,
            valid,
        )


@contextmanager
def _open_terrio(path):
    """Open a GeoTIFF with terrio.

    Args:
        path: Path to the GeoTIFF.

    Yields:
        _Scene: The scene description and readers.
    """
    try:
        import terrio
    except ImportError as error:
        raise ImportError(
            "The terrio backend needs terrio (pip install 'terrio>=0.11.0'); "
            "pass backend='legacy' to read with rasterio."
        ) from error

    # terrio rasters hold no file handle that needs closing.
    src = terrio.open_raster(str(path), lazy=True)
    per_band = list(src.band_nodata or [])
    if len(per_band) != src.count:
        per_band = [src.nodata] * src.count

    def read(bands, window):
        """Read raw band values for one window."""
        return src.read(bands, window=window)

    def valid(window, data):
        """Return pixels valid in every band, like rasterio's read_masks."""
        mask = src.read_mask(window=window)
        if mask is not None:
            # As in GDAL, an explicit dataset mask takes precedence over nodata.
            return np.asarray(mask) > 0
        ok = np.ones(data.shape[1:], dtype=bool)
        for band, nodata in zip(data, per_band):
            if nodata is not None:
                ok &= band != nodata
        return ok

    yield _Scene(
        src.driver,
        src.count,
        [str(np.dtype(src.dtype))] * src.count,
        src.crs_wkt,
        src.crs_wkt,
        src.transform,
        src.width,
        src.height,
        read,
        valid,
    )


def read_planetscope_sr(reflectance, udm2, *, mask="clear", bounds=None, backend=None):
    """Read PlanetScope PSScene surface reflectance without resampling.

    Divide raster DN by 10,000, as specified in the Planet PSScene product
    specification. Both source rasters must have the same CRS and grid.

    Sensor NoData comes from the SR file's nodata tag (0 in Planet
    deliveries) and any internal mask; a file without either treats every
    pixel as observed apart from UDM2 blackfill. A pixel is unobserved when
    any SR band is NoData, since Planet fills whole pixels, so a 0 DN in a
    single band masks all eight bands.

    Args:
        reflectance: Original 8-band PSScene Ortho Analytic SR GeoTIFF.
        udm2: The matching 8-band UDM2 or UDM2.1 GeoTIFF.
        mask: "clear" (default) masks non-clear UDM2 classes and all unusable
            flags. "observed" masks only sensor NoData and UDM2 blackfill.
        bounds: Optional WGS84 bounding box (west, south, east, north).
            Read only intersecting native pixels, snapped outward without
            resampling. None reads the full scene.
        backend: ``"terrio"`` or ``"legacy"`` (rasterio). Defaults to the
            active HyperCoast I/O backend (see ``set_io_backend``).

    Returns:
        An xarray Dataset with reflectance (band, y, x), observed and clear
        masks, UDM2 confidence, unusable flags and native CRS/affine metadata.

    Raises:
        ValueError: If the inputs are not matching 8-band GeoTIFFs on one
            north-up grid, or the bounds are invalid or miss the scene.
        ImportError: If the selected backend is not installed.
    """
    if mask not in ("clear", "observed"):
        raise ValueError("mask must be 'clear' or 'observed'.")
    import xarray as xr

    from .io_backend import resolve_backend
    from .msi_l2a import _transform_bounds

    backend = resolve_backend(backend)
    open_scene = _open_terrio if backend == "terrio" else _open_legacy

    with open_scene(reflectance) as sr, open_scene(udm2) as quality:
        if sr.driver != "GTiff" or quality.driver != "GTiff":
            raise ValueError("PlanetScope SR and UDM2 must be GeoTIFFs.")
        if sr.count != len(_BANDS) or quality.count != 8:
            raise ValueError("Expected 8 SR bands and 8 UDM2 bands.")
        if any(np.dtype(dtype).kind not in "iu" for dtype in sr.dtypes):
            raise ValueError(
                "Expected original integer-encoded PlanetScope reflectance."
            )
        if (
            not sr.crs
            or quality.crs != sr.crs
            or (quality.width, quality.height) != (sr.width, sr.height)
            or quality.transform != sr.transform
        ):
            raise ValueError(
                "PlanetScope SR and UDM2 must have the same georeferenced grid."
            )
        c, a, b, f, d, e = sr.transform
        if (a, b, c, d, e, f) == (1, 0, 0, 0, 1, 0) or b or d or a <= 0 or e >= 0:
            raise ValueError(
                "Expected a rectilinear, georeferenced PlanetScope ortho grid."
            )
        wkt = sr.crs_wkt
        window = None
        width, height = sr.width, sr.height
        if bounds is not None:
            try:
                west, south, east, north = map(float, bounds)
            except (TypeError, ValueError) as error:
                raise ValueError(
                    "Expected WGS84 bounds (west, south, east, north)."
                ) from error
            if not (
                all(map(isfinite, (west, south, east, north)))
                and -180 <= west < east <= 180
                and -90 <= south < north <= 90
            ):
                raise ValueError(
                    "Expected ordered WGS84 bounds (west, south, east, north)."
                )
            min_x, min_y, max_x, max_y = _transform_bounds(
                (west, south, east, north), wkt, backend
            )
            col0 = max(0, floor((min_x - c) / a))
            col1 = min(width, ceil((max_x - c) / a))
            row0 = max(0, floor((max_y - f) / e))
            row1 = min(height, ceil((min_y - f) / e))
            if col1 <= col0 or row1 <= row0:
                raise ValueError(
                    "The WGS84 bounds do not intersect the PlanetScope scene."
                )
            width, height = col1 - col0, row1 - row0
            window = (col0, row0, width, height)
            c, f = c + col0 * a, f + row0 * e
        flags = np.asarray(quality.read(8, window))
        raw = np.asarray(sr.read(None, window))
        observed = sr.valid(window, raw) & ((flags & 1) == 0)
        clear = observed & (np.asarray(quality.read(1, window)) == 1) & (flags == 0)
        data = raw.astype("float32")
        del raw
        data /= 10000.0
        data[:, ~(clear if mask == "clear" else observed)] = np.nan
        x = c + (np.arange(width) + 0.5) * a
        y = f + (np.arange(height) + 0.5) * e
        confidence = np.asarray(quality.read(7, window))
    gdal = (c, a, b, f, d, e)

    return xr.Dataset(
        data_vars={
            "reflectance": (
                ("band", "y", "x"),
                data,
                {
                    "long_name": "PlanetScope surface reflectance",
                    "units": "1",
                    "grid_mapping": "spatial_ref",
                },
            ),
            "observed": (("y", "x"), observed),
            "clear": (("y", "x"), clear),
            "udm2_confidence": (("y", "x"), confidence),
            "udm2_unusable": (("y", "x"), flags),
        },
        coords={
            "band": list(_BANDS),
            "x": x,
            "y": y,
            "spatial_ref": xr.Variable(
                (),
                0,
                {
                    "crs_wkt": wkt,
                    "spatial_ref": wkt,
                    "GeoTransform": " ".join(map(str, gdal)),
                },
            ),
        },
        attrs={
            "crs": wkt,
            "transform": (a, b, c, d, e, f),
            "mask_mode": mask,
            "io_backend": backend,
        },
    )
