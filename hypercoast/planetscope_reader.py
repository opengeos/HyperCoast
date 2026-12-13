# SPDX-FileCopyrightText: 2026 Bingqing Liu
#
# SPDX-License-Identifier: MIT

"""Read a paired PlanetScope ortho surface reflectance and UDM2 scene."""

from math import ceil, floor, isfinite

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


def read_planetscope_sr(reflectance, udm2, *, mask="clear", bounds=None):
    """Read PlanetScope PSScene surface reflectance without resampling.

    Divide raster DN by 10,000, as specified in the Planet PSScene product
    specification. Both source rasters must have the same CRS and grid.

    This reader uses rasterio directly and does not follow the HyperCoast
    I/O backend setting yet; a terrio path is tracked in
    https://github.com/opengeos/HyperCoast/issues/337. Sensor NoData comes
    from the SR file's nodata tag (0 in Planet deliveries); a file without
    one treats every pixel as observed apart from UDM2 blackfill. A pixel
    is unobserved when any SR band is NoData, since Planet fills whole
    pixels, so a 0 DN in a single band masks all eight bands.

    Args:
        reflectance: Original 8-band PSScene Ortho Analytic SR GeoTIFF.
        udm2: The matching 8-band UDM2 or UDM2.1 GeoTIFF.
        mask: "clear" (default) masks non-clear UDM2 classes and all unusable
            flags. "observed" masks only sensor NoData and UDM2 blackfill.
        bounds: Optional WGS84 bounding box (west, south, east, north).
            Read only intersecting native pixels, snapped outward without
            resampling. None reads the full scene.

    Returns:
        An xarray Dataset with reflectance (band, y, x), observed and clear
        masks, UDM2 confidence, unusable flags and native CRS/affine metadata.
    """
    if mask not in ("clear", "observed"):
        raise ValueError("mask must be 'clear' or 'observed'.")
    import numpy as np
    import rasterio
    import xarray as xr
    from rasterio.warp import transform_bounds
    from rasterio.windows import Window

    with rasterio.open(reflectance) as sr, rasterio.open(udm2) as quality:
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
            or quality.shape != sr.shape
            or quality.transform != sr.transform
        ):
            raise ValueError(
                "PlanetScope SR and UDM2 must have the same georeferenced grid."
            )
        transform = sr.transform
        if (
            transform.is_identity
            or transform.b != 0
            or transform.d != 0
            or transform.a <= 0
            or transform.e >= 0
        ):
            raise ValueError(
                "Expected a rectilinear, georeferenced PlanetScope ortho grid."
            )
        wkt = sr.crs.to_wkt()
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
            extent = transform_bounds("EPSG:4326", sr.crs, west, south, east, north)
            crop = sr.window(*extent)
            col0 = max(0, floor(crop.col_off))
            row0 = max(0, floor(crop.row_off))
            col1 = min(width, ceil(crop.col_off + crop.width))
            row1 = min(height, ceil(crop.row_off + crop.height))
            if col1 <= col0 or row1 <= row0:
                raise ValueError(
                    "The WGS84 bounds do not intersect the PlanetScope scene."
                )
            width, height = col1 - col0, row1 - row0
            window = Window(col0, row0, width, height)
            transform = sr.window_transform(window)
        flags = quality.read(8, window=window)
        observed = (sr.read_masks(window=window) != 0).all(axis=0) & ((flags & 1) == 0)
        clear = observed & (quality.read(1, window=window) == 1) & (flags == 0)
        data = sr.read(out_dtype="float32", window=window)
        data /= 10000.0
        data[:, ~(clear if mask == "clear" else observed)] = np.nan
        x = transform.c + (np.arange(width) + 0.5) * transform.a
        y = transform.f + (np.arange(height) + 0.5) * transform.e
        confidence = quality.read(7, window=window)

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
                    "GeoTransform": " ".join(map(str, transform.to_gdal())),
                },
            ),
        },
        attrs={"crs": wkt, "transform": tuple(transform)[:6], "mask_mode": mask},
    )
