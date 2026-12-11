# SPDX-FileCopyrightText: 2024-2026 Qiusheng Wu <giswqs@gmail.com>
#
# SPDX-License-Identifier: MIT

"""I/O backend abstraction and shared terrio helpers for HyperCoast.

Allows switching between the pure-Rust ``terrio`` backend (default when
``terrio>=0.11.0`` is installed) and the ``legacy`` Python/C stack
(``h5py``, ``h5netcdf``, ``netCDF4``, ``rasterio``, ``rioxarray``).
"""

from __future__ import annotations

import contextlib
import contextvars
import os
import sys
from pathlib import Path
from typing import Any, Iterator, Literal, Optional, Sequence, Tuple, Union

import numpy as np
import xarray as xr

BackendName = Literal["terrio", "legacy"]
VALID_BACKENDS: Tuple[str, ...] = ("terrio", "legacy")

_IO_BACKEND: Optional[str] = None
_TERRIO_XARRAY_REGISTERED = False
_PREFER_TERRIO_RASTER: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "hypercoast_prefer_terrio_raster", default=False
)


@contextlib.contextmanager
def prefer_terrio_raster() -> Iterator[None]:
    """Context manager forcing ``export_to_image(..., output=None)`` to return ``terrio.Raster``."""
    token = _PREFER_TERRIO_RASTER.set(True)
    try:
        yield
    finally:
        _PREFER_TERRIO_RASTER.reset(token)


def is_wasm() -> bool:
    """Return True when running inside a WebAssembly Python runtime (Pyodide/Emscripten)."""
    return sys.platform == "emscripten" or "pyodide" in sys.modules


def has_terrio() -> bool:
    """Return True when ``terrio`` with hyperspectral support is importable."""
    try:
        import terrio  # noqa: F401
        from terrio import hyperspectral as _hs  # noqa: F401

        return hasattr(_hs, "open_hyperspectral")
    except Exception:
        return False


def _env_backend() -> Optional[str]:
    """Read optional backend override from environment variables."""
    for key in ("HYPERCOAST_IO_BACKEND", "HYPERCOAST_BACKEND"):
        val = os.environ.get(key)
        if val and val.strip():
            return val.strip().lower()
    return None


def get_io_backend() -> str:
    """Return the active default I/O backend (``'terrio'`` or ``'legacy'``)."""
    if _IO_BACKEND is not None:
        return _IO_BACKEND
    env = _env_backend()
    if env is not None:
        if env not in VALID_BACKENDS:
            raise ValueError(
                f"Invalid HyperCoast I/O backend {env!r}. "
                f"Expected one of {VALID_BACKENDS}."
            )
        return env
    return "terrio" if has_terrio() else "legacy"


def set_io_backend(backend: Optional[str]) -> str:
    """Set the default I/O backend for HyperCoast readers and exporters.

    Args:
        backend: ``'terrio'``, ``'legacy'``, or ``None`` to reset to automatic
            detection (environment variable, else ``'terrio'`` when installed).

    Returns:
        str: The resulting active default backend.
    """
    global _IO_BACKEND
    if backend is None:
        _IO_BACKEND = None
        return get_io_backend()
    normalized = str(backend).strip().lower()
    if normalized not in VALID_BACKENDS:
        raise ValueError(
            f"Invalid HyperCoast I/O backend {backend!r}. "
            f"Expected one of {VALID_BACKENDS} or None."
        )
    if normalized == "terrio" and not has_terrio():
        raise ImportError(
            "The 'terrio' I/O backend requires terrio>=0.11.0 with hyperspectral "
            "support. Install it with: pip install 'terrio>=0.11.0'"
        )
    _IO_BACKEND = normalized
    return _IO_BACKEND


def resolve_backend(backend: Optional[str] = None) -> str:
    """Resolve an optional per-call ``backend`` argument to ``'terrio'`` or ``'legacy'``.

    Args:
        backend: Optional explicit backend override (``'terrio'`` or ``'legacy'``).

    Returns:
        str: Resolved backend name.
    """
    if backend is None:
        chosen = get_io_backend()
        if chosen == "terrio" and not has_terrio():
            if _IO_BACKEND == "terrio" or _env_backend() == "terrio":
                raise ImportError(
                    "The 'terrio' I/O backend requires terrio>=0.11.0. "
                    "Install it with: pip install 'terrio>=0.11.0'"
                )
            return "legacy"
        return chosen

    normalized = str(backend).strip().lower()
    if normalized not in VALID_BACKENDS:
        raise ValueError(
            f"Invalid HyperCoast I/O backend {backend!r}. "
            f"Expected one of {VALID_BACKENDS}."
        )
    if normalized == "terrio" and not has_terrio():
        raise ImportError(
            "The 'terrio' I/O backend requires terrio>=0.11.0 with hyperspectral "
            "support. Install it with: pip install 'terrio>=0.11.0'"
        )
    return normalized


def ensure_terrio_xarray() -> Any:
    """Import ``terrio.xarray`` and register ``.rio`` fallback when rioxarray is absent.

    Also ensures lazy ``terrio`` xarray ``BackendArray`` wrappers implement
    ``__deepcopy__`` so ``xarray`` operations such as ``.where()``, ``.align()``,
    and ``.copy(deep=True)`` work seamlessly without attempting to pickle Rust
    read-only handles.
    """
    global _TERRIO_XARRAY_REGISTERED
    import terrio.xarray as txr

    if not _TERRIO_XARRAY_REGISTERED:
        # Only registers `.rio` if rioxarray is not imported; leaves rioxarray intact.
        txr.register_rio_accessor(force=False)
        for mod_name, cls_name in (
            ("terrio.hyperspectral._xarray", "SpectralCubeBackendArray"),
            ("terrio.xarray._multidim", "_MultidimBackendArray"),
        ):
            try:
                mod = __import__(mod_name, fromlist=[cls_name])
                cls = getattr(mod, cls_name, None)
                if cls is not None and "__deepcopy__" not in cls.__dict__:
                    cls.__deepcopy__ = lambda self, memo: self  # type: ignore[method-assign]
            except Exception:
                pass
        _TERRIO_XARRAY_REGISTERED = True
    return txr


def format_crs(crs: Any) -> Optional[str]:
    """Normalize a CRS object or string into a canonical string (e.g. ``'EPSG:32610'``)."""
    if crs is None:
        return None
    if hasattr(crs, "to_epsg"):
        try:
            epsg = crs.to_epsg()
            if epsg is not None:
                return f"EPSG:{epsg}"
        except Exception:
            pass
    if hasattr(crs, "to_string"):
        try:
            s = crs.to_string()
            if s:
                return s
        except Exception:
            pass
    text = str(crs).strip()
    return text or None


def _spatial_dim_names(
    obj: Union[xr.Dataset, xr.DataArray],
) -> Tuple[Optional[str], Optional[str]]:
    """Return ``(x_dim, y_dim)`` for an xarray Dataset or DataArray."""
    dims = set(obj.dims)
    if "x" in dims and "y" in dims:
        return "x", "y"
    if "longitude" in dims and "latitude" in dims:
        return "longitude", "latitude"
    if "lon" in dims and "lat" in dims:
        return "lon", "lat"
    return None, None


def attach_spatial_metadata(
    obj: Union[xr.Dataset, xr.DataArray],
    *,
    crs: Any = None,
    geo_transform: Optional[Sequence[float]] = None,
    affine_transform: Any = None,
    x_dim: Optional[str] = None,
    y_dim: Optional[str] = None,
    set_crs_attr: bool = True,
) -> Union[xr.Dataset, xr.DataArray]:
    """Attach CF ``spatial_ref``, CRS, and affine transform in-place without deep copy.

    Uses ``.terrio`` when available (avoiding deep-copying lazy ``SpectralCube``
    arrays) and falls back to ``.rio`` when only ``rioxarray`` is installed.
    """
    if x_dim is None or y_dim is None:
        dx, dy = _spatial_dim_names(obj)
        x_dim = x_dim or dx
        y_dim = y_dim or dy

    affine = affine_transform
    if affine is None and geo_transform is not None:
        from affine import Affine

        gt = list(geo_transform)
        affine = Affine(gt[1], gt[2], gt[0], gt[4], gt[5], gt[3])

    accessor = None
    if has_terrio():
        ensure_terrio_xarray()
        accessor = obj.terrio
    elif hasattr(obj, "rio"):
        accessor = obj.rio

    if accessor is not None:
        if x_dim is not None and y_dim is not None:
            try:
                accessor.set_spatial_dims(x_dim=x_dim, y_dim=y_dim, inplace=True)
            except Exception:
                pass
        if crs is not None:
            try:
                accessor.write_crs(crs, inplace=True)
            except Exception:
                pass
        if affine is not None:
            try:
                accessor.write_transform(affine, inplace=True)
            except Exception:
                pass

    if set_crs_attr and crs is not None:
        crs_str = None
        if accessor is not None:
            try:
                crs_str = format_crs(accessor.crs)
            except Exception:
                crs_str = None
        obj.attrs["crs"] = crs_str or format_crs(crs) or str(crs)

    return obj


def cube_to_xarray(
    cube: Any,
    *,
    dims: Literal["yxw", "wyx"] = "yxw",
    lazy: bool = True,
    include_elevation: bool = True,
) -> xr.Dataset:
    """Convert a ``terrio.hyperspectral.SpectralCube`` to an ``xarray.Dataset``.

    Ensures ``spatial_ref``, CRS, and affine transform are attached in-place so
    lazy cubes work seamlessly with both ``.terrio`` and ``.rio`` accessors.
    """
    from terrio import hyperspectral as hs

    ensure_terrio_xarray()
    ds = hs.to_xarray(
        cube,
        dims=dims,
        lazy=lazy,
        include_elevation=include_elevation,
    )
    if cube.crs:
        attach_spatial_metadata(
            ds,
            crs=cube.crs,
            geo_transform=cube.geo_transform,
            set_crs_attr=True,
        )
    return ds


def get_crs(obj: Union[xr.Dataset, xr.DataArray]) -> Optional[str]:
    """Extract a CRS string from an xarray Dataset/DataArray using terrio, rio, or attrs."""
    if has_terrio():
        ensure_terrio_xarray()
        try:
            crs = obj.terrio.crs
            if crs is not None:
                return format_crs(crs)
        except Exception:
            pass
    if hasattr(obj, "rio"):
        try:
            crs = obj.rio.crs
            if crs is not None:
                return format_crs(crs)
        except Exception:
            pass
    if obj.attrs.get("crs"):
        return format_crs(obj.attrs["crs"])
    for key in ("spatial_ref", "crs"):
        if key in obj.coords:
            for attr in ("crs_wkt", "spatial_ref"):
                val = obj.coords[key].attrs.get(attr)
                if val:
                    return str(val)
    return None


def _stored_geotransform(obj: Union[xr.Dataset, xr.DataArray]) -> Any:
    """Return the stored affine transform from ``spatial_ref``/``crs`` metadata if present."""
    from affine import Affine

    for key in ("spatial_ref", "crs"):
        if key in obj.coords:
            gt_attr = obj.coords[key].attrs.get("GeoTransform")
            if gt_attr:
                try:
                    parts = [float(v) for v in str(gt_attr).split()]
                    if len(parts) >= 6:
                        return Affine(
                            parts[1], parts[2], parts[0], parts[4], parts[5], parts[3]
                        )
                except (TypeError, ValueError):
                    pass
    if "transform" in obj.attrs:
        t = obj.attrs["transform"]
        if isinstance(t, Affine):
            return t
        if isinstance(t, (tuple, list)) and len(t) >= 6:
            return Affine(*t[:6])
    return None


def get_transform(obj: Union[xr.Dataset, xr.DataArray]) -> Any:
    """Extract an ``affine.Affine`` transform from an xarray object without requiring rioxarray.

    Derives the transform from current 1-D regular-grid spatial coordinates so
    spatial subsets (slices or strided views) reflect their actual origin and
    resolution, while preserving stored transforms for rotated grids and stored
    resolution for singleton dimensions.
    """
    from affine import Affine

    stored = _stored_geotransform(obj)
    if stored is not None and (stored.b != 0.0 or stored.d != 0.0):
        return stored

    x_dim, y_dim = _spatial_dim_names(obj)
    if x_dim and y_dim and x_dim in obj.coords and y_dim in obj.coords:
        xs = np.asarray(obj.coords[x_dim].values, dtype=np.float64)
        ys = np.asarray(obj.coords[y_dim].values, dtype=np.float64)
        if xs.ndim == 1 and ys.ndim == 1 and xs.size >= 1 and ys.size >= 1:
            xres = (
                float(xs[1] - xs[0])
                if xs.size >= 2
                else (float(stored.a) if stored is not None else None)
            )
            yres = (
                float(ys[1] - ys[0])
                if ys.size >= 2
                else (float(stored.e) if stored is not None else None)
            )
            if xres is not None and yres is not None and xres != 0.0 and yres != 0.0:
                # Preserve legacy datasets (unsliced or sliced) that store upper-left
                # pixel corners directly in x/y coordinates rather than pixel centers.
                if stored is not None and stored.a != 0.0 and stored.e != 0.0:
                    x_off = (float(xs[0]) - float(stored.c)) / float(stored.a)
                    y_off = (float(ys[0]) - float(stored.f)) / float(stored.e)
                    if np.isclose(
                        x_off, round(x_off), rtol=0.0, atol=1e-5
                    ) and np.isclose(y_off, round(y_off), rtol=0.0, atol=1e-5):
                        return Affine(
                            xres,
                            0.0,
                            float(xs[0]),
                            0.0,
                            yres,
                            float(ys[0]),
                        )
                return Affine(
                    xres,
                    0.0,
                    float(xs[0]) - xres / 2.0,
                    0.0,
                    yres,
                    float(ys[0]) - yres / 2.0,
                )

    if stored is not None and stored != Affine.identity():
        return stored

    if has_terrio():
        ensure_terrio_xarray()
        try:
            if x_dim and y_dim:
                obj.terrio.set_spatial_dims(x_dim=x_dim, y_dim=y_dim, inplace=True)
            t = obj.terrio.transform()
            if t is not None and t != Affine.identity():
                return t
        except Exception:
            pass

    if hasattr(obj, "rio"):
        try:
            t = obj.rio.transform()
            if t is not None and t != Affine.identity():
                return t
        except Exception:
            pass

    return None


def _affine_to_gdal_gt(
    transform: Any,
) -> Tuple[float, float, float, float, float, float]:
    """Convert an ``affine.Affine`` or 6-tuple into a GDAL geotransform tuple."""
    from affine import Affine

    if isinstance(transform, Affine):
        return (
            float(transform.c),
            float(transform.a),
            float(transform.b),
            float(transform.f),
            float(transform.d),
            float(transform.e),
        )
    vals = tuple(float(v) for v in transform[:6])
    # Detect Affine order (a, b, c, d, e, f) vs GDAL order (c, a, b, f, d, e):
    # For standard north-up/south-up transforms, Affine has vals[1]==0, vals[3]==0.
    return (vals[2], vals[0], vals[1], vals[5], vals[3], vals[4])


def _prepare_band_first_array(
    data: Union[xr.DataArray, np.ndarray],
    *,
    transpose: bool = False,
    dtype: Any = None,
    transform: Any = None,
) -> Tuple[np.ndarray, Optional[str], Any]:
    """Normalize a 2-D or 3-D DataArray/ndarray to ``(rows, cols)`` or ``(bands, rows, cols)``."""
    from affine import Affine

    crs = None
    detected_transform = None
    flip_y = False

    if isinstance(data, xr.DataArray):
        crs = get_crs(data)
        detected_transform = get_transform(data)
        x_dim, y_dim = _spatial_dim_names(data)
        if data.ndim == 2 and x_dim and y_dim:
            arr_da = data.transpose(y_dim, x_dim)
        elif data.ndim == 3 and x_dim and y_dim:
            other_dims = [d for d in data.dims if d not in (x_dim, y_dim)]
            arr_da = data.transpose(other_dims[0], y_dim, x_dim)
        else:
            arr_da = data
            if arr_da.ndim == 3 and not transpose:
                # HyperCoast convention for raw arrays with transpose=False is (rows, cols, bands)
                arr_da = xr.DataArray(np.moveaxis(np.asarray(arr_da.values), -1, 0))
        arr = np.asarray(arr_da.values)
    else:
        arr = np.asarray(data)
        if arr.ndim == 3 and not transpose:
            # leafmap.array_to_image(..., transpose=False) expects (rows, cols, bands)
            arr = np.moveaxis(arr, -1, 0)

    eff_transform = transform if transform is not None else detected_transform
    if (
        eff_transform is not None
        and not isinstance(eff_transform, Affine)
        and isinstance(eff_transform, (tuple, list))
        and len(eff_transform) >= 6
    ):
        eff_transform = Affine(*(float(v) for v in eff_transform[:6]))

    if eff_transform is not None and getattr(eff_transform, "e", -1.0) > 0:
        flip_y = True

    if flip_y and eff_transform is not None:
        rows = arr.shape[-2]
        arr = np.flip(arr, axis=-2).copy()
        new_ymax = float(eff_transform.f) + float(eff_transform.e) * rows
        eff_transform = Affine(
            float(eff_transform.a),
            float(eff_transform.b),
            float(eff_transform.c),
            float(eff_transform.d),
            -float(eff_transform.e),
            new_ymax,
        )

    if dtype is not None:
        arr = arr.astype(np.dtype(dtype), copy=False)

    return arr, crs, eff_transform


def write_array_with_terrio(
    data: Union[xr.DataArray, np.ndarray],
    output: Union[str, os.PathLike],
    *,
    crs: Any = None,
    transform: Any = None,
    dtype: Any = None,
    nodata: Optional[float] = None,
    driver: Optional[str] = None,
    compress: Optional[str] = "DEFLATE",
    transpose: bool = False,
    colormap: Any = None,
    **kwargs: Any,
) -> str:
    """Write a 2-D or 3-D DataArray/ndarray to GeoTIFF/COG using pure-Rust ``terrio``."""
    import terrio

    out_path = str(output)
    out_dir = os.path.dirname(os.path.abspath(out_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    ext = os.path.splitext(out_path)[-1].lower()
    if ext == "":
        out_path += ".tif"
        ext = ".tif"

    if driver is None:
        if ext == ".png":
            driver = "PNG"
        elif ext in (".jpg", ".jpeg"):
            driver = "JPEG"
        elif ext == ".jp2":
            driver = "JP2OpenJPEG"
        elif ext == ".tiff":
            driver = "GTiff"
        else:
            driver = "COG"

    arr, detected_crs, final_transform = _prepare_band_first_array(
        data, transpose=transpose, dtype=dtype, transform=transform
    )
    final_crs = (
        format_crs(crs)
        if crs is not None
        else (detected_crs or _infer_geographic_crs(data))
    )

    cellsize = kwargs.pop("cellsize", None)
    if final_transform is None:
        if cellsize is None:
            final_transform = (0.0, 1.0, 0.0, float(arr.shape[-2]), 0.0, -1.0)
        else:
            if isinstance(cellsize, (tuple, list)):
                xres, yres = float(cellsize[0]), float(cellsize[1])
            else:
                xres, yres = float(cellsize), -abs(float(cellsize))
            if yres > 0:
                yres = -yres
            final_transform = (0.0, xres, 0.0, abs(yres) * arr.shape[-2], 0.0, yres)
        gt = final_transform
    else:
        gt = _affine_to_gdal_gt(final_transform)

    # Ensure array is contiguous for zero-copy Rust handoff
    arr = np.ascontiguousarray(arr)
    raster = terrio.Raster.from_array(
        arr,
        transform=gt,
        crs=final_crs,
        nodata=nodata,
    )

    write_kwargs: dict[str, Any] = {"driver": driver}
    if compress and driver.upper() in ("GTIFF", "COG"):
        write_kwargs["compress"] = str(compress).upper()
    if colormap is not None:
        write_kwargs["colormap"] = colormap
    supported_write_keys = {
        "tile_size",
        "bigtiff",
        "options",
        "band_metadata",
        "overviews",
        "metadata",
    }
    for key in supported_write_keys:
        if key in kwargs and kwargs[key] is not None:
            write_kwargs[key] = kwargs[key]
    unsupported = sorted(set(kwargs) - supported_write_keys)
    if unsupported:
        import warnings

        warnings.warn(
            f"terrio raster writer ignores unsupported keyword arguments: "
            f"{unsupported}. Pass options=... or use backend='legacy'.",
            UserWarning,
            stacklevel=2,
        )

    raster.write(out_path, **write_kwargs)
    return out_path


def export_to_image(
    data: Union[xr.DataArray, np.ndarray],
    output: Optional[Union[str, os.PathLike]] = None,
    *,
    backend: Optional[str] = None,
    crs: Any = None,
    transform: Any = None,
    dtype: Any = None,
    nodata: Optional[float] = None,
    driver: Optional[str] = None,
    compress: Optional[str] = "DEFLATE",
    transpose: bool = False,
    **kwargs: Any,
) -> Any:
    """Export a hyperspectral DataArray/ndarray to a GeoTIFF/COG or in-memory raster.

    When ``output`` is provided and the active backend is ``'terrio'``, writes the
    raster directly with ``terrio.Raster`` (no ``leafmap``, ``rasterio``, or
    ``rioxarray`` required) and returns ``str(output)``.

    When ``output`` is ``None`` (used for interactive ``leafmap.Map`` layers),
    preserves full return-type compatibility by returning a rasterio memory file
    via ``leafmap.array_to_image`` when available, or a ``terrio.Raster`` when
    ``leafmap`` / ``rasterio`` are not installed.
    """
    active = resolve_backend(backend)

    if output is not None and active == "terrio":
        return write_array_with_terrio(
            data,
            output,
            crs=crs,
            transform=transform,
            dtype=dtype,
            nodata=nodata,
            driver=driver,
            compress=compress,
            transpose=transpose,
            **kwargs,
        )

    if output is None and active == "terrio":
        use_leafmap = not _PREFER_TERRIO_RASTER.get() and not is_wasm()
        if use_leafmap:
            try:
                import rasterio  # noqa: F401
                from leafmap import array_to_image
            except ImportError:
                use_leafmap = False

        if not use_leafmap:
            import terrio

            arr, detected_crs, final_transform = _prepare_band_first_array(
                data, transpose=transpose, dtype=dtype, transform=transform
            )
            final_crs = (
                format_crs(crs)
                if crs is not None
                else (detected_crs or _infer_geographic_crs(data))
            )
            gt = (
                _affine_to_gdal_gt(final_transform)
                if final_transform is not None
                else (0.0, 1.0, 0.0, float(arr.shape[-2]), 0.0, -1.0)
            )
            return terrio.Raster.from_array(
                np.ascontiguousarray(arr),
                transform=gt,
                crs=final_crs,
                nodata=nodata,
            )

        # Ensure CRS and transform are passed even if rioxarray is not installed
        call_kwargs = dict(kwargs)
        if dtype is not None:
            call_kwargs["dtype"] = dtype
        if nodata is not None:
            call_kwargs["nodata"] = nodata
        if driver is not None:
            call_kwargs["driver"] = driver
        if compress is not None:
            call_kwargs["compress"] = compress
        if crs is not None:
            call_kwargs["crs"] = format_crs(crs)
        elif isinstance(data, xr.DataArray):
            detected_crs = get_crs(data)
            if detected_crs is not None:
                call_kwargs["crs"] = detected_crs
        if transform is not None:
            call_kwargs["transform"] = transform
        elif isinstance(data, xr.DataArray):
            detected_t = get_transform(data)
            if detected_t is not None:
                call_kwargs["transform"] = detected_t
        return array_to_image(data, output=None, transpose=transpose, **call_kwargs)

    # Legacy path (or explicit backend="legacy")
    from leafmap import array_to_image

    call_kwargs = dict(kwargs)
    if dtype is not None:
        call_kwargs["dtype"] = dtype
    if nodata is not None:
        call_kwargs["nodata"] = nodata
    if driver is not None:
        call_kwargs["driver"] = driver
    if compress is not None:
        call_kwargs["compress"] = compress
    if crs is not None:
        call_kwargs["crs"] = crs
    if transform is not None:
        call_kwargs["transform"] = transform
    return array_to_image(
        data,
        output=str(output) if output is not None else None,
        transpose=transpose,
        **call_kwargs,
    )


def open_multidim_dataset(
    source: Any,
    group: Optional[str] = None,
    *,
    mask_and_scale: bool = True,
    decode_coords: str = "all",
) -> xr.Dataset:
    """Open a local or remote NetCDF-4/HDF5/Zarr group lazily with ``terrio``."""
    from terrio.xarray import open_multidim

    ensure_terrio_xarray()
    return open_multidim(
        source,
        group=group,
        mask_and_scale=mask_and_scale,
        decode_coords=decode_coords,
    )


def _raster_to_cog_bytes(
    raster: Any,
    *,
    compress: Optional[str] = "DEFLATE",
    tile_size: Optional[int] = None,
) -> bytes:
    """Serialize a ``terrio.Raster`` to in-memory COG bytes."""
    to_bytes_kwargs: dict[str, Any] = {"driver": "COG"}
    if compress:
        to_bytes_kwargs["compress"] = str(compress).upper()
    if tile_size is not None:
        to_bytes_kwargs["tile_size"] = int(tile_size)
    return bytes(raster.to_bytes("scene.tif", **to_bytes_kwargs))


def _normalize_to_affine(transform: Any) -> Any:
    """Normalize an ``affine.Affine`` or 6-element GDAL geotransform to ``Affine``."""
    from affine import Affine

    if transform is None or isinstance(transform, Affine):
        return transform
    if isinstance(transform, (tuple, list)) and len(transform) >= 6:
        vals = tuple(float(v) for v in transform[:6])
        return Affine.from_gdal(*vals)
    return transform


def _infer_geographic_crs(data: Any) -> Optional[str]:
    """Return ``'EPSG:4326'`` when ``data`` is a lat/lon DataArray within degree bounds."""
    if not isinstance(data, xr.DataArray):
        return None
    x_dim, y_dim = _spatial_dim_names(data)
    if (x_dim, y_dim) not in (("longitude", "latitude"), ("lon", "lat")):
        return None
    if x_dim in data.coords and y_dim in data.coords:
        xs = np.asarray(data.coords[x_dim].values, dtype=np.float64)
        ys = np.asarray(data.coords[y_dim].values, dtype=np.float64)
        if (
            xs.size > 0
            and ys.size > 0
            and np.all(np.isfinite(xs))
            and np.all(np.isfinite(ys))
            and float(np.min(xs)) >= -180.0
            and float(np.max(xs)) <= 360.0
            and float(np.min(ys)) >= -90.0
            and float(np.max(ys)) <= 90.0
        ):
            return "EPSG:4326"
    return None


def array_to_cog_bytes(
    data: Union[xr.DataArray, np.ndarray, Any],
    *,
    crs: Any = None,
    transform: Any = None,
    dtype: Any = None,
    nodata: Optional[float] = None,
    compress: Optional[str] = "DEFLATE",
    transpose: bool = False,
    tile_size: Optional[int] = None,
) -> bytes:
    """Serialize a 2-D or 3-D array, DataArray, or ``terrio.Raster`` to in-memory COG bytes.

    Produces a Cloud Optimized GeoTIFF buffer using pure-Rust ``terrio`` with
    no temporary files, suitable for browser/WASM rendering with
    ``cog-tiler-wasm`` via ``anymap-ts``.

    Args:
        data: A 2-D or 3-D ``xarray.DataArray``, ``numpy.ndarray``, or
            ``terrio.Raster`` instance.
        crs: Optional CRS override (e.g., ``'EPSG:4326'``).
        transform: Optional ``affine.Affine`` or 6-element GDAL geotransform
            ``(x0, dx, rx, y0, ry, dy)`` override.
        dtype: Optional NumPy output dtype override.
        nodata: Optional NoData value.
        compress: TIFF compression (default ``'DEFLATE'``, compatible with
            ``cog-tiler-wasm``).
        transpose: Whether a raw 3-D array is already band-first ``(bands, rows, cols)``.
        tile_size: Optional internal COG tile size in pixels.

    Returns:
        bytes: Cloud Optimized GeoTIFF file bytes.
    """
    import terrio

    norm_transform = _normalize_to_affine(transform)

    if isinstance(data, terrio.Raster):
        has_override = (
            crs is not None
            or norm_transform is not None
            or dtype is not None
            or nodata is not None
        )
        if not has_override:
            return _raster_to_cog_bytes(data, compress=compress, tile_size=tile_size)

        arr = np.asarray(data)
        if dtype is not None:
            arr = arr.astype(np.dtype(dtype), copy=False)
        final_crs = format_crs(crs) if crs is not None else format_crs(data.crs)
        gt = (
            _affine_to_gdal_gt(norm_transform)
            if norm_transform is not None
            else tuple(float(v) for v in data.transform)
        )
        eff_nodata = nodata if nodata is not None else data.nodata
        rebuilt = terrio.Raster.from_array(
            np.ascontiguousarray(arr),
            transform=gt,
            crs=final_crs,
            nodata=eff_nodata,
        )
        return _raster_to_cog_bytes(rebuilt, compress=compress, tile_size=tile_size)

    if (
        not isinstance(data, (xr.DataArray, np.ndarray))
        and hasattr(data, "read")
        and hasattr(data, "transform")
        and hasattr(data, "crs")
    ):
        arr = np.asarray(data.read())
        final_crs = format_crs(crs if crs is not None else data.crs)
        final_transform = (
            norm_transform
            if norm_transform is not None
            else _normalize_to_affine(data.transform)
        )
        eff_nodata = nodata if nodata is not None else getattr(data, "nodata", None)
        if dtype is not None:
            arr = arr.astype(np.dtype(dtype), copy=False)
        if eff_nodata is None and np.issubdtype(arr.dtype, np.floating):
            eff_nodata = float("nan")
        gt = (
            _affine_to_gdal_gt(final_transform)
            if final_transform is not None
            else (0.0, 1.0, 0.0, float(arr.shape[-2]), 0.0, -1.0)
        )
        raster = terrio.Raster.from_array(
            np.ascontiguousarray(arr),
            transform=gt,
            crs=final_crs,
            nodata=eff_nodata,
        )
        return _raster_to_cog_bytes(raster, compress=compress, tile_size=tile_size)

    arr, detected_crs, final_transform = _prepare_band_first_array(
        data, transpose=transpose, dtype=dtype, transform=norm_transform
    )
    final_crs = (
        format_crs(crs)
        if crs is not None
        else (detected_crs or _infer_geographic_crs(data))
    )
    if final_transform is None:
        gt = (0.0, 1.0, 0.0, float(arr.shape[-2]), 0.0, -1.0)
    else:
        gt = _affine_to_gdal_gt(final_transform)

    arr = np.ascontiguousarray(arr)
    eff_nodata = nodata
    if eff_nodata is None and np.issubdtype(arr.dtype, np.floating):
        eff_nodata = float("nan")

    raster = terrio.Raster.from_array(
        arr,
        transform=gt,
        crs=final_crs,
        nodata=eff_nodata,
    )
    return _raster_to_cog_bytes(raster, compress=compress, tile_size=tile_size)


def write_dataset_netcdf_terrio(
    dataset: xr.Dataset,
    output: Union[str, os.PathLike],
    *,
    variable: Optional[str] = None,
) -> str:
    """Write a single-variable spatial ``xarray.Dataset`` to NetCDF via ``terrio``.

    Raises:
        ValueError: If the dataset contains multiple data variables or extra
            non-spatial coordinates (such as ``wavelength``, ``fwhm``, or
            ``elev``) that a single-raster NetCDF export would drop.
    """
    import terrio

    if variable is None:
        if len(dataset.data_vars) != 1:
            raise ValueError(
                "terrio's raster NetCDF writer only supports single-variable datasets; "
                f"found {list(dataset.data_vars)}. Install 'h5netcdf' or 'netCDF4' to "
                "export full xarray.Datasets, or pass the source file path directly."
            )
        variable = next(iter(dataset.data_vars))

    extra_coords = [
        c
        for c in dataset.coords
        if c
        not in ("x", "y", "latitude", "longitude", "lat", "lon", "spatial_ref", "crs")
    ]
    if extra_coords:
        raise ValueError(
            "terrio's raster NetCDF writer cannot preserve additional coordinates "
            f"{extra_coords}. Install 'h5netcdf' or 'netCDF4' to export full "
            "xarray.Datasets, or pass the source file path directly."
        )

    out_path = Path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    da = dataset[variable]
    arr, crs, transform = _prepare_band_first_array(da, transpose=False)
    gt = (
        _affine_to_gdal_gt(transform)
        if transform is not None
        else (0.0, 1.0, 0.0, float(arr.shape[-2]), 0.0, -1.0)
    )
    raster = terrio.Raster.from_array(
        np.ascontiguousarray(arr),
        transform=gt,
        crs=crs,
        nodata=float("nan") if np.issubdtype(arr.dtype, np.floating) else None,
    )
    raster.write(str(out_path), driver="netCDF")
    return str(out_path)


__all__ = [
    "BackendName",
    "VALID_BACKENDS",
    "array_to_cog_bytes",
    "attach_spatial_metadata",
    "cube_to_xarray",
    "ensure_terrio_xarray",
    "export_to_image",
    "format_crs",
    "get_crs",
    "get_io_backend",
    "get_transform",
    "has_terrio",
    "is_wasm",
    "open_multidim_dataset",
    "resolve_backend",
    "set_io_backend",
    "write_array_with_terrio",
    "write_dataset_netcdf_terrio",
]
