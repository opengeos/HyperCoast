# SPDX-FileCopyrightText: 2024-2026 Qiusheng Wu <giswqs@gmail.com>
#
# SPDX-License-Identifier: MIT

"""Serverless MapLibre map backend for HyperCoast powered by anymap-ts and cog-tiler-wasm.

Works identically in desktop Jupyter notebooks and in browser WebAssembly
environments (Pyodide / JupyterLite) without ``localtileserver``, ``leafmap``,
or ``ipyleaflet``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import xarray as xr

from .io_backend import array_to_cog_bytes, get_crs, is_wasm, prefer_terrio_raster


def _finite_float(value: Optional[float]) -> Optional[float]:
    """Return ``float(value)`` when finite, else ``None`` (safe for JSON comm)."""
    if value is None:
        return None
    fval = float(value)
    return fval if np.isfinite(fval) else None


try:
    from anymap_ts import MapLibreMap as _MapLibreBase
except ImportError:
    _MapLibreBase = object  # type: ignore[assignment,misc]


def has_anymap() -> bool:
    """Return True when ``anymap-ts>=0.18.0`` with WASM COG support is importable."""
    return _MapLibreBase is not object and hasattr(_MapLibreBase, "add_cog_wasm_layer")


def _to_cog_payload(
    source: Any,
    *,
    crs: Any = None,
    transform: Any = None,
    nodata: Optional[float] = None,
    compress: str = "DEFLATE",
    transpose: bool = False,
) -> Union[str, Path, bytes]:
    """Normalize a raster source into a payload accepted by ``add_cog_wasm_layer``."""
    if isinstance(source, (bytes, bytearray, memoryview)):
        return bytes(source)
    if isinstance(source, (str, Path)):
        return source
    return array_to_cog_bytes(
        source,
        crs=crs,
        transform=transform,
        nodata=nodata,
        compress=compress,
        transpose=transpose,
    )


def _auto_rescale(
    data: Any,
    vmin: Optional[float],
    vmax: Optional[float],
    nodata: Optional[float] = None,
) -> Tuple[Optional[float], Optional[float]]:
    """Compute finite 2nd/98th percentile bounds when vmin/vmax are omitted."""
    if vmin is not None and vmax is not None:
        return vmin, vmax

    max_samples = 262_144
    arr: Optional[np.ndarray] = None
    if isinstance(data, xr.DataArray):
        if data.size > max_samples and data.ndim >= 2:
            step = max(1, int(np.ceil((data.size / max_samples) ** (1.0 / data.ndim))))
            indexers = {d: slice(None, None, step) for d in data.dims}
            arr = np.asarray(data.isel(indexers).values, dtype=np.float32)
        else:
            arr = np.asarray(data.values, dtype=np.float32)
    elif isinstance(data, np.ndarray):
        if data.size > max_samples:
            step = max(1, data.size // max_samples)
            arr = np.asarray(data.ravel()[::step], dtype=np.float32)
        else:
            arr = np.asarray(data, dtype=np.float32)
    elif hasattr(data, "read") and not isinstance(data, (str, Path, bytes)):
        try:
            raw = np.asarray(data.read(), dtype=np.float32)
            if raw.size > max_samples:
                step = max(1, raw.size // max_samples)
                arr = raw.ravel()[::step]
            else:
                arr = raw
        except Exception:
            arr = None
    elif hasattr(data, "__array__"):
        try:
            raw = np.asarray(data, dtype=np.float32)
            if raw.size > max_samples:
                step = max(1, raw.size // max_samples)
                arr = raw.ravel()[::step]
            else:
                arr = raw
        except Exception:
            arr = None

    if arr is None or arr.size == 0:
        return vmin, vmax

    mask = np.isfinite(arr)
    if nodata is not None and np.isfinite(nodata):
        mask &= arr != nodata
    valid = arr[mask]
    if valid.size == 0:
        return vmin, vmax

    lo, hi = np.percentile(valid, [2.0, 98.0])
    if hi <= lo:
        lo = float(np.min(valid))
        hi = float(np.max(valid))
    return (
        float(vmin) if vmin is not None else float(lo),
        float(vmax) if vmax is not None else float(hi),
    )


class AnymapMap(_MapLibreBase):  # type: ignore[misc]
    """Interactive MapLibre GL JS map for HyperCoast using ``anymap-ts`` and ``cog-tiler-wasm``.

    Renders hyperspectral band composites and derived indices directly in the
    browser via WebAssembly COG tiling (no ``localtileserver`` required), while
    keeping full hyperspectral cubes in Python for click-to-plot spectral
    extraction.

    Args:
        center: Initial map center as ``[lng, lat]`` (or ``(lat, lng)`` if
            ``center_lat_lng=True``). Defaults to ``[-90.0, 29.5]``.
        zoom: Initial map zoom level. Defaults to ``4.0``.
        height: Map widget CSS height. Defaults to ``'600px'``.
        **kwargs: Additional keyword arguments forwarded to
            ``anymap_ts.MapLibreMap``.
    """

    def __init__(
        self,
        center: Sequence[float] = (-90.0, 29.5),
        zoom: float = 4.0,
        height: str = "600px",
        **kwargs: Any,
    ) -> None:
        """Initialize the AnymapMap widget."""
        if not has_anymap():
            raise ImportError(
                "anymap-ts>=0.18.0 with cog-tiler-wasm support is required for "
                "HyperCoast's WASM/MapLibre map backend. Install or upgrade it "
                "with: pip install 'anymap-ts>=0.18.0'"
            )
        super().__init__(center=list(center), zoom=zoom, height=height, **kwargs)
        self._datasets: Dict[str, Dict[str, Any]] = {}
        self._spectral_data: Dict[str, xr.DataArray] = {}
        self._spectral_click_handler: Optional[Callable[[Any], None]] = None

    def add_raster(
        self,
        source: Any,
        indexes: Optional[List[int]] = None,
        colormap: Optional[str] = None,
        vmin: Optional[float] = None,
        vmax: Optional[float] = None,
        nodata: Optional[float] = None,
        attribution: str = "",
        layer_name: str = "Raster",
        zoom_to_layer: bool = True,
        visible: bool = True,
        opacity: float = 1.0,
        stretch: Optional[str] = None,
        gamma: Optional[float] = None,
        reversed: bool = False,
        rescale: Optional[Union[List[float], List[List[float]]]] = None,
        compress: str = "DEFLATE",
        before_id: Optional[str] = None,
        cog_tiler_url: Optional[str] = None,
        crs: Any = None,
        transform: Any = None,
        **kwargs: Any,
    ) -> None:
        """Add a raster layer rendered client-side via ``cog-tiler-wasm``.

        Accepts a ``xarray.DataArray``, ``numpy.ndarray``, ``terrio.Raster``,
        raw GeoTIFF/COG bytes, local file path, or remote CORS-enabled COG URL.

        Args:
            source: Raster data, COG bytes, local file path, or remote COG URL.
            indexes: 1-based band indices to render (1 band for colormap, 3 for RGB).
            colormap: Single-band colormap name (e.g., ``'viridis'``, ``'turbo'``).
            vmin: Low end of rescale range. Computed from 2nd percentile when omitted.
            vmax: High end of rescale range. Computed from 98th percentile when omitted.
            nodata: NoData value override.
            attribution: Attribution text for the layer.
            layer_name: Layer identifier on the map.
            zoom_to_layer: Whether to fit map bounds to the raster on load.
            visible: Initial layer visibility.
            opacity: Layer opacity in ``[0, 1]``.
            stretch: Optional transfer curve (``'linear'``, ``'sqrt'``, or ``'log'``).
            gamma: Optional gamma correction value.
            reversed: Reverse single-band colormap direction.
            rescale: Explicit ``[min, max]`` or per-band ``[[min, max], ...]``.
            compress: COG compression when encoding arrays (default ``'DEFLATE'``).
            before_id: Optional MapLibre layer ID to insert before.
            cog_tiler_url: Optional custom ESM URL for ``cog-tiler-wasm``.
            **kwargs: Additional keyword arguments forwarded to
                ``add_cog_wasm_layer``.
        """
        eff_vmin, eff_vmax = vmin, vmax
        if rescale is None and not isinstance(
            source, (str, Path, bytes, bytearray, memoryview)
        ):
            eff_vmin, eff_vmax = _auto_rescale(source, vmin, vmax, nodata=nodata)

        payload = _to_cog_payload(
            source,
            crs=crs,
            transform=transform,
            nodata=nodata,
            compress=compress,
        )

        # Avoid non-finite floats (such as nodata=np.nan) in JSON widget comm messages.
        js_vmin = _finite_float(eff_vmin)
        js_vmax = _finite_float(eff_vmax)
        js_nodata = _finite_float(nodata)
        js_gamma = _finite_float(gamma)
        js_opacity = _finite_float(opacity)

        self.add_cog_wasm_layer(
            source=payload,
            name=layer_name,
            bidx=indexes,
            colormap=colormap,
            vmin=js_vmin,
            vmax=js_vmax,
            rescale=rescale,
            nodata=js_nodata,
            stretch=stretch,
            gamma=js_gamma,
            reversed=reversed,
            opacity=js_opacity if js_opacity is not None else 1.0,
            visible=visible,
            fit_bounds=zoom_to_layer,
            before_id=before_id,
            attribution=attribution,
            cog_tiler_url=cog_tiler_url,
            **kwargs,
        )
        # Workaround for anymap-ts==0.18.0: BaseMapRenderer.restoreState() tries to
        # call map.addLayer() for native "raster" entries without a source before
        # addCogWasmLayer replays. Marking it non-native avoids that error safely.
        layer_meta = self._layers.get(layer_name)
        if (
            isinstance(layer_meta, dict)
            and layer_meta.get("backend") == "cog-tiler-wasm"
            and layer_meta.get("type") == "raster"
        ):
            self._layers = {
                **self._layers,
                layer_name: {
                    **layer_meta,
                    "type": "cog-wasm",
                },
            }

    def update_raster(
        self,
        layer_name: str,
        indexes: Optional[List[int]] = None,
        colormap: Optional[str] = None,
        vmin: Optional[float] = None,
        vmax: Optional[float] = None,
        rescale: Optional[Union[List[float], List[List[float]]]] = None,
        nodata: Optional[float] = None,
        stretch: Optional[str] = None,
        gamma: Optional[float] = None,
        reversed: Optional[bool] = None,
        opacity: Optional[float] = None,
    ) -> None:
        """Restyle an existing WASM COG raster layer in place without re-uploading bytes.

        Args:
            layer_name: ID of the layer to update.
            indexes: Updated 1-based band indices.
            colormap: Updated colormap name.
            vmin: Updated minimum rescale value.
            vmax: Updated maximum rescale value.
            rescale: Updated rescale range.
            nodata: Updated NoData value.
            stretch: Updated transfer curve (``'linear'``, ``'sqrt'``, or ``'log'``).
            gamma: Updated gamma value.
            reversed: Reverse colormap direction.
            opacity: Updated layer opacity in ``[0, 1]``.
        """
        self.update_cog_wasm_layer(
            layer_id=layer_name,
            bidx=indexes,
            colormap=colormap,
            vmin=_finite_float(vmin),
            vmax=_finite_float(vmax),
            rescale=rescale,
            nodata=_finite_float(nodata),
            stretch=stretch,
            gamma=_finite_float(gamma),
            reversed=reversed,
            opacity=_finite_float(opacity),
        )

    def _register_dataset(
        self,
        layer_name: str,
        dataset: Any,
        sensor: Optional[str] = None,
        variable: Optional[str] = None,
    ) -> None:
        """Store a dataset for click-to-plot spectral extraction."""
        if isinstance(dataset, (xr.Dataset, xr.DataArray)):
            self._datasets[layer_name] = {
                "dataset": dataset,
                "sensor": sensor,
                "variable": variable,
            }

    def add_dataset(
        self,
        source: Union[xr.Dataset, xr.DataArray],
        indexes: Optional[List[int]] = None,
        colormap: Optional[str] = None,
        vmin: Optional[float] = None,
        vmax: Optional[float] = None,
        nodata: Optional[float] = None,
        attribution: str = "",
        layer_name: str = "Dataset",
        zoom_to_layer: bool = True,
        visible: bool = True,
        opacity: float = 1.0,
        **kwargs: Any,
    ) -> None:
        """Add an ``xarray.Dataset`` or ``xarray.DataArray`` as a WASM COG layer.

        Args:
            source: An ``xarray.Dataset`` or ``xarray.DataArray``.
            indexes: Optional 1-based band indices.
            colormap: Single-band colormap name.
            vmin: Minimum value for rescaling.
            vmax: Maximum value for rescaling.
            nodata: NoData value.
            attribution: Attribution text.
            layer_name: Layer name on the map.
            zoom_to_layer: Whether to fit bounds to the raster.
            visible: Initial layer visibility.
            opacity: Layer opacity in ``[0, 1]``.
            **kwargs: Additional keyword arguments passed to :meth:`add_raster`.
        """
        var_name: Optional[str] = None
        ds_crs = get_crs(source)
        if isinstance(source, xr.Dataset):
            if not source.data_vars:
                raise ValueError("Dataset contains no data variables.")
            var_name = next(iter(source.data_vars))
            da = source[var_name]
        else:
            da = source

        caller_crs = kwargs.pop("crs", None)
        da_crs = caller_crs if caller_crs is not None else (get_crs(da) or ds_crs)
        self.add_raster(
            da,
            indexes=indexes,
            colormap=colormap,
            vmin=vmin,
            vmax=vmax,
            nodata=nodata,
            attribution=attribution,
            layer_name=layer_name,
            zoom_to_layer=zoom_to_layer,
            visible=visible,
            opacity=opacity,
            crs=da_crs,
            **kwargs,
        )
        self._register_dataset(layer_name, source, sensor=None, variable=var_name)

    def _add_sensor_layer(
        self,
        sensor: str,
        source: Any,
        *,
        wavelengths: Any = None,
        indexes: Optional[List[int]] = None,
        colormap: Optional[str] = None,
        vmin: Optional[float] = None,
        vmax: Optional[float] = None,
        nodata: Optional[float] = None,
        attribution: str = "",
        layer_name: Optional[str] = None,
        zoom_to_layer: bool = True,
        visible: bool = True,
        opacity: float = 1.0,
        to_image_kwargs: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        """Common helper for rendering any registered hyperspectral sensor via WASM COG."""
        from .registry import get_sensor, read_sensor, sensor_to_image

        eff_layer_name = layer_name or sensor.upper()
        dataset = source
        if isinstance(source, (str, Path)):
            dataset = read_sensor(sensor, str(source), backend="terrio")

        img_kwargs = dict(to_image_kwargs or {})
        if wavelengths is not None:
            img_kwargs["wavelengths"] = wavelengths

        with prefer_terrio_raster():
            raster = sensor_to_image(
                sensor,
                dataset,
                output=None,
                backend="terrio",
                **img_kwargs,
            )
        caller_crs = kwargs.pop("crs", None)
        fallback_crs = caller_crs
        if fallback_crs is None and getattr(raster, "crs", None) is None:
            if isinstance(dataset, (xr.Dataset, xr.DataArray)):
                fallback_crs = get_crs(dataset)
            if fallback_crs is None:
                handler = get_sensor(sensor)
                if handler.crs and handler.crs.upper().startswith("EPSG:"):
                    fallback_crs = handler.crs
        self.add_raster(
            raster,
            indexes=indexes,
            colormap=colormap,
            vmin=vmin,
            vmax=vmax,
            nodata=nodata,
            attribution=attribution,
            layer_name=eff_layer_name,
            zoom_to_layer=zoom_to_layer,
            visible=visible,
            opacity=opacity,
            crs=fallback_crs,
            **kwargs,
        )
        self._register_dataset(eff_layer_name, dataset, sensor=sensor)

    def add_emit(
        self,
        source: Any,
        wavelengths: Any = None,
        indexes: Optional[List[int]] = None,
        colormap: Optional[str] = None,
        vmin: Optional[float] = None,
        vmax: Optional[float] = None,
        nodata: Optional[float] = np.nan,
        attribution: str = "NASA EMIT",
        layer_name: str = "EMIT",
        zoom_to_layer: bool = True,
        visible: bool = True,
        opacity: float = 1.0,
        method: str = "nearest",
        **kwargs: Any,
    ) -> None:
        """Add an EMIT hyperspectral dataset to the map via ``cog-tiler-wasm``.

        Args:
            source: Path to an EMIT NetCDF file or an ``xarray.Dataset``.
            wavelengths: Target wavelength(s) in nm (1 for single band, 3 for RGB).
            indexes: Optional 1-based band indices for rendering.
            colormap: Single-band colormap name.
            vmin: Minimum value for rescaling.
            vmax: Maximum value for rescaling.
            nodata: NoData value. Defaults to ``np.nan``.
            attribution: Attribution text.
            layer_name: Layer name on the map.
            zoom_to_layer: Whether to fit map bounds to the layer.
            visible: Initial layer visibility.
            opacity: Layer opacity in ``[0, 1]``.
            method: Wavelength selection method (default ``'nearest'``).
            **kwargs: Additional arguments forwarded to :meth:`add_raster`.
        """
        self._add_sensor_layer(
            "emit",
            source,
            wavelengths=wavelengths,
            indexes=indexes,
            colormap=colormap,
            vmin=vmin,
            vmax=vmax,
            nodata=nodata,
            attribution=attribution,
            layer_name=layer_name,
            zoom_to_layer=zoom_to_layer,
            visible=visible,
            opacity=opacity,
            to_image_kwargs={"method": method},
            **kwargs,
        )

    def add_pace(
        self,
        source: Any,
        wavelengths: Any = None,
        indexes: Optional[List[int]] = None,
        colormap: Optional[str] = None,
        vmin: Optional[float] = None,
        vmax: Optional[float] = None,
        nodata: Optional[float] = np.nan,
        attribution: str = "NASA PACE",
        layer_name: str = "PACE",
        zoom_to_layer: bool = True,
        visible: bool = True,
        opacity: float = 1.0,
        method: str = "nearest",
        gridded: bool = False,
        **kwargs: Any,
    ) -> None:
        """Add a PACE OCI hyperspectral dataset to the map via ``cog-tiler-wasm``.

        Args:
            source: Path to a PACE NetCDF file or an ``xarray.Dataset``.
            wavelengths: Target wavelength(s) in nm.
            indexes: Optional 1-based band indices for rendering.
            colormap: Single-band colormap name.
            vmin: Minimum value for rescaling.
            vmax: Maximum value for rescaling.
            nodata: NoData value. Defaults to ``np.nan``.
            attribution: Attribution text.
            layer_name: Layer name on the map.
            zoom_to_layer: Whether to fit map bounds to the layer.
            visible: Initial layer visibility.
            opacity: Layer opacity in ``[0, 1]``.
            method: Wavelength selection method (default ``'nearest'``).
            gridded: Whether to grid swath data before rasterizing.
            **kwargs: Additional arguments forwarded to :meth:`add_raster`.
        """
        self._add_sensor_layer(
            "pace",
            source,
            wavelengths=wavelengths,
            indexes=indexes,
            colormap=colormap,
            vmin=vmin,
            vmax=vmax,
            nodata=nodata,
            attribution=attribution,
            layer_name=layer_name,
            zoom_to_layer=zoom_to_layer,
            visible=visible,
            opacity=opacity,
            to_image_kwargs={"method": method, "gridded": gridded},
            **kwargs,
        )

    def add_aviris(
        self,
        source: Any,
        wavelengths: Any = None,
        indexes: Optional[List[int]] = None,
        colormap: Optional[str] = None,
        vmin: Optional[float] = None,
        vmax: Optional[float] = None,
        nodata: Optional[float] = np.nan,
        attribution: str = "NASA AVIRIS",
        layer_name: str = "AVIRIS",
        zoom_to_layer: bool = True,
        visible: bool = True,
        opacity: float = 1.0,
        method: str = "nearest",
        **kwargs: Any,
    ) -> None:
        """Add an AVIRIS hyperspectral dataset to the map via ``cog-tiler-wasm``."""
        self._add_sensor_layer(
            "aviris",
            source,
            wavelengths=wavelengths,
            indexes=indexes,
            colormap=colormap,
            vmin=vmin,
            vmax=vmax,
            nodata=nodata,
            attribution=attribution,
            layer_name=layer_name,
            zoom_to_layer=zoom_to_layer,
            visible=visible,
            opacity=opacity,
            to_image_kwargs={"method": method},
            **kwargs,
        )

    def add_desis(
        self,
        source: Any,
        wavelengths: Any = None,
        indexes: Optional[List[int]] = None,
        colormap: Optional[str] = None,
        vmin: Optional[float] = None,
        vmax: Optional[float] = None,
        nodata: Optional[float] = np.nan,
        attribution: str = "DESIS",
        layer_name: str = "DESIS",
        zoom_to_layer: bool = True,
        visible: bool = True,
        opacity: float = 1.0,
        method: str = "nearest",
        **kwargs: Any,
    ) -> None:
        """Add a DESIS hyperspectral dataset to the map via ``cog-tiler-wasm``."""
        self._add_sensor_layer(
            "desis",
            source,
            wavelengths=wavelengths,
            indexes=indexes,
            colormap=colormap,
            vmin=vmin,
            vmax=vmax,
            nodata=nodata,
            attribution=attribution,
            layer_name=layer_name,
            zoom_to_layer=zoom_to_layer,
            visible=visible,
            opacity=opacity,
            to_image_kwargs={"method": method},
            **kwargs,
        )

    def add_enmap(
        self,
        source: Any,
        wavelengths: Any = None,
        indexes: Optional[List[int]] = None,
        colormap: Optional[str] = None,
        vmin: Optional[float] = None,
        vmax: Optional[float] = None,
        nodata: Optional[float] = np.nan,
        attribution: str = "EnMAP",
        layer_name: str = "EnMAP",
        zoom_to_layer: bool = True,
        visible: bool = True,
        opacity: float = 1.0,
        method: str = "nearest",
        **kwargs: Any,
    ) -> None:
        """Add an EnMAP hyperspectral dataset to the map via ``cog-tiler-wasm``."""
        self._add_sensor_layer(
            "enmap",
            source,
            wavelengths=wavelengths,
            indexes=indexes,
            colormap=colormap,
            vmin=vmin,
            vmax=vmax,
            nodata=nodata,
            attribution=attribution,
            layer_name=layer_name,
            zoom_to_layer=zoom_to_layer,
            visible=visible,
            opacity=opacity,
            to_image_kwargs={"method": method},
            **kwargs,
        )

    def add_neon(
        self,
        source: Any,
        wavelengths: Any = None,
        indexes: Optional[List[int]] = None,
        colormap: Optional[str] = None,
        vmin: Optional[float] = None,
        vmax: Optional[float] = None,
        nodata: Optional[float] = np.nan,
        attribution: str = "NEON",
        layer_name: str = "NEON",
        zoom_to_layer: bool = True,
        visible: bool = True,
        opacity: float = 1.0,
        method: str = "nearest",
        **kwargs: Any,
    ) -> None:
        """Add a NEON hyperspectral dataset to the map via ``cog-tiler-wasm``."""
        self._add_sensor_layer(
            "neon",
            source,
            wavelengths=wavelengths,
            indexes=indexes,
            colormap=colormap,
            vmin=vmin,
            vmax=vmax,
            nodata=nodata,
            attribution=attribution,
            layer_name=layer_name,
            zoom_to_layer=zoom_to_layer,
            visible=visible,
            opacity=opacity,
            to_image_kwargs={"method": method},
            **kwargs,
        )

    def add_prisma(
        self,
        source: Any,
        wavelengths: Any = None,
        indexes: Optional[List[int]] = None,
        colormap: Optional[str] = None,
        vmin: Optional[float] = None,
        vmax: Optional[float] = None,
        nodata: Optional[float] = np.nan,
        attribution: str = "PRISMA",
        layer_name: str = "PRISMA",
        zoom_to_layer: bool = True,
        visible: bool = True,
        opacity: float = 1.0,
        method: str = "nearest",
        **kwargs: Any,
    ) -> None:
        """Add a PRISMA hyperspectral dataset to the map via ``cog-tiler-wasm``."""
        self._add_sensor_layer(
            "prisma",
            source,
            wavelengths=wavelengths,
            indexes=indexes,
            colormap=colormap,
            vmin=vmin,
            vmax=vmax,
            nodata=nodata,
            attribution=attribution,
            layer_name=layer_name,
            zoom_to_layer=zoom_to_layer,
            visible=visible,
            opacity=opacity,
            to_image_kwargs={"method": method},
            **kwargs,
        )

    def add_tanager(
        self,
        source: Any,
        bands: Any = None,
        wavelengths: Any = None,
        indexes: Optional[List[int]] = None,
        colormap: Optional[str] = None,
        vmin: Optional[float] = None,
        vmax: Optional[float] = None,
        nodata: Optional[float] = np.nan,
        attribution: str = "Planet Tanager",
        layer_name: str = "Tanager",
        zoom_to_layer: bool = True,
        visible: bool = True,
        opacity: float = 1.0,
        method: str = "nearest",
        **kwargs: Any,
    ) -> None:
        """Add a Planet Tanager hyperspectral dataset to the map via ``cog-tiler-wasm``."""
        img_kwargs: Dict[str, Any] = {"method": method}
        if bands is not None:
            img_kwargs["bands"] = bands
        self._add_sensor_layer(
            "tanager",
            source,
            wavelengths=wavelengths,
            indexes=indexes,
            colormap=colormap,
            vmin=vmin,
            vmax=vmax,
            nodata=nodata,
            attribution=attribution,
            layer_name=layer_name,
            zoom_to_layer=zoom_to_layer,
            visible=visible,
            opacity=opacity,
            to_image_kwargs=img_kwargs,
            **kwargs,
        )

    def add_wyvern(
        self,
        source: Any,
        wavelengths: Any = None,
        indexes: Optional[List[int]] = None,
        colormap: Optional[str] = None,
        vmin: Optional[float] = None,
        vmax: Optional[float] = None,
        nodata: Optional[float] = np.nan,
        attribution: str = "Wyvern",
        layer_name: str = "Wyvern",
        zoom_to_layer: bool = True,
        visible: bool = True,
        opacity: float = 1.0,
        method: str = "nearest",
        **kwargs: Any,
    ) -> None:
        """Add a Wyvern hyperspectral dataset to the map via ``cog-tiler-wasm``."""
        self._add_sensor_layer(
            "wyvern",
            source,
            wavelengths=wavelengths,
            indexes=indexes,
            colormap=colormap,
            vmin=vmin,
            vmax=vmax,
            nodata=nodata,
            attribution=attribution,
            layer_name=layer_name,
            zoom_to_layer=zoom_to_layer,
            visible=visible,
            opacity=opacity,
            to_image_kwargs={"method": method},
            **kwargs,
        )

    def extract_spectrum(
        self,
        lng: float,
        lat: float,
        layer_name: Optional[str] = None,
    ) -> xr.DataArray:
        """Extract the full spectral profile at ``(lng, lat)`` from a registered dataset.

        Args:
            lng: Longitude in WGS84 degrees.
            lat: Latitude in WGS84 degrees.
            layer_name: Name of the registered hyperspectral layer. Defaults to
                the most recently added hyperspectral dataset.

        Returns:
            xr.DataArray: Extracted 1-D spectrum indexed by wavelength.

        Raises:
            KeyError: If no matching hyperspectral dataset is registered.
        """
        if not self._datasets:
            raise KeyError(
                "No hyperspectral datasets registered on this map. "
                "Add one with add_emit(), add_pace(), add_dataset(), etc."
            )
        target_name = layer_name or next(reversed(self._datasets))
        if target_name not in self._datasets:
            raise KeyError(
                f"Layer {target_name!r} not found. "
                f"Registered datasets: {list(self._datasets)}"
            )

        entry = self._datasets[target_name]
        ds = entry["dataset"]
        sensor = entry["sensor"]
        var_name = entry.get("variable")

        if sensor is not None:
            from .registry import extract_sensor, get_sensor

            handler = get_sensor(sensor)
            if handler is not None and handler.extract is not None:
                result = extract_sensor(sensor, ds, lat=lat, lon=lng, backend="terrio")
                if isinstance(result, xr.Dataset):
                    return result[next(iter(result.data_vars))]
                return result

        da = (
            ds[var_name]
            if isinstance(ds, xr.Dataset) and var_name and var_name in ds.data_vars
            else (ds[next(iter(ds.data_vars))] if isinstance(ds, xr.Dataset) else ds)
        )
        dims = set(da.dims)
        if "latitude" in dims and "longitude" in dims:
            return da.sel(latitude=lat, longitude=lng, method="nearest")
        if "lat" in dims and "lon" in dims:
            return da.sel(lat=lat, lon=lng, method="nearest")
        if "y" in dims and "x" in dims:
            from .io_backend import get_crs

            x_val, y_val = float(lng), float(lat)
            crs = get_crs(ds) or get_crs(da)
            if crs and str(crs).upper() not in ("EPSG:4326", "OGC:CRS84"):
                try:
                    import terrio

                    xs, ys = terrio.transform_points([lng], [lat], "EPSG:4326", crs)
                    x_val, y_val = float(xs[0]), float(ys[0])
                except Exception:
                    from .common import convert_coords

                    coords = convert_coords([[lat, lng]], "EPSG:4326", crs)
                    x_val, y_val = float(coords[0][0]), float(coords[0][1])
            return da.sel(x=x_val, y=y_val, method="nearest")

        from .common import extract_spectral

        return extract_spectral(ds, lat=lat, lon=lng)

    def enable_spectral_click(
        self,
        layer_name: Optional[str] = None,
        callback: Optional[Callable[[xr.DataArray, float, float], None]] = None,
        output: Any = None,
        plot: bool = True,
    ) -> None:
        """Connect MapLibre click events to Python hyperspectral extraction.

        When the user clicks a point on the map, extracts the full spectrum at
        ``(lng, lat)`` from the registered dataset, stores it in
        ``self._spectral_data``, and optionally invokes ``callback`` or updates
        a matplotlib plot inside ``output``.

        Args:
            layer_name: Registered dataset layer name (defaults to latest).
            callback: Optional ``callback(spectrum, lng, lat)`` invoked on click.
            output: Optional ``ipywidgets.Output`` container for live plotting.
            plot: Whether to redraw the spectral plot inside ``output`` on click.
        """
        if self._spectral_click_handler is not None:
            self.off_map_event("click", self._spectral_click_handler)

        def _on_click(data: Any) -> None:
            if not isinstance(data, dict):
                return
            lng_lat = data.get("lngLat")
            if not lng_lat or len(lng_lat) < 2:
                return
            lng, lat = float(lng_lat[0]), float(lng_lat[1])
            spectrum = self.extract_spectrum(lng, lat, layer_name=layer_name)
            label = f"({lat:.4f}, {lng:.4f})"
            self._spectral_data[label] = spectrum
            if callback is not None:
                callback(spectrum, lng, lat)
            if plot and output is not None:
                with output:
                    try:
                        from IPython.display import clear_output

                        clear_output(wait=True)
                    except ImportError:
                        pass
                    self.plot_spectral()

        self._spectral_click_handler = _on_click
        self.on_map_event("click", _on_click)

    def plot_spectral(
        self,
        figsize: Tuple[float, float] = (8.0, 4.0),
        title: Optional[str] = None,
    ) -> Any:
        """Plot all collected clicked spectra using matplotlib.

        Args:
            figsize: Matplotlib figure size ``(width, height)`` in inches.
            title: Optional figure title.

        Returns:
            matplotlib.figure.Figure: The rendered figure.
        """
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=figsize)
        for label, da in self._spectral_data.items():
            x_coord = (
                da.coords["wavelength"].values
                if "wavelength" in da.coords
                else np.arange(da.size)
            )
            ax.plot(x_coord, np.asarray(da.values).ravel(), label=label)
        ax.set_xlabel("Wavelength (nm)")
        ax.set_ylabel("Reflectance")
        if title:
            ax.set_title(title)
        if self._spectral_data:
            ax.legend(fontsize="small")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        return fig


def default_map_backend() -> str:
    """Return the default map backend (``'anymap'`` on WASM or without leafmap, else ``'leafmap'``)."""
    import os

    env = os.environ.get("HYPERCOAST_MAP_BACKEND", "").strip().lower()
    if env in ("anymap", "wasm", "maplibre"):
        return "anymap"
    if env == "leafmap":
        return "leafmap"
    if is_wasm():
        return "anymap"
    try:
        import ipyleaflet  # noqa: F401
        import leafmap  # noqa: F401

        return "leafmap"
    except ImportError:
        return "anymap"


__all__ = [
    "AnymapMap",
    "default_map_backend",
    "has_anymap",
]
