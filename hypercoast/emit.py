# SPDX-FileCopyrightText: 2024 Erik Bolch <ebolch@contractor.usgs.gov>
# SPDX-FileCopyrightText: 2024 Qiusheng Wu <giswqs@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: MIT

"""
This Module has the functions related to working with an EMIT dataset. This includes
doing things like opening and flattening the data to work in xarray, orthorectification,
and visualization.

Some source code is adapted from https://github.com/nasa/EMIT-Data-Resources,
which is licensed under the Apache License 2.0.
Credits to the original authors, including Erik Bolch, Alex Leigh, and others.
"""

from __future__ import annotations

import importlib.util
import os
import re
from typing import TYPE_CHECKING, Any, Optional, Union

import numpy as np
import xarray as xr

from .io_backend import (
    attach_spatial_metadata,
    cube_to_xarray,
    ensure_terrio_xarray,
    export_to_image,
    open_multidim_dataset,
    resolve_backend,
)

if TYPE_CHECKING:
    import geopandas as gpd


def _emit_granule_id(filepath: Any) -> str:
    """Extract the EMIT granule identifier from a path or file-like object."""
    if isinstance(filepath, (str, os.PathLike)):
        path_str = os.fspath(filepath)
        base = path_str.split("?", 1)[0].rstrip("/").rsplit("/", 1)[-1]
        return os.path.splitext(base)[0]
    for attr in ("info",):
        fn = getattr(filepath, attr, None)
        if callable(fn):
            try:
                name = fn().get("name")
                if name:
                    return str(name).split("/")[-1].split(".")[0]
            except Exception:
                pass
    for attr in ("path", "name"):
        val = getattr(filepath, attr, None)
        if val:
            return str(val).split("/")[-1].split(".")[0]
    return "emit_granule"


def _normalize_multidim_emit_groups(
    ds: xr.Dataset,
    loc: xr.Dataset,
    wvl: Optional[xr.Dataset],
) -> tuple[xr.Dataset, xr.Dataset, Optional[xr.Dataset]]:
    """Normalize synthetic HDF5 unnamed dims to EMIT NetCDF-4 dimension names."""
    if "downtrack" not in ds.dims and ds.data_vars:
        first_var = next(iter(ds.data_vars))
        vdims = ds[first_var].dims
        rename = {}
        if len(vdims) >= 2:
            rename[vdims[0]] = "downtrack"
            rename[vdims[1]] = "crosstrack"
        if len(vdims) >= 3:
            rename[vdims[2]] = "bands"
        if rename:
            ds = ds.rename(rename)

    loc_rename = {}
    for name in ("lat", "lon", "elev"):
        if name in loc:
            dims = loc[name].dims
            if len(dims) == 2 and dims != ("downtrack", "crosstrack"):
                if dims[0] not in loc_rename:
                    loc_rename[dims[0]] = "downtrack"
                if dims[1] not in loc_rename:
                    loc_rename[dims[1]] = "crosstrack"
    for name in ("glt_x", "glt_y"):
        if name in loc:
            dims = loc[name].dims
            if len(dims) == 2 and dims != ("ortho_y", "ortho_x"):
                if dims[0] not in loc_rename:
                    loc_rename[dims[0]] = "ortho_y"
                if dims[1] not in loc_rename:
                    loc_rename[dims[1]] = "ortho_x"
    if loc_rename:
        # Handle distinct unnamed dims per variable by rebuilding cleanly when needed
        new_loc_vars = {}
        for var_name, var in loc.variables.items():
            if var_name in ("lat", "lon", "elev") and var.ndim == 2:
                new_loc_vars[var_name] = (
                    ("downtrack", "crosstrack"),
                    var.values,
                    var.attrs,
                )
            elif var_name in ("glt_x", "glt_y") and var.ndim == 2:
                new_loc_vars[var_name] = (("ortho_y", "ortho_x"), var.values, var.attrs)
            else:
                new_loc_vars[var_name] = var
        loc = xr.Dataset(new_loc_vars, attrs=loc.attrs)

    if wvl is not None and "bands" not in wvl.dims:
        new_wvl_vars = {}
        for var_name, var in wvl.variables.items():
            if var.ndim == 1:
                new_wvl_vars[var_name] = (("bands",), var.values, var.attrs)
            else:
                new_wvl_vars[var_name] = var
        wvl = xr.Dataset(new_wvl_vars, attrs=wvl.attrs)

    return ds, loc, wvl


def _can_use_terrio_emit_cube(
    filepath: Any,
    *,
    ortho: bool,
    qmask: Optional[np.ndarray],
    unpacked_bmask: Optional[np.ndarray],
) -> bool:
    """Return True when the fast lazy terrio SpectralCube EMIT path applies."""
    if not ortho or qmask is not None or unpacked_bmask is not None:
        return False
    if not isinstance(filepath, (str, os.PathLike)):
        return False
    granule_id = _emit_granule_id(filepath)
    if any(
        token in granule_id
        for token in ("L2B_MIN_", "L2B_MINUNC", "L2A_MASK_", "L1B_OBS_")
    ):
        return False
    return True


def extract_emit_l2w(
    dataset,
    latitude,
    longitude,
    *,
    max_distance_m=130,
    return_plot=False,
    backend: Optional[str] = None,
    **kwargs,
):
    """Extract native Rrs at the nearest pixel of an ACOLITE EMIT L2W swath.

    Args:
        dataset: Dataset from read_emit_l2w, or a local L2W NetCDF path.
        latitude: Requested latitude in degrees.
        longitude: Requested longitude in degrees.
        max_distance_m: Maximum distance from the requested point to a pixel center.
        return_plot: Plot the extracted spectrum instead of returning the DataArray.
        backend: I/O backend used when ``dataset`` is a path (``"terrio"`` or
            ``"legacy"``). Defaults to the active HyperCoast I/O backend.
        **kwargs: Extra options passed to the xarray line plot.

    Returns:
        The native Rrs DataArray (sr^-1), or xarray's plot result. Missing
        values remain missing; there is no interpolation or averaging.

    Raises:
        ValueError: If the coordinates are invalid, geolocation is missing,
            or no pixel center is within max_distance_m.
    """
    if not np.isfinite(latitude) or not -90 <= latitude <= 90:
        raise ValueError("latitude must be between -90 and 90 degrees.")
    if not np.isfinite(longitude):
        raise ValueError("longitude must be finite.")
    if not np.isfinite(max_distance_m) or max_distance_m <= 0:
        raise ValueError("max_distance_m must be finite and positive.")

    if isinstance(dataset, (str, os.PathLike)):
        with read_emit_l2w(dataset, backend=backend) as source:
            spectrum = extract_emit_l2w(
                source, latitude, longitude, max_distance_m=max_distance_m
            )
    else:
        if any(name not in dataset.variables for name in ("Rrs", "lat", "lon")):
            raise ValueError(
                "The L2W dataset needs Rrs and 2-D lat/lon geolocation; "
                "read it with read_emit_l2w."
            )
        if (
            dataset.lat.ndim != 2
            or dataset.lat.dims != dataset.lon.dims
            or not set(dataset.lat.dims) <= set(dataset.Rrs.dims)
        ):
            raise ValueError(
                "The L2W lat/lon geolocation must be matched 2-D arrays on the Rrs grid."
            )
        ydim, xdim = dataset.lat.dims
        lat = np.asarray(dataset.lat)
        lon = np.asarray(dataset.lon)
        valid = np.isfinite(lat) & np.isfinite(lon) & (np.abs(lat) <= 90)
        if not np.any(valid):
            raise ValueError("The L2W scene has no valid pixel coordinates.")
        dlat = np.deg2rad(lat - latitude)
        dlon = np.deg2rad((lon - longitude + 180) % 360 - 180)
        haversine = np.sin(dlat / 2) ** 2 + (
            np.cos(np.deg2rad(lat))
            * np.cos(np.deg2rad(latitude))
            * np.sin(dlon / 2) ** 2
        )
        y, x = np.unravel_index(
            np.argmin(np.where(valid, haversine, np.inf)), lat.shape
        )
        distance = float(
            12_742_000 * np.arcsin(np.sqrt(np.clip(haversine[y, x], 0, 1)))
        )
        if distance > max_distance_m:
            raise ValueError(f"No L2W pixel center within {max_distance_m:g} m.")
        spectrum = (
            dataset.Rrs.isel({ydim: y, xdim: x})
            .load()
            .assign_coords(distance_m=distance)
        )

    if return_plot:
        kwargs.setdefault("x", "wavelength")
        return spectrum.plot.line(**kwargs)
    return spectrum


def read_emit_l2w(
    filepath: Union[str, os.PathLike],
    wavelengths=None,
    *,
    method: Optional[str] = None,
    engine: Optional[str] = None,
    chunks="auto",
    backend: Optional[str] = None,
) -> xr.Dataset:
    """Read remote-sensing reflectance from an ACOLITE EMIT L2W NetCDF.

    Args:
        filepath: Path to an ACOLITE EMIT L2W file, not a NASA EMIT L2A file.
        wavelengths: Optional scalar or sequence of nominal wavelengths in nm.
            By default, all available Rrs bands are read in ascending order.
        method: Use exact wavelengths by default. Use "nearest" for previews;
            the returned wavelength coordinate is the band actually selected.
        engine: Optional xarray NetCDF engine. Only used by the legacy backend;
            passing one with the default backend selects the legacy backend.
        chunks: Dask chunk configuration. Defaults to "auto" for lazy reads.
            Use None for a small file when Dask-backed reads are not wanted.
            Ignored (no chunking) when Dask is not installed.
        backend: I/O backend to use (``"terrio"`` or ``"legacy"``). Defaults
            to the active HyperCoast I/O backend.

    Returns:
        An xarray Dataset with Rrs in sr^-1, a wavelength axis in nm, and
        native two-dimensional lat/lon. The file is not reprojected or
        resampled. Use as a context manager or call Dataset.close() when done.

    Raises:
        ValueError: If the file is not an ACOLITE L2W product, or the requested
            wavelengths are unavailable or select the same band more than once.
    """
    if method not in (None, "nearest"):
        raise ValueError("method must be None (exact) or 'nearest'")
    active = resolve_backend(backend)
    if active == "terrio" and engine is not None:
        if backend is not None:
            raise ValueError(
                "engine is an xarray option; use backend='legacy' to pass it."
            )
        active = "legacy"
    if chunks is not None and importlib.util.find_spec("dask") is None:
        chunks = None
    if active == "terrio" and isinstance(filepath, (str, os.PathLike)):
        source = open_multidim_dataset(filepath)
    else:
        source = xr.open_dataset(filepath, engine=engine, chunks=chunks)
    try:
        bands = {}
        for name in source.data_vars:
            match = re.fullmatch(r"Rrs_([0-9]+(?:[.][0-9]+)?)", name)
            if match:
                wave = float(match.group(1))
                if wave in bands:
                    raise ValueError(f"Duplicate ACOLITE Rrs wavelength: {wave:g} nm")
                bands[wave] = name
        lat, lon = source.get("lat"), source.get("lon")
        if (
            not bands
            or lat is None
            or lon is None
            or lat.ndim != 2
            or lat.dims != lon.dims
        ):
            raise ValueError(
                "Expected ACOLITE EMIT L2W with Rrs_* bands and matched 2-D lat/lon."
            )
        available = np.array(sorted(bands))
        selected = available
        if wavelengths is not None:
            requested = np.atleast_1d(np.asarray(wavelengths, dtype=float))
            if (
                requested.ndim != 1
                or not requested.size
                or not np.isfinite(requested).all()
            ):
                raise ValueError("Supply one or more finite wavelengths in nm.")
            if method == "nearest":
                if np.any((requested < available[0]) | (requested > available[-1])):
                    raise ValueError(
                        "Requested wavelengths are outside the available Rrs range."
                    )
                selected = np.asarray(
                    [available[np.abs(available - w).argmin()] for w in requested]
                )
            else:
                missing = requested[~np.isin(requested, available)]
                if missing.size:
                    raise ValueError(
                        f"Requested Rrs wavelengths are not available: {missing} nm."
                    )
                selected = requested
            if np.unique(selected).size != selected.size:
                raise ValueError(
                    "Requested wavelengths select the same Rrs band more than "
                    f"once: {selected} nm."
                )
        arrays = [source[bands[wave]] for wave in selected]
        if any(array.dims != lat.dims for array in arrays):
            raise ValueError("ACOLITE Rrs bands do not share the lat/lon grid.")
        if chunks is not None:
            # Keep the concat lazy; the terrio backend returns unchunked arrays.
            arrays = [a if a.chunks else a.chunk(chunks) for a in arrays]
        wavelength = xr.IndexVariable(
            "wavelength",
            selected,
            attrs={"units": "nm", "long_name": "Nominal wavelength"},
        )
        rrs = xr.concat(arrays, dim=wavelength).transpose(*lat.dims, "wavelength")
        rrs.name = "Rrs"
        rrs.attrs = {"long_name": "Remote sensing reflectance", "units": "sr^-1"}
        result = xr.Dataset(
            {"Rrs": rrs}, coords={"lat": lat, "lon": lon}, attrs=source.attrs
        )
        result.set_close(source.close)
        return result
    except Exception:
        source.close()
        raise


def read_emit(
    filepath: Union[str, os.PathLike],
    ortho: Optional[bool] = True,
    wavelengths: Union[tuple, list, None] = None,
    method: Optional[str] = "nearest",
    backend: Optional[str] = None,
    **kwargs,
) -> xr.Dataset:
    """
    Opens an EMIT dataset from a file path and assigns new coordinates to it.

    Args:
        filepath (str): The file path to the EMIT dataset.
        ortho (bool, optional): If True, the function will return an orthorectified dataset. Defaults to True.
        wavelengths (array-like, optional): The specific wavelengths to select. If None, all wavelengths are selected. Defaults to None.
        method (str, optional): The method to use for data selection. Defaults to "nearest".
        backend (str, optional): I/O backend to use (``"terrio"`` or ``"legacy"``).
            Defaults to the active HyperCoast I/O backend.
        **kwargs: Additional keyword arguments to be passed to `xr.open_dataset`.

    Returns:
        xarray.Dataset: The dataset with new coordinates assigned.

    """
    active = resolve_backend(backend)

    if ortho is True:
        return emit_xarray(
            filepath,
            ortho=True,
            wavelengths=wavelengths,
            method=method,
            backend=active,
            **kwargs,
        )

    if active == "terrio" and isinstance(filepath, (str, os.PathLike)):
        supported_multidim_keys = {"mask_and_scale", "decode_coords"}
        unsupported = sorted(set(kwargs) - supported_multidim_keys)
        if unsupported:
            if backend is not None:
                raise ValueError(
                    f"Unsupported keyword arguments for terrio read_emit: {unsupported}. "
                    "Use backend='legacy' to pass xarray.open_dataset options."
                )
        else:
            md_kwargs = {k: kwargs[k] for k in kwargs if k in supported_multidim_keys}
            ds = open_multidim_dataset(filepath, **md_kwargs)
            wvl = open_multidim_dataset(
                filepath, group="sensor_band_parameters", **md_kwargs
            )
            loc = open_multidim_dataset(filepath, group="location", **md_kwargs)
            ds, loc, wvl = _normalize_multidim_emit_groups(ds, loc, wvl)
            ds = ds.assign_coords(
                {
                    "downtrack": (["downtrack"], np.arange(ds.sizes["downtrack"])),
                    "crosstrack": (["crosstrack"], np.arange(ds.sizes["crosstrack"])),
                    **wvl.variables,
                    **loc.variables,
                }
            )
            ds = ds.swap_dims({"bands": "wavelengths"})
            if wavelengths is not None:
                ds = ds.sel(wavelengths=wavelengths, method=method)
            ds = ds.rename({"wavelengths": "wavelength"})
            ds["wavelength"].attrs.setdefault("units", "nm")
            return ds

    ds = xr.open_dataset(filepath, **kwargs)
    wvl = xr.open_dataset(filepath, group="sensor_band_parameters")
    loc = xr.open_dataset(filepath, group="location")
    ds = ds.assign_coords(
        {
            "downtrack": (["downtrack"], ds.downtrack.data),
            "crosstrack": (["crosstrack"], ds.crosstrack.data),
            **wvl.variables,
            **loc.variables,
        }
    )
    ds = ds.swap_dims({"bands": "wavelengths"})
    del wvl
    del loc

    if wavelengths is not None:
        ds = ds.sel(wavelengths=wavelengths, method=method)

    ds = ds.rename({"wavelengths": "wavelength"})
    return ds


def plot_emit(
    ds: Union[xr.Dataset, str],
    longitude: Optional[float] = None,
    latitude: Optional[float] = None,
    downtrack: Optional[int] = None,
    crosstrack: Optional[int] = None,
    remove_nans: Optional[bool] = True,
    x: str = "wavelengths",
    y: str = "reflectance",
    color: str = "black",
    frame_height: Optional[int] = 400,
    frame_width: Optional[int] = 600,
    title: str = None,
    method: Optional[str] = "nearest",
    ortho: Optional[bool] = True,
    options: Optional[dict] = {},
    **kwargs,
):
    """
    Plots a line graph of the reflectance data from a given dataset.

    Args:
        ds (xarray.Dataset or str): The dataset containing the reflectance data or the file path to the dataset.
        longitude (float, optional): The longitude coordinate to select for orthorectified data. Defaults to None.
        latitude (float, optional): The latitude coordinate to select for orthorectified data. Defaults to None.
        downtrack (int, optional): The downtrack coordinate to select for non-orthorectified data. Defaults to None.
        crosstrack (int, optional): The crosstrack coordinate to select for non-orthorectified data. Defaults to None.
        remove_nans (bool, optional): If True, replace non-good wavelengths with NaN. Defaults to True.
        x (str, optional): The x-axis label. Defaults to "wavelengths".
        y (str, optional): The y-axis label. Defaults to "reflectance".
        color (str, optional): The color of the line. Defaults to "black".
        frame_height (int, optional): The height of the frame. Defaults to 400.
        frame_width (int, optional): The width of the frame. Defaults to 600.
        title (str, optional): The title of the plot. If None, a default title will be generated. Defaults to None.
        method (str, optional): The method to use for data selection. Defaults to "nearest".
        ortho (bool, optional): If True, the function will use longitude and latitude for data selection. Defaults to True.
        options (dict, optional): Additional options to be passed to `hvplot.line`. Defaults to {}.
        **kwargs: Additional keyword arguments to be passed to `hvplot.line`.

    Returns:
        hvplot.Plot: The line plot of the reflectance data.
    """

    import hvplot.xarray  # noqa F401

    if ortho is True:
        if longitude is None or latitude is None:
            raise ValueError(
                "Longitude and Latitude must be provided for orthorectified data."
            )
    else:
        if downtrack is None or crosstrack is None:
            raise ValueError(
                "Downtrack and Crosstrack must be provided for non-orthorectified data."
            )

    if longitude is not None and latitude is not None:
        ortho = True

    if downtrack is not None and crosstrack is not None:
        ortho = False

    if isinstance(ds, str):
        ds = read_emit(ds, ortho=ortho)

    if remove_nans:
        ds["reflectance"].data[:, :, ds["good_wavelengths"].data == 0] = np.nan

    if ortho:
        example = ds["reflectance"].sel(
            longitude=longitude, latitude=latitude, method=method
        )
        if title is None:
            title = f"Reflectance at longitude={longitude:.3f}, latitude={latitude:.3f}"

    else:
        example = ds["reflectance"].sel(
            downtrack=downtrack, crosstrack=crosstrack, method=method
        )
        if title is None:
            title = f"Reflectance at downtrack={downtrack}, crosstrack={crosstrack}"

    line = example.hvplot.line(
        y=y,
        x=x,
        color=color,
        frame_height=frame_height,
        frame_width=frame_width,
        **kwargs,
    ).opts(title=title, **options)
    return line


def viz_emit(
    ds: Union[xr.Dataset, str],
    wavelengths: Union[tuple, list],
    cmap: Optional[str] = "viridis",
    frame_width: int = 720,
    method: Optional[str] = "nearest",
    ortho: Optional[bool] = True,
    aspect: Optional[str] = "equal",
    tiles: str = "ESRI",
    alpha: Optional[float] = 0.8,
    title: Optional[str] = None,
    options: Optional[dict] = {},
    **kwargs,
):
    """
    Visualizes the reflectance data from a given dataset at specific wavelengths.

    Args:
        ds (xarray.Dataset or str): The dataset containing the reflectance data or the file path to the dataset.
        wavelengths (array-like): The specific wavelengths to visualize.
        cmap (str, optional): The colormap to use. Defaults to "viridis".
        frame_width (int, optional): The width of the frame. Defaults to 720.
        method (str, optional): The method to use for data selection. Defaults to "nearest".
        ortho (bool, optional): If True, the function will return an orthorectified image. Defaults to True.
        aspect (str, optional): The aspect ratio of the plot. Defaults to "equal".
        tiles (str, optional): The tile source to use for the background map. Defaults to "ESRI".
        alpha (float, optional): The alpha value for the image. Defaults to 0.8.
        title (str, optional): The title of the plot. If None, a default title will be generated. Defaults to None.
        options (dict, optional): Additional options to be passed to `hvplot.image`. Defaults to {}.
        **kwargs: Additional keyword arguments to be passed to `hvplot.image`.

    Returns:
        hvplot.Plot: The image plot of the reflectance data at the specified wavelengths.
    """
    import hvplot.xarray  # noqa F401

    if isinstance(ds, str):
        ds = read_emit(ds, ortho=ortho)

    if not isinstance(wavelengths, list):
        wavelengths = [wavelengths]
    example = ds.sel(wavelength=wavelengths, method=method)

    wavelengths = ", ".join([f"{w:.3f}" for w in example["wavelength"]])

    if title is None:
        title = f"Reflectance at {wavelengths} {example.wavelength.units}"

    if ortho:
        image = example.hvplot.image(
            cmap=cmap,
            geo=ortho,
            tiles=tiles,
            alpha=alpha,
            frame_width=frame_width,
            **kwargs,
        ).opts(title=title, **options)
    else:
        image = example.hvplot.image(
            cmap=cmap, aspect=aspect, alpha=alpha, frame_width=frame_width, **kwargs
        ).opts(title=title, **options)

    return image


def emit_to_netcdf(
    data: Union[xr.Dataset, str, os.PathLike],
    output: str,
    backend: Optional[str] = None,
    wavelengths: Optional[Union[list, tuple]] = None,
    method: Optional[str] = "nearest",
    **kwargs,
) -> None:
    """
    Transposes an EMIT dataset and saves it as a NetCDF file.

    Args:
        data (xarray.Dataset or str): The dataset containing the EMIT data or the file path to the dataset.
        output (str): The file path where the NetCDF file will be saved.
        backend (str, optional): I/O backend to use (``"terrio"`` or ``"legacy"``).
            Defaults to the active HyperCoast I/O backend.
        wavelengths (array-like, optional): Specific wavelengths to select when
            exporting from a file path with the ``terrio`` backend.
        method (str, optional): Wavelength selection method. Defaults to ``"nearest"``.
        **kwargs: Additional keyword arguments to be passed to `xarray.Dataset.to_netcdf`.

    """
    active = resolve_backend(backend)
    if active == "terrio" and not kwargs:
        if isinstance(data, (str, os.PathLike)):
            import tempfile

            from terrio import hyperspectral as hs

            out_path = os.path.abspath(str(output))
            out_dir = os.path.dirname(out_path)
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
            cube = hs.open_hyperspectral(data, sensor="emit", ortho=True)
            wl_list = None
            if wavelengths is not None:
                wl_list = (
                    [float(w) for w in wavelengths]
                    if isinstance(wavelengths, (list, tuple, np.ndarray))
                    else [float(wavelengths)]
                )
            fd, tmp_path = tempfile.mkstemp(dir=out_dir or ".", suffix=".nc")
            os.close(fd)
            os.remove(tmp_path)
            try:
                hs.to_netcdf(
                    cube, tmp_path, wavelengths=wl_list, method=method or "nearest"
                )
                os.replace(tmp_path, out_path)
            except Exception:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
                raise
            return
        if isinstance(data, xr.Dataset):
            wvl_dim = "wavelengths" if "wavelengths" in data.dims else "wavelength"
            ds_geo = (
                data.transpose(wvl_dim, "latitude", "longitude")
                if wvl_dim in data.dims
                and "latitude" in data.dims
                and "longitude" in data.dims
                else data
            )
            try:
                ds_geo.to_netcdf(output)
                return
            except ImportError as exc:
                raise ImportError(
                    "Exporting an in-memory xarray.Dataset to NetCDF requires an "
                    "xarray NetCDF backend (install 'HyperCoast[legacy]' for h5netcdf/netCDF4), "
                    "or pass the EMIT file path directly to emit_to_netcdf() to use terrio."
                ) from exc
            except ValueError as exc:
                if "currently installed IO backends" in str(exc):
                    raise ImportError(
                        "Exporting an in-memory xarray.Dataset to NetCDF requires an "
                        "xarray NetCDF backend (install 'HyperCoast[legacy]' for h5netcdf/netCDF4), "
                        "or pass the EMIT file path directly to emit_to_netcdf() to use terrio."
                    ) from exc
                raise

    if isinstance(data, (str, os.PathLike)):
        data = read_emit(
            data, ortho=True, wavelengths=wavelengths, method=method, backend=active
        )

    wvl_dim = "wavelengths" if "wavelengths" in data.dims else "wavelength"
    if wvl_dim in data.dims and "latitude" in data.dims and "longitude" in data.dims:
        ds_geo = data.transpose(wvl_dim, "latitude", "longitude")
    else:
        ds_geo = data
    ds_geo.to_netcdf(output, **kwargs)


def emit_to_image(
    data: Union[xr.Dataset, str, os.PathLike],
    wavelengths: Optional[Union[list, tuple]] = None,
    method: Optional[str] = "nearest",
    output: Optional[str] = None,
    backend: Optional[str] = None,
    **kwargs,
):
    """
    Converts an EMIT dataset to an image.

    Args:
        data (xarray.Dataset or str): The dataset containing the EMIT data or the file path to the dataset.
        wavelengths (array-like, optional): The specific wavelengths to select. If None, all wavelengths are selected. Defaults to None.
        method (str, optional): The method to use for data selection. Defaults to "nearest".
        output (str, optional): The file path where the image will be saved. If None, the image will be returned as an in-memory raster object. Defaults to None.
        backend (str, optional): I/O backend to use (``"terrio"`` or ``"legacy"``).
            Defaults to the active HyperCoast I/O backend.
        **kwargs: Additional keyword arguments to be passed to the raster writer or `leafmap.array_to_image`.

    Returns:
        rasterio.Dataset, terrio.Raster, str, or None: The image converted from the dataset or the output file path.
    """
    active = resolve_backend(backend)

    if (
        active == "terrio"
        and output is not None
        and isinstance(data, (str, os.PathLike))
        and set(kwargs.keys()) <= {"driver", "compress"}
    ):
        from terrio import hyperspectral as hs

        cube = hs.open_hyperspectral(data, sensor="emit", ortho=True)
        wl_list = None
        if wavelengths is not None:
            wl_list = (
                [float(w) for w in wavelengths]
                if isinstance(wavelengths, (list, tuple, np.ndarray))
                else [float(wavelengths)]
            )
        driver = kwargs.pop("driver", None) or (
            "GTiff" if str(output).lower().endswith(".tiff") else "COG"
        )
        compress = kwargs.pop("compress", "DEFLATE")
        out_dir = os.path.dirname(os.path.abspath(str(output)))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        hs.to_image(
            cube,
            output,
            wavelengths=wl_list,
            method=method or "nearest",
            driver=driver,
            compress=str(compress).upper() if compress else None,
        )
        return str(output)

    if isinstance(data, (str, os.PathLike)):
        data = read_emit(
            data,
            ortho=True,
            wavelengths=wavelengths,
            method=method,
            backend=active,
        )
        ds = data["reflectance"]
    else:
        ds = data["reflectance"]
        if wavelengths is not None:
            ds = ds.sel(wavelength=wavelengths, method=method)

    return export_to_image(ds, output=output, backend=active, transpose=False, **kwargs)


def show_emit_l2w_spectrum(l2w, *, wavelength=559, xlim=(400, 900), max_distance_m=130):
    """Show a map of an ACOLITE EMIT L2W scene; click it to plot native Rrs.

    Args:
        l2w: ACOLITE EMIT L2W NetCDF path.
        wavelength: Requested preview wavelength in nm.
        xlim: Spectrum display range in nm (native 400-900 nm data).
        max_distance_m: Maximum distance in meters between the click and the
            center of the nearest native pixel; farther clicks are rejected.

    Returns:
        A Jupyter widget, or displays an inline viewer in Colab.
    """
    from ._emit_l2w_viewer import show_emit_l2w_spectrum as show

    return show(l2w, wavelength=wavelength, xlim=xlim, max_distance_m=max_distance_m)


########### This source code below is adapted from the EMIT-Data-Resource repository ###########
########### It is licensed under the Apache License 2.0 ########################################


def emit_xarray(
    filepath: Union[str, os.PathLike],
    ortho: Optional[bool] = False,
    qmask: Optional[np.ndarray] = None,
    unpacked_bmask: Optional[np.ndarray] = None,
    wavelengths: Optional[Union[tuple, list]] = None,
    method: Optional[str] = "nearest",
    backend: Optional[str] = None,
) -> xr.Dataset:
    """
    Streamlines opening an EMIT dataset as an xarray.Dataset.

    Args:
        filepath (str): A filepath to an EMIT netCDF file.
        ortho (bool, optional): Whether to orthorectify the dataset or leave in crosstrack/downtrack coordinates. Defaults to False.
        qmask (numpy.ndarray, optional): A numpy array output from the quality_mask function used to mask pixels based on quality flags selected in that function. Any non-orthorectified array with the proper crosstrack and downtrack dimensions can also be used. Defaults to None.
        unpacked_bmask (numpy.ndarray, optional): A numpy array from the band_mask function that can be used to mask band-specific pixels that have been interpolated. Defaults to None.
        wavelengths (array-like, optional): The specific wavelengths to select. If None, all wavelengths are selected. Defaults to None.
        method (str, optional): The method to use for data selection. Defaults to "nearest".
        backend (str, optional): I/O backend to use (``"terrio"`` or ``"legacy"``).
            Defaults to the active HyperCoast I/O backend.

    Returns:
        xarray.Dataset: An xarray.Dataset constructed based on the parameters provided.
    """
    active = resolve_backend(backend)

    if active == "terrio" and _can_use_terrio_emit_cube(
        filepath, ortho=bool(ortho), qmask=qmask, unpacked_bmask=unpacked_bmask
    ):
        from terrio import hyperspectral as hs

        cube = hs.open_hyperspectral(filepath, sensor="emit", ortho=True)
        select_post = None
        if wavelengths is not None:
            if isinstance(wavelengths, slice):
                select_post = wavelengths
            else:
                wl_list = (
                    [float(w) for w in wavelengths]
                    if isinstance(wavelengths, (list, tuple, np.ndarray))
                    else [float(wavelengths)]
                )
                cube = cube.select_wavelengths(wl_list, method=method or "nearest")
        out_xr = cube_to_xarray(cube, dims="yxw", lazy=True, include_elevation=True)
        if select_post is not None:
            out_xr = out_xr.sel(wavelength=select_post)
        if "wavelength" in out_xr.coords:
            out_xr["wavelength"].attrs.setdefault("units", "nm")
        out_xr.attrs.setdefault("granule_id", _emit_granule_id(filepath))
        out_xr.attrs["Orthorectified"] = "True"
        if "geotransform" in out_xr.attrs and isinstance(
            out_xr.attrs["geotransform"], list
        ):
            out_xr.attrs["geotransform"] = np.asarray(
                out_xr.attrs["geotransform"], dtype=np.float64
            )
        return out_xr

    granule_id = _emit_granule_id(filepath)

    # Check if mineral dataset and read in groups (only ds/loc for minunc)
    wvl_group = None
    if "L2B_MIN_" in granule_id:
        wvl_group = "mineral_metadata"
    elif "L2B_MINUNC" not in granule_id:
        wvl_group = "sensor_band_parameters"

    if active == "terrio" and isinstance(filepath, (str, os.PathLike)):
        ds = open_multidim_dataset(filepath)
        loc = open_multidim_dataset(filepath, group="location")
        wvl = open_multidim_dataset(filepath, group=wvl_group) if wvl_group else None
        ds, loc, wvl = _normalize_multidim_emit_groups(ds, loc, wvl)
        downtrack_coord = (
            ds.downtrack.data
            if "downtrack" in ds.coords
            else np.arange(ds.sizes["downtrack"])
        )
        crosstrack_coord = (
            ds.crosstrack.data
            if "crosstrack" in ds.coords
            else np.arange(ds.sizes["crosstrack"])
        )
    else:
        # Legacy h5netcdf path
        engine = "h5netcdf"
        ds = xr.open_dataset(filepath, engine=engine)
        loc = xr.open_dataset(filepath, engine=engine, group="location")
        wvl = (
            xr.open_dataset(filepath, engine=engine, group=wvl_group)
            if wvl_group
            else None
        )
        downtrack_coord = ds.downtrack.data
        crosstrack_coord = ds.crosstrack.data

    # Building Flat Dataset from Components
    data_vars = {**ds.variables}

    # Format xarray coordinates based upon emit product (no wvl for mineral uncertainty)
    coords = {
        "downtrack": (["downtrack"], downtrack_coord),
        "crosstrack": (["crosstrack"], crosstrack_coord),
        **loc.variables,
    }

    product_band_map = {
        "L2B_MIN_": "name",
        "L2A_MASK_": "mask_bands",
        "L1B_OBS_": "observation_bands",
        "L2A_RFL_": "wavelengths",
        "L1B_RAD_": "wavelengths",
        "L2A_RFLUNCERT_": "wavelengths",
    }

    if wvl is not None:
        coords = {**coords, **wvl.variables}

    out_xr = xr.Dataset(data_vars=data_vars, coords=coords, attrs=ds.attrs)
    out_xr.attrs["granule_id"] = granule_id
    if "geotransform" in out_xr.attrs and isinstance(
        out_xr.attrs["geotransform"], list
    ):
        out_xr.attrs["geotransform"] = np.asarray(
            out_xr.attrs["geotransform"], dtype=np.float64
        )

    if band := product_band_map.get(
        next((k for k in product_band_map.keys() if k in granule_id), "unknown"), None
    ):
        if "minerals" in list(out_xr.dims):
            out_xr = out_xr.swap_dims({"minerals": band})
            out_xr = out_xr.rename({band: "mineral_name"})
        elif "bands" in list(out_xr.dims) and band in out_xr.coords:
            out_xr = out_xr.swap_dims({"bands": band})

    early_wavelength_select = (
        unpacked_bmask is None
        and wavelengths is not None
        and "wavelengths" in out_xr.dims
    )
    if early_wavelength_select:
        out_xr = out_xr.sel(wavelengths=wavelengths, method=method)

    # Apply Quality and Band Masks, set fill values to NaN
    for var in list(ds.data_vars):
        raw = np.asarray(out_xr[var].values)
        if np.issubdtype(raw.dtype, np.floating):
            arr = raw.copy()
        else:
            arr = raw.astype(np.float32)
        if qmask is not None:
            arr[qmask == 1] = np.nan
        if unpacked_bmask is not None:
            arr[unpacked_bmask == 1] = np.nan
        arr[arr == -9999] = np.nan
        out_xr[var] = (out_xr[var].dims, arr, out_xr[var].attrs)

    if ortho is True:
        out_xr = ortho_xr(out_xr)
        out_xr.attrs["Orthorectified"] = "True"

    if (
        not early_wavelength_select
        and wavelengths is not None
        and "wavelengths" in out_xr.coords
    ):
        out_xr = out_xr.sel(wavelengths=wavelengths, method=method)

    if "wavelengths" in out_xr.dims or "wavelengths" in out_xr.coords:
        out_xr = out_xr.rename({"wavelengths": "wavelength"})
        out_xr["wavelength"].attrs.setdefault("units", "nm")
    return out_xr


# Function to Calculate the Lat and Lon Vectors/Coordinate Grid
def coord_vects(ds: xr.Dataset) -> np.ndarray:
    """
    This function calculates the Lat and Lon Coordinate Vectors using the GLT and Metadata from an EMIT dataset read into xarray.

    Parameters:
    ds: an xarray.Dataset containing the root variable and metadata of an EMIT dataset
    loc: an xarray.Dataset containing the 'location' group of an EMIT dataset

    Returns:
    lon, lat (numpy.array): longitude and latitude array grid for the dataset

    """
    # Retrieve Geotransform from Metadata
    GT = ds.geotransform
    # Create Array for Lat and Lon and fill
    dim_x = ds.glt_x.shape[1]
    dim_y = ds.glt_x.shape[0]
    lon = np.zeros(dim_x)
    lat = np.zeros(dim_y)
    # Note: no rotation for EMIT Data
    for x in np.arange(dim_x):
        x_geo = (GT[0] + 0.5 * GT[1]) + x * GT[1]  # Adjust coordinates to pixel-center
        lon[x] = x_geo
    for y in np.arange(dim_y):
        y_geo = (GT[3] + 0.5 * GT[5]) + y * GT[5]
        lat[y] = y_geo
    return lon, lat


def apply_glt(
    ds_array: np.ndarray,
    glt_array: np.ndarray,
    fill_value: int = -9999,
    GLT_NODATA_VALUE: Optional[int] = 0,
) -> np.ndarray:
    """
    Applies the GLT array to a numpy array of either 2 or 3 dimensions to orthorectify the data.

    Args:
        ds_array (numpy.ndarray): A numpy array of the desired variable.
        glt_array (numpy.ndarray): A GLT array constructed from EMIT GLT data.
        fill_value (int, optional): The value to fill in the output array where the GLT array has no data. Defaults to -9999.
        GLT_NODATA_VALUE (int, optional): The value in the GLT array that indicates no data. Defaults to 0.

    Returns:
        numpy.ndarray: A numpy array of orthorectified data.
    """

    # Build Output Dataset
    if ds_array.ndim == 2:
        ds_array = ds_array[:, :, np.newaxis]
    out_ds = np.full(
        (glt_array.shape[0], glt_array.shape[1], ds_array.shape[-1]),
        fill_value,
        dtype=np.float32,
    )
    valid_glt = np.all(glt_array != GLT_NODATA_VALUE, axis=-1)

    # Adjust for One based Index - make a copy to prevent decrementing multiple times inside ortho_xr when applying the glt to elev
    glt_array_copy = glt_array.copy()
    glt_array_copy[valid_glt] -= 1
    out_ds[valid_glt, :] = ds_array[
        glt_array_copy[valid_glt, 1], glt_array_copy[valid_glt, 0], :
    ]
    return out_ds


def ortho_xr(
    ds: xr.Dataset,
    GLT_NODATA_VALUE: Optional[int] = 0,
    fill_value: Optional[int] = -9999,
) -> xr.Dataset:
    """
    Uses `apply_glt` to create an orthorectified xarray dataset.

    Args:
        ds (xarray.Dataset): An xarray dataset produced by emit_xarray.
        GLT_NODATA_VALUE (int, optional): No data value for the GLT tables. Defaults to 0.
        fill_value (int, optional): The fill value for EMIT datasets. Defaults to -9999.

    Returns:
        xarray.Dataset: An orthocorrected xarray dataset.
    """
    # Build glt_ds

    glt_ds = np.nan_to_num(
        np.stack([ds["glt_x"].data, ds["glt_y"].data], axis=-1), nan=GLT_NODATA_VALUE
    ).astype(int)

    # List Variables
    var_list = list(ds.data_vars)

    # Remove flat field from data vars - the flat field is only useful with additional information before orthorectification
    if "flat_field_update" in var_list:
        var_list.remove("flat_field_update")

    # Create empty dictionary for orthocorrected data vars
    data_vars = {}

    # Extract Rawspace Dataset Variable Values (Typically Reflectance)
    for var in var_list:
        raw_ds = ds[var].data
        var_dims = ds[var].dims
        # Apply GLT to dataset
        out_ds = apply_glt(raw_ds, glt_ds, GLT_NODATA_VALUE=GLT_NODATA_VALUE)

        # Mask fill values
        out_ds[out_ds == fill_value] = np.nan

        # Update variables - Only works for 2 or 3 dimensional arrays
        if raw_ds.ndim == 2:
            out_ds = out_ds.squeeze()
            data_vars[var] = (["latitude", "longitude"], out_ds)
        else:
            data_vars[var] = (["latitude", "longitude", var_dims[-1]], out_ds)

        del raw_ds

    # Calculate Lat and Lon Vectors
    lon, lat = coord_vects(
        ds
    )  # Reorder this function to make sense in case of multiple variables

    # Apply GLT to elevation
    elev_ds = apply_glt(ds["elev"].data, glt_ds)
    elev_ds[elev_ds == fill_value] = np.nan

    # Delete glt_ds - no longer needed
    del glt_ds

    # Create Coordinate Dictionary
    coords = {
        "latitude": (["latitude"], lat),
        "longitude": (["longitude"], lon),
        **ds.coords,
    }  # unpack to add appropriate coordinates

    # Remove Unnecessary Coords
    for key in ["downtrack", "crosstrack", "lat", "lon", "glt_x", "glt_y", "elev"]:
        del coords[key]

    # Add Orthocorrected Elevation
    coords["elev"] = (["latitude", "longitude"], np.squeeze(elev_ds))

    # Build Output xarray Dataset and assign data_vars array attributes
    out_xr = xr.Dataset(data_vars=data_vars, coords=coords, attrs=ds.attrs)

    del out_ds
    # Assign Attributes from Original Datasets
    for var in var_list:
        out_xr[var].attrs = ds[var].attrs
    out_xr.coords["latitude"].attrs = ds["lat"].attrs
    out_xr.coords["longitude"].attrs = ds["lon"].attrs
    out_xr.coords["elev"].attrs = ds["elev"].attrs

    # Add Spatial Reference in recognizable format
    attach_spatial_metadata(
        out_xr,
        crs=ds.spatial_ref,
        geo_transform=ds.attrs.get("geotransform"),
        x_dim="longitude",
        y_dim="latitude",
        set_crs_attr=False,
    )

    return out_xr


def quality_mask(
    filepath: Union[str, os.PathLike],
    quality_bands: list,
    backend: Optional[str] = None,
) -> np.ndarray:
    """
    Builds a single layer mask to apply based on the bands selected from an EMIT L2A Mask file.

    Args:
        filepath (str): An EMIT L2A Mask netCDF file.
        quality_bands (list): A list of bands (quality flags only) from the mask file that should be used in creation of mask.
        backend (str, optional): I/O backend to use (``"terrio"`` or ``"legacy"``).
            Defaults to the active HyperCoast I/O backend.

    Returns:
        numpy.ndarray: A numpy array that can be used with the emit_xarray function to apply a quality mask.

    Raises:
        AttributeError: If the selected flags include a data band (5 or 6) not just flag bands.
    """
    # Check for data bands first
    if any(x in quality_bands for x in [5, 6]):
        err_str = "Selected flags include a data band (5 or 6) not just flag bands"
        raise AttributeError(err_str)

    active = resolve_backend(backend)
    if active == "terrio" and isinstance(filepath, (str, os.PathLike)):
        from terrio import hyperspectral as hs

        mask_ds = open_multidim_dataset(filepath)
        mask_parameters_ds = open_multidim_dataset(
            filepath, group="sensor_band_parameters"
        )
        if "mask_bands" in mask_parameters_ds:
            flags_used = mask_parameters_ds["mask_bands"].values[quality_bands]
            print(f"Flags used: {flags_used}")
        mask_arr = np.asarray(mask_ds["mask"].values, dtype=np.float32)
        qmask = hs.build_emit_quality_mask(mask_arr, [int(b) for b in quality_bands])
        return qmask.astype(np.float32)

    # Legacy h5netcdf path
    mask_ds = xr.open_dataset(filepath, engine="h5netcdf")
    mask_parameters_ds = xr.open_dataset(
        filepath, engine="h5netcdf", group="sensor_band_parameters"
    )
    flags_used = mask_parameters_ds["mask_bands"].data[quality_bands]
    print(f"Flags used: {flags_used}")
    qmask = np.sum(mask_ds["mask"][:, :, quality_bands].values, axis=-1)
    qmask[qmask > 1] = 1
    return qmask


def band_mask(
    filepath: Union[str, os.PathLike],
    backend: Optional[str] = None,
) -> np.ndarray:
    """
    Unpacks the packed band mask to apply to the dataset. Can be used manually or as an input in the emit_xarray() function.

    Args:
        filepath (str): An EMIT L2A Mask netCDF file.
        backend (str, optional): I/O backend to use (``"terrio"`` or ``"legacy"``).
            Defaults to the active HyperCoast I/O backend.

    Returns:
        numpy.ndarray: A numpy array that can be used with the emit_xarray function to apply a band mask.
    """
    active = resolve_backend(backend)
    if active == "terrio" and isinstance(filepath, (str, os.PathLike)):
        from terrio import hyperspectral as hs

        mask_ds = open_multidim_dataset(filepath, mask_and_scale=False)
        bmask = np.asarray(mask_ds["band_mask"].values, dtype=np.uint8)
        return hs.unpack_emit_band_mask(bmask, out_bands=285).astype(np.uint8)

    # Legacy h5netcdf path
    mask_ds = xr.open_dataset(filepath, engine="h5netcdf")
    bmask = mask_ds.band_mask.data.astype("uint8")
    unpacked_bmask = np.unpackbits(bmask, axis=-1)
    unpacked_bmask = unpacked_bmask[:, :, 0:285]
    return unpacked_bmask


def envi_header(inputpath: str) -> str:
    """
    Convert a ENVI binary/header path to a header, handling extensions.

    Args:
        inputpath (str): Path to ENVI binary file.

    Returns:
        str: The header file associated with the input reference. If the header file does not exist, it returns the expected header file path.
    """
    if (
        os.path.splitext(inputpath)[-1] == ".img"
        or os.path.splitext(inputpath)[-1] == ".dat"
        or os.path.splitext(inputpath)[-1] == ".raw"
    ):
        # headers could be at either filename.img.hdr or filename.hdr.  Check both, return the one that exists if it
        # does, if not return the latter (new file creation presumed).
        hdrfile = os.path.splitext(inputpath)[0] + ".hdr"
        if os.path.isfile(hdrfile):
            return hdrfile
        elif os.path.isfile(inputpath + ".hdr"):
            return inputpath + ".hdr"
        return hdrfile
    elif os.path.splitext(inputpath)[-1] == ".hdr":
        return inputpath
    else:
        return inputpath + ".hdr"


def raw_spatial_crop(
    ds: xr.Dataset,
    shape: gpd.GeoDataFrame,
    backend: Optional[str] = None,
) -> xr.Dataset:
    """
    Use a polygon to clip the file GLT, then a bounding box to crop the spatially raw data. Regions clipped in the GLT are set to 0 so a mask will be applied when
    used to orthorectify the data at a later point in a workflow.

    Args:
        ds (xarray.Dataset): Raw spatial EMIT data (non-orthorectified) opened with the `emit_xarray` function.
        shape (geopandas.GeoDataFrame): A polygon opened with geopandas.
        backend (str, optional): I/O backend to use (``"terrio"`` or ``"legacy"``).
            Defaults to the active HyperCoast I/O backend.

    Returns:
        xarray.Dataset: A clipped GLT and raw spatial data clipped to a bounding box.
    """
    active = resolve_backend(backend)
    # Reformat the GLT
    lon, lat = coord_vects(ds)
    ortho_y_vals = (
        ds.ortho_y.data if "ortho_y" in ds.coords else np.arange(ds.glt_x.shape[0])
    )
    ortho_x_vals = (
        ds.ortho_x.data if "ortho_x" in ds.coords else np.arange(ds.glt_x.shape[1])
    )
    data_vars = {
        "glt_x": (["latitude", "longitude"], np.asarray(ds.glt_x.values)),
        "glt_y": (["latitude", "longitude"], np.asarray(ds.glt_y.values)),
    }
    coords = {
        "latitude": (["latitude"], lat),
        "longitude": (["longitude"], lon),
        "ortho_y": (["latitude"], ortho_y_vals),
        "ortho_x": (["longitude"], ortho_x_vals),
    }
    glt_ds = xr.Dataset(data_vars=data_vars, coords=coords, attrs=ds.attrs)
    if active == "terrio":
        ensure_terrio_xarray()
        glt_ds.terrio.set_spatial_dims(
            x_dim="longitude", y_dim="latitude", inplace=True
        )
        glt_ds.terrio.write_crs(glt_ds.spatial_ref, inplace=True)
        clipped = glt_ds.terrio.clip(shape.geometry.values, shape.crs, all_touched=True)
    else:
        glt_ds.rio.write_crs(glt_ds.spatial_ref, inplace=True)
        clipped = glt_ds.rio.clip(shape.geometry.values, shape.crs, all_touched=True)

    # Pull new geotransform from clipped glt
    clipped_gt = np.array(
        [float(i) for i in clipped["spatial_ref"].GeoTransform.split(" ")]
    )  # THIS GEOTRANSFORM IS OFF BY HALF A PIXEL

    # Create Crosstrack and Downtrack masks for spatially raw dataset -1 is to account for 1 based index. May be a more robust way to do this exists
    crosstrack_mask = (ds.crosstrack >= np.nanmin(clipped.glt_x.data) - 1) & (
        ds.crosstrack <= np.nanmax(clipped.glt_x.data) - 1
    )
    downtrack_mask = (ds.downtrack >= np.nanmin(clipped.glt_y.data) - 1) & (
        ds.downtrack <= np.nanmax(clipped.glt_y.data) - 1
    )

    # Mask Areas outside of crosstrack and downtrack covered by the shape
    clipped_ds = ds.where((crosstrack_mask & downtrack_mask), drop=True)
    # Replace Full dataset geotransform with clipped geotransform
    clipped_ds.attrs["geotransform"] = clipped_gt

    # Drop unnecessary vars from dataset
    clipped_ds = clipped_ds.drop_vars(["glt_x", "glt_y", "downtrack", "crosstrack"])

    # Re-index the GLT to the new array
    glt_x_data = clipped.glt_x.data - np.nanmin(clipped.glt_x)
    glt_y_data = clipped.glt_y.data - np.nanmin(clipped.glt_y)
    clipped_ds = clipped_ds.assign_coords(
        {
            "glt_x": (["ortho_y", "ortho_x"], np.nan_to_num(glt_x_data)),
            "glt_y": (["ortho_y", "ortho_x"], np.nan_to_num(glt_y_data)),
        }
    )
    clipped_ds = clipped_ds.assign_coords(
        {
            "downtrack": (
                ["downtrack"],
                np.arange(0, clipped_ds[list(ds.data_vars.keys())[0]].shape[0]),
            ),
            "crosstrack": (
                ["crosstrack"],
                np.arange(0, clipped_ds[list(ds.data_vars.keys())[0]].shape[1]),
            ),
        }
    )

    return clipped_ds


def is_adjacent(scene: str, same_orbit: list) -> bool:
    """
    Checks if the scene numbers from the same orbit are adjacent/sequential.

    Args:
        scene (str): The scene number to check.
        same_orbit (list): A list of scene numbers from the same orbit.

    Returns:
        bool: True if the scene numbers are adjacent/sequential, False otherwise.
    """
    scene_nums = [int(scene.split(".")[-2].split("_")[-1]) for scene in same_orbit]
    return all(b - a == 1 for a, b in zip(scene_nums[:-1], scene_nums[1:]))


def merge_emit(
    datasets: dict,
    gdf: gpd.GeoDataFrame,
    backend: Optional[str] = None,
) -> xr.Dataset:
    """
    Merges xarray datasets formatted using emit_xarray. Note: GDF may only work with a single geometry.

    Args:
        datasets (dict): A dictionary of xarray datasets formatted using emit_xarray.
        gdf (gpd.GeoDataFrame): A GeoDataFrame containing the geometry to be used for merging.
        backend (str, optional): I/O backend to use (``"terrio"`` or ``"legacy"``).
            Defaults to the active HyperCoast I/O backend.

    Returns:
        xarray.Dataset: A merged xarray dataset.

    Raises:
        Exception: If there are inconsistencies in the 1D variables across datasets.
    """
    active = resolve_backend(backend)
    if active == "terrio":
        ensure_terrio_xarray()
        from terrio.xarray import merge_arrays
    else:
        from rioxarray.merge import merge_arrays

    nested_data_arrays = {}
    # loop over datasets
    for dataset in datasets:
        # create dictionary of 1D variables, which should be consistent across datasets
        one_d_arrays = {}

        # Dictionary of variables to merge
        data_arrays = {}
        # Loop over variables in dataset including elevation
        for var in list(datasets[dataset].data_vars) + ["elev"]:
            # Get 1D for this variable and add to dictionary
            if not one_d_arrays:
                # These should be an array describing the others (wavelengths, mask_bands, etc.)
                one_dim = [
                    item
                    for item in list(datasets[dataset].coords)
                    if item not in ["latitude", "longitude", "spatial_ref"]
                    and len(datasets[dataset][item].dims) == 1
                ]
                for od in one_dim:
                    one_d_arrays[od] = datasets[dataset].coords[od].data

            da = datasets[dataset][var].reset_coords("elev", drop=False)
            da = da.rename({"latitude": "y", "longitude": "x"})
            if len(da.dims) == 3:
                if any(item in list(da.coords) for item in one_dim):
                    da = da.drop_vars(one_dim)
                da = da.drop_vars("elev")
                da = da.to_array(name=var).squeeze("variable", drop=True)
                da = da.transpose(da.dims[-1], da.dims[0], da.dims[1])
            if var == "elev":
                da = da.to_array(name=var).squeeze("variable", drop=True)
            if active == "terrio":
                da.terrio.set_spatial_dims(x_dim="x", y_dim="y", inplace=True)
                if da.terrio.crs is None:
                    src_crs = (
                        datasets[dataset].terrio.crs
                        or datasets[dataset].attrs.get("crs")
                        or datasets[dataset].attrs.get("spatial_ref")
                        or "EPSG:4326"
                    )
                    da.terrio.write_crs(src_crs, inplace=True)
            data_arrays[var] = da
            nested_data_arrays[dataset] = data_arrays

    transposed_dict = {
        inner_key: {
            outer_key: inner_dict[inner_key]
            for outer_key, inner_dict in nested_data_arrays.items()
        }
        for inner_key in nested_data_arrays[next(iter(nested_data_arrays))]
    }

    del nested_data_arrays, data_arrays, da

    bounds = (
        gdf.union_all().bounds if hasattr(gdf, "union_all") else gdf.unary_union.bounds
    )

    merged = {}
    for _var in transposed_dict:
        merged[_var] = merge_arrays(
            list(transposed_dict[_var].values()),
            bounds=bounds,
            nodata=np.nan,
        )

    merged_ds = xr.Dataset(data_vars=merged, coords=one_d_arrays)
    merged_ds = merged_ds.rename({"y": "latitude", "x": "longitude"})
    del transposed_dict, merged
    return merged_ds


def ortho_browse(
    url: str,
    glt: np.ndarray,
    spatial_ref: str,
    geotransform: list,
    white_background: Optional[bool] = True,
) -> xr.Dataset:
    """
    Use an EMIT GLT, geotransform, and spatial ref to orthorectify a browse image. (browse images are in native resolution)

    Args:
        url (str): URL of the browse image.
        glt (numpy.ndarray): A GLT array constructed from EMIT GLT data.
        spatial_ref (str): Spatial reference system.
        geotransform (list): A list of six numbers that define the affine transform between pixel coordinates and map coordinates.
        white_background (bool, optional): If True, the fill value for the orthorectified image is white (255). If False, the fill value is black (0). Defaults to True.

    Returns:
        xarray.DataArray: An orthorectified browse image in the form of an xarray DataArray.
    """
    from skimage import io

    # Read Data
    data = io.imread(url)
    # Orthorectify using GLT and transpose so band is first dimension
    if white_background is True:
        fill = 255
    else:
        fill = 0
    ortho_data = apply_glt(data, glt, fill_value=fill).transpose(2, 0, 1)
    coords = {
        "y": (
            ["y"],
            (geotransform[3] + 0.5 * geotransform[5])
            + np.arange(glt.shape[0]) * geotransform[5],
        ),
        "x": (
            ["x"],
            (geotransform[0] + 0.5 * geotransform[1])
            + np.arange(glt.shape[1]) * geotransform[1],
        ),
    }
    ortho_data = ortho_data.astype(int)
    ortho_data[ortho_data == -1] = 0
    # Place in xarray.datarray
    da = xr.DataArray(ortho_data, dims=["band", "y", "x"], coords=coords)
    attach_spatial_metadata(
        da, crs=spatial_ref, x_dim="x", y_dim="y", set_crs_attr=False
    )
    return da


########### This source code above is adapted from the EMIT-Data-Resource repository ###########
########### It is licensed under the Apache License 2.0 ########################################
