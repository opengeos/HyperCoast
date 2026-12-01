# SPDX-FileCopyrightText: 2025 Advait Dhamorikar <advaitdhamorikar[at]gmail.com>
#
# SPDX-License-Identifier: MIT

import os
from typing import Any, List, Optional, Tuple, Union

import numpy as np
import xarray as xr
from affine import Affine

from .common import convert_coords
from .io_backend import (
    cube_to_xarray,
    export_to_image,
    get_crs,
    get_transform,
    resolve_backend,
)


def read_prisma(
    filepath: Union[str, os.PathLike],
    wavelengths: Optional[List[float]] = None,
    method: str = "nearest",
    backend: Optional[str] = None,
    **kwargs: Any,
) -> xr.Dataset:
    """
    Reads PRISMA hyperspectral Level-2 .he5 data and returns an xarray dataset with
    reflectance values, associated wavelengths, and geospatial metadata.

    This function loads both VNIR and SWIR spectral cubes, scales the raw integer
    values to physical reflectance units, merges them into a single spectral
    dataset, sorts wavelengths in ascending order, and assigns spatial coordinates
    derived from product corner coordinates. It also writes the CRS and affine
    transform to the dataset.

    Args:
        filepath (str): Path to the PRISMA .he5 file.
        wavelengths (List[float], optional): Wavelengths to select. If None,
            all available wavelengths are included.
        method (str, optional): Method used when selecting wavelengths (e.g.,
            "nearest"). Defaults to "nearest".
        backend (str, optional): I/O backend to use (``"terrio"`` or ``"legacy"``).
            Defaults to the active HyperCoast I/O backend.
        **kwargs (Any): Additional keyword arguments passed to wavelength
            selection.

    Returns:
        xr.Dataset: Dataset containing reflectance data with coordinates and CRS.
    """
    active = resolve_backend(backend)
    if active == "terrio":
        from terrio import hyperspectral as hs

        cube = hs.open_hyperspectral(filepath, sensor="prisma")
        ds = cube_to_xarray(cube, dims="yxw", lazy=True)
        ds["reflectance"].attrs.update(
            {
                "units": "unitless",
                "_FillValue": np.nan,
                "standard_name": "reflectance",
                "long_name": "Combined atmospherically corrected surface reflectance",
            }
        )
        if "wavelength" in ds.coords:
            ds["wavelength"].attrs.update(
                {"long_name": "center wavelength", "units": "nm"}
            )
        if "x" in ds.coords:
            ds["x"].attrs.setdefault("units", "m")
        if "y" in ds.coords:
            ds["y"].attrs.setdefault("units", "m")

        crs_str = get_crs(ds) or ds.attrs.get("crs")
        global_atts = dict(ds.attrs)
        global_atts["Conventions"] = "CF-1.6"
        ds.attrs = dict(
            units="unitless",
            _FillValue=-9999,
            grid_mapping="crs",
            standard_name="reflectance",
            long_name="atmospherically corrected surface reflectance",
            crs=crs_str,
        )
        ds.attrs.update(global_atts)
        if crs_str:
            ds.attrs["crs"] = crs_str

        if wavelengths is not None:
            ds = ds.sel(wavelength=wavelengths, method=method, **kwargs)
        return ds

    import h5py
    import rioxarray  # noqa: F401 -- registers .rio accessor

    with h5py.File(filepath, "r") as f:
        vnir_cube_path = "HDFEOS/SWATHS/PRS_L2D_HCO/Data Fields/VNIR_Cube"
        swir_cube_path = "HDFEOS/SWATHS/PRS_L2D_HCO/Data Fields/SWIR_Cube"
        vnir_cube_data = f[vnir_cube_path][()]
        swir_cube_data = f[swir_cube_path][()]
        vnir_wavelengths = f.attrs["List_Cw_Vnir"][()]
        swir_wavelengths = f.attrs["List_Cw_Swir"][()]
        l2_scale_vnir_min = f.attrs["L2ScaleVnirMin"][()]
        l2_scale_vnir_max = f.attrs["L2ScaleVnirMax"][()]
        l2_scale_swir_min = f.attrs["L2ScaleSwirMin"][()]
        l2_scale_swir_max = f.attrs["L2ScaleSwirMax"][()]
        epsg_code = f.attrs["Epsg_Code"][()]
        ul_easting = f.attrs["Product_ULcorner_easting"][()]
        ul_northing = f.attrs["Product_ULcorner_northing"][()]
        lr_easting = f.attrs["Product_LRcorner_easting"][()]
        lr_northing = f.attrs["Product_LRcorner_northing"][()]

    fill_value = -9999
    max_data_value = 65535

    vnir_cube_data = l2_scale_vnir_min + (
        vnir_cube_data.astype(np.float32) / max_data_value
    ) * (l2_scale_vnir_max - l2_scale_vnir_min)
    swir_cube_data = l2_scale_swir_min + (
        swir_cube_data.astype(np.float32) / max_data_value
    ) * (l2_scale_swir_max - l2_scale_swir_min)

    vnir_cube_data[vnir_cube_data == fill_value] = np.nan
    swir_cube_data[swir_cube_data == fill_value] = np.nan

    combined_reflectance = np.concatenate((vnir_cube_data, swir_cube_data), axis=1)
    combined_wavelengths = np.concatenate((vnir_wavelengths, swir_wavelengths))

    valid_indices = combined_wavelengths > 0
    combined_wavelengths = combined_wavelengths[valid_indices]
    combined_reflectance = combined_reflectance[:, valid_indices, :]
    sort_indices = np.argsort(combined_wavelengths)
    combined_wavelengths = combined_wavelengths[sort_indices]
    combined_reflectance = combined_reflectance[:, sort_indices, :]

    rows = combined_reflectance.shape[0]
    cols = combined_reflectance.shape[2]
    x_res = (lr_easting - ul_easting) / cols
    y_res = (lr_northing - ul_northing) / rows

    transform = Affine.translation(ul_easting, ul_northing) * Affine.scale(x_res, y_res)
    x_coords = np.array([transform * (i, 0) for i in range(cols)])[:, 0]
    y_coords = np.array([transform * (0, j) for j in range(rows)])[:, 1]

    ds = xr.Dataset(
        data_vars=dict(
            reflectance=(
                ["y", "wavelength", "x"],
                combined_reflectance,
                dict(
                    units="unitless",
                    _FillValue=np.nan,
                    standard_name="reflectance",
                    long_name="Combined atmospherically corrected surface reflectance",
                ),
            ),
        ),
        coords=dict(
            wavelength=(
                ["wavelength"],
                combined_wavelengths,
                dict(long_name="center wavelength", units="nm"),
            ),
            y=(["y"], y_coords, dict(units="m")),
            x=(["x"], x_coords, dict(units="m")),
        ),
    )

    ds["reflectance"] = ds.reflectance.transpose("y", "x", "wavelength")

    transform = Affine.translation(ul_easting, ul_northing) * Affine.scale(x_res, y_res)
    crs = f"EPSG:{epsg_code}"
    if crs is None:
        raise ValueError(
            "Dataset has no CRS. Please ensure read_prisma writes CRS before returning."
        )
    ds.rio.write_crs(crs, inplace=True)
    ds.rio.write_transform(transform, inplace=True)

    global_atts = ds.attrs
    global_atts["Conventions"] = "CF-1.6"
    ds.attrs = dict(
        units="unitless",
        _FillValue=-9999,
        grid_mapping="crs",
        standard_name="reflectance",
        long_name="atmospherically corrected surface reflectance",
        crs=ds.rio.crs.to_string(),
    )
    ds.attrs.update(global_atts)

    if wavelengths is not None:
        ds = ds.sel(wavelength=wavelengths, method=method, **kwargs)

    return ds


def prisma_to_image(
    dataset: Union[xr.Dataset, str, os.PathLike],
    wavelengths: Optional[np.ndarray] = None,
    method: str = "nearest",
    output: Optional[str] = None,
    backend: Optional[str] = None,
    **kwargs: Any,
):
    """
    Converts a PRISMA hyperspectral dataset to a georeferenced image.

    If given a file path, the dataset is read using `read_prisma` and converted
    into a spatially referenced raster image. Optionally, a subset of wavelengths
    can be selected, and values are scaled or clipped before writing to an image.

    Args:
        dataset (Union[xr.Dataset, str]): The PRISMA dataset or the path to the
            dataset file (.he5).
        wavelengths (np.ndarray, optional): Wavelengths to select from the dataset.
            If None, all wavelengths are included. Defaults to None.
        method (str, optional): Method to use for wavelength selection (e.g.,
            "nearest"). Defaults to "nearest".
        output (str, optional): File path to save the output raster. If None, a
            raster object will be returned instead of being saved. Defaults to None.
        backend (str, optional): I/O backend to use (``"terrio"`` or ``"legacy"``).
            Defaults to the active HyperCoast I/O backend.
        **kwargs (Any): Additional arguments passed to the raster writer or
            `leafmap.array_to_image`, including data type (`dtype`), compression,
            and colormap.

    Returns:
        Optional[rasterio.Dataset]: If `output` is None, returns the in-memory
        raster object created from the dataset. If `output` is provided, saves
        the raster to disk and returns the output file path.
    """
    active = resolve_backend(backend)

    if isinstance(dataset, (str, os.PathLike)):
        dataset = read_prisma(
            dataset, wavelengths=wavelengths, method=method, backend=active
        )
    elif wavelengths is not None:
        dataset = dataset.sel(wavelength=wavelengths, method=method)

    crs = get_crs(dataset)
    transform = get_transform(dataset)
    resolution = (transform.a, transform.e) if transform is not None else None

    output_array = dataset["reflectance"].values
    if not np.any(np.isfinite(output_array)):
        print("Warning: All reflectance values are NaN. Output image will be blank.")
        return None

    output_dtype = kwargs.pop("dtype", np.float32)

    vmin, vmax = np.nanpercentile(output_array, (2, 98))
    output_array = np.clip(output_array, vmin, vmax)

    if output_dtype == np.uint8:
        denom = vmax - vmin
        if denom > 0:
            output_array = ((output_array - vmin) / denom * 255).astype(np.uint8)
        else:
            output_array = np.zeros_like(output_array, dtype=np.uint8)
        dtype_arg = np.uint8
    else:
        dtype_arg = output_dtype

    result = export_to_image(
        output_array,
        output=output,
        backend=active,
        transpose=False,
        crs=crs,
        transform=transform,
        cellsize=resolution,
        dtype=dtype_arg,
        **kwargs,
    )

    return output if output is not None else result


def extract_prisma(
    dataset: xr.Dataset,
    lat: float,
    lon: float,
    offset: float = 15.0,
) -> xr.DataArray:
    """
    Extracts an averaged reflectance spectrum from a PRISMA hyperspectral dataset.

    A square spatial window is centered at the specified latitude and longitude,
    and the reflectance values within that window are averaged across the spatial
    dimensions to produce a single spectrum.

    Args:
        dataset (xarray.Dataset): The PRISMA dataset containing reflectance data,
            with valid CRS information.
        lat (float): Latitude of the center point.
        lon (float): Longitude of the center points.
        offset (float, optional): Half-size of the square window for extraction,
            expressed in the dataset's projected coordinate units (e.g., meters).
            Defaults to 15.0.

    Returns:
        xarray.DataArray: A 1D array containing the averaged reflectance values
        across wavelengths. If no matching pixels are found, returns NaN values.
    """
    crs = get_crs(dataset)
    if crs is None:
        raise ValueError("Dataset CRS not set. Please provide dataset with CRS info.")

    # Convert lat/lon to projected coords
    x_proj, y_proj = convert_coords([(lat, lon)], "epsg:4326", crs)[0]

    da = dataset["reflectance"]
    x_con = (da["x"] > x_proj - offset) & (da["x"] < x_proj + offset)
    y_con = (da["y"] > y_proj - offset) & (da["y"] < y_proj + offset)

    try:
        data = da.where(x_con & y_con, drop=True)
        data = data.mean(dim=["x", "y"], skipna=True)
    except ValueError:
        # No matching pixels
        data = np.full(da.sizes["wavelength"], np.nan)

    return xr.DataArray(
        data,
        dims=["wavelength"],
        coords={"wavelength": dataset.coords["wavelength"]},
    )
