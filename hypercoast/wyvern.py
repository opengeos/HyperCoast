# SPDX-FileCopyrightText: 2025 Qiusheng Wu <giswqs@gmail.com>
#
# SPDX-License-Identifier: MIT

"""
This Module has the functions related to working with a Wyvern dataset.
"""

import os
from typing import Optional, Union

import xarray as xr

from .common import convert_coords
from .io_backend import (
    cube_to_xarray,
    export_to_image,
    get_crs,
    resolve_backend,
)


def read_wyvern(
    filepath: Union[str, os.PathLike],
    wavelengths: Optional[Union[list, tuple]] = None,
    method: Optional[str] = "nearest",
    wavelength_list: Optional[list] = None,
    backend: Optional[str] = None,
    **kwargs,
) -> xr.Dataset:
    """
    Reads Wyvern data from a given file and returns an xarray Dataset.

    Args:
        filepath (str): Path to the file to read.
        wavelengths (array-like, optional): Specific wavelengths to select. If
            None, all wavelengths are selected.
        method (str, optional): Method to use for selection when wavelengths is not
            None. Defaults to "nearest".
        wavelength_list (list, optional): The list of wavelengths to use. If
            None, the wavelengths will be inferred from the dataset attributes.
            Defaults to None.
        backend (str, optional): I/O backend to use (``"terrio"`` or ``"legacy"``).
            Defaults to the active HyperCoast I/O backend.
        **kwargs: Additional keyword arguments to pass to the `sel` method when
            wavelengths is not None.

    Returns:
        xr.Dataset: An xarray Dataset containing the Wyvern data.
    """
    active = resolve_backend(backend)
    if active == "terrio":
        from terrio import hyperspectral as hs

        cube = hs.open_hyperspectral(
            filepath,
            sensor="wyvern",
            wavelengths=(
                [float(w) for w in wavelength_list]
                if wavelength_list is not None
                else None
            ),
        )
        dataset = cube_to_xarray(cube, dims="yxw", lazy=True)
        if wavelength_list is not None:
            dataset = dataset.assign_coords(wavelength=list(wavelength_list))
        elif "wavelength" not in dataset.coords and "wavelength" in dataset.dims:
            dataset = dataset.assign_coords(
                wavelength=list(range(1, dataset.sizes["wavelength"] + 1))
            )
        if wavelengths is not None:
            dataset = dataset.sel(wavelength=wavelengths, method=method, **kwargs)
        return dataset

    import rioxarray  # noqa: F401 -- registers .rio accessor

    if wavelength_list is None:
        wavelength_list = get_wyvern_wavelengths(filepath, backend="legacy")

    dataset = xr.open_dataset(filepath)
    dataset = dataset.rename(
        {"band": "wavelength", "band_data": "reflectance"}
    ).transpose("y", "x", "wavelength")
    dataset["wavelength"] = wavelength_list

    if wavelengths is not None:
        dataset = dataset.sel(wavelength=wavelengths, method=method, **kwargs)

    dataset.attrs["crs"] = dataset.rio.crs.to_string()

    return dataset


def wyvern_to_image(
    dataset: Union[xr.Dataset, str, os.PathLike],
    wavelengths: Union[list, tuple] = None,
    method: Optional[str] = "nearest",
    output: Optional[str] = None,
    backend: Optional[str] = None,
    **kwargs,
):
    """
    Converts a Wyvern dataset to an image.

    Args:
        dataset (xarray.Dataset or str): The dataset containing the Wyvern data
            or the file path to the dataset.
        wavelengths (array-like, optional): The specific wavelengths to select.
            If None, all wavelengths are selected. Defaults to None.
        method (str, optional): The method to use for data interpolation.
            Defaults to "nearest".
        output (str, optional): The file path where the image will be saved. If
            None, the image will be returned as an in-memory raster object. Defaults to None.
        backend (str, optional): I/O backend to use (``"terrio"`` or ``"legacy"``).
            Defaults to the active HyperCoast I/O backend.
        **kwargs: Additional keyword arguments to be passed to the raster writer
            or `leafmap.array_to_image`.

    Returns:
        rasterio.Dataset, terrio.Raster, str, or None: The image converted from
            the dataset or the output file path.
    """
    import numpy as np

    active = resolve_backend(backend)

    if isinstance(dataset, (str, os.PathLike)):
        dataset = read_wyvern(
            dataset, wavelengths=wavelengths, method=method, backend=active
        )
    elif wavelengths is not None:
        dataset = dataset.sel(wavelength=wavelengths, method=method)

    # Handle nodata values and data type conversion
    reflectance = dataset["reflectance"]
    nodata = kwargs.get("nodata", None)

    # Remove vmin and vmax from kwargs as they are not valid array_to_image parameters
    # They will be passed to add_raster instead
    kwargs.pop("vmin", None)
    kwargs.pop("vmax", None)

    # Check if nodata requires float32 (negative values or NaN)
    requires_float32 = False
    if nodata is not None:
        if isinstance(nodata, float) and np.isnan(nodata):
            requires_float32 = True
        elif nodata < 0:
            requires_float32 = True

    if requires_float32:
        if reflectance.dtype == np.uint16 or reflectance.dtype == np.uint8:
            reflectance = reflectance.astype(np.float32)
        kwargs["dtype"] = "float32"

    return export_to_image(
        reflectance,
        output=output,
        backend=active,
        transpose=False,
        **kwargs,
    )


def extract_wyvern(ds: xr.Dataset, lat: float, lon: float) -> xr.DataArray:
    """
    Extracts Wyvern data from a given xarray Dataset.

    Args:
        ds (xarray.Dataset): The dataset containing the Wyvern data.
        lat (float): The latitude of the point to extract.
        lon (float): The longitude of the point to extract.

    Returns:
        xarray.DataArray: The extracted data.
    """

    crs = get_crs(ds) or ds.attrs["crs"]

    x, y = convert_coords([[lat, lon]], "epsg:4326", crs)[0]

    values = ds.sel(x=x, y=y, method="nearest")["reflectance"].values

    da = xr.DataArray(
        values, dims=["wavelength"], coords={"wavelength": ds.coords["wavelength"]}
    )

    return da


def filter_wyvern(
    dataset: xr.Dataset,
    lat: Union[float, tuple],
    lon: Union[float, tuple],
    return_plot: Optional[bool] = False,
    **kwargs,
) -> xr.Dataset:
    """
    Filters a Wyvern dataset based on latitude and longitude.

    Args:
        dataset (xr.Dataset): The Wyvern dataset to filter.
        lat (float or tuple): The latitude to filter by. If a tuple or list,
            it represents a range.
        lon (float or tuple): The longitude to filter by. If a tuple or
            list, it represents a range.

    Returns:
        xr.DataArray: The filtered Wyvern data.
    """

    if isinstance(lat, list) or isinstance(lat, tuple):
        min_lat = min(lat)
        max_lat = max(lat)
    else:
        min_lat = lat
        max_lat = lat

    if isinstance(lon, list) or isinstance(lon, tuple):
        min_lon = min(lon)
        max_lon = max(lon)
    else:
        min_lon = lon
        max_lon = lon

    if min_lat == max_lat and min_lon == max_lon:
        coords = [[min_lat, min_lon]]
    else:
        coords = [[min_lat, min_lon], [max_lat, max_lon]]
    crs = get_crs(dataset) or dataset.attrs["crs"]
    coords = convert_coords(coords, "epsg:4326", crs)

    if len(coords) == 1:
        x, y = coords[0]
        da = dataset.sel(x=x, y=y, method="nearest")["reflectance"]
    else:
        x_min, y_min = coords[0]
        x_max, y_max = coords[1]
        da = dataset.sel(x=slice(x_min, x_max), y=slice(y_min, y_max))["reflectance"]

    if return_plot:
        rrs_stack = da.stack(
            {"pixel": ["y", "x"]},
            create_index=False,
        )
        rrs_stack.plot.line(hue="pixel", **kwargs)
    else:
        return da


def get_wyvern_wavelengths(
    filepath: Union[str, os.PathLike],
    backend: Optional[str] = None,
):
    """
    Gets the wavelengths of a Wyvern dataset.

    Args:
        filepath (str): The path to the Wyvern dataset.
        backend (str, optional): I/O backend to use (``"terrio"`` or ``"legacy"``).
            Defaults to the active HyperCoast I/O backend.

    Returns:
        list: The wavelengths of the Wyvern dataset.
    """
    active = resolve_backend(backend)
    if active == "terrio":
        from terrio import hyperspectral as hs

        cube = hs.open_hyperspectral(filepath, sensor="wyvern")
        if cube.wavelengths_nm:
            return [
                int(round(w)) if float(w).is_integer() else float(w)
                for w in cube.wavelengths_nm
            ]
        return list(range(1, cube.bands + 1))

    import pandas as pd
    import rioxarray

    da = rioxarray.open_rasterio(filepath)
    if "long_name" in da.attrs and isinstance(da.attrs["long_name"], list):
        all_wavelengths = [int(i.split("_")[1]) for i in da.attrs["long_name"]]
    else:
        band_count = da.shape[0]

        if band_count == 23:
            url = "https://github.com/opengeos/datasets/releases/download/hypercoast/wyvern_dragonette-1_wavelengths.csv"
            df = pd.read_csv(url)
            all_wavelengths = df["wavelength"].tolist()
        elif band_count == 31:
            url = "https://github.com/opengeos/datasets/releases/download/hypercoast/wyvern_dragonette-3_wavelengths.csv"
            df = pd.read_csv(url)
            all_wavelengths = df["wavelength"].tolist()
        else:
            print("No long_name found in the dataset attributes, using band number")
            all_wavelengths = list(range(1, da.shape[0] + 1))

    return all_wavelengths
