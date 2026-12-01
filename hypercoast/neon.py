# SPDX-FileCopyrightText: 2024 Qiusheng Wu <giswqs@gmail.com>
#
# SPDX-License-Identifier: MIT

"""This module contains functions to read and process NEON AOP hyperspectral data.
More info about the data can be found at https://bit.ly/3Rfszdc.
The source code is adapted from https://bit.ly/3KwyZkn. Credit goes to the
original authors.
"""

import os
from typing import Any, List, Optional, Union

import numpy as np
import xarray as xr

from .common import convert_coords
from .io_backend import (
    cube_to_xarray,
    export_to_image,
    get_crs,
    resolve_backend,
)


def _walk_multidim_datasets(node: dict, results: list) -> None:
    """Recursively collect dataset entries from ``terrio.MultidimDataset.info()``."""
    for arr in node.get("arrays", ()):
        path = str(arr.get("path", "")).lstrip("/")
        shape = tuple(d.get("size", 0) for d in arr.get("dimensions", ()))
        dtype = arr.get("data_type", "unknown")
        results.append((path, shape, dtype))
    for unsup in node.get("unsupported_arrays", ()):
        path = str(unsup.get("path", "")).lstrip("/")
        shape = tuple(unsup.get("shape", ()))
        dtype = unsup.get("data_type", "unknown")
        results.append((path, shape, dtype))
    for child in node.get("groups", ()):
        _walk_multidim_datasets(child, results)


def list_neon_datasets(
    filepath: Union[str, os.PathLike],
    print_node: bool = False,
    backend: Optional[str] = None,
) -> None:
    """
    Lists all the datasets in an HDF5 file.

    Args:
        filepath (str): The path to the HDF5 file.
        print_node (bool, optional): If True, prints the node object of each dataset.
            If False, prints the name of each dataset. Defaults to False.
        backend (str, optional): I/O backend to use (``"terrio"`` or ``"legacy"``).
            Defaults to the active HyperCoast I/O backend.
    """
    active = resolve_backend(backend)
    if active == "terrio":
        import terrio

        md = terrio.open_multidim(filepath)
        entries: list = []
        _walk_multidim_datasets(md.info()["root"], entries)
        for path, shape, dtype in entries:
            if print_node:
                print(f'<Dataset "{path}": shape {shape}, type "{dtype}">')
            else:
                print(path)
        return

    import h5py

    with h5py.File(filepath, "r") as f:
        if print_node:

            def list_dataset(_, node):
                if isinstance(node, h5py.Dataset):
                    print(node)

        else:

            def list_dataset(name, node):
                if isinstance(node, h5py.Dataset):
                    print(name)

        f.visititems(list_dataset)


def read_neon(
    filepath: Union[str, os.PathLike],
    wavelengths: Optional[List[float]] = None,
    method: str = "nearest",
    backend: Optional[str] = None,
    **kwargs: Any,
) -> xr.Dataset:
    """
    Reads NEON AOP hyperspectral hdf5 files and returns an xarray dataset.

    Args:
        filepath (str): The path to the hdf5 file.
        wavelengths (List[float], optional): The wavelengths to select. If None,
            all wavelengths are selected. Defaults to None.
        method (str, optional): The method to use for selection. Defaults to
            "nearest".
        backend (str, optional): I/O backend to use (``"terrio"`` or ``"legacy"``).
            Defaults to the active HyperCoast I/O backend.
        **kwargs (Any): Additional arguments to pass to the selection method.

    Returns:
        xr.Dataset: The dataset containing the reflectance data.
    """
    active = resolve_backend(backend)
    if active == "terrio":
        from terrio import hyperspectral as hs

        cube = hs.open_hyperspectral(filepath, sensor="neon")
        dataset = cube_to_xarray(cube, dims="yxw", lazy=True)
        if "wavelength" in dataset.coords:
            rounded_wl = [round(float(num), 2) for num in dataset["wavelength"].values]
            dataset = dataset.assign_coords(wavelength=rounded_wl)
        if cube.geo_transform is not None:
            gt = cube.geo_transform
            dataset.attrs["transform"] = (gt[1], gt[2], gt[0], gt[4], gt[5], gt[3])
        dataset["reflectance"].attrs.update(dataset.attrs)
        if wavelengths is not None:
            dataset = dataset.sel(wavelength=wavelengths, method=method, **kwargs)
        return dataset

    import h5py

    with h5py.File(filepath, "r") as f:
        # Extract site code dynamically from NEON HDF file metadata
        # At the root of `keys` NEON stores the site code, which is the `root` folder at the [0] index of object `keys`
        site_code = list(f.keys())[0]

        # Access the reflectance data using the site code
        site_refl = f[site_code]["Reflectance"]

        # Extract wavelengths
        wavelengths_list = site_refl["Metadata"]["Spectral_Data"]["Wavelength"][
            ()
        ].tolist()
        wavelengths_list = [round(num, 2) for num in wavelengths_list]

        # Extract EPSG code
        epsg_code = site_refl["Metadata"]["Coordinate_System"]["EPSG Code"][()]
        epsg_code_number = int(epsg_code.decode("utf-8"))

        # Extract map info
        mapInfo_string = site_refl["Metadata"]["Coordinate_System"]["Map_Info"][
            ()
        ].decode("utf-8")
        mapInfo_split = mapInfo_string.split(",")

        res = float(mapInfo_split[5]), float(mapInfo_split[6])

        # Extract reflectance array and shape
        site_reflArray = site_refl["Reflectance_Data"]
        refl_shape = site_reflArray.shape

        # Calculate coordinates
        xMin = float(mapInfo_split[3])
        yMax = float(mapInfo_split[4])

        xMax = xMin + (refl_shape[1] * res[0])
        yMin = yMax - (refl_shape[0] * res[1])

        # Handle scale factor and no-data value
        scaleFactor = site_reflArray.attrs["Scale_Factor"]
        noDataValue = site_reflArray.attrs["Data_Ignore_Value"]

        da = site_reflArray[:, :, :].astype(float)
        da[da == int(noDataValue)] = np.nan
        da[da < 0] = np.nan
        da[da > 10000] = np.nan
        da = da / scaleFactor

        coords = {
            "y": np.linspace(yMax, yMin, da.shape[0]),
            "x": np.linspace(xMin, xMax, da.shape[1]),
            "wavelength": wavelengths_list,
        }

        xda = xr.DataArray(
            da,
            coords=coords,
            dims=["y", "x", "wavelength"],
            attrs={
                "scale_factor": scaleFactor,
                "no_data_value": noDataValue,
                "crs": f"EPSG:{epsg_code_number}",
                "transform": (res[0], 0.0, xMin, 0.0, -res[1], yMax),
            },
        )

        if wavelengths is not None:
            xda = xda.sel(wavelength=wavelengths, method=method, **kwargs)

        dataset = xda.to_dataset(name="reflectance")
        dataset.attrs = dataset["reflectance"].attrs

    return dataset


def neon_to_image(
    dataset: Union[xr.Dataset, str, os.PathLike],
    wavelengths: Optional[np.ndarray] = None,
    method: str = "nearest",
    output: Optional[str] = None,
    backend: Optional[str] = None,
    **kwargs: Any,
):
    """
    Converts an NEON dataset to an image.

    Args:
        dataset (Union[xr.Dataset, str]): The dataset containing the NEON data
            or the file path to the dataset.
        wavelengths (np.ndarray, optional): The specific wavelengths to select. If None, all
            wavelengths are selected. Defaults to None.
        method (str, optional): The method to use for data interpolation.
            Defaults to "nearest".
        output (str, optional): The file path where the image will be saved. If
            None, the image will be returned as an in-memory raster object. Defaults to None.
        backend (str, optional): I/O backend to use (``"terrio"`` or ``"legacy"``).
            Defaults to the active HyperCoast I/O backend.
        **kwargs (Any): Additional keyword arguments to be passed to the raster
            writer or `leafmap.array_to_image`.

    Returns:
        Optional[rasterio.Dataset]: The image converted from the dataset, or the
            output file path.
    """
    active = resolve_backend(backend)

    if isinstance(dataset, (str, os.PathLike)):
        dataset = read_neon(
            dataset, wavelengths=wavelengths, method=method, backend=active
        )
    elif wavelengths is not None:
        dataset = dataset.sel(wavelength=wavelengths, method=method)

    return export_to_image(
        dataset["reflectance"],
        output=output,
        backend=active,
        transpose=False,
        dtype=np.float32,
        crs=get_crs(dataset),
        **kwargs,
    )


def extract_neon(ds, lat, lon):
    """
    Extracts NEON AOP data from a given xarray Dataset.

    Args:
        ds (xarray.Dataset): The dataset containing the NEON AOP data.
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
