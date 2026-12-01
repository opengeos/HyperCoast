# SPDX-FileCopyrightText: 2025 Advait Dhamorikar <advaitdhamorikar[at]gmail.com>
#
# SPDX-License-Identifier: MIT

import glob
import os
import xml.etree.ElementTree as ET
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


def _extract_enmap_wavelengths_from_xml(metadata_xml_path: str) -> List[float]:
    """
    Extracts EnMAP spectral center wavelengths (in nm) from the metadata XML file.
    Looks for <wavelengthCenterOfBand> inside each <bandID> block.
    """

    tree = ET.parse(metadata_xml_path)
    root = tree.getroot()

    wavelengths = []
    for band_elem in root.findall(".//bandID"):
        wl_elem = band_elem.find("wavelengthCenterOfBand")
        if wl_elem is not None and wl_elem.text:
            wavelengths.append(float(wl_elem.text))

    if not wavelengths:
        raise ValueError(
            f"No wavelengthCenterOfBand elements found in XML: {metadata_xml_path}"
        )

    return wavelengths


def read_enmap(
    filepath: Union[str, os.PathLike],
    wavelengths: Optional[List[float]] = None,
    method: str = "nearest",
    metadata_xml: Optional[str] = None,
    backend: Optional[str] = None,
    **kwargs: Any,
) -> xr.Dataset:
    """
    Reads EnMAP hyperspectral GeoTIFF (COG) and returns an xarray dataset.
    If wavelengths are not in the file, they will be extracted from the
    associated Metadata XML file in the same directory.
    Masks NoData values as NaN.
    """
    active = resolve_backend(backend)
    if active == "terrio":
        from terrio import hyperspectral as hs

        cube = hs.open_hyperspectral(
            filepath, sensor="enmap", metadata_xml=metadata_xml
        )
        ds = cube_to_xarray(cube, dims="yxw", lazy=True)
        if "wavelength" in ds.coords:
            rounded = [round(float(num), 2) for num in ds["wavelength"].values]
            ds = ds.assign_coords(wavelength=rounded)
        if "y" in ds.coords:
            ds["y"].attrs.setdefault("units", "m")
            ds["y"].attrs.setdefault("standard_name", "projection_y_coordinate")
        if "x" in ds.coords:
            ds["x"].attrs.setdefault("units", "m")
            ds["x"].attrs.setdefault("standard_name", "projection_x_coordinate")

        global_atts = dict(ds.attrs)
        global_atts["Conventions"] = "CF-1.6"
        ds.attrs = {
            "units": "unitless",
            "_FillValue": 0,
            "grid_mapping": "crs",
            "standard_name": "reflectance",
            "long_name": "surface reflectance",
        }
        ds.attrs.update(global_atts)
        ds.attrs["_FillValue"] = 0
        crs_str = get_crs(ds)
        if crs_str:
            ds.attrs["crs"] = crs_str

        if wavelengths is not None:
            ds = ds.sel(wavelength=wavelengths, method=method, **kwargs)
        return ds

    import rioxarray  # noqa: F401 -- registers .rio accessor

    ds = xr.open_dataset(filepath, engine="rasterio")

    if "wavelength" in ds:
        wavelength = ds["wavelength"].values.tolist()
    elif "wavelength" in ds.attrs:
        wavelength = [
            float(w) for w in str(ds.attrs["wavelength"]).replace(",", " ").split()
        ]
    else:
        if metadata_xml is not None:
            xml_path = metadata_xml
        else:
            folder = os.path.dirname(os.fspath(filepath))
            pattern_lower = os.path.join(folder, "*METADATA.xml")
            pattern_upper = os.path.join(folder, "*METADATA.XML")

            matches = glob.glob(pattern_lower) + glob.glob(pattern_upper)
            if not matches:
                raise ValueError(
                    f"No wavelength information in GeoTIFF and no matching METADATA XML found in {folder}"
                )
            xml_path = matches[0]
        wavelength = _extract_enmap_wavelengths_from_xml(xml_path)

    wavelength = [round(float(num), 2) for num in wavelength]

    cols, rows = ds.x.size, ds.y.size
    rio_transform = ds.rio.transform()
    xres, _, xmin, _, yres, ymax = list(rio_transform)[:6]
    xarr = np.array([xmin + i * xres for i in range(cols)])
    yarr = np.array([ymax + i * yres for i in range(rows)])

    ds["y"] = xr.DataArray(
        yarr,
        dims=("y",),
        attrs={"units": "m", "standard_name": "projection_y_coordinate"},
    )
    ds["x"] = xr.DataArray(
        xarr,
        dims=("x",),
        attrs={"units": "m", "standard_name": "projection_x_coordinate"},
    )

    # Dataset attributes
    global_atts = ds.attrs
    global_atts["Conventions"] = "CF-1.6"
    ds.attrs = {
        "units": "unitless",
        "_FillValue": 0,
        "grid_mapping": "crs",
        "standard_name": "reflectance",
        "long_name": "surface reflectance",
    }
    ds.attrs.update(global_atts)

    ds = ds.transpose("y", "x", "band")
    ds = ds.rename({"band": "wavelength", "band_data": "reflectance"})
    ds.coords["wavelength"] = wavelength

    if ds.rio.crs:
        ds.attrs["crs"] = ds.rio.crs.to_string()
    ds.rio.write_transform(rio_transform)

    if wavelengths is not None:
        ds = ds.sel(wavelength=wavelengths, method=method, **kwargs)

    return ds


def enmap_to_image(
    dataset: Union[xr.Dataset, str, os.PathLike],
    wavelengths: Optional[np.ndarray] = None,
    method: str = "nearest",
    output: Optional[str] = None,
    scale_factor: float = 10000.0,
    rgb_wavelengths: Optional[List[float]] = None,
    backend: Optional[str] = None,
    **kwargs: Any,
):
    """
    Converts an EnMAP dataset to an RGB image.
    Automatically masks NoData and scales reflectance if needed.

    Args:
        dataset (Union[xr.Dataset, str]): Path or xarray Dataset.
        wavelengths (np.ndarray, optional): Wavelengths to select.
        method (str): Selection method ("nearest" by default).
        output (str, optional): File path to save image. If None, returns an in-memory raster object.
        scale_factor (float): Scale factor to convert integer reflectance to 0–1.
        rgb_wavelengths (list, optional): Wavelengths (nm) to use for RGB, e.g., [660, 560, 480].
        backend (str, optional): I/O backend to use (``"terrio"`` or ``"legacy"``).
            Defaults to the active HyperCoast I/O backend.
        **kwargs: Passed to the raster writer or leafmap.array_to_image().
    """
    active = resolve_backend(backend)

    if isinstance(dataset, (str, os.PathLike)):
        dataset = read_enmap(dataset, method=method, backend=active)

    if wavelengths is not None:
        dataset = dataset.sel(wavelength=wavelengths, method=method)
    elif rgb_wavelengths is not None:
        dataset = dataset.sel(wavelength=rgb_wavelengths, method=method)
    else:
        rgb_wavelengths = [660, 560, 480]  # Red, Green, Blue in nm
        dataset = dataset.sel(wavelength=rgb_wavelengths, method="nearest")

    arr = dataset["reflectance"]

    if "_FillValue" in dataset.attrs:
        nodata = dataset.attrs["_FillValue"]
        arr = arr.where(arr != nodata)

    if scale_factor and float(np.nanmax(arr.values)) > 1.5:
        arr = arr / scale_factor

    return export_to_image(
        arr,
        output=output,
        backend=active,
        transpose=False,
        dtype=np.float32,
        **kwargs,
    )


def extract_enmap(ds: xr.Dataset, lat: float, lon: float) -> xr.DataArray:
    """
    Extracts EnMAP reflectance spectrum from a given xarray Dataset.

    Args:
        ds (xarray.Dataset): The dataset containing the EnMAP data.
        lat (float): The latitude of the point to extract.
        lon (float): The longitude of the point to extract.

    Returns:
        xarray.DataArray: The extracted spectrum with wavelength as coordinate.
    """
    crs = get_crs(ds)
    if not crs:
        raise ValueError("Dataset has no CRS in attributes.")

    x, y = convert_coords([[lat, lon]], "epsg:4326", crs)[0]

    values = ds.sel(x=x, y=y, method="nearest")["reflectance"].values

    da = xr.DataArray(
        values,
        dims=["wavelength"],
        coords={"wavelength": ds.coords["wavelength"]},
        name="reflectance",
    )

    return da
