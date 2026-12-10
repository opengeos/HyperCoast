# SPDX-FileCopyrightText: 2026 Bingqing Liu
# SPDX-License-Identifier: MIT
# Inference-only adaptation of bingqing-liu/Coastal-Water-Quality (678598f).
"""Predict coastal water quality from Sentinel-2 MSI ACOLITE L2W data."""

from importlib.util import find_spec
from pathlib import Path

__all__ = ["predict_msi_chla", "predict_msi_tss", "predict_msi_acdom"]


def _predict(l2w, product, cache_dir):
    """Validate inputs and dispatch Sentinel-2 MSI water-quality prediction.

    Args:
        l2w: Path to a local ACOLITE Sentinel-2 MSI ``*_L2W.nc`` NetCDF file.
        product: Product key (``'chla'``, ``'tss'``, or ``'acdom'``).
        cache_dir: Optional directory for caching verified model artifacts.

    Returns:
        xarray.DataArray: Predicted product on the input L2W grid.

    Raises:
        FileNotFoundError: If ``l2w`` does not exist.
        ValueError: If ``l2w`` is not an ACOLITE ``*_L2W.nc`` file.
        ImportError: If optional ``hypercoast[ml]`` dependencies are missing.
    """
    path = Path(l2w)
    if not path.is_file():
        raise FileNotFoundError(path)
    if not path.name.lower().endswith("_l2w.nc"):
        raise ValueError(
            "Expected an ACOLITE Sentinel-2 MSI *_L2W.nc file with Rrs bands."
        )
    if any(
        find_spec(package) is None
        for package in ("torch", "pytorch_lightning", "netCDF4")
    ):
        raise ImportError('MSI inference requires pip install "hypercoast[ml]".')
    from ._msi_inference.predict import predict

    return predict(path, product, cache_dir)


def predict_msi_chla(l2w, *, cache_dir=None):
    """Predict chlorophyll-a (mg m-3) from an ACOLITE Sentinel-2 MSI L2W NetCDF.

    Args:
        l2w: Path to a local ACOLITE Sentinel-2 MSI ``*_L2W.nc`` file.
        cache_dir: Optional directory root for verified model artifacts.

    Returns:
        xarray.DataArray: Geolocated chlorophyll-a prediction on the input L2W grid.

    Raises:
        FileNotFoundError: If ``l2w`` does not exist.
        ValueError: If ``l2w`` is not an ACOLITE ``*_L2W.nc`` file.
        ImportError: If optional ``hypercoast[ml]`` dependencies are missing.
    """
    return _predict(l2w, "chla", cache_dir)


def predict_msi_tss(l2w, *, cache_dir=None):
    """Predict total suspended solids (g m-3) on the input MSI L2W grid.

    Args:
        l2w: Path to a local ACOLITE Sentinel-2 MSI ``*_L2W.nc`` file.
        cache_dir: Optional directory root for verified model artifacts.

    Returns:
        xarray.DataArray: Geolocated TSS prediction on the input L2W grid.

    Raises:
        FileNotFoundError: If ``l2w`` does not exist.
        ValueError: If ``l2w`` is not an ACOLITE ``*_L2W.nc`` file.
        ImportError: If optional ``hypercoast[ml]`` dependencies are missing.
    """
    return _predict(l2w, "tss", cache_dir)


def predict_msi_acdom(l2w, *, cache_dir=None):
    """Predict CDOM absorption at 440 nm (m-1) on the input MSI L2W grid.

    Args:
        l2w: Path to a local ACOLITE Sentinel-2 MSI ``*_L2W.nc`` file.
        cache_dir: Optional directory root for verified model artifacts.

    Returns:
        xarray.DataArray: Geolocated aCDOM(440) prediction on the input L2W grid.

    Raises:
        FileNotFoundError: If ``l2w`` does not exist.
        ValueError: If ``l2w`` is not an ACOLITE ``*_L2W.nc`` file.
        ImportError: If optional ``hypercoast[ml]`` dependencies are missing.
    """
    return _predict(l2w, "acdom", cache_dir)
