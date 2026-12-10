# SPDX-FileCopyrightText: 2026 Bingqing Liu
# SPDX-License-Identifier: MIT
# Inference-only adaptation of bingqing-liu/Coastal-Water-Quality (678598f).
"""Predict coastal water quality from Sentinel-2 MSI ACOLITE L2W data."""

from importlib.util import find_spec
from pathlib import Path

__all__ = ["predict_msi_chla", "predict_msi_tss", "predict_msi_acdom"]


def _predict(l2w, product, cache_dir):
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

    The optional cache root holds verified model files. Returns a geolocated
    xarray.DataArray on the input L2W grid. Does not run ACOLITE or plot data.
    """
    return _predict(l2w, "chla", cache_dir)


def predict_msi_tss(l2w, *, cache_dir=None):
    """Predict total suspended solids (g m-3) on the input MSI L2W grid."""
    return _predict(l2w, "tss", cache_dir)


def predict_msi_acdom(l2w, *, cache_dir=None):
    """Predict CDOM absorption at 440 nm (m-1) on the input MSI L2W grid."""
    return _predict(l2w, "acdom", cache_dir)
