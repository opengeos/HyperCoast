# SPDX-FileCopyrightText: 2026 Bingqing Liu
# SPDX-FileCopyrightText: 2026 Qiusheng Wu <giswqs@gmail.com>
# SPDX-License-Identifier: MIT AND CC-BY-4.0
# Prediction entry point adapted from bingqing-liu/Coastal-Water-Quality (06fe425).
"""Public, inference-only functions for Coastal Water Quality."""

import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

__all__ = [
    "predict_emit_water_quality",
    "predict_emit_chla",
    "predict_emit_tss",
    "predict_emit_acdom",
]
from ._emit_inference.assets import get_artifacts

_HERE = Path(__file__).resolve().parent / "_emit_inference"


def predict_emit_water_quality(l2w, *, output_dir=None):
    """Return Chl-a, TSS, and aCDOM(440) on the native EMIT swath.

    l2w
        Local ACOLITE EMIT Level-2 Water NetCDF containing the Rrs_* variables.
        NASA EMIT Level-2A surface reflectance is not an accepted input.
    output_dir
        Optional new directory where predictions.nc and predictions.npz are
        saved. Without it, outputs are temporary and the returned xarray
        Dataset is loaded into memory before the temporary files are removed.

    This function runs the versioned EMIT bundle on CPU. It does not
    download a scene, run atmospheric correction, or plot anything.
    """
    return _predict(l2w, output_dir=output_dir)


def predict_emit_chla(l2w, *, output_dir=None):
    """Run only chlorophyll-a inference and return its geolocated DataArray (mg m-3)."""
    return _predict(l2w, output_dir=output_dir, product="chla")


def predict_emit_tss(l2w, *, output_dir=None):
    """Run only total suspended solids inference and return its geolocated DataArray (g m-3)."""
    return _predict(l2w, output_dir=output_dir, product="tss")


def predict_emit_acdom(l2w, *, output_dir=None):
    """Run only aCDOM(440) inference and return its geolocated DataArray (m-1)."""
    return _predict(l2w, output_dir=output_dir, product="acdom")


def _predict(l2w, *, output_dir, product=None):
    import xarray as xr
    from netCDF4 import Dataset

    source = Path(l2w).expanduser().resolve(strict=True)
    if not source.is_file():
        raise ValueError(f"Expected a local ACOLITE L2W NetCDF file: {source}")
    with Dataset(source) as ds:
        geo = [ds.variables.get(key) for key in ("lat", "lon")]
        if (
            not any(key.startswith("Rrs_") for key in ds.variables)
            or any(var is None or var.ndim != 2 for var in geo)
            or geo[0].shape != geo[1].shape
        ):
            raise ValueError(
                "Expected ACOLITE EMIT L2W with Rrs_* bands and matched 2-D lat/lon."
            )

    if find_spec("torch") is None:
        raise ImportError("EMIT prediction needs PyTorch. Install hypercoast[ml].")
    model_dir = get_artifacts()

    def predict(destination):
        command = [
            sys.executable,
            str(_HERE / "predict.py"),
            str(source),
            str(destination),
            str(model_dir),
            *(("chla", "tss", "acdom") if product is None else (product,)),
        ]
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode:
            details = result.stderr.strip() or result.stdout.strip()
            raise RuntimeError(f"EMIT prediction failed:\n{details}")
        with xr.open_dataset(destination / "predictions.nc", engine="netcdf4") as ds:
            ds = ds.set_coords(["lat", "lon"])
            return (ds if product is None else ds[product]).load()

    if output_dir is not None:
        destination = Path(output_dir).expanduser().resolve()
        if destination.exists():
            raise FileExistsError(f"Choose a new prediction directory: {destination}")
        return predict(destination)
    with TemporaryDirectory(prefix="cwq-emit-") as directory:
        return predict(Path(directory) / "predictions")
