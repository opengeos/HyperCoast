# SPDX-FileCopyrightText: 2026 Bingqing Liu
# SPDX-FileCopyrightText: 2026 Qiusheng Wu <giswqs@gmail.com>
# SPDX-License-Identifier: MIT AND CC-BY-4.0
# Prediction entry point adapted from bingqing-liu/Coastal-Water-Quality (06fe425).
"""Public, inference-only functions for Coastal Water Quality."""

import shutil
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

from ._emit_inference.assets import get_artifacts

__all__ = [
    "predict_emit_water_quality",
    "predict_emit_chla",
    "predict_emit_tss",
    "predict_emit_acdom",
]

_HERE = Path(__file__).resolve().parent / "_emit_inference"


def predict_emit_water_quality(l2w, *, output_dir=None):
    """Predict Chl-a, TSS and aCDOM(440) from an ACOLITE EMIT L2W file.

    The versioned EMIT model bundle runs on CPU. This function does not
    download a scene, run atmospheric correction or plot anything.

    Args:
        l2w (str): Path to a local ACOLITE EMIT Level-2 Water NetCDF file
            containing the ``Rrs_*`` variables. NASA EMIT Level-2A surface
            reflectance is not an accepted input.
        output_dir (str, optional): New directory in which to save
            ``predictions.nc`` and ``predictions.npz``. It must not already
            exist. Defaults to None, which keeps the results in memory only.

    Returns:
        xarray.Dataset: The ``chla`` (mg m-3), ``tss`` (g m-3) and ``acdom``
            (m-1) variables on the native EMIT swath, with ``lat`` and
            ``lon`` coordinates.

    Raises:
        ImportError: If PyTorch is not installed.
        ValueError: If the input is not an ACOLITE EMIT L2W file.
        FileExistsError: If ``output_dir`` already exists.
        RuntimeError: If the prediction worker fails.
    """
    return _predict(l2w, output_dir=output_dir)


def predict_emit_chla(l2w, *, output_dir=None):
    """Predict chlorophyll-a from an ACOLITE EMIT L2W file.

    Args:
        l2w (str): Path to a local ACOLITE EMIT Level-2 Water NetCDF file.
        output_dir (str, optional): New directory in which to save the
            prediction files. Defaults to None.

    Returns:
        xarray.DataArray: Chlorophyll-a concentration (mg m-3) with ``lat``
            and ``lon`` coordinates.
    """
    return _predict(l2w, output_dir=output_dir, product="chla")


def predict_emit_tss(l2w, *, output_dir=None):
    """Predict total suspended solids from an ACOLITE EMIT L2W file.

    Args:
        l2w (str): Path to a local ACOLITE EMIT Level-2 Water NetCDF file.
        output_dir (str, optional): New directory in which to save the
            prediction files. Defaults to None.

    Returns:
        xarray.DataArray: Total suspended solids (g m-3) with ``lat`` and
            ``lon`` coordinates.
    """
    return _predict(l2w, output_dir=output_dir, product="tss")


def predict_emit_acdom(l2w, *, output_dir=None):
    """Predict aCDOM(440) from an ACOLITE EMIT L2W file.

    Args:
        l2w (str): Path to a local ACOLITE EMIT Level-2 Water NetCDF file.
        output_dir (str, optional): New directory in which to save the
            prediction files. Defaults to None.

    Returns:
        xarray.DataArray: CDOM absorption coefficient at 440 nm (m-1) with
            ``lat`` and ``lon`` coordinates.
    """
    return _predict(l2w, output_dir=output_dir, product="acdom")


def _predict(l2w, *, output_dir, product=None):
    """Validate the input, fetch the models and run the prediction worker.

    Args:
        l2w (str): Path to a local ACOLITE EMIT Level-2 Water NetCDF file.
        output_dir (str | None): New directory for the prediction files, or
            None to use a temporary directory.
        product (str, optional): One of ``chla``, ``tss`` or ``acdom``, or
            None for all three.

    Returns:
        xarray.Dataset | xarray.DataArray: All products, or the one requested.
    """
    if find_spec("torch") is None or find_spec("netCDF4") is None:
        raise ImportError(
            'EMIT prediction needs PyTorch and netCDF4. Install them with pip install "hypercoast[ml]".'
        )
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

    model_dir = get_artifacts()

    def predict(destination):
        """Run the worker into ``destination`` and load its NetCDF output.

        Args:
            destination (Path): New directory for the worker's output files.

        Returns:
            xarray.Dataset | xarray.DataArray: The loaded predictions.
        """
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
        try:
            # Create the directory here so cleanup only removes what this call made.
            destination.mkdir(parents=True)
        except FileExistsError:
            raise FileExistsError(
                f"Choose a new prediction directory: {destination}"
            ) from None
        try:
            return predict(destination)
        except BaseException:
            # Remove a partial output so a retry with the same path can succeed.
            shutil.rmtree(destination, ignore_errors=True)
            raise
    with TemporaryDirectory(prefix="cwq-emit-") as directory:
        return predict(Path(directory) / "predictions")
