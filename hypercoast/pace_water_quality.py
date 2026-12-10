# SPDX-FileCopyrightText: 2026 Bingqing Liu
# SPDX-License-Identifier: MIT AND CC-BY-4.0
# Inference-only code ported from Coastal-Water-Quality at 06fe425.

"""Pretrained PACE-OCI AOP inference on the native swath."""

import json
import os
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import xarray as xr

from ._pace_assets import get_artifacts

__all__ = [
    "predict_pace_water_quality",
    "predict_pace_chla",
    "predict_pace_tss",
    "predict_pace_acdom",
]


_PRODS = {
    "chla": ("chl-a", "chla", "chlorophyll-a concentration", "mg m-3"),
    "tss": ("tss", "tss", "total suspended solids concentration", "g m-3"),
    "acdom": ("acdom", "acdom440", "CDOM absorption coefficient at 440 nm", "m-1"),
}


def _model_inputs(model_dir):
    override = model_dir or os.environ.get("COASTAL_WATER_QUALITY_PACE_MODELS")
    if override is None:
        return get_artifacts()
    directory = Path(override).expanduser().resolve(strict=True)
    if not directory.is_dir():
        raise NotADirectoryError(directory)
    return directory


def _predict(aop_file, model_dir, output_dir, products):
    if any(
        find_spec(name) is None for name in ("torch", "netCDF4", "pytorch_lightning")
    ):
        raise ImportError('PACE prediction requires pip install "hypercoast[ml]".')
    from netCDF4 import Dataset

    from .pace import read_pace

    source = Path(aop_file).expanduser().resolve(strict=True)
    if not source.is_file():
        raise ValueError("Expected a local NASA PACE OCI Level-2 AOP NetCDF file.")
    with Dataset(source) as raw:
        geo = raw.groups.get("geophysical_data")
        nav = raw.groups.get("navigation_data")
        if (
            geo is None
            or "Rrs" not in geo.variables
            or nav is None
            or any(key not in nav.variables for key in ("latitude", "longitude"))
        ):
            raise ValueError(
                "Expected L2 AOP Rrs with native latitude and longitude, not SFREFL."
            )

    destination = (
        Path(output_dir).expanduser().resolve() if output_dir is not None else None
    )
    if destination is not None and destination.exists():
        raise FileExistsError(f"Choose a new output directory: {destination}")
    directory = _model_inputs(model_dir)
    options = (
        directory / "pace_input_inventory.json",
        directory.parent / "pace_input_inventory.json",
    )
    manifest_path = next((f for f in options if f.is_file()), None)
    if manifest_path is None:
        raise FileNotFoundError(
            "pace_input_inventory.json is missing from the model bundle."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    bands = manifest["products"]["chla"]["bands_nm"]
    old_keys = [_PRODS[name][1] for name in products]
    if any(manifest["products"][key]["bands_nm"] != bands for key in old_keys):
        raise ValueError("The PACE bundle's model wavelengths do not match.")

    from ._pace_runtime import load_models, predict

    with read_pace(str(source)) as dataset:
        try:
            reflectance = dataset["Rrs"].sel(wavelength=bands)
        except KeyError as exc:
            raise ValueError(
                "The AOP file does not contain the exact PACE model bands."
            ) from exc
        if not np.array_equal(reflectance.wavelength.values, bands):
            raise ValueError("Unexpected PACE wavelength sequence.")
        if reflectance.ndim != 3 or reflectance.dims[-1] != "wavelength":
            raise ValueError("Expected a swath with a wavelength axis.")
        rrs = reflectance.values.astype(np.float32, copy=False)
        lat = reflectance.latitude.values.copy()
        lon = reflectance.longitude.values.copy()
    if lat.shape != rrs.shape[:2] or lon.shape != lat.shape:
        raise ValueError(
            "PACE latitude and longitude do not align with the reflectance swath."
        )

    eligible = np.isfinite(rrs).all(axis=-1) & np.isfinite(lat) & np.isfinite(lon)
    eligible &= rrs[..., bands.index(560)] >= rrs[..., bands.index(440)]
    count = int(eligible.sum())
    if count == 0:
        raise ValueError("No PACE pixels pass the model's original spectral screen.")
    pixels = rrs[eligible]
    del rrs
    models = load_models(manifest, directory, old_keys)
    dims = ("scan", "pixel")
    result = xr.Dataset(
        coords={
            "latitude": (dims, lat, {"units": "degrees_north"}),
            "longitude": (dims, lon, {"units": "degrees_east"}),
        },
        attrs={
            "source_granule": source.name,
            "input": "NASA PACE OCI L2 AOP Rrs",
            "spectral_screen": "Finite spectra and Rrs(560) >= Rrs(440)",
            "qa_note": "Original model spectral screen; no additional NASA flag filtering applied.",
        },
    )
    for name, old_key in zip(products, old_keys):
        y = predict(old_key, models, pixels)
        if y.size != count or not np.isfinite(y).all():
            raise ValueError(f"Nonfinite or misaligned prediction: {name}.")
        layer = np.full(lat.shape, np.nan, dtype=np.float32)
        layer[eligible] = y
        _, _, label, unit = _PRODS[name]
        metadata = {"long_name": label, "units": unit, "source_granule": source.name}
        if name == "acdom":
            metadata["reference_wavelength_nm"] = 440
        result[name] = (dims, layer, metadata)

    if destination is not None:
        destination.mkdir(parents=True, exist_ok=False)
        result.to_netcdf(destination / f"{source.stem}.CoastalWQ.nc", engine="netcdf4")
    return result if len(products) > 1 else result[products[0]]


def predict_pace_water_quality(aop_file, *, model_dir=None, output_dir=None):
    """Run three pretrained models on the native NASA PACE OCI L2 AOP swath.

    The default model files are fetched and checksum-verified on first use.
    Use model_dir to select an existing local model bundle. The legacy
    COASTAL_WATER_QUALITY_PACE_MODELS environment override is still supported.
    SFREFL is not an inference input. Output is returned in memory unless a
    new output_dir is supplied for NetCDF export.
    """
    return _predict(aop_file, model_dir, output_dir, tuple(_PRODS))


def predict_pace_chla(aop_file, *, model_dir=None, output_dir=None):
    """Predict only chlorophyll-a (mg m-3) from a local PACE L2 AOP file."""
    return _predict(aop_file, model_dir, output_dir, ("chla",))


def predict_pace_tss(aop_file, *, model_dir=None, output_dir=None):
    """Predict only total suspended solids (g m-3) from a local PACE L2 AOP file."""
    return _predict(aop_file, model_dir, output_dir, ("tss",))


def predict_pace_acdom(aop_file, *, model_dir=None, output_dir=None):
    """Predict only CDOM absorption at 440 nm (m-1) from a local PACE L2 AOP file."""
    return _predict(aop_file, model_dir, output_dir, ("acdom",))
