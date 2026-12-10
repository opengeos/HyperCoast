# SPDX-FileCopyrightText: 2026 Bingqing Liu
# SPDX-License-Identifier: MIT
# Inference-only adaptation of bingqing-liu/Coastal-Water-Quality (678598f).
import io
import pickle
import threading
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
import xarray as xr

from .assets import MODEL_VERSION, get_asset
from .model_inference import (
    infer_minmax,
    infer_robust,
    preprocess_emit_data_minmax,
    preprocess_emit_data_Robust,
)
from .moe_model import MoE_VAE
from .preprocess import LogScaler, RobustMinMaxScaler

MODELS = {
    "chla": (
        "Chl-a",
        [443, 492, 560, 665, 704, 740],
        [128, 64, 32],
        [32, 64, 128],
        30,
        "mg m-3",
    ),
    "tss": (
        "TSS",
        [443, 492, 560, 665, 704, 740, 783, 833, 865],
        [128, 64, 32],
        [32, 64, 128],
        50,
        "g m-3",
    ),
    "acdom": ("aCDOM440", [443, 492, 560, 665, 704], [64, 32], [32, 64], 5, "m-1"),
}


LABELS = {
    "chla": ("Chlorophyll-a", "mg m⁻³"),
    "tss": ("Total suspended solids", "g m⁻³"),
    "acdom": ("CDOM absorption at 440 nm", "m⁻¹"),
}


_SAFE_GLOBALS_LOCK = threading.Lock()


class _ScalerUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        safe = {
            ("preprocess", "RobustMinMaxScaler"): RobustMinMaxScaler,
            ("preprocess", "LogScaler"): LogScaler,
            ("collections", "OrderedDict"): OrderedDict,
            ("torch._utils", "_rebuild_tensor_v2"): torch._utils._rebuild_tensor_v2,
            ("torch.storage", "_load_from_bytes"): lambda b: torch.load(
                io.BytesIO(b), map_location="cpu", weights_only=True
            ),
        }
        if (module, name) not in safe:
            raise pickle.UnpicklingError(f"Unexpected MSI scaler type: {module}.{name}")
        return safe[(module, name)]


def predict(l2w, product, cache_dir=None):
    """Thin wrapper around the tested Sentinel-2 model and scalers."""
    folder, bands, encoder, decoder, _, units = MODELS[product]
    l2w = Path(l2w)

    def model_file(name):
        return get_asset(f"{folder}/{name}", cache_dir)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = MoE_VAE(
        input_dim=len(bands),
        output_dim=1,
        latent_dim=16,
        encoder_hidden_dims=encoder,
        decoder_hidden_dims=decoder,
        activation="leakyrelu",
        use_norm="layer",
        use_dropout=False,
        use_softplus_output=product == "chla",
        num_experts=4,
        k=2,
        noisy_gating=True,
    ).to(device)
    model.load_state_dict(
        torch.load(
            model_file("best_model_minloss.pth"), map_location=device, weights_only=True
        )
    )
    model.eval()
    if product == "chla":
        test, rrs, mask, latitude, longitude = preprocess_emit_data_minmax(
            nc_path=str(l2w),
            diff_before_norm=False,
            diff_after_norm=False,
            full_band_wavelengths=np.array(bands),
            use_spectral_mask=False,
        )
        result = infer_minmax(model, test, rrs, mask, log_offset=1)
    else:
        with model_file("scalers_Rrs_real.pkl").open("rb") as stream:
            input_scaler = _ScalerUnpickler(stream).load()
        scaler_path = model_file("scaler.pt")
        with _SAFE_GLOBALS_LOCK:
            with torch.serialization.safe_globals(
                [
                    (RobustMinMaxScaler, "preprocess.RobustMinMaxScaler"),
                    (LogScaler, "preprocess.LogScaler"),
                ]
            ):
                output_scaler = torch.load(
                    scaler_path, map_location="cpu", weights_only=True
                )
        test, rrs, mask, latitude, longitude = preprocess_emit_data_Robust(
            nc_path=str(l2w),
            scaler_Rrs=input_scaler,
            full_band_wavelengths=np.array(bands),
            use_spectral_mask=False,
        )
        result = infer_robust(model, test, rrs, mask, output_scaler)
    with xr.open_dataset(l2w) as ds:
        lat, lon = ds.lat.values, ds.lon.values
    if result.shape != lat.shape or any(
        not np.array_equal(np.ma.filled(a, np.nan), b, equal_nan=True)
        for a, b in ((latitude, lat), (longitude, lon))
    ):
        raise ValueError("Prediction does not match the L2W geolocation grid.")
    return xr.DataArray(
        result,
        dims=("y", "x"),
        name=product,
        coords={"latitude": (("y", "x"), lat), "longitude": (("y", "x"), lon)},
        attrs={
            "units": units,
            "long_name": LABELS[product][0],
            "model_version": MODEL_VERSION,
        },
    )
