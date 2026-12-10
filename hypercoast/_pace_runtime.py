# SPDX-FileCopyrightText: 2026 Bingqing Liu
# SPDX-License-Identifier: CC-BY-4.0
# Inference-only code ported from Coastal-Water-Quality at 06fe425.

import collections
import io
import pickle

import numpy as np
import torch

from ._pace_model import MoE_VAE
from ._pace_scalers import LogScaler, RobustMinMaxScaler

FOLDERS = {"chla": "chl-a", "tss": "tss", "acdom440": "acdom"}


def safe_storage(raw):
    return torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)


class ScalerReader(pickle.Unpickler):
    """Allow only the exact reviewed symbols in the two supplied input scalers."""

    def find_class(self, module, name):
        allowed = {
            ("preprocess", "RobustMinMaxScaler"): RobustMinMaxScaler,
            ("torch._utils", "_rebuild_tensor_v2"): torch._utils._rebuild_tensor_v2,
            ("torch.storage", "_load_from_bytes"): safe_storage,
            ("collections", "OrderedDict"): collections.OrderedDict,
        }
        if (module, name) not in allowed:
            raise pickle.UnpicklingError(f"Disallowed scaler symbol: {module}.{name}")
        return allowed[(module, name)]


def load_models(manifest, directory, products):
    result = {}
    for key in products:
        p = directory / FOLDERS[key]
        model = MoE_VAE(**manifest["products"][key]["architecture_settings"]).eval()
        state = torch.load(
            p / "best_model_minloss.pth", map_location="cpu", weights_only=True
        )
        model.load_state_dict(state, strict=True)
        rrs_scaler, y_scalers = None, None
        if key != "chla":
            with (p / "scalers_Rrs_real.pkl").open("rb") as f:
                rrs_scaler = ScalerReader(f).load()
            with torch.serialization.safe_globals(
                [
                    (RobustMinMaxScaler, "preprocess.RobustMinMaxScaler"),
                    (LogScaler, "preprocess.LogScaler"),
                ]
            ):
                y_scalers = torch.load(
                    p / "scaler.pt", map_location="cpu", weights_only=True
                )
        result[key] = model, rrs_scaler, y_scalers
    return result


@torch.inference_mode()
def predict(key, models, pixels):
    model, rrs_scaler, y_scalers = models[key]
    result = []
    for batch in torch.from_numpy(pixels).split(2048):
        if key == "chla":
            minimum = batch.amin(1, keepdim=True)
            spread = batch.amax(1, keepdim=True) - minimum
            spread = torch.where(
                spread < 10 * torch.finfo(batch.dtype).eps, 1.0, spread
            )
            inputs = (batch - minimum) / spread * 9 + 1
        else:
            inputs = rrs_scaler.transform(batch)
        y = model(inputs)["pred_y"]
        original = (
            (10**y - 1)
            if key == "chla"
            else y_scalers["log"].inverse_transform(
                y_scalers["robust"].inverse_transform(y)
            )
        )
        result.append(original.numpy().reshape(-1))
    return np.concatenate(result)
