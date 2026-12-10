# SPDX-FileCopyrightText: 2026 Bingqing Liu
# SPDX-License-Identifier: CC-BY-4.0
# Adapted from bingqing-liu/Coastal-Water-Quality, commit 06fe425.

"""Inference-only worker; isolated to preserve scaler module names and CPU settings."""

import argparse
from pathlib import Path

import inference_runtime as ep
import netCDF4 as nc
import numpy as np
import torch

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("l2w", type=Path)
parser.add_argument("out", type=Path)
parser.add_argument("modeldir", type=Path)
parser.add_argument("keys", nargs="+", choices=("chla", "tss", "acdom"))
args = parser.parse_args()
l2, out, modeldir, keys = args.l2w, args.out, args.modeldir, args.keys
product_to_model = {"chla": "chla", "tss": "tss", "acdom": "acdom440"}
model_keys = [product_to_model[key] for key in keys]
out.mkdir(parents=True, exist_ok=False)

torch.set_num_threads(4)
models = ep.load_models(modeldir, torch.device("cpu"), products=model_keys)


def f(n, k):
    return np.ma.filled(n[k][:].astype(np.float32), np.nan)


with nc.Dataset(l2) as n:
    lat, lon = f(n, "lat"), f(n, "lon")
    wave_names = [k for k in n.variables if k.startswith("Rrs_")]
    if not wave_names:
        raise ValueError("The input has no ACOLITE Rrs_* bands.")
    required = sorted({band for key in model_keys for band in ep.PRODUCT_BANDS[key]})
    missing = [f"Rrs_{band}" for band in required if f"Rrs_{band}" not in n.variables]
    if missing:
        raise ValueError(
            "L2W is missing required EMIT model bands: " + ", ".join(missing)
        )
    getbands = lambda w: f"Rrs_{w}"
    arrays = {}
    for key, modelkey in zip(keys, model_keys):
        bands = list(dict.fromkeys(getbands(w) for w in ep.PRODUCT_BANDS[modelkey]))
        assert len(bands) == len(ep.PRODUCT_BANDS[modelkey])
        cfg = models[modelkey]
        pred = np.full(lat.shape, np.nan, dtype=np.float32)
        for start in range(0, lat.shape[0], 128):
            sl = slice(start, start + 128)
            cube = np.stack(
                [np.ma.filled(n[k][sl, :].astype(np.float32), np.nan) for k in bands],
                axis=-1,
            )
            ix = [bands.index(getbands(w)) for w in (440, 559)]
            ok = np.isfinite(cube).all(axis=-1) & (cube[..., ix[0]] <= cube[..., ix[1]])
            spectra = cube[ok]
            if len(spectra) == 0:
                continue
            if key == "chla":
                lowest = spectra.min(axis=1, keepdims=True)
                span = spectra.max(axis=1, keepdims=True) - lowest
                scale = 9 / np.where(span < 10 * np.finfo(np.float32).eps, 1, span)
                spectra = spectra * scale + (1 - lowest * scale)
            else:
                spectra = cfg["scaler_Rrs"].transform(torch.from_numpy(spectra)).numpy()
            results = []
            with torch.inference_mode():
                for batch in torch.from_numpy(spectra).split(
                    1024 if key == "chla" else 2048
                ):
                    z = cfg["model"](batch)["pred_y"].cpu()
                    if key == "chla":
                        z = (10 ** z.numpy()) - 1
                    else:
                        sc = cfg["scaler_dict"]
                        z = (
                            sc["log"]
                            .inverse_transform(sc["robust"].inverse_transform(z))
                            .numpy()
                        )
                    results.append(z.reshape(-1))
            pred[sl][ok] = np.concatenate(results)
        arrays[key] = pred

np.savez_compressed(out / "predictions.npz", lat=lat, lon=lon, **arrays)
maps = {product_to_model[key]: array for key, array in arrays.items()}
ep.save_products_to_nc(
    {"latitude": lat, "longitude": lon, **maps}, str(out / "predictions.nc")
)
