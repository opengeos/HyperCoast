# SPDX-FileCopyrightText: 2026 Bingqing Liu
# SPDX-License-Identifier: CC-BY-4.0
# Adapted from bingqing-liu/Coastal-Water-Quality, commit 06fe425.

"""Load the three released inference configurations and save native products."""

import os
import pickle

import numpy as np
import torch

try:
    from .inference_model import MoE_VAE
except ImportError:  # run as a script by predict.py, with this folder on sys.path
    from inference_model import MoE_VAE

BANDS_403_701 = [
    403,
    411,
    418,
    425,
    433,
    440,
    448,
    455,
    463,
    470,
    477,
    485,
    492,
    500,
    507,
    515,
    522,
    530,
    537,
    544,
    552,
    559,
    567,
    574,
    582,
    589,
    597,
    604,
    611,
    619,
    626,
    634,
    641,
    649,
    656,
    664,
    671,
    679,
    686,
    693,
    701,
]

BANDS_403_723 = BANDS_403_701 + [708, 716, 723]

BANDS_403_895 = BANDS_403_723 + [
    731,
    738,
    746,
    753,
    768,
    776,
    783,
    790,
    798,
    805,
    813,
    820,
    828,
    835,
    843,
    850,
    858,
    865,
    873,
    880,
    887,
    895,
]

PRODUCT_BANDS = {"chla": BANDS_403_723, "tss": BANDS_403_895, "acdom440": BANDS_403_701}


def _build_model(
    input_dim, encoder_hidden_dims, decoder_hidden_dims, use_softplus_output, device
):
    """Construct a MoE-VAE with the EMIT product architecture.

    Args:
        input_dim (int): Number of input spectral bands.
        encoder_hidden_dims (list[int]): Encoder hidden layer widths.
        decoder_hidden_dims (list[int]): Decoder hidden layer widths.
        use_softplus_output (bool): Whether to apply a softplus on the output
            (used for the chl-a model).
        device (torch.device): Device to place the model on.

    Returns:
        MoE_VAE: The constructed (untrained) model on ``device``.
    """
    return MoE_VAE(
        input_dim=input_dim,
        output_dim=1,
        latent_dim=16,
        encoder_hidden_dims=encoder_hidden_dims,
        decoder_hidden_dims=decoder_hidden_dims,
        activation="leakyrelu",
        use_norm="layer",
        use_dropout=False,
        use_softplus_output=use_softplus_output,
        num_experts=4,
        k=2,
        noisy_gating=True,
    ).to(device)


def load_models(model_dir, device, products=None):
    """Build the chl-a, TSS and aCDOM models and load their weights/scalers.

    Args:
        model_dir (str): Directory containing the ``Chl-a``, ``TSS`` and
            ``aCDOM440`` model subfolders.
        device (torch.device): Device to load the models onto.
        products: Optional subset of model keys. Defaults to all three.

    Note:
        The scalers are unpickled, which can run arbitrary code. Only pass a
        ``model_dir`` that ``assets.get_artifacts()`` has just verified
        against its pinned SHA-256 digests, in a cache only trusted users
        can write to.

    Returns:
        dict: Mapping of product name to a dict with the loaded ``model`` and,
            for TSS/aCDOM, the ``scaler_Rrs`` and ``scaler_dict`` objects.
    """
    selected = set(PRODUCT_BANDS if products is None else products)
    loaded = {}
    if "chla" in selected:
        chla_model = _build_model(
            input_dim=len(PRODUCT_BANDS["chla"]),
            encoder_hidden_dims=[128, 64, 32],
            decoder_hidden_dims=[32, 64, 128],
            use_softplus_output=True,
            device=device,
        )
        chla_model.load_state_dict(
            torch.load(
                os.path.join(model_dir, "Chl-a", "best_model_minloss.pth"),
                map_location=device,
                weights_only=True,
            )
        )
        chla_model.eval()
        loaded["chla"] = {"model": chla_model}
    if "tss" in selected:
        tss_model = _build_model(
            input_dim=len(PRODUCT_BANDS["tss"]),
            encoder_hidden_dims=[128, 64, 32],
            decoder_hidden_dims=[32, 64, 128],
            use_softplus_output=False,
            device=device,
        )
        tss_dir = os.path.join(model_dir, "TSS")
        tss_model.load_state_dict(
            torch.load(
                os.path.join(tss_dir, "best_model_minloss.pth"),
                map_location=device,
                weights_only=True,
            )
        )
        with open(os.path.join(tss_dir, "scalers_Rrs_real.pkl"), "rb") as f:
            tss_scaler_Rrs = pickle.load(f)
        tss_scaler_dict = torch.load(
            os.path.join(tss_dir, "scaler.pt"), map_location="cpu", weights_only=False
        )
        tss_model.eval()
        loaded["tss"] = {
            "model": tss_model,
            "scaler_Rrs": tss_scaler_Rrs,
            "scaler_dict": tss_scaler_dict,
        }
    if "acdom440" in selected:
        acdom_model = _build_model(
            input_dim=len(PRODUCT_BANDS["acdom440"]),
            encoder_hidden_dims=[64, 32],
            decoder_hidden_dims=[32, 64],
            use_softplus_output=False,
            device=device,
        )
        acdom_dir = os.path.join(model_dir, "aCDOM440")
        acdom_model.load_state_dict(
            torch.load(
                os.path.join(acdom_dir, "best_model_minloss.pth"),
                map_location=device,
                weights_only=True,
            )
        )
        with open(os.path.join(acdom_dir, "scalers_Rrs_real.pkl"), "rb") as f:
            acdom_scaler_Rrs = pickle.load(f)
        acdom_scaler_dict = torch.load(
            os.path.join(acdom_dir, "scaler.pt"), map_location="cpu", weights_only=False
        )
        acdom_model.eval()
        loaded["acdom440"] = {
            "model": acdom_model,
            "scaler_Rrs": acdom_scaler_Rrs,
            "scaler_dict": acdom_scaler_dict,
        }
    return loaded


def save_products_to_nc(maps, output_nc):
    """Write the merged chl-a / TSS / aCDOM maps to a multi-variable NetCDF.

    The variables share the L2W swath geolocation (2D ``lat``/``lon``), so the
    output preserves the native scene geometry.

    Args:
        maps (dict): ``latitude`` and ``longitude`` arrays plus the predicted
            ``chla``, ``tss`` and/or ``acdom440`` maps.
        output_nc (str): Output NetCDF path.

    Returns:
        str: The path to the written NetCDF.
    """
    import xarray as xr

    os.makedirs(os.path.dirname(output_nc) or ".", exist_ok=True)
    dims = ("y", "x")
    metadata = {
        "chla": ("chla", "chlorophyll-a concentration", "mg m-3"),
        "tss": ("tss", "total suspended solids", "g m-3"),
        "acdom": ("acdom440", "CDOM absorption coefficient at 440 nm", "m-1"),
    }
    fields = {
        name: (dims, maps[key], {"long_name": label, "units": units})
        for name, (key, label, units) in metadata.items()
        if key in maps
    }
    fields["lat"] = (
        dims,
        maps["latitude"],
        {"long_name": "latitude", "units": "degrees_north"},
    )
    fields["lon"] = (
        dims,
        maps["longitude"],
        {"long_name": "longitude", "units": "degrees_east"},
    )
    ds_out = xr.Dataset(
        data_vars=fields,
        attrs={
            "title": "EMIT derived water quality products",
            "columns": ", ".join(
                ["lat", "lon", *(key for key in metadata if key in fields)]
            ),
        },
    )
    encoding = {name: {"zlib": True, "complevel": 4} for name in fields}
    for name in metadata.keys() & fields.keys():
        encoding[name]["_FillValue"] = np.nan
    ds_out.to_netcdf(output_nc, encoding=encoding)
    ds_out.close()
    return output_nc
