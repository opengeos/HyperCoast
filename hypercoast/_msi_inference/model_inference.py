# SPDX-FileCopyrightText: 2026 Bingqing Liu
# SPDX-License-Identifier: MIT
# Inference-only adaptation of bingqing-liu/Coastal-Water-Quality (678598f).
import re

import numpy as np
import torch
from netCDF4 import Dataset
from scipy.ndimage import gaussian_filter1d
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, TensorDataset


def preprocess_emit_data_Robust(
    nc_path,
    scaler_Rrs,
    use_diff=False,
    full_band_wavelengths=None,
    use_spectral_mask=True,
):

    if full_band_wavelengths is None:
        raise ValueError(
            "full_band_wavelengths must be provided to match EMIT Rrs bands"
        )

    def find_closest_band(target, available_bands):
        rrs_bands = [b for b in available_bands if b.startswith("Rrs_")]
        available_waves = [int(b.split("_")[1]) for b in rrs_bands]
        if not available_waves:
            raise ValueError("❌ No Rrs_* bands found in dataset")
        closest_wave = min(available_waves, key=lambda w: abs(w - target))
        return f"Rrs_{closest_wave}"

    dataset = Dataset(nc_path)

    latitude = dataset.variables["lat"][:]
    longitude = dataset.variables["lon"][:]

    all_vars = dataset.variables.keys()

    # ============================
    # band selection
    # ============================
    bands_to_extract = []
    for w in full_band_wavelengths:
        band_name = f"Rrs_{int(w)}"
        if band_name in all_vars:
            bands_to_extract.append(band_name)
        else:
            closest = find_closest_band(int(w), all_vars)
            print(f"⚠️ {band_name} does not exist, using {closest}")
            bands_to_extract.append(closest)

    filtered_Rrs = np.array([dataset.variables[band][:] for band in bands_to_extract])
    filtered_Rrs = np.moveaxis(filtered_Rrs, 0, -1)

    # ============================
    # 🔥 mask（核心改动）
    # ============================
    mask_nanfree = np.all(~np.isnan(filtered_Rrs), axis=2)

    target_443 = (
        f"Rrs_443"
        if "Rrs_443" in bands_to_extract
        else find_closest_band(443, bands_to_extract)
    )
    target_560 = (
        f"Rrs_560"
        if "Rrs_560" in bands_to_extract
        else find_closest_band(560, bands_to_extract)
    )

    print(f"Using {target_443} and {target_560} for mask check.")

    idx_443 = bands_to_extract.index(target_443)
    idx_560 = bands_to_extract.index(target_560)

    if use_spectral_mask:
        mask_condition = filtered_Rrs[:, :, idx_443] <= filtered_Rrs[:, :, idx_560]
        mask = mask_nanfree & mask_condition
        print("✅ Spectral mask ENABLED")
    else:
        mask = mask_nanfree
        print("⚠️ Spectral mask DISABLED (only NaN)")

    print(f"Remaining pixels: {int(np.sum(mask))}")

    if not np.any(mask):
        raise ValueError("❌ No valid pixels")

    valid_test_data = filtered_Rrs[mask]

    # ============================
    # smooth + diff
    # ============================
    if use_diff:
        from scipy.ndimage import gaussian_filter1d

        Rrs_smoothed = np.array(
            [gaussian_filter1d(spectrum, sigma=1) for spectrum in valid_test_data]
        )
        Rrs_processed = np.diff(Rrs_smoothed, axis=1)
        print("✅ [5] Performed Gaussian smoothing + first-order differencing")
    else:
        Rrs_processed = valid_test_data
        print("✅ [5] Smoothing and differencing not enabled")

    # ============================
    # normalize
    # ============================
    Rrs_normalized = scaler_Rrs.transform(
        torch.tensor(Rrs_processed, dtype=torch.float32)
    ).numpy()

    # ============================
    # DataLoader
    # ============================
    test_tensor = TensorDataset(torch.tensor(Rrs_normalized).float())
    test_loader = DataLoader(test_tensor, batch_size=2048, shuffle=False)

    print("✅ [6] DataLoader construction completed")

    return test_loader, filtered_Rrs, mask, latitude, longitude


def infer_robust(model, test_loader, Rrs, mask, TSS_scalers_dict):
    device = next(model.parameters()).device
    predictions_all = []

    # === Model inference ===
    with torch.no_grad():
        for batch in test_loader:
            batch = batch[0].to(device)
            output_dict = model(batch)

            # === Inverse transform using scalers ===
            predictions_log = TSS_scalers_dict["robust"].inverse_transform(
                torch.tensor(output_dict["pred_y"].cpu().numpy(), dtype=torch.float32)
            )
            predictions_real = (
                TSS_scalers_dict["log"].inverse_transform(predictions_log).numpy()
            )
            predictions_all.append(predictions_real)

    predictions_all = np.vstack(predictions_all).squeeze(-1)

    # Fill predictions into 2D array according to mask
    outputs = np.full((Rrs.shape[0], Rrs.shape[1]), np.nan)
    outputs[mask] = predictions_all

    return outputs


def preprocess_emit_data_minmax(
    nc_path,
    full_band_wavelengths=None,
    diff_before_norm=False,
    diff_after_norm=False,
    use_spectral_mask=True,
):

    print(f"📥 Start processing: {nc_path}")

    if full_band_wavelengths is None or len(full_band_wavelengths) == 0:
        raise ValueError("full_band_wavelengths must be provided")

    full_band_wavelengths = [int(w) for w in full_band_wavelengths]

    try:
        with Dataset(nc_path) as dataset:

            latitude = dataset.variables["lat"][:]
            longitude = dataset.variables["lon"][:]

            all_vars = set(dataset.variables.keys())

            available_wavelengths = [
                float(v.split("_")[1]) for v in all_vars if v.startswith("Rrs_")
            ]

            def find_closest_band(target_nm):
                nearest = min(available_wavelengths, key=lambda w: abs(w - target_nm))
                return f"Rrs_{int(nearest)}"

            # ============================
            # band selection
            # ============================
            bands_to_extract = []
            for w in full_band_wavelengths:
                band_name = f"Rrs_{w}"
                if band_name in all_vars:
                    bands_to_extract.append(band_name)
                else:
                    closest = find_closest_band(w)
                    print(f"⚠️ {band_name} not found, using {closest}")
                    bands_to_extract.append(closest)

            seen = set()
            bands_to_extract = [
                b for b in bands_to_extract if not (b in seen or seen.add(b))
            ]

            if len(bands_to_extract) == 0:
                raise ValueError("❌ No usable bands")

            # ============================
            # stack
            # ============================
            Rrs_stack = []
            for band in bands_to_extract:
                Rrs_stack.append(dataset.variables[band][:])

            Rrs = np.array(Rrs_stack)
            Rrs = np.moveaxis(Rrs, 0, -1)
            filtered_Rrs = Rrs

            # ============================
            # find 440 & 560
            # ============================
            have_waves = [int(b.split("_")[1]) for b in bands_to_extract]

            def nearest_idx(target_nm):
                nearest_w = min(have_waves, key=lambda w: abs(w - target_nm))
                return bands_to_extract.index(f"Rrs_{nearest_w}")

            idx_440 = (
                bands_to_extract.index("Rrs_440")
                if "Rrs_440" in bands_to_extract
                else nearest_idx(440)
            )
            idx_560 = (
                bands_to_extract.index("Rrs_560")
                if "Rrs_560" in bands_to_extract
                else nearest_idx(560)
            )

            print(
                f"✅ Mask bands: {bands_to_extract[idx_440]} & {bands_to_extract[idx_560]}"
            )

            # ============================
            # 🔥 mask（核心）
            # ============================
            mask_nanfree = np.all(~np.isnan(filtered_Rrs), axis=2)

            if use_spectral_mask:
                mask_condition = (
                    filtered_Rrs[:, :, idx_560] >= filtered_Rrs[:, :, idx_440]
                )
                mask = mask_nanfree & mask_condition
                print("✅ Spectral mask ENABLED")
            else:
                mask = mask_nanfree
                print("⚠️ Spectral mask DISABLED")

            print(f"Remaining pixels: {int(np.sum(mask))}")

            if not np.any(mask):
                raise ValueError("❌ No valid pixels")

            valid_test_data = filtered_Rrs[mask]

        # ============================
        # smoothing
        # ============================
        if diff_before_norm or diff_after_norm:
            from scipy.ndimage import gaussian_filter1d

            Rrs_smoothed = np.array(
                [gaussian_filter1d(spectrum, sigma=1) for spectrum in valid_test_data]
            )
        else:
            Rrs_smoothed = valid_test_data

        # ============================
        # diff before
        # ============================
        if diff_before_norm:
            Rrs_preprocessed = np.diff(Rrs_smoothed, axis=1)
        else:
            Rrs_preprocessed = Rrs_smoothed

        # ============================
        # normalize
        # ============================
        scalers = [MinMaxScaler((1, 10)) for _ in range(Rrs_preprocessed.shape[0])]

        Rrs_normalized = np.array(
            [
                scalers[i].fit_transform(row.reshape(-1, 1)).flatten()
                for i, row in enumerate(Rrs_preprocessed)
            ]
        )

        # ============================
        # diff after
        # ============================
        if diff_after_norm:
            Rrs_normalized = np.diff(Rrs_normalized, axis=1)

        # ============================
        # dataloader
        # ============================
        test_tensor = TensorDataset(torch.tensor(Rrs_normalized).float())
        test_loader = DataLoader(test_tensor, batch_size=1024, shuffle=False)

        return test_loader, Rrs, mask, latitude, longitude

    except Exception as e:
        print(f"❌ ERROR: {e}")
        return None


def infer_minmax(model, test_loader, Rrs, mask, log_offset):
    device = next(model.parameters()).device
    predictions_all = []

    # === Model inference ===
    with torch.no_grad():
        for batch in test_loader:
            batch = batch[0].to(device)
            output_dict = model(batch)
            predictions = output_dict["pred_y"]
            predictions_np = predictions.cpu().numpy()
            predictions_original = (10**predictions_np) - log_offset
            predictions_all.append(predictions_original)

    predictions_all = np.vstack(predictions_all).squeeze(-1)

    # Fill predictions into 2D array according to mask
    outputs = np.full((Rrs.shape[0], Rrs.shape[1]), np.nan)
    outputs[mask] = predictions_all

    return outputs
