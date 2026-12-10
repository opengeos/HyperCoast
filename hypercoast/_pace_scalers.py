# SPDX-FileCopyrightText: 2026 Bingqing Liu
# SPDX-License-Identifier: CC-BY-4.0
# Inference-only code ported from Coastal-Water-Quality at 06fe425.

"""Inference components retained from the lab PACE pilot."""

import torch


class RobustMinMaxScaler:
    """
    Robust MinMax scaler for PyTorch tensors with quantile-based scaling option.

    Args:
        feature_range: Desired range (min, max) for scaling
        global_scale: If True, scale using global quantiles across all features.
                     If False, scale each feature independently.
        robust: If True, use quantiles instead of min/max for robust scaling
        quantile_range: Tuple of (lower, upper) quantiles to use (e.g., (0.05, 0.95))
        clip_outliers: If True, clip values outside quantile range to the quantile values
    """

    def __init__(
        self,
        feature_range=(0, 1),
        global_scale=True,
        robust=True,
        quantile_range=(0.25, 0.75),
        clip_outliers=False,
    ):
        self.feature_range = feature_range
        self.global_scale = global_scale
        self.robust = robust
        self.quantile_range = quantile_range
        self.clip_outliers = clip_outliers
        self.min_val = None
        self.max_val = None
        self.fitted = False

    def transform(self, X):
        """
        Transform the data using fitted parameters.

        Args:
            X (torch.Tensor): Input tensor of shape [batch_size, features]

        Returns:
            torch.Tensor: Scaled tensor
        """
        if not self.fitted:
            raise ValueError("Scaler must be fitted before transform")

        if not isinstance(X, torch.Tensor):
            X = torch.tensor(X, dtype=torch.float32)

        # Clip outliers if using robust scaling
        if self.robust and self.clip_outliers:
            X = torch.clamp(X, min=self.min_val, max=self.max_val)

        # Avoid division by zero
        range_val = self.max_val - self.min_val
        range_val = torch.where(range_val == 0, torch.ones_like(range_val), range_val)

        # Scale to [0, 1]
        scaled = (X - self.min_val) / range_val

        # Scale to desired range
        min_target, max_target = self.feature_range
        return scaled * (max_target - min_target) + min_target

    def inverse_transform(self, X):
        """
        Inverse transform the scaled data back to original scale.

        Args:
            X (torch.Tensor): Scaled tensor

        Returns:
            torch.Tensor: Original scale tensor
        """
        if not self.fitted:
            raise ValueError("Scaler must be fitted before inverse_transform")

        if not isinstance(X, torch.Tensor):
            X = torch.tensor(X, dtype=torch.float32)

        min_target, max_target = self.feature_range

        # Scale back to [0, 1]
        normalized = (X - min_target) / (max_target - min_target)

        # Scale back to original range
        range_val = self.max_val - self.min_val
        range_val = torch.where(range_val == 0, torch.ones_like(range_val), range_val)

        return normalized * range_val + self.min_val


class LogScaler:
    """
    Special log scaler that handles negative values by shifting and then applying log10.

    Steps:
    1. Shift all values by adding abs(global_min) so minimum becomes 0
    2. Add a small safety term to avoid log(0)
    3. Apply log10 transformation
    """

    def __init__(self, shift_min=False, safety_term=1e-8):
        self.safety_term = safety_term
        self.shift_min = shift_min  # Whether to shift minimum value to 0
        self.global_min = None
        self.shift_value = None
        self.fitted = False

    def transform(self, y):
        """
        Transform the data: shift to make min=0, add safety term, then log10.

        Args:
            y (torch.Tensor or np.array): Input values

        Returns:
            torch.Tensor: Log-transformed values
        """
        if not self.fitted:
            raise ValueError("Scaler must be fitted before transform")

        if not isinstance(y, torch.Tensor):
            y = torch.tensor(y, dtype=torch.float32)

        # Step 1: Shift values so minimum becomes 0
        if self.shift_min:
            # Shift to make minimum = 0
            shifted = y - self.global_min
        else:
            # Use pre-calculated shift value
            shifted = torch.clamp(y, min=0)  # Ensure no negative values

        # Step 2: Add safety term to avoid log(0)
        safe_values = shifted + self.safety_term

        # Step 3: Apply log10
        log_values = torch.log10(safe_values)

        return log_values

    def inverse_transform(self, y_log):
        """
        Inverse transform: 10^y - safety_term - shift_value.

        Args:
            y_log (torch.Tensor or np.array): Log-transformed values

        Returns:
            torch.Tensor: Original scale values
        """
        if not self.fitted:
            raise ValueError("Scaler must be fitted before inverse_transform")

        if not isinstance(y_log, torch.Tensor):
            y_log = torch.tensor(y_log, dtype=torch.float32)

        # Step 1: Apply 10^y
        exp_values = torch.pow(10, y_log)

        # Step 2: Remove safety term
        safe_removed = exp_values - self.safety_term

        # Step 3: Remove shift to restore original range
        if self.shift_min:
            original_values = safe_removed - self.global_min
        else:
            original_values = safe_removed

        return original_values
