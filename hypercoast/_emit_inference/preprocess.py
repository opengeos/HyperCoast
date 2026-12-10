# SPDX-FileCopyrightText: 2026 Bingqing Liu
# SPDX-License-Identifier: CC-BY-4.0
# Adapted from bingqing-liu/Coastal-Water-Quality, commit 06fe425.

"""Runtime transforms for the bundled, already-fitted scaler."""

import torch


class RobustMinMaxScaler:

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
        if self.robust and self.clip_outliers:
            X = torch.clamp(X, min=self.min_val, max=self.max_val)
        range_val = self.max_val - self.min_val
        range_val = torch.where(range_val == 0, torch.ones_like(range_val), range_val)
        scaled = (X - self.min_val) / range_val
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
        normalized = (X - min_target) / (max_target - min_target)
        range_val = self.max_val - self.min_val
        range_val = torch.where(range_val == 0, torch.ones_like(range_val), range_val)
        return normalized * range_val + self.min_val


class LogScaler:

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
        if self.shift_min:
            shifted = y - self.global_min
        else:
            shifted = torch.clamp(y, min=0)
        safe_values = shifted + self.safety_term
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
        exp_values = torch.pow(10, y_log)
        safe_removed = exp_values - self.safety_term
        if self.shift_min:
            original_values = safe_removed - self.global_min
        else:
            original_values = safe_removed
        return original_values
