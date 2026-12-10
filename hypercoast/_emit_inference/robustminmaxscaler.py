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
