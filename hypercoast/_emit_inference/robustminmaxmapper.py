# SPDX-FileCopyrightText: 2026 Bingqing Liu
# SPDX-License-Identifier: CC-BY-4.0
# Adapted from bingqing-liu/Coastal-Water-Quality, commit 06fe425.

"""Runtime transforms for the bundled, already-fitted scaler."""

import torch


class RobustMinMaxMapper:

    def transform(self, X):
        """
        Transform the data X to match reference data's range.

        Args:
            X (torch.Tensor): Input tensor of shape [batch_size, features]

        Returns:
            torch.Tensor: Mapped tensor with reference data's range
        """
        if not self.fitted:
            raise ValueError("Mapper must be fitted before transform")
        if not isinstance(X, torch.Tensor):
            X = torch.tensor(X, dtype=torch.float32)
        if self.robust and self.clip_outliers:
            X = torch.clamp(X, min=self.x_min, max=self.x_max)
        x_range = self.x_max - self.x_min
        x_range = torch.where(x_range == 0, torch.ones_like(x_range), x_range)
        normalized = (X - self.x_min) / x_range
        ref_range = self.ref_max - self.ref_min
        transformed = normalized * ref_range + self.ref_min
        if self.clip_outliers:
            transformed = torch.clamp(transformed, min=self.ref_min, max=self.ref_max)
        return transformed

    def inverse_transform(self, X):
        """
        Inverse transform the mapped data back to original X scale.

        Args:
            X (torch.Tensor): Mapped tensor

        Returns:
            torch.Tensor: Original scale tensor
        """
        if not self.fitted:
            raise ValueError("Mapper must be fitted before inverse_transform")
        if not isinstance(X, torch.Tensor):
            X = torch.tensor(X, dtype=torch.float32)
        ref_range = self.ref_max - self.ref_min
        ref_range = torch.where(ref_range == 0, torch.ones_like(ref_range), ref_range)
        normalized = (X - self.ref_min) / ref_range
        x_range = self.x_max - self.x_min
        return normalized * x_range + self.x_min
