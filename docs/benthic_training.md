<!-- SPDX-FileCopyrightText: 2026 Bingqing Liu -->
<!-- SPDX-License-Identifier: MIT -->

# Supervised benthic mapping

Use a georeferenced multiband image and an integer training-label GeoTIFF
on exactly the same grid. Set unlabeled and uncertain pixels to the raster's
nodata value. The model produces candidate labels, not field-verified labels.

Install `rasterio` and `scikit-learn` if they are not already installed.

```python
import hypercoast as hc

run = hc.train_benthic_labels(
    "surface_reflectance.tif",
    "training_labels.tif",
    "candidate_labels.tif",
)
print(run["training_pixels"])
```

For binary mapping, supply the code mapping explicitly, for example
`class_map={4: 1, 7: 0, 8: 0}`. Other codes are ignored in training.
For model comparison, use `classifier="auto"` with an aligned polygon or
spatial block ID raster passed as `groups`. Without usable grouped validation,
auto uses random forest as a baseline. Use a separate survey or scene to
evaluate transferability.

::: hypercoast.benthic_training
