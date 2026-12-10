# msi module

::: hypercoast.msi

## Predict coastal water quality

Install the `ml` extra and provide a local ACOLITE Sentinel-2 MSI L2W NetCDF on its native processing grid. The predictions use `Rrs_*` (sr⁻¹); neither an L2R file nor a separate Coastal Water Quality installation is needed for inference. The original pretrained weights and fitted scalers are retrieved from a pinned public snapshot, verified with SHA-256, and cached. Set `HYPERCOAST_CACHE_DIR` to use a different cache root.

```python
import hypercoast

chla = hypercoast.predict_msi_chla(l2w)
tss = hypercoast.predict_msi_tss(l2w)
acdom = hypercoast.predict_msi_acdom(l2w)
```

For data download, ACOLITE settings, RGB overlays, and export, see the [Sentinel-2 water-quality notebook](https://github.com/bingqing-liu/Coastal-Water-Quality/blob/678598fbe1f00fda0a74c6a16f40175e8d236dcf/book/sentinel-2-water-quality.ipynb).

::: hypercoast.msi_water_quality
