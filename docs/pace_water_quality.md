# PACE water-quality inference

The PACE prediction functions use a local NASA PACE OCI Level-2 AOP NetCDF containing remote sensing reflectance (Rrs). SFREFL is for the RGB backdrop, not for model inference. The prediction functions do not download satellite files or run an additional atmospheric correction.

## Install the pretrained models

Install a HyperCoast version with native PACE inference and its ML dependencies:

```bash
python -m pip install "hypercoast[ml]"
```

On the first prediction, HyperCoast fetches the pinned original PACE v1 pretrained weights and fitted scalers, verifies their SHA-256 checksums, and caches them under `~/.cache/hypercoast/pace-model-v1`. It reuses those files offline after verification. Set `HYPERCOAST_CACHE_DIR` to change the cache root. Keep the cache writable only by trusted users.

No separate Coastal Water Quality installation is required. To use an existing trusted local model bundle instead, pass `model_dir` or set `COASTAL_WATER_QUALITY_PACE_MODELS`.

## Try the example

Download the [2024-08-06 NASA PACE L2 AOP Rrs example subset](https://github.com/bingqing-liu/Coastal-Water-Quality/tree/main/assets/pace-sample-20240806), or use your own local L2 AOP file.

```python
import hypercoast

aop_file = "PACE_20240806_sample_L2_AOP_Rrs.nc"
chla = hypercoast.predict_pace_chla(aop_file)
tss = hypercoast.predict_pace_tss(aop_file)
acdom = hypercoast.predict_pace_acdom(aop_file)

products = hypercoast.predict_pace_water_quality(aop_file)
```

The individual functions each return an `xarray.DataArray`. The combined function returns an `xarray.Dataset` with `chla`, `tss`, and `acdom` and preserves the native two-dimensional latitude and longitude coordinates. `acdom` is CDOM absorption at 440 nm. To save a NetCDF, pass an `output_dir` that does not already exist. Inference uses the model's original Rrs screening rule and does not apply an additional NASA quality mask.

## Plot the retrievals

`viz_pace_water_quality` draws Chl-a, TSS, and aCDOM(440) side by side on a regular longitude-latitude display grid. Pass a same-overpass NASA L2 SFREFL file to show a true-color background beneath the retrievals; missing retrievals stay transparent. The inputs and their masks are not changed.

```python
fig = hypercoast.viz_pace_water_quality(
    chla, tss, acdom, sfrefl="PACE_L2_SFREFL.nc"
)
```

## API reference

::: hypercoast._pace_water_quality_viz.viz_pace_water_quality


::: hypercoast.pace_water_quality