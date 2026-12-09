# PACE water-quality inference

These functions run the lab's pretrained models, rather than opening published maps. The input is a local NASA PACE OCI L2 AOP NetCDF containing L2 AOP Rrs. SFREFL is for the RGB backdrop, not for inference. Neither atmospheric correction nor downloads run inside these functions.

## Development installation

The `pace` extra belongs to `coastal-water-quality`, not HyperCoast. The PACE backend is not released yet; these are developer setup steps, not a public release installation. The local backend revision used for validation is `54109c1`. With a PACE-enabled Coastal Water Quality checkout next to the HyperCoast checkout, run these commands from the HyperCoast directory:

```bash
python -m pip install -e .
python -m pip install -e "../Coastal-Water-Quality[pace]"
```

Point `model_dir` to your trusted local PACE model bundle. Neither checkout distributes the bundle. Its `pace_input_inventory.json` can be in the model directory or its parent. You can alternatively set `COASTAL_WATER_QUALITY_PACE_MODELS`.

```python
from pathlib import Path
import hypercoast

aop_file = Path('PACE_OCI.20240806T185711.L2.OC_AOP.V3_2.nc')
models = Path('pace-models')

products = hypercoast.predict_pace_water_quality(aop_file, model_dir=models)
chla = hypercoast.predict_pace_chla(aop_file, model_dir=models)
```

`predict_pace_tss` and `predict_pace_acdom` run their own models only. Each returns an `xarray.DataArray`. The combined function returns an `xarray.Dataset` with three separate variables (`chla`, `tss`, and `acdom`) on the native swath with 2-D latitude and longitude. `acdom` is the absorption coefficient at 440 nm. To save a NetCDF, pass an `output_dir` that does not already exist. The result applies the original Rrs screen, not an additional NASA quality-flag mask.

## API reference

::: hypercoast.pace_water_quality
