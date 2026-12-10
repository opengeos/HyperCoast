# EMIT water quality

Install the optional inference dependencies with `pip install "hypercoast[ml]"`.
Then pass an ACOLITE EMIT Level-2 Water NetCDF to HyperCoast:

```python
import hypercoast

products = hypercoast.predict_emit_water_quality("scene_L2W.nc")
```

An existing L2W needs no local ACOLITE installation to run prediction. The
first run downloads and verifies the pinned EMIT v1 weights and fitted
scalers; subsequent runs reuse the local cache. No separate Coastal Water
Quality package is needed. Set `HYPERCOAST_CACHE_DIR` to choose a cache root.

The pretrained models and original inference code are from
[Coastal Water Quality](https://github.com/bingqing-liu/Coastal-Water-Quality/tree/06fe425b5e06362b2aa89c48c5eac083b8e2742e/emit),
by Bingqing Liu and collaborators (CC BY 4.0). No training code or training data
is required.

::: hypercoast.emit_water_quality
