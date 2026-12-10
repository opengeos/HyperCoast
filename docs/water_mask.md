# Optional land/water mask

Apply a land/water mask after prediction and before plotting or exporting. This
does not change atmospheric correction or model inputs.

```python
emit_masked = hypercoast.apply_water_mask(emit_products, "land-water.tif")
pace_masked = hypercoast.apply_water_mask(pace_products, "land-water.tif", samples=17)
```

Use a raster covering the scene or subset you want to process. The GeoTIFF
route expects a north-up, geographic EPSG:4326 mask and uses the legacy extra.
For an already aligned water-fraction DataArray, rasterio is not needed.
Unknown coverage becomes missing rather than land. A 2020 reference does not
measure water extent on the date of a later satellite overpass. 50% is a test
threshold, not a calibrated default for production products.

::: hypercoast.water_mask
