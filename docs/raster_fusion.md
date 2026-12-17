# Aligned raster fusion

`hypercoast.fuse_aligned_rasters` applies a user-provided model or algorithm
to one window at a time. The inputs are floating-point GeoTIFFs with the
same projected CRS and bounds, and an integer ratio between their pixel
sizes (for example, a 60 m input and 20 m guidance). Align and calibrate
the inputs before calling this function.

```python
import numpy as np
import hypercoast

def nearest_baseline(low, high):
    # Replace this baseline with your model, including its own normalization.
    ratio = high.shape[-1] // low.shape[-1]
    return np.repeat(np.repeat(low, ratio, axis=1), ratio, axis=2)

hypercoast.fuse_aligned_rasters(
    "low_60m.tif", "guidance_20m.tif", "fused_20m.tif", nearest_baseline,
    tile_size=96, halo=0,
)
```

The callback reads two float32 arrays as (bands, rows, columns) and returns
all low-resolution bands at the guidance resolution. It receives NaNs for
NoData, masks, and padding; model-specific fill or normalization belongs
inside the callback. The output contains NoData where either input lacks
support. Only the core of each tile is written; an optional halo supplies
additional model context. No model or weights are included.

This function writes the output window by window with rasterio, so it needs
the `legacy` extra (`pip install "hypercoast[legacy]"`). It does not go
through the `terrio` I/O backend, which has no windowed GeoTIFF writer.

::: hypercoast.raster_fusion
