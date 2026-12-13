<!-- SPDX-FileCopyrightText: 2026 Bingqing Liu -->
<!-- SPDX-License-Identifier: MIT -->

# PlanetScope native surface reflectance reader

Read 8-band PSScene Ortho Analytic SR and its matching UDM2 or UDM2.1.
This reader accepts already available GeoTIFFs and does not access Planet
accounts, order imagery, or perform atmospheric correction.

```python
from hypercoast import read_planetscope_sr

ds = read_planetscope_sr(
    "scene_3B_AnalyticMS_SR_8b.tif",
    "scene_3B_udm2.tif",
    bounds=(-82.65, 27.53, -82.55, 27.63),  # west, south, east, north; WGS84
)
print(ds.reflectance.dims)  # band, y, x
```

The reader divides original integer values by 10,000. It preserves the native
grid and returns the resulting CRS and affine transform, plus pixel-center
coordinates. A crop reads only intersecting native pixels, snaps outward to the
pixel grid, and never resamples either raster. Use `bounds=None` (default) to
read the full native grid. This is an eager reader; use a crop for large scenes.

The default `mask="clear"` retains observed pixels whose UDM2 clear flag is set
and whose unusable flags are zero. Use `mask="observed"` to keep haze and cloud
pixels unless the source marks them NoData or the UDM2 blackfill bit is set.
The output always includes both `observed` and `clear` masks, UDM2 confidence,
and unusable flags so callers can make a separate masking choice.

The reader follows the HyperCoast I/O backend: terrio by default when it is
installed, or rasterio with `backend="legacy"` (also set with
`set_io_backend()` or `HYPERCOAST_IO_BACKEND`). Both backends return the same
values, masks, coordinates and metadata; the dataset's `io_backend` attribute
records which one was used.

- [Planet PSScene product specification](https://assets.planet.com/docs/Planet_PSScene_Imagery_Product_Spec_letter_screen.pdf#page=26)
- [Planet UDM2 and UDM2.1 specification](https://docs.planet.com/data/imagery/udm/)

::: hypercoast.planetscope_reader
