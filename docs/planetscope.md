<!-- SPDX-FileCopyrightText: 2026 Bingqing Liu -->
<!-- SPDX-License-Identifier: MIT -->

# PlanetScope orthorectified surface reflectance

This workflow uses **8-band PSScene Ortho Analytic Surface
Reflectance** product, identified by `3B_AnalyticMS_SR_8b` in the delivered
filename. It is separate from Sentinel-2 MSI Level-2A and from Analysis-Ready
PlanetScope (ARPS) subscription products.

HyperCoast retrieves the SR and UDM2 raster pair from an **existing successful,
direct-download** Planet Orders API order. It does not search the
Planet catalogue, create/activate an order, reserve quota, or request delivery.
It makes only read/download API calls. Whether initial ordering/activation
uses your allowance depends on your agreement; no quota claim is made for
all accounts. Cloud-only, partial, or mosaic/composite deliveries are
not supported in this first version.

Use an order with individual assets or one ZIP. Multiple per-bundle ZIPs are not downloaded automatically; extract each existing ZIP separately with the offline helper. With a ZIP already on disk, use `unpack_planetscope_sr(archive, out_dir="data")` instead; it requires no account or network access.

Download from an existing order:

```python
from hypercoast import download_planetscope_sr

# Set PL_API_KEY outside the notebook. Do not put API keys in source control.
paths = download_planetscope_sr(order_id, out_dir="data")
for scene_id, files in paths.items():
    print(scene_id, files["reflectance"], files["udm2"])
```

Use the `analytic_8b_sr_udm2` bundle. Four-band products are not accepted. Original names are preserved under the order ID.
Files are published individually only after a full streamed download.
Previously saved outputs aren't replaced. If an asset download fails after
other assets were saved, retain those outputs and use a fresh output directory
for a complete retry.

Primary sources:
- [PlanetScope products and original names](https://docs.planet.com/data/imagery/planetscope/)
- [Planet Orders GET/download mechanics](https://docs.planet.com/develop/apis/orders/mechanics/)
- [PSScene bundle asset types](https://docs.planet.com/develop/apis/orders/product_bundles/)
- [Planet API authentication](https://docs.planet.com/develop/authentication/)

::: hypercoast.planetscope
