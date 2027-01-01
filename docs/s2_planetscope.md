# Same-day Sentinel-2 and PlanetScope pairs

`search_s2_planetscope_pairs` searches Sentinel-2 L2A and PlanetScope
8-band surface reflectance with UDM2. By default it uses the acquisition's
UTC date; pass an IANA timezone to match local calendar days. A Planet
Data API key and terrio are required. Whole-scene cloud estimates are a first pass
only, not a cloud or glint assessment of your study area.

```python
from hypercoast import search_s2_planetscope_pairs

pairs = search_s2_planetscope_pairs(
    bbox=(-85.43, 29.72, -85.28, 29.90),
    dates=("2024-04-01", "2024-04-30"),
    date_timezone="America/New_York",
    max_cloud_cover=10,
)
```

`download_s2_planetscope_pair` accepts a successful, single-scene Planet
order for the selected pair. It does not create or activate orders. The
download needs a Copernicus token unless the SAFE is already present.

`assess_s2_planetscope_quality` flags SCL clouds, cirrus and cloud shadows,
as well as non-clear Planet UDM2 pixels over the shared AOI. It also
checks data coverage. SCL classes 0, 1, 2, and 7 are conservatively excluded from common coverage. Compare both RGB images for sun glint. A pair
remains `needs_glint_review` until you explicitly confirm that both
images are suitable. A clear mask is not proof that sun glint is absent.
The mask screen requires the legacy extra.

::: hypercoast.s2_planetscope
