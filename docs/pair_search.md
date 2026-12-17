# Search overlapping EMIT and Sentinel-2 scenes

Search the public NASA CMR and Copernicus Data Space catalogs without
downloading products or signing in. For a rectangular WGS84 area, the
result includes exact granule and product identifiers, UTC acquisition
start times, the time gap, shared footprint area and AOI coverage, and
catalog cloud percentages when available.

```python
from hypercoast import search_emit_s2_pairs

pairs = search_emit_s2_pairs(
    bbox=(-96.6, 28.15, -95.7, 28.8),
    temporal=("2024-10-06", "2024-10-06"),
    level="L2A",
    max_time_gap_hours=48,
    min_overlap_fraction=0.1,
    max_cloud_cover=25,
)
```

`level="L2A"` matches EMIT L2A reflectance with Sentinel-2 L2A surface
reflectance. Set `level="L1B"` for EMIT L1B radiance and Sentinel-2 L1C
top-of-atmosphere reflectance. The latter are different physical
quantities, not equivalent model inputs. EMIT uses collection version
`002` by default. The `temporal` range constrains EMIT; Sentinel-2
prospects may fall outside it within the requested tolerance.

Set `max_cloud_cover=25` to require **both scenes** to report less than
25% cloud cover, or use 30 for a less restrictive search. Scenes with
missing cloud metadata are excluded when the filter is on. Leave it
unset to include any cloud percentage. These are scene-wide catalog
values, not measurements within the AOI.

The coverage statistic is the geometric intersection of both scene
footprints and the AOI divided by the AOI area. A good geometric match
can still include clouds, glint, or missing data; inspect both RGB/QA
products before choosing a fusion pair. Footprint geometry uses terrio,
which HyperCoast already installs, so no extra is needed.

::: hypercoast.pair_search

## Same-day Sentinel-2 and PlanetScope pairs

`search_s2_planetscope_pairs` searches Sentinel-2 L2A and PlanetScope
8-band surface reflectance with UDM2. By default it uses the acquisition's
UTC date; pass an IANA timezone to match local calendar days. A Planet
Data API key is required. Whole-scene cloud estimates are a first pass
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
checks data coverage. Compare both RGB images for sun glint. A pair
remains `needs_glint_review` until you explicitly confirm that both
images are suitable. A clear mask is not proof that sun glint is absent.
The mask screen requires the legacy extra.

::: hypercoast.s2_planetscope
