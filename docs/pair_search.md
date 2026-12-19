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

## Preview Level-2A pairs

```python
from hypercoast import plot_emit_s2_pair_previews

plot_emit_s2_pair_previews(pairs, bbox=(-96.6, 28.15, -95.7, 28.8))
```

Each row shows the exact EMIT and Sentinel-2 catalog thumbnail, when
available. These browse images are not co-registered and do not share a
common stretch. Use them to screen candidates before downloading original
imagery. This function requires the visualization dependencies and
Pillow (install `hypercoast[viz,legacy]`).

::: hypercoast.pair_previews

## Compare aligned RGB after downloading a pair

```python
from hypercoast import plot_emit_s2_rgb

plot_emit_s2_rgb(emit_file, s2_safe, bbox)
```

The selected L2A files are placed on the same Sentinel-2 display grid
and rendered with the same reflectance limits. Resampling EMIT to this
grid does not increase its real spatial resolution. This helper needs
the legacy and visualization extras. Pass `return_rgb=True` if the
two aligned arrays are needed for further analysis.

::: hypercoast.pair_rgb

## Explore Sentinel-2 MSI Level-2A spectra

```python
import hypercoast

m = hypercoast.Map()
m.add_basemap("SATELLITE")
m.add_msi_l2a(s2_safe, bounds=bbox)
m.add("spectral")
m
```

Click a pixel in the RGB layer to plot calibrated surface reflectance
at the nominal MSI band centers, including the red-edge, NIR, and SWIR
bands. Clicks use the Level-2A Dataset, not the stretched RGB image.
The SAFE reader samples native 10, 20, and 60 m measurements onto a
common 20 m grid by nearest neighbor; that does not add detail to the
coarser bands. This is surface reflectance, not ACOLITE L2W Rrs.
`add_msi_l2a()` and `add("spectral")` require the Leafmap backend
(`hypercoast.Map(backend="leafmap")`, the default outside browser/WASM
environments).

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
