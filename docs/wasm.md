# Browser & WebAssembly (Pyodide / JupyterLite)

[![JupyterLite](https://jupyterlite.readthedocs.io/en/latest/_static/badge.svg)](https://hypercoast.org/lite/)

HyperCoast can run entirely inside a web browser using WebAssembly (Pyodide / JupyterLite) with no backend server, combining three pure-WASM components:

1. **[`terrio`](https://github.com/opengeos/terrio)** (Rust compiled to Pyodide WASM) for reading hyperspectral NetCDF-4, HDF5, Zarr, ENVI, and GeoTIFF scenes and writing in-memory Cloud Optimized GeoTIFF (COG) bytes.
2. **[`anymap-ts`](https://github.com/opengeos/anymap-ts)** (pure-Python `anywidget` + MapLibre GL JS) for interactive browser maps.
3. **[`cog-tiler-wasm`](https://www.npmjs.com/package/cog-tiler-wasm)** wired through `anymap-ts` for serverless, client-side XYZ raster tiling (replacing `localtileserver`).

Try it directly in your browser:

- **[HyperCoast Playground](playground.md)**: zero-code interactive viewer (`terrio-js` + `cog-tiler-wasm`) for local files and remote COGs.
- **[HyperCoast JupyterLite](https://hypercoast.org/lite/)**: full Python-in-the-browser notebooks (`quickstart.ipynb` and `pace_remote.ipynb`) running `hypercoast`, `terrio`, and `anymap-ts` in Pyodide.

## Quick Usage

On Pyodide/WASM (or whenever `leafmap` is not installed), `hypercoast.Map()` automatically selects `AnymapMap`. On desktop Jupyter, you can also opt in explicitly with `backend="anymap"`:

```python
import hypercoast

ds = hypercoast.read_emit("emit_scene.nc")

# Automatically uses AnymapMap in Pyodide/WASM; opt in on desktop with backend="anymap"
m = hypercoast.Map(backend="anymap", center=[-90.0, 29.3], zoom=8)
m.add_emit(ds, wavelengths=[650, 560, 480], layer_name="EMIT RGB")

# Restyle in place without re-uploading COG bytes
m.update_raster("EMIT RGB", indexes=[1], colormap="turbo", vmin=0.0, vmax=0.35, opacity=0.85)

# Connect click events to Python full-spectrum extraction
m.enable_spectral_click(layer_name="EMIT RGB")
m
```

You can also serialize any `DataArray`, NumPy array, or `terrio.Raster` directly to in-memory COG bytes:

```python
cog_bytes = hypercoast.array_to_cog_bytes(ds["reflectance"].isel(wavelength=[0, 1, 2]))
```

## Installing in Pyodide / JupyterLite

`requirements.txt` uses PEP 508 `sys_platform != "emscripten"` markers so desktop-only native packages (`localtileserver`, `psutil`, `geopandas`, `leafmap`, etc.) are automatically skipped under Pyodide.

Because PyPI does not accept `pyemscripten` wheels, host `terrio`'s Pyodide wheel (from [`opengeos/terrio` releases](https://github.com/opengeos/terrio/releases)) in `lite/wheels/` alongside `hypercoast` and `anymap-ts`:

```bash
pip install -r lite/requirements.txt
# Place terrio-*pyemscripten*.whl, hypercoast-*.whl, and anymap_ts-*.whl in lite/wheels/
cd lite && jupyter lite build
# Verify the built notebooks headlessly in Chromium
python -m playwright install chromium
python ../scripts/test_jupyterlite.py ../site/lite
```

## Running the Pyodide Smoke Test Locally

```bash
npm install pyodide@0.29.5
node scripts/test_pyodide.mjs path/to/terrio-pyemscripten.whl path/to/hypercoast.whl path/to/anymap_ts.whl
```

## Known Browser & WASM Constraints

- **No direct HTTP reads inside `terrio` WASM**: `terrio`'s Pyodide wheel disables native HTTP/TLS crates. Fetch remote files into Pyodide's virtual filesystem first with `pyodide.http.pyfetch` (from CORS-enabled URLs) or pass `bytes`. For pre-published CORS-enabled COGs, `m.add_raster("https://.../scene.tif")` streams directly in JS through `cog-tiler-wasm`.
- **COG layout & compression**: For multi-band hyperspectral COGs streamed over HTTP, generate a **band-interleaved COG** (`INTERLEAVE=BAND`) with `256x256` tiles and `DEFLATE` compression using `terrio convert`:
  ```bash
  terrio convert input.tif output_cog.tif -f COG \
    --compress DEFLATE --tile-size 256 \
    --co INTERLEAVE=BAND --co PREDICTOR=3
  ```
  Band interleaving lets `cog-tiler-wasm` fetch only the 1 or 3 displayed bands for map rendering and zooming instead of downloading all bands at once, while `256x256` tiles with `DEFLATE` + `PREDICTOR=3` keep per-tile payloads small for full-spectrum point queries too. (Use `--co PREDICTOR=3` for floating-point data and `--co PREDICTOR=2` for integer data.)
- **32-bit WASM memory ceiling**: Pyodide has a ~2 to 4 GB address space, so keep browser scenes modest or spatially/spectrally subsetted.
- **Desktop-only features**: PyTorch water-quality models (`chla`, `moe_vae`), `earthaccess` interactive login flows, and `run_acolite` (subprocess) remain desktop/server-only.
