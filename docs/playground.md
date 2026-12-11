---
hide:
  - toc
---

# Playground

Explore, visualize, and extract spectral signatures from hyperspectral and multispectral data directly in your browser. Everything runs locally in WebAssembly using [`terrio-js`](https://terrio.dev/javascript/) (hyperspectral NetCDF-4, HDF5, and GeoTIFF I/O) and [`cog-tiler-wasm`](https://www.npmjs.com/package/cog-tiler-wasm) on [MapLibre GL JS](https://maplibre.org/): local files never leave your computer.

<div id="hc-playground" markdown="0">
  <div class="hcp-toolbar">
    <div class="hcp-status-row">
      <span id="hcp-status" class="hcp-status">Initializing WebAssembly viewer...</span>
      <div class="hcp-samples">
        <span class="hcp-samples-label">Samples:</span>
        <button type="button" id="hcp-sample-coastal" class="hcp-chip hcp-chip-primary">Coastal Hyperspectral (36 bands, instant)</button>
        <button type="button" data-url="https://raw.githubusercontent.com/opengeos/data/main/raster/landsat7.tif" data-name="landsat7.tif" class="hcp-chip">Landsat 7 (6 bands, 4.9 MB)</button>
        <button type="button" data-url="https://data.source.coop/giswqs/opengeos/dem.tif" data-name="dem.tif" class="hcp-chip">DEM COG (6 MB)</button>
      </div>
    </div>

    <div class="hcp-loader-grid">
      <div id="hcp-drop" class="hcp-drop">
        <div><strong>Drop a hyperspectral file</strong> or <label class="hcp-file-label">browse<input type="file" id="hcp-file" accept=".nc,.nc4,.h5,.he5,.hdf5,.tif,.tiff,image/tiff" class="hcp-visually-hidden"></label></div>
        <span class="hcp-hint">EMIT (.nc), PACE (.nc), AVIRIS (.nc), NEON (.h5), PRISMA (.he5), Tanager (.h5), EnMAP / DESIS / Wyvern / COG (.tif)</span>
      </div>

      <div class="hcp-url-box">
        <div class="hcp-url-row">
          <input type="url" id="hcp-url" placeholder="https://... (CORS-enabled COG, GeoTIFF, NetCDF, or HDF5 URL)" />
          <select id="hcp-sensor" title="Sensor override for NetCDF/HDF5 files">
            <option value="">Sensor: Auto</option>
            <option value="emit">EMIT</option>
            <option value="pace">PACE</option>
            <option value="aviris">AVIRIS</option>
            <option value="neon">NEON</option>
            <option value="prisma">PRISMA</option>
            <option value="tanager">Tanager</option>
            <option value="enmap">EnMAP</option>
            <option value="desis">DESIS</option>
            <option value="wyvern">Wyvern</option>
          </select>
          <button type="button" id="hcp-load-url" class="md-button md-button--primary hcp-btn-sm">Load URL</button>
        </div>
      </div>
    </div>
  </div>

  <div class="hcp-workspace">
    <div class="hcp-map-wrap">
      <div id="hcp-map" class="hcp-map"></div>
      <div class="hcp-map-overlay">
        <select id="hcp-basemap" title="Basemap style">
          <option value="dark" selected>Basemap: Dark</option>
          <option value="light">Basemap: Light</option>
          <option value="osm">Basemap: OpenStreetMap</option>
        </select>
        <button type="button" id="hcp-fit" class="hcp-btn-map" title="Fit map to scene bounds">Fit Bounds</button>
      </div>
      <div id="hcp-click-hint" class="hcp-click-hint">Click anywhere on the scene to extract and plot its spectral signature.</div>
    </div>

    <div class="hcp-controls">
      <div class="hcp-card">
        <div class="hcp-card-head">
          <div class="hcp-card-title">
            <h3>Scene &amp; Bands</h3>
            <span id="hcp-scene-badge" class="hcp-badge">No data</span>
          </div>
          <div class="hcp-mode-tabs" role="tablist">
            <button type="button" id="hcp-mode-rgb" class="hcp-tab active" data-mode="rgb">RGB Composite</button>
            <button type="button" id="hcp-mode-single" class="hcp-tab" data-mode="single">Single Band</button>
          </div>
        </div>
        <div id="hcp-scene-meta" class="hcp-meta">Load a sample or drop a local file to begin.</div>

        <div id="hcp-rgb-controls" class="hcp-control-group">
          <div class="hcp-presets">
            <button type="button" id="hcp-preset-true" class="hcp-chip">True Color</button>
            <button type="button" id="hcp-preset-nir" class="hcp-chip">False Color (NIR)</button>
          </div>
          <div class="hcp-band-grid">
            <label class="hcp-field"><span>Red</span><select id="hcp-band-r"></select></label>
            <label class="hcp-field"><span>Green</span><select id="hcp-band-g"></select></label>
            <label class="hcp-field"><span>Blue</span><select id="hcp-band-b"></select></label>
          </div>
        </div>

        <div id="hcp-single-controls" class="hcp-control-group" hidden>
          <div class="hcp-single-grid">
            <label class="hcp-field"><span>Band</span><select id="hcp-band-single"></select></label>
            <label class="hcp-field">
              <span>Colormap</span>
              <select id="hcp-colormap">
                <option value="turbo" selected>turbo</option>
                <option value="viridis">viridis</option>
                <option value="terrain">terrain</option>
                <option value="magma">magma</option>
                <option value="plasma">plasma</option>
                <option value="inferno">inferno</option>
                <option value="cividis">cividis</option>
                <option value="spectral">spectral</option>
                <option value="rdylgn">rdylgn</option>
                <option value="blues">blues</option>
                <option value="greens">greens</option>
                <option value="reds">reds</option>
                <option value="gray">gray</option>
              </select>
            </label>
            <label class="hcp-check"><input type="checkbox" id="hcp-reversed"> Reverse colormap</label>
          </div>
        </div>

        <div class="hcp-control-group">
          <div class="hcp-style-row">
            <label class="hcp-field-inline"><span>Min</span><input type="number" id="hcp-vmin" step="any" value="0"></label>
            <label class="hcp-field-inline"><span>Max</span><input type="number" id="hcp-vmax" step="any" value="0.35"></label>
            <button type="button" id="hcp-auto-stretch" class="hcp-chip hcp-auto-btn" title="Auto-rescale to 2nd-98th percentile">Auto</button>
            <label class="hcp-field-inline">
              <span>Stretch</span>
              <select id="hcp-stretch">
                <option value="linear" selected>linear</option>
                <option value="sqrt">sqrt</option>
                <option value="log">log</option>
              </select>
            </label>
            <label class="hcp-field-inline"><span>Gamma</span><input type="number" id="hcp-gamma" value="1" min="0.1" max="5" step="0.1"></label>
            <label class="hcp-field-inline hcp-opacity-field">
              <span>Opacity (<strong id="hcp-opacity-val">90%</strong>)</span>
              <input type="range" id="hcp-opacity" min="0" max="100" value="90">
            </label>
          </div>
        </div>

        <div class="hcp-actions">
          <button type="button" id="hcp-render-btn" class="md-button md-button--primary hcp-btn-sm">Apply</button>
          <button type="button" id="hcp-download-tif" class="md-button hcp-btn-sm" disabled>Download GeoTIFF</button>
        </div>
      </div>
    </div>
  </div>

  <div class="hcp-spectrum-card">
    <div class="hcp-spectrum-head">
      <div>
        <h3>Spectral Signatures</h3>
        <span id="hcp-spectrum-subtitle" class="hcp-hint">Click points on the map to compare full spectral profiles.</span>
      </div>
      <div class="hcp-spectrum-actions">
        <button type="button" id="hcp-clear-spectra" class="hcp-chip" disabled>Clear Points</button>
        <button type="button" id="hcp-export-csv" class="hcp-chip" disabled>Export CSV</button>
      </div>
    </div>
    <div class="hcp-chart-wrap">
      <canvas id="hcp-chart" width="900" height="280"></canvas>
    </div>
    <div id="hcp-legend" class="hcp-legend"></div>
  </div>

  <details class="hcp-info-details">
    <summary>Dataset Metadata (JSON)</summary>
    <pre id="hcp-info" class="hcp-info">No dataset loaded.</pre>
  </details>
</div>

!!! tip "Optimizing multi-band hyperspectral COGs for fast browser streaming"
    For large multi-band hyperspectral rasters (such as Wyvern, EnMAP, or DESIS) hosted on S3, GitHub, or Source Cooperative, convert them to a **band-interleaved Cloud Optimized GeoTIFF** (`INTERLEAVE=BAND`) with `256x256` tiles using [`terrio`](https://terrio.dev/):

    ```bash
    terrio convert input.tif output_cog.tif -f COG \
      --compress DEFLATE --tile-size 256 \
      --co INTERLEAVE=BAND --co PREDICTOR=3
    ```

    Pixel-interleaved (`INTERLEAVE=PIXEL`) COGs pack all bands into every tile, so rendering a 3-band RGB composite or zooming in downloads every spectral band (often 20+ MB per `512x512` tile). Band-interleaved (`INTERLEAVE=BAND`) COGs store each band in its own `256x256` tile, so RGB rendering downloads only the 3 displayed bands (for a 23-band `512x512` raster, shrinking individual tile payloads from ~20 MB to ~200 KB) and keeps zooming responsive; full-spectrum point clicks read all bands across those smaller compressed tiles instead of inflating huge pixel-interleaved blocks. Omit `--co PREDICTOR=3` for integer rasters (or use `--co PREDICTOR=2`).
