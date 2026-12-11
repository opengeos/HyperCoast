/* SPDX-FileCopyrightText: 2024-2026 Qiusheng Wu <giswqs@gmail.com>
 * SPDX-License-Identifier: MIT
 */

/**
 * HyperCoast Browser Playground:
 *   - terrio-js (WASM) for hyperspectral NetCDF-4/HDF5/GeoTIFF reading & COG encoding
 *   - cog-tiler-wasm for serverless client-side MapLibre XYZ tiling & colormaps
 *   - MapLibre GL JS for interactive map rendering
 *   - Canvas 2D spectral signature chart with multi-point stacking & CSV export
 */
(function () {
  "use strict";

  const TERRIO_URL = "https://cdn.jsdelivr.net/npm/terrio-js@0.13.1/terrio.js";
  const COG_TILER_URL = "https://esm.sh/cog-tiler-wasm@0.6.2";
  const MAPLIBRE_JS_URL = "https://esm.sh/maplibre-gl@5.24.0";
  const MAPLIBRE_CSS_URL = "https://unpkg.com/maplibre-gl@5.24.0/dist/maplibre-gl.css";

  const PROTOCOL = "hc-cog";
  const LAYER_ID = "hc-raster-layer";
  const SOURCE_ID = "hc-raster-source";

  const PALETTE = [
    "#38bdf8",
    "#f97316",
    "#22c55e",
    "#e879f9",
    "#facc15",
    "#fb7185",
    "#2dd4bf",
    "#a78bfa",
  ];

  const BASEMAPS = {
    dark: "https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",
    light: "https://basemaps.cartocdn.com/gl/positron-gl-style/style.json",
    osm: {
      version: 8,
      sources: {
        osm: {
          type: "raster",
          tiles: ["https://tile.openstreetmap.org/{z}/{x}/{y}.png"],
          tileSize: 256,
          attribution: "&copy; OpenStreetMap contributors",
        },
      },
      layers: [{ id: "osm", type: "raster", source: "osm" }],
    },
  };

  let terrioPromise = null;
  let cogTilerPromise = null;
  let maplibrePromise = null;
  let protocolRegistered = false;

  // Active protocol state shared by MapLibre's custom protocol handler
  const protocolState = {
    cogSource: null,
    render: {},
  };

  // Page session state (cleaned up on instant navigation)
  let map = null;
  let maplibregl = null;
  let generation = 0;
  let renderGeneration = 0;
  let spectraEpoch = 0;
  let revision = 0;
  let currentMode = "rgb";
  let currentBounds = null;
  let currentCogBytes = null;
  let currentScene = null;
  let markers = [];
  let spectra = [];
  let pendingStyleHandler = null;
  let resizeAttached = false;
  let fullscreenHandler = null;
  let session = { tiles: 0, points: 0 };
  let readyStatusText = "";

  const $ = (id) => document.getElementById(id);

  function setStatus(text, isError) {
    const el = $("hcp-status");
    if (!el) return;
    el.textContent = text;
    el.classList.toggle("hcp-error", !!isError);
    if (!isError && (text.startsWith("Ready:") || text.startsWith("Streaming ") || text.startsWith("Loaded "))) {
      readyStatusText = text;
    }
  }

  function updateActivityStatus(s = session) {
    if (s !== session || s.points > 0) return;
    const el = $("hcp-status");
    if (!el || el.classList.contains("hcp-error")) return;
    const cur = el.textContent || "";
    const isTileMsg = cur.startsWith("Loading tiles (");
    const isReadyMsg = !!readyStatusText && cur === readyStatusText;
    if (s.tiles > 0 && currentScene && currentScene.kind === "direct-cog") {
      if (isReadyMsg || isTileMsg) {
        el.textContent = `Loading tiles (${s.tiles} in flight)...`;
      }
    } else if (isTileMsg && readyStatusText) {
      el.textContent = readyStatusText;
    }
  }

  function errMsg(e) {
    return e && e.message ? e.message : String(e);
  }

  function ensureCss(href) {
    if (document.querySelector(`link[href="${href}"]`)) return;
    const link = document.createElement("link");
    link.rel = "stylesheet";
    link.href = href;
    document.head.appendChild(link);
  }

  function loadMapLibre() {
    if (!maplibrePromise) {
      ensureCss(MAPLIBRE_CSS_URL);
      maplibrePromise = import(MAPLIBRE_JS_URL).then((m) => m.default || m);
    }
    return maplibrePromise;
  }

  function loadCogTiler() {
    if (!cogTilerPromise) {
      cogTilerPromise = import(COG_TILER_URL).then(async (m) => {
        await m.init();
        return m;
      });
    }
    return cogTilerPromise;
  }

  function loadTerrio() {
    if (!terrioPromise) {
      terrioPromise = import(TERRIO_URL).then(async (m) => {
        await m.default();
        return m;
      });
    }
    return terrioPromise;
  }

  // Valid 1x1 transparent PNG returned when a tile is outside bounds or unavailable
  const TRANSPARENT_PNG = new Uint8Array([
    137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 1, 0,
    0, 0, 1, 8, 6, 0, 0, 0, 31, 21, 196, 137, 0, 0, 0, 10, 73, 68, 65, 84, 120,
    156, 99, 0, 1, 0, 0, 5, 0, 1, 13, 10, 45, 180, 0, 0, 0, 0, 73, 69, 78, 68,
    174, 66, 96, 130,
  ]);

  function freeCogSource(src) {
    if (src && typeof src.free === "function") {
      try {
        src.free();
      } catch {
        // ignore double free
      }
    }
  }

  function registerProtocol(ml) {
    if (protocolRegistered) return;
    ml.addProtocol(PROTOCOL, async (params, abortController) => {
      if (abortController && abortController.signal && abortController.signal.aborted) {
        return { data: TRANSPARENT_PNG };
      }
      const prefix = `${PROTOCOL}://`;
      if (!params.url.startsWith(prefix) || !protocolState.cogSource) {
        return { data: TRANSPARENT_PNG };
      }
      const parts = params.url.slice(prefix.length).split("/");
      if (parts.length !== 4) return { data: TRANSPARENT_PNG };
      const z = Number(parts[1]);
      const x = Number(parts[2]);
      const y = Number(parts[3]);
      if (!Number.isInteger(z) || !Number.isInteger(x) || !Number.isInteger(y)) {
        return { data: TRANSPARENT_PNG };
      }
      const signal = abortController ? abortController.signal : undefined;
      const s = session;
      s.tiles += 1;
      updateActivityStatus(s);
      try {
        const renderOpts = signal ? { ...protocolState.render, signal } : protocolState.render;
        const png = await protocolState.cogSource.renderTilePNG(z, x, y, renderOpts);
        return { data: png };
      } catch (e) {
        if (!e || e.name !== "AbortError") {
          console.error("hc-cog tile error:", e);
        }
        return { data: TRANSPARENT_PNG };
      } finally {
        s.tiles = Math.max(0, s.tiles - 1);
        updateActivityStatus(s);
      }
    });
    protocolRegistered = true;
  }

  function releaseScene() {
    if (currentScene && currentScene.kind === "terrio-cube" && currentScene.cube) {
      try {
        currentScene.cube.free();
      } catch {
        // ignore double free
      }
    }
    if (protocolState.cogSource) {
      freeCogSource(protocolState.cogSource);
    }
    if (currentScene && currentScene.cogSource && currentScene.cogSource !== protocolState.cogSource) {
      freeCogSource(currentScene.cogSource);
    }
    currentScene = null;
    currentCogBytes = null;
    protocolState.cogSource = null;
    readyStatusText = "";
    if ($("hcp-download-tif")) $("hcp-download-tif").disabled = true;
    clearSpectra();
  }

  function removeMapRaster() {
    if (!map) return;
    if (map.getLayer(LAYER_ID)) map.removeLayer(LAYER_ID);
    if (map.getSource(SOURCE_ID)) map.removeSource(SOURCE_ID);
  }

  function attachMapRaster(bounds, shouldFit = true) {
    if (!map) return;
    if (typeof map.isStyleLoaded === "function" && !map.isStyleLoaded()) {
      const attachGen = generation;
      const attachRenderGen = renderGeneration;
      if (pendingStyleHandler) {
        map.off("style.load", pendingStyleHandler);
      }
      pendingStyleHandler = () => {
        pendingStyleHandler = null;
        if (
          attachGen === generation &&
          attachRenderGen === renderGeneration &&
          protocolState.cogSource
        ) {
          attachMapRaster(bounds, shouldFit);
        }
      };
      map.once("style.load", pendingStyleHandler);
      return;
    }
    removeMapRaster();
    revision += 1;
    const validBounds =
      Array.isArray(bounds) &&
      bounds.length === 4 &&
      bounds.every((v) => typeof v === "number" && Number.isFinite(v));
    currentBounds = validBounds ? bounds : null;

    let sourceMaxZoom;
    if (protocolState.cogSource && typeof protocolState.cogSource.info === "function") {
      try {
        const mz = Number(protocolState.cogSource.info().maxzoom);
        if (Number.isInteger(mz) && mz >= 0 && mz <= 22) sourceMaxZoom = mz;
      } catch {
        // leave default maxzoom
      }
    }

    map.addSource(SOURCE_ID, {
      type: "raster",
      tiles: [`${PROTOCOL}://${revision}/{z}/{x}/{y}`],
      tileSize: 256,
      ...(validBounds ? { bounds } : {}),
      ...(sourceMaxZoom !== undefined ? { maxzoom: sourceMaxZoom } : {}),
    });
    const opacity = Number($("hcp-opacity").value) / 100;
    map.addLayer({
      id: LAYER_ID,
      type: "raster",
      source: SOURCE_ID,
      paint: { "raster-opacity": Number.isFinite(opacity) ? opacity : 0.9 },
    });
    if (shouldFit && validBounds) {
      map.fitBounds(
        [
          [bounds[0], bounds[1]],
          [bounds[2], bounds[3]],
        ],
        { padding: 36, duration: 700 },
      );
    }
  }

  function refreshTiles() {
    if (!map || !protocolState.cogSource) return;
    revision += 1;
    const src = map.getSource(SOURCE_ID);
    if (src && typeof src.setTiles === "function") {
      src.setTiles([`${PROTOCOL}://${revision}/{z}/{x}/{y}`]);
    }
    const opacity = Number($("hcp-opacity").value) / 100;
    if (map.getLayer(LAYER_ID) && Number.isFinite(opacity)) {
      map.setPaintProperty(LAYER_ID, "raster-opacity", opacity);
    }
  }

  function nearestBandIndex(wavelengths, targetNm) {
    if (!wavelengths || wavelengths.length === 0) return 0;
    let best = 0;
    let bestDiff = Infinity;
    for (let i = 0; i < wavelengths.length; i++) {
      const diff = Math.abs(wavelengths[i] - targetNm);
      if (diff < bestDiff) {
        bestDiff = diff;
        best = i;
      }
    }
    return best;
  }

  function formatBandLabel(index, wavelengths) {
    if (wavelengths && Number.isFinite(wavelengths[index])) {
      return `Band ${index + 1} (${wavelengths[index].toFixed(1)} nm)`;
    }
    return `Band ${index + 1}`;
  }

  function populateBandSelectors(bandCount, wavelengths) {
    const ids = ["hcp-band-r", "hcp-band-g", "hcp-band-b", "hcp-band-single"];
    for (const id of ids) {
      const sel = $(id);
      sel.replaceChildren();
      for (let i = 0; i < bandCount; i++) {
        const opt = document.createElement("option");
        opt.value = String(i);
        opt.textContent = formatBandLabel(i, wavelengths);
        sel.appendChild(opt);
      }
    }

    if (bandCount < 3) {
      setMode("single");
      $("hcp-mode-rgb").disabled = true;
      $("hcp-band-single").value = "0";
    } else {
      $("hcp-mode-rgb").disabled = false;
      setMode("rgb");
      if (wavelengths && wavelengths.length === bandCount) {
        $("hcp-band-r").value = String(nearestBandIndex(wavelengths, 660));
        $("hcp-band-g").value = String(nearestBandIndex(wavelengths, 560));
        $("hcp-band-b").value = String(nearestBandIndex(wavelengths, 480));
        $("hcp-band-single").value = String(nearestBandIndex(wavelengths, 560));
      } else {
        $("hcp-band-r").value = String(Math.min(2, bandCount - 1));
        $("hcp-band-g").value = String(Math.min(1, bandCount - 1));
        $("hcp-band-b").value = "0";
        $("hcp-band-single").value = "0";
      }
    }
  }

  function setMode(mode) {
    currentMode = mode;
    $("hcp-mode-rgb").classList.toggle("active", mode === "rgb");
    $("hcp-mode-single").classList.toggle("active", mode === "single");
    $("hcp-rgb-controls").hidden = mode !== "rgb";
    $("hcp-single-controls").hidden = mode !== "single";
  }

  function readStyleOptions() {
    const vmin = Number($("hcp-vmin").value);
    const vmax = Number($("hcp-vmax").value);
    const gamma = Number($("hcp-gamma").value);
    const stretch = $("hcp-stretch").value;
    const colormap = $("hcp-colormap").value;
    const reversed = $("hcp-reversed").checked;

    const opts = {
      min: Number.isFinite(vmin) ? vmin : 0,
      max: Number.isFinite(vmax) && vmax > vmin ? vmax : (Number.isFinite(vmin) ? vmin + 1 : 1),
      stretch,
      gamma: Number.isFinite(gamma) && gamma > 0 ? gamma : 1,
    };
    if (currentMode === "single") {
      opts.colormap = colormap;
      opts.reversed = reversed;
    }
    return opts;
  }

  function computePercentiles(arr) {
    const valid = [];
    const stride = Math.max(1, Math.floor(arr.length / 20000));
    for (let i = 0; i < arr.length; i += stride) {
      const v = arr[i];
      if (Number.isFinite(v) && v > -9000) valid.push(v);
    }
    if (valid.length === 0) return [0, 1];
    valid.sort((a, b) => a - b);
    const lo = valid[Math.floor(valid.length * 0.02)];
    const hi = valid[Math.floor(valid.length * 0.98)];
    return hi > lo ? [lo, hi] : [valid[0], valid[valid.length - 1] + 1e-6];
  }

  /**
   * Build COG bytes for the currently selected 1 or 3 bands from a hyperspectral cube
   * (either a terrio-js SpectralCube or the built-in synthetic coastal cube) and
   * attach them to MapLibre through cog-tiler-wasm.
   */
  async function renderCurrentScene(autoStretch, fitBounds) {
    if (!currentScene) return;
    const gen = generation;
    const rGen = ++renderGeneration;
    try {
      const cogTiler = await loadCogTiler();
      if (gen !== generation || rGen !== renderGeneration) return;

      if (currentScene.kind === "direct-cog") {
        const style = readStyleOptions();
        const bidx =
          currentMode === "rgb" && currentScene.bands >= 3
            ? [
                Number($("hcp-band-r").value) + 1,
                Number($("hcp-band-g").value) + 1,
                Number($("hcp-band-b").value) + 1,
              ]
            : [Number($("hcp-band-single").value) + 1];
        protocolState.cogSource = currentScene.cogSource;
        protocolState.render = { ...style, bidx };

        if (autoStretch) {
          try {
            const stats = await currentScene.cogSource.statistics({ maxSize: 256, bidx });
            if (gen !== generation || rGen !== renderGeneration) return;
            const bandStats = bidx.map((b) => stats[`b${b}`]).filter(Boolean);
            if (bandStats.length > 0) {
              const lo = Math.min(...bandStats.map((s) => s.percentile_2 ?? s.min ?? 0));
              const hi = Math.max(...bandStats.map((s) => s.percentile_98 ?? s.max ?? 1));
              if (Number.isFinite(lo) && Number.isFinite(hi) && hi > lo) {
                $("hcp-vmin").value = Number(lo.toPrecision(4));
                $("hcp-vmax").value = Number(hi.toPrecision(4));
                protocolState.render.min = lo;
                protocolState.render.max = hi;
              }
            }
          } catch {
            // keep user rescale
          }
        }

        if (gen !== generation || rGen !== renderGeneration) return;
        if (fitBounds) {
          attachMapRaster(currentScene.cogSource.boundsLonLat);
        } else {
          refreshTiles();
        }
        return;
      }

      // Hyperspectral cube (synthetic or terrio-js SpectralCube): export selected 1 or 3 bands to COG
      const bandIndices =
        currentMode === "rgb" && currentScene.bands >= 3
          ? [
              Number($("hcp-band-r").value),
              Number($("hcp-band-g").value),
              Number($("hcp-band-b").value),
            ]
          : [Number($("hcp-band-single").value)];

      setStatus("Encoding selected bands to in-memory COG...", false);
      const t = await loadTerrio();
      if (gen !== generation || rGen !== renderGeneration) return;

      let cogBytes;
      let samplePixels;
      if (currentScene.kind === "synthetic") {
        const { rows, cols, data, geoTransform, crs } = currentScene;
        const bandSize = rows * cols;
        const flat = new Float32Array(bandIndices.length * bandSize);
        for (let b = 0; b < bandIndices.length; b++) {
          const srcOff = bandIndices[b] * bandSize;
          flat.set(data.subarray(srcOff, srcOff + bandSize), b * bandSize);
        }
        samplePixels = flat;
        const ds = t.rasterFromArray(
          flat,
          cols,
          rows,
          new Float64Array(geoTransform),
          crs,
          NaN,
        );
        try {
          cogBytes = ds.toBytes("scene.tif", { format: "COG", compress: "DEFLATE" });
        } finally {
          ds.free();
        }
      } else {
        // terrio-js SpectralCube
        const sub = currentScene.cube.selectBandIndices(bandIndices);
        try {
          samplePixels = sub.read();
          const gt = sub.geoTransform;
          const crs = sub.crs || "EPSG:4326";
          if (gt && gt.length === 6) {
            const ds = t.rasterFromArray(
              samplePixels,
              sub.cols,
              sub.rows,
              new Float64Array(gt),
              crs,
              NaN,
            );
            try {
              cogBytes = ds.toBytes("scene.tif", { format: "COG", compress: "DEFLATE" });
            } finally {
              ds.free();
            }
          } else {
            cogBytes = sub.toGeotiffBytes();
          }
        } finally {
          sub.free();
        }
      }

      if (autoStretch && samplePixels) {
        const [lo, hi] = computePercentiles(samplePixels);
        $("hcp-vmin").value = Number(lo.toPrecision(4));
        $("hcp-vmax").value = Number(hi.toPrecision(4));
      }

      currentCogBytes = cogBytes;
      $("hcp-download-tif").disabled = false;

      const cogSrc = await cogTiler.openCog(cogBytes);
      if (gen !== generation || rGen !== renderGeneration) {
        freeCogSource(cogSrc);
        return;
      }
      if (protocolState.cogSource && protocolState.cogSource !== currentScene.cogSource) {
        freeCogSource(protocolState.cogSource);
      }
      protocolState.cogSource = cogSrc;
      const style = readStyleOptions();
      protocolState.render = {
        ...style,
        bidx: bandIndices.length === 3 ? [1, 2, 3] : [1],
      };

      if (fitBounds || !map.getSource(SOURCE_ID)) {
        attachMapRaster(cogSrc.boundsLonLat);
      } else {
        refreshTiles();
      }
      setStatus(`Ready: ${currentScene.name} (${currentScene.bands} bands, ${currentScene.rows}x${currentScene.cols})`, false);
    } catch (e) {
      if (gen === generation && rGen === renderGeneration) {
        setStatus(`Render failed: ${errMsg(e)}`, true);
      }
    }
  }

  /**
   * Generate a realistic 36-band coastal hyperspectral cube (400-900 nm)
   * over Barataria Bay, Louisiana with four distinct coastal endmembers:
   * Clear Coastal Water, Algal Bloom (Chl-a), Turbid Sediment Plume, and Marsh Vegetation.
   */
  async function loadSyntheticCoastalSample() {
    const gen = ++generation;
    releaseScene();
    setStatus("Generating 36-band coastal hyperspectral cube in WebAssembly...", false);

    const rows = 96;
    const cols = 128;
    const nBands = 36;
    const wavelengths = [];
    for (let i = 0; i < nBands; i++) {
      wavelengths.push(400 + (i * 500) / (nBands - 1));
    }

    // Endmember reflectance curves (400..900 nm)
    const clearWater = wavelengths.map(
      (w) => 0.015 + 0.055 * Math.exp(-(((w - 475) / 65) ** 2)) + 0.01 * Math.exp(-(((w - 540) / 50) ** 2)),
    );
    const algalBloom = wavelengths.map(
      (w) =>
        0.02 +
        0.095 * Math.exp(-(((w - 555) / 40) ** 2)) -
        0.018 * Math.exp(-(((w - 670) / 18) ** 2)) +
        0.07 * Math.exp(-(((w - 705) / 22) ** 2)),
    );
    const turbidPlume = wavelengths.map(
      (w) =>
        0.04 +
        0.16 * Math.exp(-(((w - 615) / 95) ** 2)) +
        0.05 * Math.exp(-(((w - 780) / 70) ** 2)),
    );
    const marshVeg = wavelengths.map((w) => {
      const green = 0.08 * Math.exp(-(((w - 550) / 38) ** 2));
      const redEdge = 0.34 / (1 + Math.exp(-(w - 710) / 14));
      return 0.03 + green + redEdge;
    });

    const data = new Float32Array(nBands * rows * cols);
    const bandSize = rows * cols;
    for (let r = 0; r < rows; r++) {
      const ny = r / (rows - 1); // 0 north -> 1 south
      for (let c = 0; c < cols; c++) {
        const nx = c / (cols - 1); // 0 west -> 1 east
        // Spatial endmember weights
        const wVeg = Math.max(0, Math.min(1, (0.38 - ny + 0.08 * Math.sin(nx * 7)) * 4.5));
        const wBloom = Math.exp(-(((nx - 0.35) ** 2 + (ny - 0.56) ** 2) / 0.035));
        const wPlume = Math.exp(-(((nx - 0.72) ** 2 + (ny - 0.52) ** 2) / 0.045));
        const wClear = Math.max(0.15, ny * 0.9);
        const sum = wVeg + wBloom + wPlume + wClear;
        const pIdx = r * cols + c;

        for (let b = 0; b < nBands; b++) {
          const val =
            (wVeg * marshVeg[b] +
              wBloom * algalBloom[b] +
              wPlume * turbidPlume[b] +
              wClear * clearWater[b]) /
            sum;
          data[b * bandSize + pIdx] = Math.max(0.005, val);
        }
      }
    }

    const west = -90.22;
    const north = 29.48;
    const dx = 0.44 / cols;
    const dy = -0.32 / rows;
    const geoTransform = [west, dx, 0, north, 0, dy];

    currentScene = {
      kind: "synthetic",
      name: "Barataria Bay Coastal Sample",
      sensor: "synthetic",
      bands: nBands,
      rows,
      cols,
      wavelengths,
      data,
      geoTransform,
      crs: "EPSG:4326",
      info: {
        name: "Barataria Bay Synthetic Coastal Hyperspectral Cube",
        sensor: "synthetic",
        shape: [nBands, rows, cols],
        wavelengths_nm: [wavelengths[0], wavelengths[nBands - 1]],
        crs: "EPSG:4326",
        bounds: [west, north + dy * rows, west + dx * cols, north],
        endmembers: ["Clear Coastal Water", "Algal Bloom (Chl-a)", "Turbid Sediment Plume", "Coastal Marsh"],
      },
    };

    updateSceneUi();
    populateBandSelectors(nBands, wavelengths);
    await renderCurrentScene(true, true);
    if (gen !== generation) return;

    // Seed two comparison points so visitors immediately see contrasting spectra
    await samplePointAt(-90.07, 29.30, "Algal Bloom");
    if (gen !== generation) return;
    await samplePointAt(-89.91, 29.31, "Turbid Plume");
  }

  async function openLocalFile(file) {
    const gen = ++generation;
    setStatus(`Reading ${file.name} (${(file.size / 1e6).toFixed(1)} MB) locally in WebAssembly...`, false);
    try {
      const bytes = new Uint8Array(await file.arrayBuffer());
      if (gen !== generation) return;
      await openBytesScene(bytes, file.name, gen);
    } catch (e) {
      if (gen === generation) setStatus(`Failed to open ${file.name}: ${errMsg(e)}`, true);
    }
  }

  async function openRemoteUrl(url, displayName) {
    const gen = ++generation;
    const name = displayName || url.split("/").pop().split("?")[0] || "remote-scene";
    const lower = name.toLowerCase();

    // Stream GeoTIFF / COG directly via cog-tiler-wasm range requests when no sensor override is set
    const sensorOverride = $("hcp-sensor").value;
    if ((lower.endsWith(".tif") || lower.endsWith(".tiff")) && !sensorOverride) {
      releaseScene();
      setStatus(`Streaming ${name} via cog-tiler-wasm HTTP range requests...`, false);
      try {
        const cogTiler = await loadCogTiler();
        if (gen !== generation) return;
        const cogSource = await cogTiler.openCog(url);
        if (gen !== generation) return;
        const info = cogSource.info();
        const bands = Number(info.count || (cogSource.levels[0] && cogSource.levels[0].bands) || 1);
        const rows = Number(info.height || (cogSource.levels[0] && cogSource.levels[0].height) || 0);
        const cols = Number(info.width || (cogSource.levels[0] && cogSource.levels[0].width) || 0);

        currentScene = {
          kind: "direct-cog",
          name,
          sensor: "COG",
          bands,
          rows,
          cols,
          wavelengths: null,
          cogSource,
          info,
        };
        $("hcp-download-tif").disabled = true;
        updateSceneUi();
        populateBandSelectors(bands, null);
        await renderCurrentScene(true, true);
        if (gen === generation) {
          setStatus(`Streaming ${name} (${bands} bands, ${cogSource.crsLabel})`, false);
        }
      } catch (e) {
        if (gen === generation) setStatus(`Could not stream ${name}: ${errMsg(e)}`, true);
      }
      return;
    }

    // Fetch NetCDF / HDF5 / custom-sensor file into memory and open with terrio-js
    setStatus(`Fetching ${name} (CORS required)...`, false);
    try {
      const resp = await fetch(url);
      if (!resp.ok) throw new Error(`HTTP ${resp.status} ${resp.statusText}`);
      const bytes = new Uint8Array(await resp.arrayBuffer());
      if (gen !== generation) return;
      await openBytesScene(bytes, name, gen);
    } catch (e) {
      if (gen === generation) {
        setStatus(
          `Could not fetch ${name}: ${errMsg(e)}. Ensure the server sends Access-Control-Allow-Origin: * or drop the local file instead.`,
          true,
        );
      }
    }
  }

  function buildTerrioCubeScene(cube, filename) {
    try {
      const wavelengths = Array.from(cube.wavelengthsNm || []);
      const info = cube.info();
      return {
        kind: "terrio-cube",
        name: filename,
        sensor: cube.sensor,
        bands: cube.bands,
        rows: cube.rows,
        cols: cube.cols,
        wavelengths: wavelengths.length === cube.bands ? wavelengths : null,
        cube,
        info,
      };
    } catch (err) {
      try {
        cube.free();
      } catch {
        // ignore double free
      }
      throw err;
    }
  }

  async function openBytesScene(bytes, filename, gen) {
    const sensorOverride = $("hcp-sensor").value || undefined;
    const lower = filename.toLowerCase();

    // Try terrio-js hyperspectral reader first (NetCDF, HDF5, EnMAP/DESIS/Wyvern/EMIT/PACE/NEON/PRISMA/Tanager/AVIRIS)
    let openedAsHyperspectral = false;
    if (
      sensorOverride ||
      lower.endsWith(".nc") ||
      lower.endsWith(".nc4") ||
      lower.endsWith(".h5") ||
      lower.endsWith(".he5") ||
      lower.endsWith(".hdf5")
    ) {
      const t = await loadTerrio();
      if (gen !== generation) return;
      const opts = sensorOverride ? { sensor: sensorOverride } : {};
      const cube = t.openHyperspectral(bytes, filename, opts);
      const nextScene = buildTerrioCubeScene(cube, filename);
      releaseScene();
      currentScene = nextScene;
      openedAsHyperspectral = true;
    } else {
      // GeoTIFF/COG: try terrio hyperspectral auto-detection for known sensors, else cog-tiler-wasm directly
      let hyperspectralErr = null;
      try {
        const t = await loadTerrio();
        if (gen !== generation) return;
        const cube = t.openHyperspectral(bytes, filename, {});
        const nextScene = buildTerrioCubeScene(cube, filename);
        releaseScene();
        currentScene = nextScene;
        openedAsHyperspectral = true;
      } catch (hsErr) {
        hyperspectralErr = hsErr;
        console.debug("terrio hyperspectral auto-detect skipped; falling back to COG:", hsErr);
        let cogSource;
        try {
          const cogTiler = await loadCogTiler();
          if (gen !== generation) return;
          cogSource = await cogTiler.openCog(bytes);
        } catch (cogErr) {
          throw new Error(
            `COG reader failed (${errMsg(cogErr)}); hyperspectral reader error: ${errMsg(hyperspectralErr)}`,
          );
        }
        if (gen !== generation) {
          freeCogSource(cogSource);
          return;
        }
        releaseScene();
        const info = cogSource.info();
        const bands = Number(info.count || (cogSource.levels[0] && cogSource.levels[0].bands) || 1);
        const rows = Number(info.height || (cogSource.levels[0] && cogSource.levels[0].height) || 0);
        const cols = Number(info.width || (cogSource.levels[0] && cogSource.levels[0].width) || 0);
        currentCogBytes = bytes;
        currentScene = {
          kind: "direct-cog",
          name: filename,
          sensor: "GeoTIFF",
          bands,
          rows,
          cols,
          wavelengths: null,
          cogSource,
          info,
        };
        $("hcp-download-tif").disabled = false;
      }
    }

    updateSceneUi();
    populateBandSelectors(currentScene.bands, currentScene.wavelengths);
    await renderCurrentScene(true, true);
    if (gen === generation && !openedAsHyperspectral) {
      setStatus(`Loaded ${filename} (${currentScene.bands} bands, ${currentScene.rows}x${currentScene.cols})`, false);
    }
  }

  function updateSceneUi() {
    if (!currentScene) return;
    $("hcp-scene-badge").textContent = String(currentScene.sensor || "raster").toUpperCase();
    const wlText =
      currentScene.wavelengths && currentScene.wavelengths.length > 0
        ? `, ${currentScene.wavelengths[0].toFixed(0)}-${currentScene.wavelengths[currentScene.wavelengths.length - 1].toFixed(0)} nm`
        : "";
    $("hcp-scene-meta").textContent = `${currentScene.name} (${currentScene.bands} bands, ${currentScene.rows} x ${currentScene.cols}${wlText})`;
    $("hcp-info").textContent = JSON.stringify(currentScene.info, null, 2);
  }

  async function samplePointAt(lng, lat, customLabel) {
    if (!currentScene) return;
    const gen = generation;
    const epoch = spectraEpoch;
    let xValues = null;
    let yValues = null;
    let xUnit = "Wavelength (nm)";

    try {
      if (currentScene.kind === "synthetic") {
        const [x0, dx, , y0, , dy] = currentScene.geoTransform;
        const col = Math.floor((lng - x0) / dx);
        const row = Math.floor((lat - y0) / dy);
        if (row < 0 || row >= currentScene.rows || col < 0 || col >= currentScene.cols) {
          setStatus(`Clicked (${lat.toFixed(4)}, ${lng.toFixed(4)}) is outside the scene.`, false);
          return;
        }
        const bandSize = currentScene.rows * currentScene.cols;
        const pIdx = row * currentScene.cols + col;
        xValues = currentScene.wavelengths.slice();
        yValues = [];
        for (let b = 0; b < currentScene.bands; b++) {
          yValues.push(currentScene.data[b * bandSize + pIdx]);
        }
      } else if (currentScene.kind === "terrio-cube") {
        const prof = currentScene.cube.extractPoint(lat, lng);
        xValues = Array.from(prof.wavelengths_nm || []);
        yValues = Array.from(prof.values || []);
        if (xValues.length !== yValues.length) {
          xValues = yValues.map((_, i) => i + 1);
          xUnit = "Band Index";
        }
      } else if (currentScene.kind === "direct-cog") {
        const s = session;
        s.points += 1;
        setStatus(`Extracting spectrum at (${lat.toFixed(4)}, ${lng.toFixed(4)})...`, false);
        if (map && typeof map.getCanvas === "function") {
          map.getCanvas().style.cursor = "wait";
        }
        let res;
        try {
          res = await currentScene.cogSource.point(lng, lat);
        } finally {
          s.points = Math.max(0, s.points - 1);
          if (s === session && s.points === 0) {
            if (map && typeof map.getCanvas === "function") {
              map.getCanvas().style.cursor = "";
            }
            const el = $("hcp-status");
            if (
              el &&
              (el.textContent || "").startsWith("Extracting spectrum at (") &&
              readyStatusText
            ) {
              setStatus(readyStatusText, false);
              updateActivityStatus(s);
            }
          }
        }
        if (gen !== generation || epoch !== spectraEpoch || !currentScene || s !== session) {
          return;
        }
        if (!res || res.outside) {
          setStatus(`Clicked (${lat.toFixed(4)}, ${lng.toFixed(4)}) is outside raster bounds.`, false);
          return;
        }
        const rawNodata = currentScene.info ? currentScene.info.nodata : null;
        const hasNodata = typeof rawNodata === "number" && Number.isFinite(rawNodata);
        const isFloat32 = currentScene.info && currentScene.info.dtype === "float32";
        const nodata = hasNodata && isFloat32 ? Math.fround(rawNodata) : rawNodata;
        yValues = Array.from(res.values || [], (v) =>
          hasNodata && (isFloat32 ? Math.fround(v) : v) === nodata ? NaN : v,
        );
        if (!yValues.some((v) => Number.isFinite(v))) {
          setStatus(`Clicked (${lat.toFixed(4)}, ${lng.toFixed(4)}) is nodata.`, false);
          return;
        }
        xValues = yValues.map((_, i) => i + 1);
        xUnit = "Band Index";
      }
    } catch (e) {
      if (gen === generation && epoch === spectraEpoch) {
        setStatus(`Could not extract spectrum at (${lat.toFixed(4)}, ${lng.toFixed(4)}): ${errMsg(e)}`, true);
      }
      return;
    }

    if (
      gen !== generation ||
      epoch !== spectraEpoch ||
      !currentScene ||
      !yValues ||
      yValues.length === 0
    ) {
      return;
    }

    const color = PALETTE[spectra.length % PALETTE.length];
    const label = customLabel
      ? `${customLabel} (${lat.toFixed(3)}, ${lng.toFixed(3)})`
      : `P${spectra.length + 1} (${lat.toFixed(4)}, ${lng.toFixed(4)})`;

    spectra.push({ label, color, lat, lng, xValues, yValues, xUnit });

    if (map && maplibregl) {
      const marker = new maplibregl.Marker({ color })
        .setLngLat([lng, lat])
        .addTo(map);
      markers.push(marker);
    }

    if ($("hcp-clear-spectra")) $("hcp-clear-spectra").disabled = false;
    if ($("hcp-export-csv")) $("hcp-export-csv").disabled = false;
    drawChart();
    renderLegend();
  }

  function clearSpectra() {
    spectraEpoch += 1;
    for (const m of markers) m.remove();
    markers = [];
    spectra = [];
    if ($("hcp-clear-spectra")) $("hcp-clear-spectra").disabled = true;
    if ($("hcp-export-csv")) $("hcp-export-csv").disabled = true;
    drawChart();
    renderLegend();
  }

  function renderLegend() {
    const el = $("hcp-legend");
    if (!el) return;
    el.replaceChildren();
    for (const s of spectra) {
      const item = document.createElement("span");
      item.className = "hcp-legend-item";
      const swatch = document.createElement("span");
      swatch.className = "hcp-legend-swatch";
      swatch.style.background = s.color;
      item.appendChild(swatch);
      item.appendChild(document.createTextNode(s.label));
      el.appendChild(item);
    }
  }

  function drawChart() {
    const canvas = $("hcp-chart");
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const width = Math.max(300, Math.round(rect.width || 900));
    const height = Math.max(180, Math.round(rect.height || 260));
    canvas.width = width * dpr;
    canvas.height = height * dpr;

    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);

    const isDark = document.body.getAttribute("data-md-color-scheme") === "slate";
    const textColor = isDark ? "#cbd5e1" : "#334155";
    const gridColor = isDark ? "rgba(148,163,184,0.18)" : "rgba(100,116,139,0.2)";

    const pad = { top: 18, right: 20, bottom: 38, left: 56 };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;

    if (spectra.length === 0) {
      ctx.fillStyle = textColor;
      ctx.font = "13px system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("Click anywhere on the map to extract spectral signatures", width / 2, height / 2);
      return;
    }

    let xMin = Infinity;
    let xMax = -Infinity;
    let yMin = Infinity;
    let yMax = -Infinity;
    for (const s of spectra) {
      for (let i = 0; i < s.xValues.length; i++) {
        const xv = s.xValues[i];
        const yv = s.yValues[i];
        if (Number.isFinite(xv)) {
          if (xv < xMin) xMin = xv;
          if (xv > xMax) xMax = xv;
        }
        if (Number.isFinite(yv)) {
          if (yv < yMin) yMin = yv;
          if (yv > yMax) yMax = yv;
        }
      }
    }
    if (!Number.isFinite(xMin) || !Number.isFinite(xMax)) {
      xMin = 0;
      xMax = 1;
    } else if (xMax <= xMin) {
      const span = Math.abs(xMin) * 0.1 || 1;
      xMin -= span;
      xMax += span;
    }
    if (!Number.isFinite(yMin) || !Number.isFinite(yMax)) {
      yMin = 0;
      yMax = 1;
    } else if (yMax <= yMin) {
      const span = Math.abs(yMin) * 0.1 || 1;
      yMin -= span;
      yMax += span;
    }
    const yPad = (yMax - yMin) * 0.08;
    yMin -= yPad;
    yMax += yPad;

    const toX = (v) => pad.left + ((v - xMin) / (xMax - xMin)) * plotW;
    const toY = (v) => pad.top + plotH - ((v - yMin) / (yMax - yMin)) * plotH;

    // Gridlines and tick labels
    ctx.strokeStyle = gridColor;
    ctx.lineWidth = 1;
    ctx.fillStyle = textColor;
    ctx.font = "11px system-ui, sans-serif";

    const yTicks = 5;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (let i = 0; i <= yTicks; i++) {
      const val = yMin + (i / yTicks) * (yMax - yMin);
      const y = toY(val);
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(width - pad.right, y);
      ctx.stroke();
      ctx.fillText(val.toPrecision(3), pad.left - 8, y);
    }

    const xTicks = 6;
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (let i = 0; i <= xTicks; i++) {
      const val = xMin + (i / xTicks) * (xMax - xMin);
      const x = toX(val);
      ctx.beginPath();
      ctx.moveTo(x, pad.top);
      ctx.lineTo(x, pad.top + plotH);
      ctx.stroke();
      ctx.fillText(Math.round(val).toString(), x, pad.top + plotH + 6);
    }

    // Axis titles
    ctx.fillStyle = textColor;
    ctx.font = "12px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(spectra[0].xUnit || "Wavelength (nm)", pad.left + plotW / 2, height - 14);

    // Draw curves
    for (const s of spectra) {
      ctx.strokeStyle = s.color;
      ctx.fillStyle = s.color;
      ctx.lineWidth = 2;
      ctx.beginPath();
      let started = false;
      for (let i = 0; i < s.xValues.length; i++) {
        const xv = s.xValues[i];
        const yv = s.yValues[i];
        if (!Number.isFinite(xv) || !Number.isFinite(yv)) {
          started = false;
          continue;
        }
        const px = toX(xv);
        const py = toY(yv);
        if (!started) {
          ctx.moveTo(px, py);
          started = true;
        } else {
          ctx.lineTo(px, py);
        }
      }
      ctx.stroke();

      if (s.xValues.length <= 40) {
        for (let i = 0; i < s.xValues.length; i++) {
          if (!Number.isFinite(s.xValues[i]) || !Number.isFinite(s.yValues[i])) continue;
          ctx.beginPath();
          ctx.arc(toX(s.xValues[i]), toY(s.yValues[i]), 3, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }
  }

  function exportSpectraCsv() {
    if (spectra.length === 0) return;
    const xCol = spectra[0].xUnit === "Band Index" ? "band" : "wavelength_nm";
    const header = [xCol, ...spectra.map((s) => `"${s.label.replace(/"/g, '""')}"`)].join(",");
    const n = spectra[0].xValues.length;
    const rows = [header];
    for (let i = 0; i < n; i++) {
      const xVal = spectra[0].xValues[i];
      const vals = [Number.isFinite(xVal) ? xVal : ""];
      for (const s of spectra) {
        const v = s.yValues[i];
        vals.push(Number.isFinite(v) ? v : "");
      }
      rows.push(vals.join(","));
    }
    const blob = new Blob([rows.join("\n")], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "hypercoast_spectra.csv";
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function downloadCurrentGeoTiff() {
    if (!currentCogBytes) return;
    const blob = new Blob([currentCogBytes], { type: "image/tiff" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    const stem = (currentScene && currentScene.name ? currentScene.name : "hypercoast").replace(/\.[^.]+$/, "");
    a.download = currentScene && currentScene.kind === "direct-cog" ? `${stem}.tif` : `${stem}_composite.tif`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function teardown() {
    generation += 1;
    renderGeneration += 1;
    session = { tiles: 0, points: 0 };
    releaseScene();
    if (resizeAttached) {
      window.removeEventListener("resize", drawChart);
      resizeAttached = false;
    }
    if (fullscreenHandler) {
      document.removeEventListener("fullscreenchange", fullscreenHandler);
      document.removeEventListener("webkitfullscreenchange", fullscreenHandler);
      fullscreenHandler = null;
    }
    if (map && pendingStyleHandler) {
      map.off("style.load", pendingStyleHandler);
      pendingStyleHandler = null;
    }
    if (map) {
      map.remove();
      map = null;
    }
  }

  async function initPlayground() {
    const root = $("hc-playground");
    if (!root) {
      teardown();
      return;
    }
    if (root.dataset.ready) return;
    root.dataset.ready = "1";
    const initGen = ++generation;
    session = { tiles: 0, points: 0 };

    try {
      maplibregl = await loadMapLibre();
      if (initGen !== generation) return;
      registerProtocol(maplibregl);

      const mapWrap = root.querySelector(".hcp-map-wrap");
      map = new maplibregl.Map({
        container: "hcp-map",
        style: BASEMAPS.dark,
        center: [-90.0, 29.32],
        zoom: 9,
      });
      map.addControl(
        new maplibregl.FullscreenControl(mapWrap ? { container: mapWrap } : {}),
        "top-right",
      );
      map.addControl(new maplibregl.NavigationControl(), "top-right");
      map.addControl(new maplibregl.ScaleControl(), "bottom-right");
      fullscreenHandler = () => {
        if (map) map.resize();
      };
      document.addEventListener("fullscreenchange", fullscreenHandler);
      document.addEventListener("webkitfullscreenchange", fullscreenHandler);

      map.on("click", (e) => {
        void samplePointAt(e.lngLat.lng, e.lngLat.lat);
      });

      map.on("load", () => {
        if (initGen !== generation || !map) return;
        void loadSyntheticCoastalSample();
      });
    } catch (e) {
      delete root.dataset.ready;
      setStatus(`Failed to initialize MapLibre: ${errMsg(e)}`, true);
      return;
    }

    // Wire UI events
    $("hcp-sample-coastal").addEventListener("click", () => void loadSyntheticCoastalSample());
    root.querySelectorAll("[data-url]").forEach((btn) => {
      btn.addEventListener("click", () => void openRemoteUrl(btn.dataset.url, btn.dataset.name));
    });

    $("hcp-file").addEventListener("change", (e) => {
      if (e.target.files && e.target.files[0]) {
        void openLocalFile(e.target.files[0]);
        e.target.value = "";
      }
    });

    const drop = $("hcp-drop");
    drop.addEventListener("dragover", (e) => {
      e.preventDefault();
      drop.classList.add("hcp-over");
    });
    drop.addEventListener("dragleave", () => drop.classList.remove("hcp-over"));
    drop.addEventListener("drop", (e) => {
      e.preventDefault();
      drop.classList.remove("hcp-over");
      if (e.dataTransfer.files && e.dataTransfer.files[0]) {
        void openLocalFile(e.dataTransfer.files[0]);
      }
    });

    $("hcp-load-url").addEventListener("click", () => {
      const url = $("hcp-url").value.trim();
      if (url) void openRemoteUrl(url);
    });

    $("hcp-basemap").addEventListener("change", () => {
      if (!map) return;
      const key = $("hcp-basemap").value;
      if (pendingStyleHandler) {
        map.off("style.load", pendingStyleHandler);
      }
      pendingStyleHandler = () => {
        pendingStyleHandler = null;
        if (protocolState.cogSource) {
          attachMapRaster(currentBounds, false);
        }
      };
      map.once("style.load", pendingStyleHandler);
      map.setStyle(BASEMAPS[key] || BASEMAPS.dark);
    });

    $("hcp-fit").addEventListener("click", () => {
      if (map && currentBounds) {
        map.fitBounds(
          [
            [currentBounds[0], currentBounds[1]],
            [currentBounds[2], currentBounds[3]],
          ],
          { padding: 36, duration: 700 },
        );
      }
    });

    $("hcp-mode-rgb").addEventListener("click", () => {
      setMode("rgb");
      void renderCurrentScene(false, false);
    });
    $("hcp-mode-single").addEventListener("click", () => {
      setMode("single");
      void renderCurrentScene(false, false);
    });

    $("hcp-preset-true").addEventListener("click", () => {
      if (!currentScene || currentScene.bands < 3) return;
      setMode("rgb");
      if (currentScene.wavelengths) {
        $("hcp-band-r").value = String(nearestBandIndex(currentScene.wavelengths, 660));
        $("hcp-band-g").value = String(nearestBandIndex(currentScene.wavelengths, 560));
        $("hcp-band-b").value = String(nearestBandIndex(currentScene.wavelengths, 480));
      } else {
        $("hcp-band-r").value = "2";
        $("hcp-band-g").value = "1";
        $("hcp-band-b").value = "0";
      }
      void renderCurrentScene(true, false);
    });

    $("hcp-preset-nir").addEventListener("click", () => {
      if (!currentScene || currentScene.bands < 3) return;
      setMode("rgb");
      if (currentScene.wavelengths) {
        $("hcp-band-r").value = String(nearestBandIndex(currentScene.wavelengths, 840));
        $("hcp-band-g").value = String(nearestBandIndex(currentScene.wavelengths, 660));
        $("hcp-band-b").value = String(nearestBandIndex(currentScene.wavelengths, 560));
      } else {
        const last = currentScene.bands - 1;
        $("hcp-band-r").value = String(Math.min(3, last));
        $("hcp-band-g").value = String(Math.min(2, last));
        $("hcp-band-b").value = String(Math.min(1, last));
      }
      void renderCurrentScene(true, false);
    });

    $("hcp-render-btn").addEventListener("click", () => void renderCurrentScene(false, false));
    $("hcp-auto-stretch").addEventListener("click", () => void renderCurrentScene(true, false));

    for (const id of ["hcp-colormap", "hcp-stretch", "hcp-reversed"]) {
      $(id).addEventListener("change", () => {
        if (!protocolState.cogSource) return;
        const style = readStyleOptions();
        protocolState.render = { ...protocolState.render, ...style };
        refreshTiles();
      });
    }

    $("hcp-opacity").addEventListener("input", () => {
      $("hcp-opacity-val").textContent = `${$("hcp-opacity").value}%`;
      if (map && map.getLayer(LAYER_ID)) {
        map.setPaintProperty(LAYER_ID, "raster-opacity", Number($("hcp-opacity").value) / 100);
      }
    });

    $("hcp-clear-spectra").addEventListener("click", clearSpectra);
    $("hcp-export-csv").addEventListener("click", exportSpectraCsv);
    $("hcp-download-tif").addEventListener("click", downloadCurrentGeoTiff);

    if (!resizeAttached) {
      window.addEventListener("resize", drawChart);
      resizeAttached = true;
    }
    drawChart();
  }

  if (window.document$) {
    window.document$.subscribe(() => void initPlayground());
  } else {
    document.addEventListener("DOMContentLoaded", () => void initPlayground());
  }
})();
