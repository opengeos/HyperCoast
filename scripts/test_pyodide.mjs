// SPDX-FileCopyrightText: 2024-2026 Qiusheng Wu <giswqs@gmail.com>
//
// SPDX-License-Identifier: MIT
//
// Pyodide smoke test for HyperCoast + terrio + anymap-ts in Node.js.
//
// Usage:
//   npm install pyodide@0.29.5
//   node scripts/test_pyodide.mjs <terrio.whl> <hypercoast.whl> [anymap_ts.whl] [--fixtures <dir>]

import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import { createRequire } from "node:module";
import { basename, join, resolve } from "node:path";

async function importPyodide() {
  try {
    const mod = await import("pyodide");
    return mod.loadPyodide ? mod : mod.default;
  } catch {
    const req = createRequire(join(process.cwd(), "package.json"));
    const mod = req("pyodide");
    return mod.loadPyodide ? mod : mod.default;
  }
}

const rawArgs = process.argv.slice(2);
let fixturesDir = null;
const positional = [];
for (let i = 0; i < rawArgs.length; i++) {
  if (rawArgs[i] === "--fixtures" && i + 1 < rawArgs.length) {
    fixturesDir = resolve(rawArgs[++i]);
  } else {
    positional.push(rawArgs[i]);
  }
}

const [terrioWhl, hypercoastWhl, anymapWhl] = positional;
if (!terrioWhl || !hypercoastWhl) {
  console.error(
    "usage: node scripts/test_pyodide.mjs <terrio-pyodide.whl> <hypercoast.whl> [anymap_ts.whl] [--fixtures <dir>]",
  );
  process.exit(2);
}

const { loadPyodide } = await importPyodide();
const pyodide = await loadPyodide();
await pyodide.loadPackage(["micropip"]);

const mountWheel = (whlPath) => {
  const dest = `/tmp/${basename(whlPath)}`;
  pyodide.FS.writeFile(dest, readFileSync(whlPath));
  return `emfs:${dest}`;
};

// Mount optional real NetCDF-4 / HDF5 fixture files into /tmp/fixtures
const mountedFixtures = {};
if (fixturesDir && existsSync(fixturesDir)) {
  pyodide.FS.mkdirTree("/tmp/fixtures");
  for (const name of readdirSync(fixturesDir)) {
    const full = join(fixturesDir, name);
    if (statSync(full).isFile()) {
      const dest = `/tmp/fixtures/${name}`;
      pyodide.FS.writeFile(dest, readFileSync(full));
      mountedFixtures[name] = dest;
    }
  }
}

// Install with full dependency resolution (matching JupyterLite %pip install)
// so requirements.txt Emscripten markers and transitive deps are verified end to end.
const wheels = [mountWheel(terrioWhl)];
if (anymapWhl) {
  wheels.push(mountWheel(anymapWhl));
}
wheels.push(mountWheel(hypercoastWhl));

pyodide.globals.set("wheels", wheels);
pyodide.globals.set("expect_anymap", Boolean(anymapWhl));
pyodide.globals.set("mounted_fixtures", mountedFixtures);

await pyodide.runPythonAsync(`
import micropip
await micropip.install(list(wheels))
`);

const summary = pyodide.runPython(`
import base64
import json
from pathlib import Path

import numpy as np
import xarray as xr
import terrio
import hypercoast

assert hypercoast.is_wasm() is True
assert hypercoast.get_io_backend() == "terrio"
assert hypercoast.default_map_backend() == "anymap"

# 1. Verify synthetic WGS84 hyperspectral cube -> in-memory COG bytes with preserved CRS
wavelengths = np.array([450.0, 550.0, 650.0])
lat = np.linspace(30.0, 29.85, 16)
lon = np.linspace(-90.5, -90.31, 20)
data = np.linspace(0.02, 0.35, 16 * 20 * 3, dtype=np.float32).reshape(16, 20, 3)
ds = xr.Dataset(
    {"reflectance": (("latitude", "longitude", "wavelength"), data)},
    coords={"latitude": lat, "longitude": lon, "wavelength": wavelengths},
    attrs={"crs": "EPSG:4326"},
)

cog_bytes = hypercoast.array_to_cog_bytes(ds["reflectance"], crs="EPSG:4326")
assert cog_bytes[:4] in (b"II*\\x00", b"MM\\x00*"), cog_bytes[:4]
r = terrio.open_bytes(cog_bytes, "scene.tif")
assert (r.width, r.height, r.count) == (20, 16, 3)
assert r.crs is not None

# 2. Verify file-backed hyperspectral readers in Pyodide Emscripten FS (AVIRIS ENVI, EnMAP, DESIS, Wyvern)
work = Path("/tmp/scenes")
work.mkdir(exist_ok=True)

# AVIRIS ENVI (.img + .hdr) in UTM EPSG:32610
aviris_img = work / "ang20240101_rfl.img"
aviris_hdr = work / "ang20240101_rfl.hdr"
bsq = (np.arange(3 * 4 * 4, dtype="<f4").reshape(3, 4, 4) * 0.01 + 0.05)
aviris_img.write_bytes(bsq.tobytes())
aviris_hdr.write_text(
    "ENVI\\n"
    "samples = 4\\nlines = 4\\nbands = 3\\nheader offset = 0\\n"
    "file type = ENVI Standard\\ndata type = 4\\ninterleave = bsq\\nbyte order = 0\\n"
    "map info = {UTM, 1.0, 1.0, 500000.0, 4100000.0, 10.0, 10.0, 10, North, WGS-84}\\n"
    "wavelength units = Nanometers\\n"
    "wavelength = {450.0, 550.0, 650.0}\\n"
    "data ignore value = -9999\\n",
    encoding="utf-8",
)
ds_aviris = hypercoast.read_aviris(str(aviris_img))
assert "reflectance" in ds_aviris
# Exercise projected UTM -> WGS84 coordinate conversion via terrio (no pyproj in Pyodide)
spec_aviris = hypercoast.extract_aviris(ds_aviris, lat=37.046, lon=-123.0)
assert spec_aviris.size == 3

# EnMAP GeoTIFF + METADATA.XML in UTM EPSG:32610
enmap_tif = work / "ENMAP01-____L2A-DT0001_SPECTRAL_IMAGE.TIF"
enmap_xml = work / "ENMAP01-____L2A-DT0001_METADATA.XML"
arr = (np.arange(3 * 4 * 4, dtype=np.float32).reshape(3, 4, 4) * 100.0 + 500.0)
terrio.Raster.from_array(
    arr, (500000.0, 30.0, 0.0, 4100000.0, 0.0, -30.0), crs="EPSG:32610"
).write(str(enmap_tif))
enmap_xml.write_text(
    "<level><bandCharacterisation>"
    "<bandID><wavelengthCenterOfBand>480.0</wavelengthCenterOfBand><fwhmOfBand>6.0</fwhmOfBand></bandID>"
    "<bandID><wavelengthCenterOfBand>560.0</wavelengthCenterOfBand><fwhmOfBand>6.5</fwhmOfBand></bandID>"
    "<bandID><wavelengthCenterOfBand>660.0</wavelengthCenterOfBand><fwhmOfBand>7.0</fwhmOfBand></bandID>"
    "</bandCharacterisation></level>",
    encoding="utf-8",
)
ds_enmap = hypercoast.read_enmap(str(enmap_tif))
assert "reflectance" in ds_enmap
assert hypercoast.extract_enmap(ds_enmap, lat=37.046, lon=-123.0).size == 3

# DESIS and Wyvern GeoTIFFs
desis_tif = work / "desis.tif"
terrio.Raster.from_array(
    bsq, (500000.0, 30.0, 0.0, 4100000.0, 0.0, -30.0), crs="EPSG:32610"
).write(
    str(desis_tif),
    band_metadata=[{"description": "450.0"}, {"description": "550.0"}, {"description": "650.0"}],
)
ds_desis = hypercoast.read_desis(str(desis_tif))
assert hypercoast.extract_desis(ds_desis, lat=37.046, lon=-123.0).size == 3

wyvern_tif = work / "wyvern.tif"
terrio.Raster.from_array(
    bsq, (500000.0, 5.0, 0.0, 4100000.0, 0.0, -5.0), crs="EPSG:32610"
).write(
    str(wyvern_tif),
    band_metadata=[{"description": "Band_503"}, {"description": "Band_560"}, {"description": "Band_660"}],
)
ds_wyvern = hypercoast.read_wyvern(str(wyvern_tif))
assert hypercoast.extract_wyvern(ds_wyvern, lat=37.046, lon=-123.0).size == 3

tested_sensors = ["aviris", "enmap", "desis", "wyvern"]

# Optional mounted NetCDF-4 / HDF5 fixtures (EMIT, PACE, NEON, PRISMA, Tanager)
fixtures = dict(mounted_fixtures.to_py())
if "emit.nc" in fixtures:
    ds_emit = hypercoast.read_emit(fixtures["emit.nc"])
    assert "reflectance" in ds_emit
    tested_sensors.append("emit")
if "pace.nc" in fixtures:
    ds_pace = hypercoast.read_pace(fixtures["pace.nc"])
    assert "Rrs" in ds_pace
    tested_sensors.append("pace")
if "neon.h5" in fixtures:
    ds_neon = hypercoast.read_neon(fixtures["neon.h5"])
    assert hypercoast.extract_neon(ds_neon, lat=37.046, lon=-123.0).size == 3
    tested_sensors.append("neon")
if "prisma.he5" in fixtures:
    ds_prisma = hypercoast.read_prisma(fixtures["prisma.he5"])
    assert hypercoast.extract_prisma(ds_prisma, lat=37.046, lon=-123.0).size == 4
    tested_sensors.append("prisma")
if "tanager.h5" in fixtures:
    ds_tanager = hypercoast.read_tanager(fixtures["tanager.h5"])
    assert "toa_radiance" in ds_tanager
    tested_sensors.append("tanager")

msg = f"hypercoast {hypercoast.__version__} + terrio {terrio.__version__} in Pyodide: ok (sensors={','.join(tested_sensors)})"

# 3. Verify anymap-ts + cog-tiler-wasm map integration and JSON-safe comm payloads
if expect_anymap:
    assert hypercoast.has_anymap(), "anymap-ts wheel was provided but has_anymap() returned False"

if hypercoast.has_anymap():
    m = hypercoast.Map()
    assert isinstance(m, hypercoast.AnymapMap)
    m.add_emit(ds, wavelengths=[450, 550, 650], layer_name="EMIT-wasm")
    last = m._js_calls[-1]
    assert last["method"] == "addCogWasmLayer"
    assert last["kwargs"]["isBase64"] is True
    # Ensure strict JSON compatibility (no NaN / Infinity in traitlet payloads)
    json.dumps(last, allow_nan=False)
    decoded = base64.b64decode(last["kwargs"]["source"])
    assert decoded[:4] in (b"II*\\x00", b"MM\\x00*")
    r_emit = terrio.open_bytes(decoded, "emit.tif")
    assert r_emit.crs is not None, "add_emit COG payload lost CRS"

    m.update_raster("EMIT-wasm", indexes=[1], colormap="turbo", vmin=0.0, vmax=0.35, opacity=0.85)
    json.dumps(m._js_calls[-1], allow_nan=False)

    spec = m.extract_spectrum(-90.4, 29.92, layer_name="EMIT-wasm")
    assert spec.size == 3

    # Also test a projected sensor end-to-end on AnymapMap
    m.add_aviris(ds_aviris, wavelengths=[650, 550, 450], layer_name="AVIRIS-wasm")
    json.dumps(m._js_calls[-1], allow_nan=False)
    spec_proj = m.extract_spectrum(-123.0, 37.046, layer_name="AVIRIS-wasm")
    assert spec_proj.size == 3

    msg += " (anymap-ts cog-tiler-wasm ok)"

msg
`);
console.log(summary);
