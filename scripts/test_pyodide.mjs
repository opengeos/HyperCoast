// SPDX-FileCopyrightText: 2024-2026 Qiusheng Wu <giswqs@gmail.com>
//
// SPDX-License-Identifier: MIT
//
// Pyodide smoke test for HyperCoast + terrio + anymap-ts in Node.js.
//
// Usage:
//   npm install pyodide@0.29.5
//   node scripts/test_pyodide.mjs <terrio.whl> <hypercoast.whl> [anymap_ts.whl]

import { readFileSync } from "node:fs";
import { basename } from "node:path";
import { loadPyodide } from "pyodide";

const [terrioWhl, hypercoastWhl, anymapWhl] = process.argv.slice(2);
if (!terrioWhl || !hypercoastWhl) {
  console.error(
    "usage: node scripts/test_pyodide.mjs <terrio-pyodide.whl> <hypercoast.whl> [anymap_ts.whl]",
  );
  process.exit(2);
}

const pyodide = await loadPyodide();
await pyodide.loadPackage(["micropip", "numpy", "pandas", "scipy", "matplotlib"]);

const mountWheel = (whlPath) => {
  const dest = `/tmp/${basename(whlPath)}`;
  pyodide.FS.writeFile(dest, readFileSync(whlPath));
  return `emfs:${dest}`;
};

const toInstall = [
  "affine",
  "xarray",
  mountWheel(terrioWhl),
  mountWheel(hypercoastWhl),
];
if (anymapWhl) {
  toInstall.push(
    "anywidget",
    "ipywidgets",
    "psygnal",
    "traitlets",
    "xyzservices",
    mountWheel(anymapWhl),
  );
}

pyodide.globals.set("wheels", toInstall);
pyodide.globals.set("expect_anymap", Boolean(anymapWhl));
await pyodide.runPythonAsync(`
import micropip
await micropip.install(list(wheels), deps=False)
`);

const summary = pyodide.runPython(`
import base64
import numpy as np
import xarray as xr
import terrio
import hypercoast

assert hypercoast.is_wasm() is True
assert hypercoast.get_io_backend() == "terrio"
assert hypercoast.default_map_backend() == "anymap"

# Build a synthetic 3-band WGS84 hyperspectral cube and serialize to COG bytes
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

msg = f"hypercoast {hypercoast.__version__} + terrio {terrio.__version__} in Pyodide: ok"

if expect_anymap:
    assert hypercoast.has_anymap(), "anymap-ts wheel was provided but has_anymap() returned False"

if hypercoast.has_anymap():
    m = hypercoast.Map()
    assert isinstance(m, hypercoast.AnymapMap)
    m.add_emit(ds, wavelengths=[450, 550, 650], layer_name="EMIT-wasm")
    last = m._js_calls[-1]
    assert last["method"] == "addCogWasmLayer"
    assert last["kwargs"]["isBase64"] is True
    assert base64.b64decode(last["kwargs"]["source"])[:4] == b"II*\\x00"
    spec = m.extract_spectrum(-90.4, 29.92, layer_name="EMIT-wasm")
    assert spec.size == 3
    msg += " (anymap-ts cog-tiler-wasm ok)"

msg
`);
console.log(summary);
