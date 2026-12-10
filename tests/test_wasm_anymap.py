# SPDX-FileCopyrightText: 2024-2026 Qiusheng Wu <giswqs@gmail.com>
#
# SPDX-License-Identifier: MIT

"""Tests for HyperCoast WASM/Pyodide compatibility and anymap-ts + cog-tiler-wasm backend."""

from __future__ import annotations

import base64
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

import hypercoast
from hypercoast.anymap import AnymapMap, default_map_backend, has_anymap
from hypercoast.io_backend import array_to_cog_bytes, has_terrio, is_wasm


def _make_synthetic_cube(
    n_bands: int = 5,
    rows: int = 16,
    cols: int = 20,
) -> xr.Dataset:
    """Create a small synthetic WGS84 hyperspectral xarray.Dataset."""
    rng = np.random.default_rng(42)
    wavelengths = np.linspace(450.0, 850.0, n_bands)
    lat = np.linspace(30.0, 29.85, rows)
    lon = np.linspace(-90.5, -90.31, cols)
    data = rng.uniform(0.02, 0.35, size=(rows, cols, n_bands)).astype(np.float32)

    ds = xr.Dataset(
        {
            "reflectance": (
                ("latitude", "longitude", "wavelength"),
                data,
            )
        },
        coords={
            "latitude": lat,
            "longitude": lon,
            "wavelength": wavelengths,
        },
        attrs={"crs": "EPSG:4326"},
    )
    return ds


def test_import_hypercoast_without_desktop_viz_packages():
    """Verify `import hypercoast` succeeds when desktop-only packages are blocked."""
    code = """
import builtins, sys

BLOCKED = {
    "leafmap",
    "ipyleaflet",
    "bqplot",
    "ipyfilechooser",
    "ipywidgets",
    "localtileserver",
    "geopandas",
    "rasterio",
    "rioxarray",
    "h5py",
    "netCDF4",
    "requests",
    "matplotlib",
    "psutil",
    "earthaccess",
}

real_import = builtins.__import__
def guarded_import(name, *args, **kwargs):
    top = name.split(".")[0]
    if top in BLOCKED:
        raise ImportError(f"Blocked in WASM test: {name}")
    return real_import(name, *args, **kwargs)

builtins.__import__ = guarded_import

import hypercoast
assert hasattr(hypercoast, "read_emit")
assert hasattr(hypercoast, "read_pace")
assert hasattr(hypercoast, "AnymapMap")
assert hasattr(hypercoast, "array_to_cog_bytes")
assert hasattr(hypercoast, "is_wasm")
assert hypercoast.default_map_backend() == "anymap"
print("WASM_IMPORT_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert "WASM_IMPORT_OK" in proc.stdout


def test_requirements_txt_emscripten_markers():
    """Verify requirements.txt resolves only WASM-compatible packages on Emscripten."""
    from packaging.requirements import Requirement

    req_path = Path(__file__).resolve().parent.parent / "requirements.txt"
    wasm_env = {
        "sys_platform": "emscripten",
        "os_name": "posix",
        "platform_system": "Emscripten",
    }
    selected = []
    for raw in req_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        req = Requirement(line)
        if req.marker is None or req.marker.evaluate(wasm_env):
            selected.append(req.name.lower())

    forbidden = {"localtileserver", "psutil", "geopandas", "leafmap", "earthaccess"}
    assert forbidden.isdisjoint(
        selected
    ), f"Forbidden WASM deps: {forbidden & set(selected)}"
    for expected in (
        "affine",
        "anymap-ts",
        "numpy",
        "pandas",
        "scipy",
        "terrio",
        "xarray",
    ):
        assert expected in selected, f"Missing expected WASM dep: {expected}"


def test_is_wasm_detection(monkeypatch):
    """Test is_wasm() checks sys.platform and pyodide in sys.modules."""
    assert is_wasm() is False
    monkeypatch.setattr(sys, "platform", "emscripten")
    assert is_wasm() is True


@pytest.mark.skipif(not has_terrio(), reason="terrio is not installed")
def test_array_to_cog_bytes_roundtrip():
    """Test array_to_cog_bytes serializes 2D/3D DataArrays and terrio.Raster to valid COG bytes."""
    import terrio

    ds = _make_synthetic_cube(n_bands=3, rows=16, cols=20)
    da = ds["reflectance"]
    cog_bytes = array_to_cog_bytes(da, crs="EPSG:4326", compress="DEFLATE")

    assert isinstance(cog_bytes, bytes)
    assert cog_bytes[:4] in (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+")

    r = terrio.open_bytes(cog_bytes, "scene.tif")
    assert r.width == 20
    assert r.height == 16
    assert r.count == 3

    # Also test passing a terrio.Raster directly (including explicit overrides)
    cog_bytes2 = array_to_cog_bytes(r, nodata=-9999.0, compress="DEFLATE")
    assert cog_bytes2[:4] in (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+")
    r2 = terrio.open_bytes(cog_bytes2, "scene2.tif")
    assert r2.nodata == -9999.0

    # Verify 6-element GDAL geotransform tuple is preserved accurately
    gdal_gt = (-90.5, 0.01, 0.0, 30.0, 0.0, -0.01)
    raw_arr = np.ones((2, 8, 10), dtype=np.float32)
    cog_bytes3 = array_to_cog_bytes(
        raw_arr,
        crs="EPSG:4326",
        transform=gdal_gt,
        transpose=True,
    )
    r3 = terrio.open_bytes(cog_bytes3, "scene3.tif")
    assert tuple(round(v, 6) for v in r3.transform) == gdal_gt


@pytest.mark.skipif(
    not (has_anymap() and has_terrio()),
    reason="anymap-ts and terrio are required",
)
def test_map_backend_dispatch(monkeypatch):
    """Test hypercoast.Map dispatches to AnymapMap explicitly and under WASM."""
    m = hypercoast.Map(backend="anymap")
    assert isinstance(m, AnymapMap)

    monkeypatch.setenv("HYPERCOAST_MAP_BACKEND", "anymap")
    assert default_map_backend() == "anymap"
    m_env = hypercoast.Map()
    assert isinstance(m_env, AnymapMap)

    monkeypatch.delenv("HYPERCOAST_MAP_BACKEND", raising=False)
    monkeypatch.setattr(sys, "platform", "emscripten")
    assert default_map_backend() == "anymap"
    m_wasm = hypercoast.Map()
    assert isinstance(m_wasm, AnymapMap)


@pytest.mark.skipif(
    not (has_anymap() and has_terrio()),
    reason="anymap-ts and terrio are required",
)
def test_anymap_add_dataset_update_and_spectral_click():
    """Test AnymapMap renders DataArray via cog-tiler-wasm and extracts spectra on click."""
    import terrio

    ds = _make_synthetic_cube(n_bands=5, rows=16, cols=20)
    rgb = ds["reflectance"].isel(wavelength=[0, 2, 4])

    m = AnymapMap(center=[-90.4, 29.9], zoom=9)
    m.add_dataset(
        ds,
        indexes=[1, 3, 5],
        layer_name="synthetic-cube",
        opacity=0.9,
        stretch="sqrt",
        gamma=1.2,
    )

    call = m._js_calls[-1]
    assert call["method"] == "addCogWasmLayer"
    kwargs = call["kwargs"]
    assert kwargs["id"] == "synthetic-cube"
    assert kwargs["isBase64"] is True
    assert kwargs["bidx"] == [1, 3, 5]
    assert kwargs["stretch"] == "sqrt"
    assert kwargs["gamma"] == 1.2
    assert kwargs["opacity"] == 0.9

    decoded_cog = base64.b64decode(kwargs["source"])
    assert decoded_cog[:4] in (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+")
    r = terrio.open_bytes(decoded_cog, "synthetic.tif")
    assert (r.width, r.height, r.count) == (20, 16, 5)

    # Restyle in place without re-uploading bytes
    m.update_raster(
        "synthetic-cube", colormap="turbo", vmin=0.05, vmax=0.3, opacity=0.7
    )
    upd = m._js_calls[-1]
    assert upd["method"] == "updateCogWasmLayer"
    assert upd["kwargs"]["colormap"] == "turbo"
    assert upd["kwargs"]["opacity"] == 0.7

    # Also test add_raster on a 3-band DataArray directly
    m.add_raster(rgb, layer_name="rgb-composite", vmin=0.0, vmax=0.4)
    assert m._js_calls[-1]["method"] == "addCogWasmLayer"
    assert m._js_calls[-1]["kwargs"]["id"] == "rgb-composite"

    # Click-to-extract full 5-band spectrum in Python
    clicked_spectra = []
    m.enable_spectral_click(
        layer_name="synthetic-cube",
        callback=lambda spec, lng, lat: clicked_spectra.append((spec, lng, lat)),
        plot=False,
    )
    # Simulate a MapLibre click event delivered from JS via _js_events
    m._js_events = [
        {"type": "click", "data": {"lngLat": [-90.4, 29.92], "point": [100, 100]}}
    ]

    assert len(clicked_spectra) == 1
    spec, lng, lat = clicked_spectra[0]
    assert lng == pytest.approx(-90.4)
    assert lat == pytest.approx(29.92)
    assert spec.size == 5
    assert len(m._spectral_data) == 1


@pytest.mark.skipif(
    not (has_anymap() and has_terrio()),
    reason="anymap-ts and terrio are required",
)
def test_anymap_add_emit_and_add_pace():
    """Test AnymapMap.add_emit and add_pace emit valid COG bytes to cog-tiler-wasm."""
    ds = _make_synthetic_cube(n_bands=4, rows=12, cols=16)

    m = AnymapMap()
    m.add_emit(ds, wavelengths=[450, 650, 850], layer_name="EMIT-test")
    emit_call = m._js_calls[-1]
    assert emit_call["method"] == "addCogWasmLayer"
    assert emit_call["kwargs"]["id"] == "EMIT-test"
    assert emit_call["kwargs"]["isBase64"] is True
    assert base64.b64decode(emit_call["kwargs"]["source"])[:4] == b"II*\x00"

    # Synthetic PACE dataset uses Rrs variable (already gridded)
    pace_ds = ds.rename({"reflectance": "Rrs"})
    m.add_pace(
        pace_ds,
        wavelengths=[450, 650, 850],
        gridded=True,
        layer_name="PACE-test",
    )
    pace_call = m._js_calls[-1]
    assert pace_call["method"] == "addCogWasmLayer"
    assert pace_call["kwargs"]["id"] == "PACE-test"
    assert pace_call["kwargs"]["isBase64"] is True
    assert base64.b64decode(pace_call["kwargs"]["source"])[:4] == b"II*\x00"

    # EMIT has no registered extractor; extract_spectrum should fall back cleanly
    emit_spec = m.extract_spectrum(-90.4, 29.92, layer_name="EMIT-test")
    assert emit_spec.size == 4

    # Failed add_dataset must preserve existing dataset registration
    with pytest.raises(ValueError, match="no data variables"):
        m.add_dataset(xr.Dataset(), layer_name="EMIT-test")
    assert m.extract_spectrum(-90.4, 29.92, layer_name="EMIT-test").size == 4

    # Projected (y, x, wavelength) Dataset extraction preserves variable and spectral dim
    proj_ds = xr.Dataset(
        {
            "reflectance": (
                ("y", "x", "wavelength"),
                np.ones((6, 8, 4), dtype=np.float32),
            )
        },
        coords={
            "y": np.linspace(30.0, 29.9, 6),
            "x": np.linspace(-90.5, -90.4, 8),
            "wavelength": np.array([450.0, 550.0, 650.0, 750.0]),
        },
        attrs={"crs": "EPSG:4326"},
    )
    m.add_dataset(proj_ds, layer_name="projected-cube")
    proj_spec = m.extract_spectrum(-90.45, 29.95, layer_name="projected-cube")
    assert proj_spec.size == 4
    assert "wavelength" in proj_spec.dims


@pytest.mark.skipif(not has_terrio(), reason="terrio is required")
def test_export_to_image_in_memory_flips_south_up_transform():
    """Ensure in-memory terrio export flips a caller-supplied south-up transform."""
    from affine import Affine

    from hypercoast.io_backend import export_to_image, prefer_terrio_raster

    arr = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    south_up = Affine(0.01, 0.0, -90.0, 0.0, 0.01, 29.0)
    with prefer_terrio_raster():
        raster = export_to_image(
            arr, output=None, crs="EPSG:4326", transform=south_up, backend="terrio"
        )
    # Row 0 after north-up flip must be the former bottom row [3.0, 4.0]
    read_arr = np.asarray(raster.read())
    assert read_arr.shape == (1, 2, 2)
    assert np.allclose(read_arr[0, 0], [3.0, 4.0])
    assert raster.transform[5] < 0
