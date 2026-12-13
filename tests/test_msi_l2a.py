# SPDX-FileCopyrightText: 2026 Bingqing Liu
#
# SPDX-License-Identifier: MIT

"""Native SAFE reader tests without private data or network access."""

import subprocess
import sys

import numpy as np
import pytest

rio = pytest.importorskip("rasterio")
from rasterio.transform import from_origin

from hypercoast import read_msi_l2a
from hypercoast.io_backend import has_terrio
from hypercoast.msi_l2a import _terrio_reports_scale

TERRIO_OK = has_terrio() and _terrio_reports_scale()
BACKENDS = ["legacy"] + (["terrio"] if TERRIO_OK else [])
ORIGIN = (410000, 4500000)


def _metadata(modern=True, extra=""):
    """Build minimal MTD_MSIL2A.xml text.

    Args:
        modern: Whether to use processing baseline 05.11 with BOA offsets.
        extra: Additional XML inserted before the closing tag.

    Returns:
        str: The metadata document.
    """
    text = "<metadata><BOA_QUANTIFICATION_VALUE>10000</BOA_QUANTIFICATION_VALUE>"
    text += (
        f"<PROCESSING_BASELINE>{'05.11' if modern else '03.00'}</PROCESSING_BASELINE>"
    )
    if modern:
        for number in (0, 1, 4, 9):
            text += f'<BOA_ADD_OFFSET band_id="{number}">-1000</BOA_ADD_OFFSET>'
    return text + extra + "</metadata>"


def _write_band(path, dn, res):
    """Write one native JPEG2000 band on the test tile grid.

    Args:
        path: Output .jp2 path.
        dn: 2-D uint16 digital numbers.
        res: Pixel size in meters.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with rio.open(
        path,
        "w",
        driver="JP2OpenJPEG",
        width=dn.shape[1],
        height=dn.shape[0],
        count=1,
        dtype="uint16",
        crs="EPSG:32610",
        transform=from_origin(*ORIGIN, res, res),
        REVERSIBLE="YES",
        QUALITY=100,
        RESOLUTIONS=1,
    ) as dst:
        dst.write(dn, 1)


def _safe(root, modern=True, extra="", granules=("tile",), random=False):
    """Create a synthetic SAFE with B02 (10 m), B05 (20 m) and B01 (60 m).

    Args:
        root: SAFE directory to create.
        modern: Whether the metadata carries BOA offsets.
        extra: Additional metadata XML.
        granules: Granule directory names to create.
        random: Fill bands with random DNs instead of the fixed pattern.

    Returns:
        pathlib.Path: The SAFE directory.
    """
    with rio.Env() as env:
        if "JP2OpenJPEG" not in env.drivers():
            pytest.skip("GDAL JP2OpenJPEG support is required")
    root.mkdir()
    (root / "MTD_MSIL2A.xml").write_text(_metadata(modern, extra))
    rng = np.random.default_rng(7)
    for granule in granules:
        for band, res in [("B02", 10), ("B05", 20), ("B01", 60)]:
            side = 1200 // res
            if random:
                dn = rng.integers(0, 3000, (side, side), dtype=np.uint16)
            else:
                dn = np.full((side, side), 1200, dtype=np.uint16)
                dn[0, 0] = 900
                dn[-1, -1] = 0
            folder = root / "GRANULE" / granule / "IMG_DATA" / f"R{res}m"
            _write_band(folder / f"scene_{band}_{res}m.jp2", dn, res)
    return root


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("modern", [True, False])
def test_native_calibration(tmp_path, modern, backend):
    """Apply offsets once, keep negative reflectance and mask DN 0."""
    safe = _safe(tmp_path / "test.SAFE", modern=modern)
    ds = read_msi_l2a(safe, "B02", backend=backend)
    assert ds.attrs["resolution_m"] == 10
    assert ds.attrs["crs"] == "EPSG:32610"
    assert ds.attrs["io_backend"] == backend
    assert ds["B02"][0, 0].item() == pytest.approx(-0.01 if modern else 0.09)
    assert ds["B02"][1, 1].item() == pytest.approx(0.02 if modern else 0.12)
    assert np.isnan(ds["B02"][-1, -1].item())


@pytest.mark.parametrize("backend", BACKENDS)
def test_explicit_alignment_preserves_native_provenance(tmp_path, backend):
    """Repeat coarser samples when aligning to a finer grid."""
    safe = _safe(tmp_path / "test.SAFE")
    native = read_msi_l2a(safe, "B05", backend=backend)
    assert native["B05"].shape == (60, 60)
    with pytest.raises(ValueError, match="explicit target_resolution"):
        read_msi_l2a(safe, ("B02", "B05"), backend=backend)
    mixed = read_msi_l2a(safe, ("B02", "B05"), target_resolution=10, backend=backend)
    assert mixed["B05"].shape == (120, 120)
    assert mixed["B05"].attrs["native_resolution_m"] == 20
    assert mixed.attrs["resampling"] == "nearest"
    np.testing.assert_allclose(
        mixed["B05"], np.repeat(np.repeat(native["B05"].values, 2, axis=0), 2, axis=1)
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_bounds_with_regridding(tmp_path, backend):
    """Crop to WGS84 bounds on the target grid and regrid every band to it."""
    safe = _safe(tmp_path / "test.SAFE", random=True)
    full = read_msi_l2a(
        safe, ("B02", "B05", "B01"), target_resolution=20, backend=backend
    )
    bounds = (-124.0605, 40.6389, -124.0555, 40.6423)
    crop = read_msi_l2a(
        safe,
        ("B02", "B05", "B01"),
        target_resolution=20,
        bounds=bounds,
        backend=backend,
    )
    assert 0 < crop["B02"].size < full["B02"].size
    x0 = (crop.x.values[0] - full.x.values[0]) / 20
    y0 = (full.y.values[0] - crop.y.values[0]) / 20
    assert x0 == int(x0) and y0 == int(y0)
    window = dict(
        x=slice(int(x0), int(x0) + crop.sizes["x"]),
        y=slice(int(y0), int(y0) + crop.sizes["y"]),
    )
    for band in ("B02", "B05", "B01"):
        np.testing.assert_array_equal(
            crop[band].values, full[band].isel(**window).values
        )
    transform = crop.attrs["transform"]
    assert transform[2] == crop.x.values[0] - 10
    assert transform[5] == crop.y.values[0] + 10
    with pytest.raises(ValueError, match="do not intersect"):
        read_msi_l2a(safe, "B02", bounds=(10.0, 10.0, 10.1, 10.1), backend=backend)


@pytest.mark.parametrize("backend", BACKENDS)
def test_downsampling_picks_native_samples(tmp_path, backend):
    """Downsampling with nearest picks the native pixel under each center."""
    safe = _safe(tmp_path / "test.SAFE", random=True)
    native = read_msi_l2a(safe, "B02", backend=backend)["B02"].values
    coarse = read_msi_l2a(safe, "B02", target_resolution=60, backend=backend)
    np.testing.assert_array_equal(coarse["B02"].values, native[3::6, 3::6])


@pytest.mark.skipif(len(BACKENDS) < 2, reason="terrio>=0.12.0 is not installed")
def test_backends_match(tmp_path):
    """Both backends return identical arrays, coordinates and metadata."""
    safe = _safe(tmp_path / "test.SAFE", random=True)
    bounds = (-124.0605, 40.6389, -124.0555, 40.6423)
    for kwargs in (
        {"bands": "B05"},
        {"bands": ("B02", "B05", "B01"), "target_resolution": 10},
        {"bands": ("B02", "B05", "B01"), "target_resolution": 60},
        {"bands": ("B02", "B05"), "target_resolution": 20, "bounds": bounds},
    ):
        legacy = read_msi_l2a(safe, backend="legacy", **kwargs)
        terrio = read_msi_l2a(safe, backend="terrio", **kwargs)
        for band in legacy.data_vars:
            np.testing.assert_array_equal(legacy[band].values, terrio[band].values)
            assert legacy[band].attrs == terrio[band].attrs
        np.testing.assert_array_equal(legacy.x.values, terrio.x.values)
        np.testing.assert_array_equal(legacy.y.values, terrio.y.values)
        assert legacy.spatial_ref.attrs == terrio.spatial_ref.attrs
        assert {k: v for k, v in legacy.attrs.items() if k != "io_backend"} == {
            k: v for k, v in terrio.attrs.items() if k != "io_backend"
        }


@pytest.mark.skipif(len(BACKENDS) < 2, reason="terrio>=0.12.0 is not installed")
def test_terrio_reads_without_rasterio(tmp_path):
    """The default terrio backend works when rasterio cannot be imported."""
    safe = _safe(tmp_path / "test.SAFE")
    code = f"""
import builtins
real_import = builtins.__import__
def guarded(name, *args, **kwargs):
    if name.split(".")[0] == "rasterio":
        raise ImportError("rasterio blocked")
    return real_import(name, *args, **kwargs)
builtins.__import__ = guarded
from hypercoast.msi_l2a import read_msi_l2a
ds = read_msi_l2a({str(safe)!r}, "B02", backend="terrio")
assert ds["B02"].shape == (120, 120)
print("OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120
    )
    assert proc.returncode == 0, proc.stderr
    assert "OK" in proc.stdout


@pytest.mark.parametrize("backend", BACKENDS)
def test_special_values_from_metadata(tmp_path, backend):
    """Mask special values declared in the SAFE metadata."""
    extra = (
        "<Special_Values><SPECIAL_VALUE_TEXT>SATURATED</SPECIAL_VALUE_TEXT>"
        "<SPECIAL_VALUE_INDEX>900</SPECIAL_VALUE_INDEX></Special_Values>"
    )
    safe = _safe(tmp_path / "test.SAFE", extra=extra)
    ds = read_msi_l2a(safe, "B02", backend=backend)
    assert np.isnan(ds["B02"][0, 0].item())
    assert ds["B02"][1, 1].item() == pytest.approx(0.02)


def test_granule_selection(tmp_path):
    """Require an exact granule name when the SAFE has several."""
    safe = _safe(tmp_path / "test.SAFE", granules=("T10TCL", "T10TCK"))
    with pytest.raises(ValueError, match=r"\['T10TCK', 'T10TCL'\]"):
        read_msi_l2a(safe, "B02", backend="legacy")
    with pytest.raises(ValueError, match="not found"):
        read_msi_l2a(safe, "B02", granule="T99XXX", backend="legacy")
    ds = read_msi_l2a(safe, "B02", granule="T10TCK", backend="legacy")
    assert ds.attrs["granule"] == "T10TCK"


def test_missing_granule_directory(tmp_path):
    """Report a SAFE without image granules as missing data."""
    safe = tmp_path / "test.SAFE"
    safe.mkdir()
    (safe / "MTD_MSIL2A.xml").write_text(_metadata())
    with pytest.raises(FileNotFoundError, match="No granule"):
        read_msi_l2a(safe, "B02", backend="legacy")


def test_metadata_validation(tmp_path):
    """Reject DTDs and modern baselines without offsets for requested bands."""
    safe = _safe(tmp_path / "test.SAFE")
    metadata = safe / "MTD_MSIL2A.xml"
    metadata.write_text('<!DOCTYPE m [<!ENTITY x "y">]>' + _metadata())
    with pytest.raises(ValueError, match="DTD"):
        read_msi_l2a(safe, "B02", backend="legacy")
    metadata.write_text(_metadata().replace('band_id="1"', 'band_id="2"'))
    with pytest.raises(ValueError, match="BOA_ADD_OFFSET"):
        read_msi_l2a(safe, "B02", backend="legacy")


def test_argument_validation(tmp_path):
    """Validate bands, target_resolution and the backend name."""
    safe = _safe(tmp_path / "test.SAFE")
    assert read_msi_l2a(safe, "B05", target_resolution=np.int64(20)).sizes == {
        "y": 60,
        "x": 60,
    }
    for value in (True, 15, 20.0):
        with pytest.raises(ValueError, match="target_resolution"):
            read_msi_l2a(safe, "B02", target_resolution=value)
    with pytest.raises(ValueError, match="distinct native"):
        read_msi_l2a(safe, ("B02", "B02"))
    with pytest.raises(ValueError, match="distinct native"):
        read_msi_l2a(safe, "B10")
    with pytest.raises(ValueError, match="backend"):
        read_msi_l2a(safe, "B02", backend="gdal")


def test_requires_original_level_2a_metadata(tmp_path):
    """Refuse a folder without MTD_MSIL2A.xml."""
    with pytest.raises(FileNotFoundError, match="MTD_MSIL2A.xml"):
        read_msi_l2a(tmp_path, "B02")


@pytest.mark.parametrize("backend", BACKENDS)
def test_rejects_declared_scale(tmp_path, backend):
    """Reject bands that declare a scale, even a zero one, on both backends."""
    safe = _safe(tmp_path / "test.SAFE")
    (band,) = (safe / "GRANULE" / "tile" / "IMG_DATA" / "R10m").glob("*_B02_10m.jp2")
    aux = band.with_name(band.name + ".aux.xml")
    for scale in ("0.0001", "0"):
        aux.write_text(
            '<PAMDataset><PAMRasterBand band="1"><Offset>0</Offset>'
            f"<Scale>{scale}</Scale></PAMRasterBand></PAMDataset>"
        )
        with rio.open(band) as src:
            if src.scales != (float(scale),):
                pytest.skip("This GDAL build does not read .aux.xml band scales.")
        with pytest.raises(ValueError, match="raw unsigned DNs"):
            read_msi_l2a(safe, "B02", backend=backend)


@pytest.mark.skipif(not has_terrio(), reason="terrio>=0.12.0 is not installed")
def test_old_terrio_is_refused(tmp_path, monkeypatch):
    """Refuse the terrio path on terrio releases that hide band scales."""
    from hypercoast import msi_l2a

    safe = _safe(tmp_path / "test.SAFE")
    monkeypatch.setattr(msi_l2a, "_terrio_reports_scale", lambda: False)
    with pytest.raises(ImportError, match=r"terrio>=0\.12\.0"):
        read_msi_l2a(safe, "B02", backend="terrio")
