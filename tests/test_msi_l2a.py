# SPDX-FileCopyrightText: 2026 Bingqing Liu
#
# SPDX-License-Identifier: MIT

"""Native SAFE reader tests without private data or network access."""

import numpy as np
import pytest

rio = pytest.importorskip("rasterio")
from rasterio.transform import from_origin

from hypercoast import read_msi_l2a


def _safe(root, modern=True):
    metadata = "<metadata><BOA_QUANTIFICATION_VALUE>10000</BOA_QUANTIFICATION_VALUE>"
    metadata += (
        f"<PROCESSING_BASELINE>{'05.11' if modern else '03.00'}</PROCESSING_BASELINE>"
    )
    if modern:
        for number in (1, 4):
            metadata += f'<BOA_ADD_OFFSET band_id="{number}">-1000</BOA_ADD_OFFSET>'
    root.mkdir()
    (root / "MTD_MSIL2A.xml").write_text(metadata + "</metadata>")
    with rio.Env() as env:
        if "JP2OpenJPEG" not in env.drivers():
            pytest.skip("GDAL JP2OpenJPEG support is required")
    for band, res in [("B02", 10), ("B05", 20)]:
        side = 640 // res
        path = root / "GRANULE" / "tile" / "IMG_DATA" / f"R{res}m"
        path.mkdir(parents=True)
        dn = np.full((side, side), 1200, dtype=np.uint16)
        dn[0, 0] = 900
        dn[-1, -1] = 0
        with rio.open(
            path / f"scene_{band}_{res}m.jp2",
            "w",
            driver="JP2OpenJPEG",
            width=side,
            height=side,
            count=1,
            dtype="uint16",
            crs="EPSG:32610",
            transform=from_origin(410000, 4500000, res, res),
            REVERSIBLE="YES",
            QUALITY=100,
            RESOLUTIONS=1,
        ) as dst:
            dst.write(dn, 1)
    return root


@pytest.mark.parametrize("modern", [True, False])
def test_native_calibration(tmp_path, modern):
    safe = _safe(tmp_path / "test.SAFE", modern=modern)
    ds = read_msi_l2a(safe, "B02")
    assert ds.attrs["resolution_m"] == 10
    assert ds.attrs["crs"] == "EPSG:32610"
    assert ds["B02"][0, 0].item() == pytest.approx(-0.01 if modern else 0.09)
    assert ds["B02"][1, 1].item() == pytest.approx(0.02 if modern else 0.12)
    assert np.isnan(ds["B02"][-1, -1].item())


def test_explicit_alignment_preserves_native_provenance(tmp_path):
    safe = _safe(tmp_path / "test.SAFE")
    native = read_msi_l2a(safe, "B05")
    assert native["B05"].shape == (32, 32)
    with pytest.raises(ValueError, match="explicit target_resolution"):
        read_msi_l2a(safe, ("B02", "B05"))
    mixed = read_msi_l2a(safe, ("B02", "B05"), target_resolution=10)
    assert mixed["B05"].shape == (64, 64)
    assert mixed["B05"].attrs["native_resolution_m"] == 20
    assert mixed.attrs["resampling"] == "nearest"
    np.testing.assert_allclose(
        mixed["B05"], np.repeat(np.repeat(native["B05"].values, 2, axis=0), 2, axis=1)
    )


def test_requires_original_level_2a_metadata(tmp_path):
    with pytest.raises(FileNotFoundError, match="MTD_MSIL2A.xml"):
        read_msi_l2a(tmp_path, "B02")
