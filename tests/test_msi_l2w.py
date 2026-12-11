# SPDX-FileCopyrightText: 2026 Bingqing Liu
# SPDX-License-Identifier: MIT

"""Tests for native ACOLITE MSI L2W data and map layers."""

import base64
from io import BytesIO

import numpy as np
import pytest
from PIL import Image

Dataset = pytest.importorskip("netCDF4").Dataset

import hypercoast


@pytest.fixture
def l2w(tmp_path):
    p = tmp_path / "S2A_MSI_L2W.nc"
    with Dataset(p, "w") as ds:
        for dim in ("y", "x"):
            ds.createDimension(dim, 2)
        for name, data in {
            "lat": [[28.001, 28.001], [28, 28]],
            "lon": [[-94, -93.999], [-94, -93.999]],
            "Rrs_492": [[0.002, np.nan], [0.002, 0.002]],
            "Rrs_560": [[0.006, np.nan], [0.006, 0.006]],
            "Rrs_665": [[0.012, np.nan], [0.012, 0.012]],
        }.items():
            ds.createVariable(name, "f4", ("y", "x"))[:] = data
    return p


def test_msi_read_and_coordinate_extract(l2w):
    with hypercoast.read_msi_l2w(l2w, backend="legacy", chunks=None) as ds:
        assert ds.Rrs.attrs["units"] == "sr^-1"
        np.testing.assert_array_equal(ds.wavelength, [492, 560, 665])
        line = hypercoast.extract_msi_l2w(ds, 28.001, -94.0)
        np.testing.assert_allclose(line, [0.002, 0.006, 0.012])
        assert np.isnan(hypercoast.extract_msi_l2w(ds, 28.001, -93.999)).all()


def test_msi_rgb_is_rrs_in_rgb_order_and_clicks_read_native_spectrum(l2w):
    with hypercoast.read_msi_l2w(l2w, backend="legacy", chunks=None) as ds:
        m = hypercoast.Map()
        m.add_msi_l2w(
            ds, wavelengths=[665, 560, 492], vmin=0, vmax=0.02, zoom_to_layer=False
        )
        m.add("spectral", xlim=(400, 900))
        layer = m.cog_layer_dict["MSI L2W"]
        assert layer["source"].rgb_nm == (665.0, 560.0, 492.0)
        pic = base64.b64decode(layer["layer"].url.split(",", 1)[1])
        rgba = np.asarray(Image.open(BytesIO(pic)))
        valid = rgba[..., 3] == 255
        assert valid.any() and not valid.all()
        np.testing.assert_allclose(
            np.unique(rgba[valid, :3], axis=0), [[153, 77, 26]], atol=1
        )
        m._interaction_callbacks(type="click", coordinates=[28.001, -94.0])
        np.testing.assert_allclose(
            m._spectral_data["(28.0010 -94.0000)"], [0.002, 0.006, 0.012]
        )
        before = set(m._spectral_data)
        m._interaction_callbacks(type="click", coordinates=[28.001, -93.999])
        assert set(m._spectral_data) == before


def test_msi_single_band_and_ambiguous_composites(l2w):
    m = hypercoast.Map()
    m.add_msi_l2w(l2w, wavelengths=[560], zoom_to_layer=False)
    assert m.cog_layer_dict["MSI L2W"]["source"].preview_nm == 560
    with pytest.raises(ValueError, match="distinct"):
        m.add_msi_l2w(l2w, wavelengths=[665, 665, 492], layer_name="bad")
    with pytest.raises(ValueError, match="one wavelength or three"):
        m.add_msi_l2w(l2w, wavelengths=[492, 560], layer_name="bad")


@pytest.mark.parametrize("from_dataset", [True, False])
def test_msi_uses_only_displayed_bands_for_rgb_and_clicks(l2w, from_dataset):
    """Pixels with missing 560 nm still draw when other bands define RGB."""
    with Dataset(l2w, "a") as ds:
        ds["Rrs_560"][:] = np.nan
        ds.createVariable("Rrs_704", "f4", ("y", "x"))[:] = [
            [0.008, 0.008],
            [0.008, np.nan],
        ]

    with hypercoast.read_msi_l2w(l2w, backend="legacy", chunks=None) as ds:
        source = ds if from_dataset else l2w
        m = hypercoast.Map()
        m.add_msi_l2w(source, wavelengths=[704, 665, 492], zoom_to_layer=False)
        m.add("spectral", xlim=(400, 900))
        layer = m.cog_layer_dict["MSI L2W"]
        np.testing.assert_array_equal(
            layer["source"].valid, [[True, False], [True, False]]
        )
        pic = base64.b64decode(layer["layer"].url.split(",", 1)[1])
        rgba = np.asarray(Image.open(BytesIO(pic)))
        valid = rgba[..., 3] == 255
        assert valid.any() and not valid.all()
        np.testing.assert_allclose(
            np.unique(rgba[valid, :3], axis=0), [[102, 153, 26]], atol=1
        )
        m._interaction_callbacks(type="click", coordinates=[28.001, -94.0])
        np.testing.assert_allclose(
            m._spectral_data["(28.0010 -94.0000)"], [0.002, np.nan, 0.012, 0.008]
        )
        before = set(m._spectral_data)
        m._interaction_callbacks(type="click", coordinates=[28, -93.999])
        assert set(m._spectral_data) == before
        m.add_msi_l2w(source, wavelengths=[667], layer_name="red", zoom_to_layer=False)
        assert m.cog_layer_dict["red"]["source"].preview_nm == 665
        with pytest.raises(ValueError, match="No positive finite Rrs at 560 nm"):
            m.add_msi_l2w(source, wavelengths=[560], layer_name="green")


@pytest.mark.parametrize("from_dataset", [True, False])
@pytest.mark.parametrize("wavelengths", [[620], [620, 560, 492]])
def test_msi_rejects_distant_nearest_band(l2w, from_dataset, wavelengths):
    """An absent requested wavelength does not silently become another band."""
    with hypercoast.read_msi_l2w(l2w, backend="legacy", chunks=None) as ds:
        m = hypercoast.Map()
        source = ds if from_dataset else l2w
        with pytest.raises(
            ValueError, match=r"No native Rrs band within 5 nm of 620 nm"
        ):
            m.add_msi_l2w(source, wavelengths=wavelengths)
        assert "MSI L2W" not in m.cog_layer_dict
