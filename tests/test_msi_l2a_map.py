# SPDX-FileCopyrightText: 2026 Bingqing Liu
#
# SPDX-License-Identifier: MIT

"""Tests for the native MSI Level-2A Spectral tool."""

import numpy as np
import pytest
import xarray as xr

pytest.importorskip("rioxarray")
pytest.importorskip("leafmap")
pytest.importorskip("bqplot")

from affine import Affine
from rasterio.warp import transform

from hypercoast import Map


def test_msi_spectral_tool_samples_calibrated_dataset():
    """Dispatch real map click callbacks and verify non-RGB and missing bands."""
    affine = Affine(20, 0, 410000, 0, -20, 4500000)
    x, y = [410010, 410030], [4499990, 4499970]
    ds = xr.Dataset(
        {
            band: (("y", "x"), np.array([[val, val + 0.1], [val, val]]))
            for band, val in {
                "B02": 0.02,
                "B03": 0.03,
                "B04": 0.04,
                "B08": 0.6,
                "B8A": -0.01,
                "B11": np.nan,
            }.items()
        },
        coords={"x": x, "y": y},
        attrs={"crs": "EPSG:32610", "transform": tuple(affine)[:6]},
    )
    ds["B02"][1, 1] = np.nan
    m = Map()
    m.add_msi_l2a(ds, zoom_to_layer=False)
    assert m.cog_layer_dict["Sentinel-2 MSI"]["layer"].url.startswith("data:image/png;")
    m.add("spectral")
    try:
        for px, py in [(x[0], y[0]), (x[1], y[0]), (x[1], y[1]), (x[1] + 200, y[0])]:
            lon, lat = transform(ds.attrs["crs"], "EPSG:4326", [px], [py])
            m._interaction_callbacks(type="click", coordinates=(lat[0], lon[0]))
        samples = m._spectral_data
        np.testing.assert_array_equal(
            samples["wavelength"], [490, 560, 665, 842, 865, 1610]
        )
        first, second = [value for key, value in samples.items() if key != "wavelength"]
        np.testing.assert_allclose(first, [0.02, 0.03, 0.04, 0.6, -0.01, np.nan])
        np.testing.assert_allclose(second, [0.12, 0.13, 0.14, 0.7, 0.09, np.nan])
        assert len(m._plot_markers) == 2
    finally:
        m.close()


def test_msi_sliced_dataset_out_of_domain_and_10m_precision():
    """Verify sliced transforms, out-of-domain clicks, and 10 m pixel keys."""
    affine = Affine(10, 0, 500000, 0, -10, 6650050)
    x = [500005.0, 500015.0]
    y = [6650045.0, 6650035.0, 6650025.0]
    grid = np.array([[0.01, 0.02], [0.05, 0.06], [0.09, 0.10]], dtype=np.float32)
    ds = xr.Dataset(
        {
            "B02": (("y", "x"), grid),
            "B03": (("y", "x"), grid + 0.01),
            "B04": (("y", "x"), grid + 0.02),
            "B08": (("y", "x"), grid + 0.20),
        },
        coords={"x": x, "y": y},
        attrs={"crs": "EPSG:32610", "transform": tuple(affine)[:6]},
    )
    # Slice retains the original attrs["transform"], so add_msi_l2a must derive
    # the transform from the sliced coordinates.
    sliced = ds.isel(y=slice(1, None))
    m = Map()
    m.add_msi_l2a(sliced, zoom_to_layer=False)
    m.add("spectral")
    try:
        # Click outside UTM zone 10 domain (triggers CPLE_AppDefinedError in GDAL)
        m._interaction_callbacks(type="click", coordinates=(0.0, -33.0))
        assert len(m._spectral_data) == 0

        # Click two adjacent 10 m pixels in the sliced dataset
        for py in (6650035.0, 6650025.0):
            lon, lat = transform("EPSG:32610", "EPSG:4326", [500005.0], [py])
            m._interaction_callbacks(type="click", coordinates=(lat[0], lon[0]))

        sample_keys = [k for k in m._spectral_data if k != "wavelength"]
        assert len(sample_keys) == 2
        values = [m._spectral_data[k][0] for k in sample_keys]
        np.testing.assert_allclose(values, [0.05, 0.09], rtol=1e-5)
        gdf = m.spectral_to_gdf()
        assert len(gdf) == 2
    finally:
        m.close()


def test_msi_then_emit_or_pace_rejects_mismatched_wavelength_axis():
    """Mixing MSI with EMIT or PACE rejects the click and preserves export."""
    affine = Affine(20, 0, 410000, 0, -20, 4500000)
    x, y = [410010.0, 410030.0], [4499990.0, 4499970.0]
    msi_ds = xr.Dataset(
        {
            band: (("y", "x"), np.full((2, 2), val, dtype=np.float32))
            for band, val in {
                "B02": 0.02,
                "B03": 0.03,
                "B04": 0.04,
                "B08": 0.60,
            }.items()
        },
        coords={"x": x, "y": y},
        attrs={"crs": "EPSG:32610", "transform": tuple(affine)[:6]},
    )
    lon, lat = transform("EPSG:32610", "EPSG:4326", [x[0]], [y[0]])
    emit_waves = np.array([400.0, 500.0, 600.0, 700.0, 800.0])
    emit_ds = xr.Dataset(
        {
            "reflectance": (
                ("latitude", "longitude", "wavelength"),
                np.full((1, 1, len(emit_waves)), 0.15, dtype=np.float32),
            )
        },
        coords={"latitude": [lat[0]], "longitude": [lon[0]], "wavelength": emit_waves},
    )
    pace_ds = xr.Dataset(
        {
            "Rrs": (
                ("latitude", "longitude", "wavelength"),
                np.full((1, 1, 3), 0.01, dtype=np.float32),
            )
        },
        coords={
            "latitude": [lat[0]],
            "longitude": [lon[0]],
            "wavelength": np.array([443.0, 490.0, 560.0]),
        },
    )

    m = Map()
    m.add_msi_l2a(msi_ds, zoom_to_layer=False)
    m.cog_layer_dict["EMIT"] = {"hyper": "EMIT", "xds": emit_ds}
    m.cog_layer_dict["PACE"] = {"hyper": "PACE", "xds": pace_ds}
    m.add("spectral")
    try:
        # Click MSI first
        m._interaction_callbacks(type="click", coordinates=(lat[0], lon[0]))
        before_keys = set(m._spectral_data)
        assert len(before_keys) == 2
        assert len(m._plot_markers) == 1

        # Switch to EMIT and click: must reject without mutating collected data
        from hypercoast.ui import SpectralWidget

        widget = next(
            c.widget
            for c in m.controls
            if isinstance(getattr(c, "widget", None), SpectralWidget)
        )
        layers_dropdown = widget.children[0]
        layers_dropdown.value = "EMIT"
        m._interaction_callbacks(type="click", coordinates=(lat[0], lon[0]))
        assert set(m._spectral_data) == before_keys
        assert len(m._plot_markers) == 1

        # Switch to PACE and click: must also reject cleanly
        layers_dropdown.value = "PACE"
        m._interaction_callbacks(type="click", coordinates=(lat[0], lon[0]))
        assert set(m._spectral_data) == before_keys
        assert len(m._plot_markers) == 1

        df = m.spectral_to_df()
        assert len(df) == 4
    finally:
        m.close()
