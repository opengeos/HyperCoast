# SPDX-FileCopyrightText: 2026 Bingqing Liu
# SPDX-License-Identifier: MIT

"""Native-pixel selection for the EMIT L2W map."""

import numpy as np
import pytest

Dataset = pytest.importorskip("netCDF4").Dataset

import hypercoast
from hypercoast._emit_l2w_viewer import _Scene


def test_click_reads_native_rrs_and_never_fills_a_masked_pixel(tmp_path):
    path = tmp_path / "emit_L2W.nc"
    with Dataset(path, "w") as ds:
        for dim in ("y", "x"):
            ds.createDimension(dim, 2)
        for name, data in {
            "lat": [[28.001, 28.001], [28, 28]],
            "lon": [[-94, -93.999], [-94, -93.999]],
            "Rrs_440": [[0.001, np.nan], [0.002, 0.003]],
            "Rrs_559": [[0.004, np.nan], [0.005, 0.006]],
        }.items():
            ds.createVariable(name, "f4", ("y", "x"))[:] = data
    scene = _Scene(path)
    row, col, values = scene.pick(scene.lat[0, 0], scene.lon[0, 0], 130)
    assert (row, col) == (0, 0)
    np.testing.assert_allclose(values, [0.001, 0.004])
    assert scene.pick(scene.lat[0, 1], scene.lon[0, 1], 130) is None

    # Exercise the event callback registered on the public ipyleaflet map.
    viewer = hypercoast.show_emit_l2w_spectrum(path)
    left, right = viewer.children
    map_widget = left.children[0]
    status, spectrum = right.children
    map_widget._interaction_callbacks(
        type="click", coordinates=[float(scene.lat[0, 0]), float(scene.lon[0, 0])]
    )
    assert "native row 0, column 0" in status.value
    assert bytes(spectrum.value).startswith(b"\x89PNG\r\n\x1a\n")
    map_widget._interaction_callbacks(
        type="click", coordinates=[float(scene.lat[0, 1]), float(scene.lon[0, 1])]
    )
    assert "No valid Rrs" in status.value
    assert not spectrum.value


def test_pace_style_map_uses_the_shared_spectral_widget():
    import xarray as xr

    ds = xr.Dataset(
        {
            "Rrs": (
                ("y", "x", "wavelength"),
                [[[0.001, 0.004], [np.nan, np.nan]], [[-0.001, 0.005], [0.003, 0.006]]],
            )
        },
        coords={
            "lat": (("y", "x"), [[28.001, 28.001], [28, 28]]),
            "lon": (("y", "x"), [[-94, -93.999], [-94, -93.999]]),
            "wavelength": [440, 559],
        },
    )
    m = hypercoast.Map()
    m.add_emit_l2w(
        ds, wavelengths=[559], colormap="jet", vmin=0, vmax=0.02, zoom_to_layer=False
    )
    m.add_colormap(cmap="jet", vmin=0, vmax=0.02, label="Rrs (sr^-1)")
    m.add("spectral", xlim=(400, 900))
    m._interaction_callbacks(type="click", coordinates=[28.0, -94.0])
    np.testing.assert_allclose(m._spectral_data["(28.0000 -94.0000)"], [-0.001, 0.005])
    before = set(m._spectral_data)
    m._interaction_callbacks(type="click", coordinates=[28.001, -93.999])
    assert set(m._spectral_data) == before


def _write_l2w(path, rrs440=0.001):
    """Write a 2x2 ACOLITE-style L2W NetCDF with two Rrs bands."""
    with Dataset(path, "w") as ds:
        ds.isodate = "2024-10-06T00:00:00"
        for dim in ("y", "x"):
            ds.createDimension(dim, 2)
        for name, data in {
            "lat": [[28.001, 28.001], [28, 28]],
            "lon": [[-94, -93.999], [-94, -93.999]],
            "Rrs_440": [[rrs440, np.nan], [0.002, 0.003]],
            "Rrs_559": [[0.004, np.nan], [0.005, 0.006]],
        }.items():
            ds.createVariable(name, "f4", ("y", "x"))[:] = data
    return path


def test_file_backed_layer_works_in_the_shared_spectral_widget(tmp_path):
    path = _write_l2w(tmp_path / "scene_L2W.nc")
    m = hypercoast.Map()
    m.add_emit_l2w(path, zoom_to_layer=False)
    m.add("spectral", xlim=(400, 900))
    m._interaction_callbacks(type="click", coordinates=[28.001, -94.0])
    np.testing.assert_allclose(m._spectral_data["wavelength"], [440, 559])
    np.testing.assert_allclose(m._spectral_data["(28.0010 -94.0000)"], [0.001, 0.004])


def test_spectra_on_a_different_wavelength_axis_are_not_mixed(tmp_path):
    import xarray as xr

    path = _write_l2w(tmp_path / "scene_L2W.nc")
    other = xr.Dataset(
        {"Rrs": (("y", "x", "wavelength"), np.full((2, 2, 2), 0.002))},
        coords={
            "lat": (("y", "x"), [[28.001, 28.001], [28, 28]]),
            "lon": (("y", "x"), [[-94, -93.999], [-94, -93.999]]),
            "wavelength": [450, 560],
        },
    )
    m = hypercoast.Map()
    m.add_emit_l2w(path, layer_name="first", zoom_to_layer=False)
    m.add_emit_l2w(other, layer_name="second", zoom_to_layer=False)
    m.add("spectral", xlim=(400, 900))
    from hypercoast.ui import SpectralWidget

    widget = next(
        c.widget
        for c in m.controls
        if isinstance(getattr(c, "widget", None), SpectralWidget)
    )
    layers = widget.children[0]
    layers.value = "first"
    m._interaction_callbacks(type="click", coordinates=[28.001, -94.0])
    layers.value = "second"
    m._interaction_callbacks(type="click", coordinates=[28.0, -93.999])
    assert set(m._spectral_data) == {"wavelength", "(28.0010 -94.0000)"}


def test_transposed_dataset_cube_matches_the_geolocation(tmp_path):
    import xarray as xr

    ds = xr.Dataset(
        {
            "Rrs": (
                ("wavelength", "y", "x"),
                [[[0.001, 0.002], [0.003, 0.004]], [[0.005, 0.006], [0.007, 0.008]]],
            )
        },
        coords={
            "lat": (("y", "x"), [[28.001, 28.001], [28, 28]]),
            "lon": (("y", "x"), [[-94, -93.999], [-94, -93.999]]),
            "wavelength": [440, 559],
        },
    )
    scene = _Scene.from_dataset(ds)
    row, col, values = scene.pick(28.001, -93.999, 130)
    assert (row, col) == (0, 1)
    np.testing.assert_allclose(values, [0.002, 0.006])


def test_mismatched_rgb_sibling_is_skipped_with_a_warning(tmp_path):
    import pytest

    path = _write_l2w(tmp_path / "scene_L2W.nc")
    with Dataset(tmp_path / "scene_L2R.nc", "w") as ds:
        for dim in ("y", "x"):
            ds.createDimension(dim, 2)
        for name in ("lat", "lon", "rhot_665", "rhot_550", "rhot_470"):
            ds.createVariable(name, "f4", ("y", "x"))[:] = np.full((2, 2), 10.0)
    scene = _Scene(path)
    with pytest.warns(UserWarning, match="RGB background"):
        uri, *_ = scene.overlay_data(130)
    assert uri.startswith("data:image/png;base64,")


def test_read_emit_l2w_dataset_feeds_the_map(tmp_path):
    import pytest

    path = _write_l2w(tmp_path / "scene_L2W.nc")
    for backend in ("legacy", "terrio"):
        try:
            ds = hypercoast.read_emit_l2w(path, chunks=None, backend=backend)
        except (ImportError, ValueError) as error:
            if backend == "terrio":
                pytest.skip(f"terrio backend unavailable: {error}")
            raise
        with ds:
            m = hypercoast.Map()
            m.add_emit_l2w(ds, zoom_to_layer=False)
            m.add("spectral", xlim=(400, 900))
            m._interaction_callbacks(type="click", coordinates=[28.001, -94.0])
            np.testing.assert_allclose(
                m._spectral_data["(28.0010 -94.0000)"], [0.001, 0.004]
            )


def test_rgb_background_is_skipped_without_netcdf4(tmp_path, monkeypatch):
    import hypercoast._emit_l2w_viewer as viewer

    path = _write_l2w(tmp_path / "scene_L2W.nc")
    (tmp_path / "scene_L2R.nc").touch()
    scene = _Scene(path)

    def missing(*args, **kwargs):
        raise ImportError("no netCDF4")

    monkeypatch.setattr(viewer, "rgb_on_l2w", missing)
    with pytest.warns(UserWarning, match="RGB background"):
        uri, *_ = scene.overlay_data(130)
    assert uri.startswith("data:image/png;base64,")
