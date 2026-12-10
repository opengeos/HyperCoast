# SPDX-FileCopyrightText: 2026 Bingqing Liu
# SPDX-License-Identifier: MIT

"""Native-pixel selection for the EMIT L2W map."""

import numpy as np
from netCDF4 import Dataset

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
