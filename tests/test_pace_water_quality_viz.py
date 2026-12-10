# SPDX-FileCopyrightText: 2026 Bingqing Liu
#
# SPDX-License-Identifier: MIT

import matplotlib
import numpy as np
import pytest
import xarray as xr

from hypercoast import viz_pace_water_quality
from hypercoast._pace_water_quality_viz import _display_grid, _read_rgb

matplotlib.use("Agg")


def _layers():
    lon, lat = np.meshgrid([-90.01, -90, -89.99], [29.99, 30, 30.01])
    chla = xr.DataArray(
        [[1.0, 2, 3], [4, np.nan, 6], [7, 8, 9]],
        dims=("scan", "pixel"),
        coords={
            "longitude": (("scan", "pixel"), lon),
            "latitude": (("scan", "pixel"), lat),
        },
    )
    return chla, chla * 2, chla / 10


def test_display_nearest_preserves_mask_and_swath_edges():
    layer, _, _ = _layers()
    coords = np.array([[-90, 30], [-89.99, 30], [-89.95, 30]])
    result = _display_grid(
        layer.longitude.values,
        layer.latitude.values,
        layer.values,
        coords,
        1,
        (-91, -89, 29, 31),
    )
    np.testing.assert_allclose(result, [np.nan, 6, np.nan], equal_nan=True)


def test_no_rgb_and_no_input_mutation():
    import matplotlib.pyplot as plt

    layers = _layers()
    original = [x.copy(deep=True) for x in layers]
    figure = viz_pace_water_quality(*layers)
    try:
        assert len(figure.axes) == 6
        assert all(len(ax.images) == 1 for ax in figure.axes[:3])
        assert all(
            np.ma.getmaskarray(ax.images[0].get_array()).any() for ax in figure.axes[:3]
        )
        for before, after in zip(original, layers):
            xr.testing.assert_identical(before, after)
    finally:
        plt.close(figure)


def test_reject_mismatched_prediction_navigation():
    chla, tss, acdom = _layers()
    tss = tss.assign_coords(longitude=tss.longitude + 0.002)
    with pytest.raises(ValueError, match="same native PACE AOP grid"):
        viz_pace_water_quality(chla, tss, acdom)


def _make_sfrefl(path, layout="cube", wavelengths=(450.0, 555.0, 665.0)):
    """Write a tiny synthetic PACE L2 SFREFL NetCDF.

    Args:
        path: Output file path.
        layout: ``"cube"`` for a 3D ``rhos`` variable or ``"bands"`` for
            per-wavelength ``rhos_<nm>`` variables.
        wavelengths: Band centers in nanometers.

    Returns:
        The output path.
    """
    netCDF4 = pytest.importorskip("netCDF4")
    lon, lat = np.meshgrid(np.linspace(-90.02, -89.98, 5), np.linspace(29.98, 30.02, 5))
    with netCDF4.Dataset(path, "w") as nc:
        nc.createDimension("number_of_lines", 5)
        nc.createDimension("pixels_per_line", 5)
        nc.createDimension("wavelength_3d", len(wavelengths))
        nav = nc.createGroup("navigation_data")
        dims = ("number_of_lines", "pixels_per_line")
        nav.createVariable("longitude", "f4", dims)[:] = lon
        nav.createVariable("latitude", "f4", dims)[:] = lat
        geo = nc.createGroup("geophysical_data")
        cube = np.stack(
            [np.full((5, 5), 0.02 * (k + 1), dtype=np.float32) for k in range(3)],
            axis=-1,
        )
        if layout == "cube":
            var = geo.createVariable("rhos", "f4", (*dims, "wavelength_3d"))
            var[:] = cube[..., : len(wavelengths)]
        else:
            for k, wl in enumerate(wavelengths):
                geo.createVariable(f"rhos_{int(wl)}", "f4", dims)[:] = cube[..., k]
        sbp = nc.createGroup("sensor_band_parameters")
        sbp.createVariable("wavelength_3d", "f4", ("wavelength_3d",))[:] = wavelengths
    return path


@pytest.mark.parametrize("backend", ["terrio", "legacy"])
@pytest.mark.parametrize("layout", ["cube", "bands"])
def test_read_rgb_layouts_and_backends(tmp_path, layout, backend):
    if backend == "terrio":
        pytest.importorskip("terrio")
    path = _make_sfrefl(tmp_path / "sfrefl.nc", layout)
    lon, lat, rgb = _read_rgb(path, backend=backend)
    assert lon.shape == lat.shape == rgb.shape[:2] == (5, 5)
    # Red, green, blue order: 665, 555, 450 nm.
    np.testing.assert_allclose(rgb[0, 0], [0.06, 0.04, 0.02], rtol=1e-6)


def test_read_rgb_rejects_missing_bands(tmp_path):
    path = _make_sfrefl(tmp_path / "sfrefl.nc", "bands", (450.0, 555.0, 865.0))
    with pytest.raises(ValueError, match="red, green, or blue"):
        _read_rgb(path)


def test_sfrefl_background_and_vmax(tmp_path):
    import matplotlib.pyplot as plt

    path = _make_sfrefl(tmp_path / "sfrefl.nc")
    figure = viz_pace_water_quality(
        *_layers(),
        sfrefl=path,
        vmax=(10, 20, 0.5),
        cmap=plt.get_cmap("jet").with_extremes(bad="red"),
    )
    try:
        for ax, high in zip(figure.axes[:3], (10, 20, 0.5)):
            background, overlay = ax.images
            assert background.get_array().shape[-1] == 4
            assert overlay.get_clim() == (0, high)
            assert overlay.get_cmap().get_bad()[-1] == 0
    finally:
        plt.close(figure)


def test_bounds_validation_and_0_360_longitudes():
    import matplotlib.pyplot as plt

    chla, tss, acdom = _layers()
    with pytest.raises(ValueError, match="antimeridian"):
        viz_pace_water_quality(chla, tss, acdom, bounds=(-89, -91, 29, 31))
    with pytest.raises(ValueError, match="single row or column"):
        viz_pace_water_quality(chla[:, :1], tss[:, :1], acdom[:, :1])
    shifted = [x.assign_coords(longitude=x.longitude + 360) for x in (chla, tss, acdom)]
    figure = viz_pace_water_quality(*shifted)
    try:
        assert figure.axes[0].images[0].get_extent()[0] < 0
    finally:
        plt.close(figure)


def test_antimeridian_jump_does_not_inflate_radius():
    lon = np.array([[179.995, -179.995], [179.995, -179.995]])
    lat = np.array([[30.0, 30.0], [30.01, 30.01]])
    values = np.ones((2, 2))
    result = _display_grid(
        lon, lat, values, np.array([[0.0, 30.0]]), 1, (-1, 1, 29.99, 30.02)
    )
    assert np.isnan(result).all()


def test_west_bound_at_180_and_over_color():
    import matplotlib.pyplot as plt

    layers = [x.assign_coords(longitude=x.longitude + 270) for x in _layers()]
    figure = viz_pace_water_quality(
        *layers,
        bounds=(180, 181, 29.9, 30.1),
        cmap=plt.get_cmap("jet").with_extremes(over="magenta"),
    )
    try:
        cmap = figure.axes[0].images[0].get_cmap()
        assert cmap.get_over() == pytest.approx(cmap(1.0))
    finally:
        plt.close(figure)


def test_clear_errors_for_missing_coords_and_antimeridian_extent():
    chla, tss, acdom = _layers()
    with pytest.raises(ValueError, match="longitude and latitude"):
        viz_pace_water_quality(chla.drop_vars("longitude"), tss, acdom)
    crossing = [
        x.assign_coords(longitude=x.longitude + 269.99) for x in (chla, tss, acdom)
    ]
    with pytest.raises(ValueError, match="explicit regional bounds"):
        viz_pace_water_quality(*crossing)


def test_reject_1d_coordinates():
    da = xr.DataArray(
        np.ones((2, 2)),
        dims=("latitude", "longitude"),
        coords={"latitude": [30.0, 30.01], "longitude": [-90.0, -89.99]},
    )
    with pytest.raises(ValueError, match="2D longitude and latitude"):
        viz_pace_water_quality(da, da, da)
