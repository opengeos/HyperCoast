# SPDX-FileCopyrightText: 2026 Bingqing Liu
# SPDX-License-Identifier: CC-BY-4.0

import numpy as np
import pytest
import xarray as xr

from hypercoast import viz_emit_water_quality


@pytest.fixture
def layers():
    coords = {
        "lat": (("y", "x"), [[28.0, 28.1], [28.2, 28.3]]),
        "lon": (("y", "x"), [[-96.0, -96.1], [-96.2, -96.3]]),
    }
    a = xr.DataArray([[1.0, 2.0], [np.nan, 4.0]], dims=("y", "x"), coords=coords)
    return a, a + 1, a + 2


def test_emit_viz_without_rgb(layers):
    import matplotlib.pyplot as plt

    fig = viz_emit_water_quality(*layers)
    try:
        assert len(fig.axes) == 6
        assert all(len(ax.images) == 1 for ax in fig.axes[:3])
        for ax, layer in zip(fig.axes[:3], layers, strict=True):
            np.testing.assert_array_equal(
                ax.images[0].get_array().filled(np.nan), layer.values
            )
    finally:
        plt.close(fig)


def test_emit_viz_with_matching_l2r(tmp_path, layers):
    import matplotlib.pyplot as plt

    base = layers[0] / 100
    rgb = xr.Dataset({"rhos_664": base, "rhos_552": 2 * base, "rhos_470": 3 * base})
    rgb.to_netcdf(tmp_path / "scene_L2R.nc")
    fig = viz_emit_water_quality(*layers, l2w=tmp_path / "scene_L2W.nc")
    try:
        actual = fig.axes[0].images[0].get_array()
        np.testing.assert_allclose(
            actual[0, 0], [*(np.array([0.01, 0.02, 0.03]) / 0.15), 1]
        )
        assert actual[1, 0, 3] == 0  # NaN reflectance is transparent
    finally:
        plt.close(fig)


def test_emit_viz_rejects_mixed_retrieval_grids(layers):
    chla, tss, acdom = layers
    with pytest.raises(ValueError, match="geolocation"):
        viz_emit_water_quality(chla, tss.assign_coords(lon=tss.lon + 1), acdom)


def test_emit_viz_accepts_transposed_retrievals(layers):
    import matplotlib.pyplot as plt

    chla, tss, acdom = layers
    fig = viz_emit_water_quality(
        chla, tss.transpose("x", "y", transpose_coords=False), acdom
    )
    try:
        np.testing.assert_array_equal(
            fig.axes[1].images[0].get_array().filled(np.nan), tss.values
        )
    finally:
        plt.close(fig)


def test_emit_viz_accepts_fully_transposed_retrievals(layers):
    import matplotlib.pyplot as plt

    chla, tss, acdom = layers
    fig = viz_emit_water_quality(chla, tss.transpose("x", "y"), acdom)
    plt.close(fig)


def test_emit_geographic_plot_uses_native_swath_values():
    import matplotlib.pyplot as plt
    from matplotlib.collections import QuadMesh

    y, x = np.mgrid[:3, :4]
    lat = 28 + 0.05 * y + 0.02 * x
    lon = -97 + 0.06 * x - 0.01 * y
    arrays = xr.DataArray(
        np.where((x == 2) & (y == 1), np.nan, x + y),
        dims=("y", "x"),
        coords={"lat": (("y", "x"), lat), "lon": (("y", "x"), lon)},
    )
    fig = viz_emit_water_quality(arrays, (arrays + 1).T, arrays + 2, georeferenced=True)
    try:
        mesh = fig.axes[0].collections[0]
        assert isinstance(mesh, QuadMesh)
        coords = mesh.get_coordinates()
        mid = (
            coords[:-1, :-1] + coords[1:, :-1] + coords[:-1, 1:] + coords[1:, 1:]
        ) / 4
        np.testing.assert_allclose(mid[..., 0], lon)
        np.testing.assert_allclose(mid[..., 1], lat)
        for ax, data in zip(
            fig.axes[:3], [arrays, arrays + 1, arrays + 2], strict=True
        ):
            mapped = ax.collections[-1].get_array().reshape(data.shape)
            np.testing.assert_array_equal(mapped.filled(np.nan), data.values)
        assert fig.axes[0].get_xlabel() == "Longitude (°)"
        assert fig.axes[0].get_ylabel() == "Latitude (°)"
    finally:
        plt.close(fig)


def test_emit_geographic_plot_omits_cells_with_missing_geolocation():
    import matplotlib.pyplot as plt

    y, x = np.mgrid[:5, :6]
    lon = 179 + 0.4 * x
    lon[lon > 180] -= 360
    lon[0, 0] = np.nan
    a = xr.DataArray(
        1.0 + x + y,
        dims=("y", "x"),
        coords={"lat": (("y", "x"), 28 + 0.1 * y), "lon": (("y", "x"), lon)},
    )
    fig = viz_emit_water_quality(a, a, a, georeferenced=True)
    try:
        rendered = fig.axes[0].collections[0].get_array().reshape(a.shape)
        assert rendered.mask[0, 0]
        assert not rendered.mask[-1, -1]
        left, right = fig.axes[0].get_xlim()
        assert right - left < 4  # no world-spanning mesh at the antimeridian
    finally:
        plt.close(fig)


def test_emit_geographic_plot_places_rgb_on_same_grid(layers, tmp_path):
    import matplotlib.pyplot as plt

    base = layers[0] / 100
    xr.Dataset({"rhos_664": base, "rhos_552": base, "rhos_470": base}).to_netcdf(
        tmp_path / "scene_L2R.nc"
    )
    fig = viz_emit_water_quality(
        *layers, l2w=tmp_path / "scene_L2W.nc", georeferenced=True
    )
    try:
        fig.canvas.draw()
        rgb, product = fig.axes[0].collections
        np.testing.assert_array_equal(rgb.get_coordinates(), product.get_coordinates())
        assert rgb.get_facecolors()[2, 3] == 0
    finally:
        plt.close(fig)


@pytest.mark.parametrize("georeferenced", [False, True])
def test_emit_viz_uses_available_texas_rgb_bands(layers, tmp_path, georeferenced):
    import matplotlib.pyplot as plt

    base = layers[0] / 100
    xr.Dataset(
        {
            "rhos_664": base,
            "rhos_559": 2 * base,
            "rhos_492": 3 * base,
            "rhos_865": 99 * base,
        }
    ).to_netcdf(tmp_path / "scene_L2R.nc")
    fig = viz_emit_water_quality(
        *layers, l2w=tmp_path / "scene_L2W.nc", georeferenced=georeferenced
    )
    try:
        if georeferenced:
            fig.canvas.draw()
            rgb, estimate = fig.axes[0].collections
            np.testing.assert_array_equal(
                rgb.get_coordinates(), estimate.get_coordinates()
            )
            colors = rgb.get_facecolors().reshape(2, 2, 4)
        else:
            colors = fig.axes[0].images[0].get_array()
        np.testing.assert_allclose(
            colors[0, 0], [*(np.array([0.01, 0.02, 0.03]) / 0.15), 1]
        )
        assert colors[1, 0, 3] == 0
    finally:
        plt.close(fig)


def test_emit_viz_does_not_use_nir_as_a_missing_blue_band(layers, tmp_path):
    import matplotlib.pyplot as plt

    base = layers[0] / 100
    xr.Dataset({"rhos_664": base, "rhos_559": base, "rhos_865": base}).to_netcdf(
        tmp_path / "scene_L2R.nc"
    )
    with pytest.warns(UserWarning, match="Skipping RGB"):
        fig = viz_emit_water_quality(*layers, l2w=tmp_path / "scene_L2W.nc")
    try:
        assert len(fig.axes[0].images) == 1
    finally:
        plt.close(fig)


def test_emit_geographic_plot_keeps_cells_next_to_missing_geolocation():
    import matplotlib.pyplot as plt

    y, x = np.mgrid[:5, :6]
    lat = 28 + 0.05 * y + 0.02 * x
    lon = -97 + 0.06 * x - 0.01 * y
    full = xr.DataArray(
        1.0 + x + y,
        dims=("y", "x"),
        coords={"lat": (("y", "x"), lat), "lon": (("y", "x"), lon)},
    )
    holed_lon = lon.copy()
    holed_lon[2, 3] = np.nan  # interior hole
    holed_lon[x + y > 7] = np.nan  # a diagonal swath edge
    holed = full.assign_coords(lon=(("y", "x"), holed_lon))
    reference = viz_emit_water_quality(full, full, full, georeferenced=True)
    fig = viz_emit_water_quality(holed, holed, holed, georeferenced=True)
    try:
        rendered = fig.axes[0].collections[0].get_array().reshape(full.shape)
        np.testing.assert_array_equal(rendered.mask, ~np.isfinite(holed_lon))
        # Located cells keep the corners of the complete grid.
        located = np.isfinite(holed_lon)
        used = np.zeros((6, 7), dtype=bool)
        for di in (0, 1):
            for dj in (0, 1):
                used[di : di + 5, dj : dj + 6] |= located
        np.testing.assert_allclose(
            fig.axes[0].collections[0].get_coordinates()[used],
            reference.axes[0].collections[0].get_coordinates()[used],
        )
    finally:
        plt.close(fig)
        plt.close(reference)


def test_emit_geographic_plot_frames_only_located_cells():
    import matplotlib.pyplot as plt

    y, x = np.mgrid[:100, :100]
    lon = -97 + 0.01 * (x + y)
    lat = 28 + 0.01 * (y - x)
    inside = (x + y >= 95) & (x + y <= 105)
    a = xr.DataArray(
        np.ones(lon.shape),
        dims=("y", "x"),
        coords={
            "lat": (("y", "x"), np.where(inside, lat, np.nan)),
            "lon": (("y", "x"), np.where(inside, lon, np.nan)),
        },
    )
    fig = viz_emit_water_quality(a, a, a, georeferenced=True)
    try:
        left, right = fig.axes[0].get_xlim()
        assert right - left < 0.15  # a narrow diagonal strip, not the grid
        rendered = fig.axes[0].collections[0].get_array().reshape(a.shape)
        np.testing.assert_array_equal(rendered.mask, ~inside)
    finally:
        plt.close(fig)


def test_emit_geographic_plot_keeps_cells_around_a_deep_notch():
    import matplotlib.pyplot as plt

    y, x = np.mgrid[:8, :8]
    lon = -97 + 0.06 * x - 0.01 * y
    lon[4:7, 5:8] = np.nan  # a 3 x 3 notch on the right edge
    a = xr.DataArray(
        np.ones(lon.shape),
        dims=("y", "x"),
        coords={
            "lat": (("y", "x"), 28 + 0.05 * y + 0.02 * x),
            "lon": (("y", "x"), lon),
        },
    )
    fig = viz_emit_water_quality(a, a, a, georeferenced=True)
    try:
        rendered = fig.axes[0].collections[0].get_array().reshape(a.shape)
        np.testing.assert_array_equal(rendered.mask, ~np.isfinite(lon))
    finally:
        plt.close(fig)
