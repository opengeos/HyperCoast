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
