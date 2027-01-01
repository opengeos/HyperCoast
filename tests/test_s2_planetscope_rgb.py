# SPDX-FileCopyrightText: 2026 Bingqing Liu
#
# SPDX-License-Identifier: MIT

"""Regression test for aligned paired reflectance RGB."""

import numpy as np
import pytest
import xarray as xr

pytest.importorskip("rioxarray")
plt = pytest.importorskip("matplotlib.pyplot")

from hypercoast import plot_s2_planetscope_rgb


def test_rgb_alignment_and_shared_stretch():
    """Both panels cover the same bounds with an equal linear stretch."""
    msi = (
        xr.DataArray(
            np.broadcast_to(np.array([0.02, 0.05, 0.1])[:, None, None], (3, 10, 10)),
            dims=("band", "y", "x"),
            coords={
                "band": ["B02", "B03", "B04"],
                "y": np.linspace(1, 0, 10),
                "x": np.linspace(0, 1, 10),
            },
        )
        .rio.write_crs("EPSG:4326")
        .rio.write_nodata(np.nan)
    )
    planet = msi.assign_coords(band=["blue", "green", "red"])
    fig = plot_s2_planetscope_rgb(msi, planet, (0.1, 0.1, 0.9, 0.9))
    try:
        a, b = (ax.images[0] for ax in fig.axes)
        assert a.get_extent() == b.get_extent()
        np.testing.assert_allclose(a.get_array(), b.get_array())
        np.testing.assert_allclose(a.get_array()[100, 100], [0.5, 0.25, 0.1, 1])
    finally:
        plt.close(fig)


def test_multispectral_map_clicks_preserve_band_axis_and_stretch():
    """Two map clicks retain calibrated samples and the original named bands."""
    pytest.importorskip("leafmap")
    pytest.importorskip("bqplot")
    import base64
    from io import BytesIO

    from PIL import Image
    from rasterio.warp import transform

    from hypercoast import map_multispectral_reflectance

    names = [
        "coastal_blue",
        "blue",
        "green_i",
        "green",
        "yellow",
        "red",
        "rededge",
        "nir",
    ]
    values = np.broadcast_to(
        np.linspace(0.02, 0.16, 8)[:, None, None], (8, 2, 2)
    ).copy()
    values[:, 0, 1] += 0.01
    x, y = [410010, 410030], [4499990, 4499970]
    array = (
        xr.DataArray(
            values, dims=("band", "y", "x"), coords={"band": names, "x": x, "y": y}
        )
        .rio.write_crs("EPSG:32610")
        .rio.write_nodata(np.nan)
    )
    m = map_multispectral_reflectance(
        array, ("red", "green", "blue"), layer_name="PlanetScope", vmin=0.02, vmax=0.18
    )
    try:
        image = m.cog_layer_dict["PlanetScope"]["layer"].url
        rgba = np.asarray(Image.open(BytesIO(base64.b64decode(image.split(",")[1]))))
        assert rgba.shape[-1] == 4
        for px in x:
            lon, lat = transform("EPSG:32610", "EPSG:4326", [px], [y[0]])
            m._interaction_callbacks(type="click", coordinates=(lat[0], lon[0]))
        np.testing.assert_array_equal(m._spectral_data["wavelength"], names)
        samples = [v for k, v in m._spectral_data.items() if k != "wavelength"]
        assert len(samples) == 2
        np.testing.assert_allclose(samples[0], values[:, 0, 0])
        np.testing.assert_allclose(samples[1], values[:, 0, 1])
        assert len(m._plot_markers) == 2
    finally:
        m.close()
