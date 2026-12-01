# SPDX-FileCopyrightText: 2026 Qiusheng Wu <giswqs@gmail.com>
#
# SPDX-License-Identifier: MIT

"""Comprehensive parity test suite comparing terrio vs legacy backends across all 9 sensors."""

from __future__ import annotations

import functools
import http.server
import threading
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import xarray as xr

import hypercoast
from hypercoast.aviris import aviris_to_image, extract_aviris, read_aviris
from hypercoast.cloud import to_cog
from hypercoast.common import pca
from hypercoast.desis import desis_to_image, extract_desis, read_desis
from hypercoast.emit import (
    band_mask,
    emit_to_image,
    emit_to_netcdf,
    emit_xarray,
    merge_emit,
    quality_mask,
    raw_spatial_crop,
    read_emit,
)
from hypercoast.enmap import enmap_to_image, extract_enmap, read_enmap
from hypercoast.io_backend import (
    get_crs,
    get_io_backend,
    get_transform,
    has_terrio,
    resolve_backend,
    set_io_backend,
)
from hypercoast.neon import extract_neon, list_neon_datasets, neon_to_image, read_neon
from hypercoast.pace import (
    extract_pace,
    pace_to_image,
    read_pace,
    read_pace_aop,
    read_pace_bgc,
    read_pace_chla,
)
from hypercoast.prisma import extract_prisma, prisma_to_image, read_prisma
from hypercoast.registry import extract_sensor, read_sensor, sensor_to_image
from hypercoast.tanager import extract_tanager, read_tanager, tanager_to_image
from hypercoast.wyvern import (
    extract_wyvern,
    get_wyvern_wavelengths,
    read_wyvern,
    wyvern_to_image,
)

terrio = pytest.importorskip("terrio")


# ---------------------------------------------------------------------------
# Fixture builders
# ---------------------------------------------------------------------------


def _make_emit_nc(path: Path, *, lon_origin: float = -118.2) -> Path:
    """Create a realistic NetCDF-4 EMIT L2A reflectance fixture with named dims."""
    netCDF4 = pytest.importorskip("netCDF4")
    with netCDF4.Dataset(path, "w") as nc:
        nc.geotransform = np.array(
            [lon_origin, 0.1, 0.0, 34.2, 0.0, -0.1], dtype=np.float64
        )
        nc.spatial_ref = (
            'GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],'
            'PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]]'
        )
        nc.createDimension("downtrack", 2)
        nc.createDimension("crosstrack", 2)
        nc.createDimension("bands", 3)
        nc.createDimension("ortho_y", 2)
        nc.createDimension("ortho_x", 3)

        refl = nc.createVariable(
            "reflectance",
            "f4",
            ("downtrack", "crosstrack", "bands"),
            fill_value=-9999.0,
        )
        refl[:] = np.array(
            [
                [[0.10, 0.20, 0.30], [0.40, -9999.0, 0.60]],
                [[0.70, 0.80, 0.90], [0.15, 0.25, 0.35]],
            ],
            dtype=np.float32,
        )

        sbp = nc.createGroup("sensor_band_parameters")
        vw = sbp.createVariable("wavelengths", "f8", ("bands",))
        vw[:] = [450.0, 550.0, 650.0]
        vw.units = "nm"
        vf = sbp.createVariable("fwhm", "f8", ("bands",))
        vf[:] = [7.4, 7.5, 7.6]
        vg = sbp.createVariable("good_wavelengths", "i4", ("bands",))
        vg[:] = [1, 0, 1]

        loc = nc.createGroup("location")
        loc.createVariable("glt_x", "i4", ("ortho_y", "ortho_x"))[:] = [
            [0, 1, 2],
            [1, 2, 0],
        ]
        loc.createVariable("glt_y", "i4", ("ortho_y", "ortho_x"))[:] = [
            [0, 1, 1],
            [2, 2, 0],
        ]
        loc.createVariable("lat", "f8", ("downtrack", "crosstrack"))[:] = [
            [34.15, 34.15],
            [34.05, 34.05],
        ]
        loc.createVariable("lon", "f8", ("downtrack", "crosstrack"))[:] = [
            [lon_origin + 0.05, lon_origin + 0.15],
            [lon_origin + 0.05, lon_origin + 0.15],
        ]
        loc.createVariable("elev", "f4", ("downtrack", "crosstrack"))[:] = [
            [10.0, 20.0],
            [30.0, -9999.0],
        ]
    return path


def _make_emit_mask_nc(path: Path) -> Path:
    """Create a synthetic EMIT L2A Mask NetCDF-4 fixture."""
    netCDF4 = pytest.importorskip("netCDF4")
    with netCDF4.Dataset(path, "w") as nc:
        nc.createDimension("downtrack", 2)
        nc.createDimension("crosstrack", 2)
        nc.createDimension("bands", 8)
        nc.createDimension("packed_bands", 36)

        mask = nc.createVariable("mask", "f4", ("downtrack", "crosstrack", "bands"))
        arr = np.zeros((2, 2, 8), dtype=np.float32)
        arr[0, 1, 0] = 1.0
        arr[1, 0, 2] = 1.0
        mask[:] = arr

        bmask = nc.createVariable(
            "band_mask", "u1", ("downtrack", "crosstrack", "packed_bands")
        )
        barr = np.zeros((2, 2, 36), dtype=np.uint8)
        barr[0, 0, 0] = 0b1010_0000
        bmask[:] = barr

        sbp = nc.createGroup("sensor_band_parameters")
        mb = sbp.createVariable("mask_bands", "i4", ("bands",))
        mb[:] = np.arange(8, dtype=np.int32)
    return path


def _make_pace_nc(path: Path) -> Path:
    """Create a realistic NetCDF-4 PACE OCI L2 AOP/BGC fixture."""
    netCDF4 = pytest.importorskip("netCDF4")
    with netCDF4.Dataset(path, "w") as nc:
        nc.title = "PACE OCI Level-2 Data"
        nc.createDimension("number_of_lines", 4)
        nc.createDimension("pixels_per_line", 4)
        nc.createDimension("wavelength_3d", 3)

        nav = nc.createGroup("navigation_data")
        lat = np.tile(np.linspace(29.0, 28.7, 4, dtype=np.float32), (4, 1)).T
        lon = np.tile(np.linspace(-90.0, -89.7, 4, dtype=np.float32), (4, 1))
        nav.createVariable("latitude", "f4", ("number_of_lines", "pixels_per_line"))[
            :
        ] = lat
        nav.createVariable("longitude", "f4", ("number_of_lines", "pixels_per_line"))[
            :
        ] = lon

        geo = nc.createGroup("geophysical_data")
        rrs = np.linspace(0.005, 0.02, 4 * 4 * 3, dtype=np.float32).reshape(4, 4, 3)
        rrs[1, 1, 0] = -32767.0
        vrrs = geo.createVariable(
            "Rrs",
            "f4",
            ("number_of_lines", "pixels_per_line", "wavelength_3d"),
            fill_value=-32767.0,
        )
        vrrs[:] = rrs
        vchl = geo.createVariable(
            "chlor_a", "f4", ("number_of_lines", "pixels_per_line")
        )
        vchl[:] = np.linspace(0.5, 4.0, 16, dtype=np.float32).reshape(4, 4)

        sbp = nc.createGroup("sensor_band_parameters")
        sbp.createVariable("wavelength_3d", "f4", ("wavelength_3d",))[:] = [
            443.0,
            555.0,
            650.0,
        ]
    return path


def _make_neon_h5(path: Path) -> Path:
    """Create a synthetic NEON AOP HDF5 fixture."""
    h5py = pytest.importorskip("h5py")
    with h5py.File(path, "w") as f:
        site = f.create_group("SITE")
        refl = site.create_group("Reflectance")
        data = np.array(
            [
                [[1000, 2000, 3000], [3500, -9999, 4500]],
                [[5000, 6000, 7000], [1500, 2500, 12000]],
            ],
            dtype=np.int16,
        )
        ds = refl.create_dataset("Reflectance_Data", data=data)
        ds.attrs["Data_Ignore_Value"] = np.int32(-9999)
        ds.attrs["Scale_Factor"] = np.float64(10000.0)

        meta = refl.create_group("Metadata")
        spec = meta.create_group("Spectral_Data")
        spec.create_dataset(
            "Wavelength", data=np.array([440.123, 550.456, 660.789], dtype=np.float64)
        )
        spec.create_dataset("FWHM", data=np.array([5.1, 5.2, 5.3], dtype=np.float64))

        cs = meta.create_group("Coordinate_System")
        cs.create_dataset("EPSG Code", data=np.bytes_(b"32610"))
        cs.create_dataset(
            "Map_Info",
            data=np.bytes_(
                b"UTM, 1.0, 1.0, 500000.0, 4100000.0, 10.0, 10.0, 10, North"
            ),
        )
    return path


def _make_prisma_he5(path: Path) -> Path:
    """Create a synthetic PRISMA L2D HDF-EOS5 fixture."""
    h5py = pytest.importorskip("h5py")
    with h5py.File(path, "w") as f:
        f.attrs["Product_ULcorner_easting"] = np.float64(500000.0)
        f.attrs["Product_ULcorner_northing"] = np.float64(4100090.0)
        f.attrs["Product_LRcorner_easting"] = np.float64(500090.0)
        f.attrs["Product_LRcorner_northing"] = np.float64(4100000.0)
        f.attrs["Epsg_Code"] = np.int32(32610)
        f.attrs["List_Cw_Vnir"] = np.array([650.0, 450.0], dtype=np.float64)
        f.attrs["List_Cw_Swir"] = np.array([1500.0, 1000.0], dtype=np.float64)
        f.attrs["L2ScaleVnirMin"] = np.float64(0.0)
        f.attrs["L2ScaleVnirMax"] = np.float64(1.0)
        f.attrs["L2ScaleSwirMin"] = np.float64(0.0)
        f.attrs["L2ScaleSwirMax"] = np.float64(2.0)

        # (rows=3, bands=2, cols=3)
        vnir = np.linspace(5000, 60000, 3 * 2 * 3, dtype=np.uint16).reshape(3, 2, 3)
        swir = np.linspace(10000, 50000, 3 * 2 * 3, dtype=np.uint16).reshape(3, 2, 3)
        grp = f.create_group("HDFEOS/SWATHS/PRS_L2D_HCO/Data Fields")
        grp.create_dataset("VNIR_Cube", data=vnir)
        grp.create_dataset("SWIR_Cube", data=swir)
    return path


def _make_tanager_h5(path: Path, cube_name: str = "toa_radiance") -> Path:
    """Create a synthetic Planet Tanager HDF5 fixture."""
    h5py = pytest.importorskip("h5py")
    rng = np.random.default_rng(7)
    n_bands, h, w = 6, 4, 4
    with h5py.File(path, "w") as f:
        df = f.create_group("HDFEOS/SWATHS/HYP/Data Fields")
        data = rng.uniform(0.1, 1.0, size=(n_bands, h, w)).astype(np.float32)
        data[0, 1, 2] = -9999.0
        cube = df.create_dataset(cube_name, data=data)
        cube.attrs["_FillValue"] = np.float32(-9999.0)
        cube.attrs["scale_factor"] = np.float32(0.5)
        df.create_dataset(
            "Wavelength",
            data=np.array([450, 500, 550, 600, 650, 700], dtype=np.float32),
        )
        df.create_dataset("FWHM", data=np.full(n_bands, 5.5, dtype=np.float32))
        gf = f.create_group("HDFEOS/SWATHS/HYP/Geolocation Fields")
        lat = np.tile(np.linspace(34.2, 34.1, h, dtype=np.float32), (w, 1)).T
        lon = np.tile(np.linspace(-118.2, -118.1, w, dtype=np.float32), (h, 1))
        gf.create_dataset("Latitude", data=lat)
        gf.create_dataset("Longitude", data=lon)
    return path


def _make_aviris_envi(tmp_path: Path) -> Path:
    """Create a synthetic AVIRIS-NG ENVI (.img + .hdr) fixture."""
    raw_path = tmp_path / "ang20240101_rfl.img"
    hdr_path = tmp_path / "ang20240101_rfl.hdr"
    bsq = np.arange(3 * 3 * 4, dtype="<f4").reshape(3, 3, 4) * 0.01 + 0.05
    raw_path.write_bytes(bsq.tobytes())
    hdr_path.write_text(
        "ENVI\n"
        "samples = 4\nlines = 3\nbands = 3\nheader offset = 0\n"
        "file type = ENVI Standard\ndata type = 4\ninterleave = bsq\nbyte order = 0\n"
        "map info = {UTM, 1.0, 1.0, 500000.0, 4100000.0, 10.0, 10.0, 10, North, WGS-84}\n"
        "wavelength units = Nanometers\n"
        "wavelength = {450.123, 550.456, 650.789}\n"
        "fwhm = {5.0, 5.1, 5.2}\n"
        "bbl = {1, 1, 1}\n"
        "data ignore value = -9999\n",
        encoding="utf-8",
    )
    return raw_path


def _make_enmap(tmp_path: Path) -> Path:
    """Create a synthetic EnMAP GeoTIFF + sibling METADATA.XML fixture."""
    tif = tmp_path / "ENMAP01-____L2A-DT0001_SPECTRAL_IMAGE.TIF"
    xml = tmp_path / "ENMAP01-____L2A-DT0001_METADATA.XML"
    arr = np.arange(3 * 3 * 4, dtype=np.float32).reshape(3, 3, 4) * 100.0 + 500.0
    arr[0, 0, 0] = 0.0
    terrio.Raster.from_array(
        arr, (500000.0, 30.0, 0.0, 4100000.0, 0.0, -30.0), crs="EPSG:32610"
    ).write(str(tif))
    xml.write_text(
        "<level><bandCharacterisation>"
        "<bandID><wavelengthCenterOfBand>480.12</wavelengthCenterOfBand><fwhmOfBand>6.0</fwhmOfBand></bandID>"
        "<bandID><wavelengthCenterOfBand>560.34</wavelengthCenterOfBand><fwhmOfBand>6.5</fwhmOfBand></bandID>"
        "<bandID><wavelengthCenterOfBand>660.56</wavelengthCenterOfBand><fwhmOfBand>7.0</fwhmOfBand></bandID>"
        "</bandCharacterisation></level>",
        encoding="utf-8",
    )
    return tif


# ---------------------------------------------------------------------------
# Phase 1: Backend abstraction tests
# ---------------------------------------------------------------------------


def test_backend_switching_and_env_override(monkeypatch):
    assert has_terrio() is True
    try:
        set_io_backend(None)
        monkeypatch.delenv("HYPERCOAST_IO_BACKEND", raising=False)
        monkeypatch.delenv("HYPERCOAST_BACKEND", raising=False)
        assert get_io_backend() == "terrio"
        assert resolve_backend() == "terrio"
        assert resolve_backend("legacy") == "legacy"

        set_io_backend("legacy")
        assert get_io_backend() == "legacy"
        assert resolve_backend() == "legacy"
        assert resolve_backend("terrio") == "terrio"

        set_io_backend(None)
        monkeypatch.setenv("HYPERCOAST_IO_BACKEND", "legacy")
        assert get_io_backend() == "legacy"

        with pytest.raises(ValueError, match="Invalid HyperCoast I/O backend"):
            resolve_backend("invalid_backend")
    finally:
        set_io_backend(None)


def test_registry_passes_backend_argument(tmp_path):
    tif = tmp_path / "wyvern_dragonette-001.tif"
    terrio.Raster.from_array(
        np.ones((23, 3, 3), dtype=np.float32) * 0.25,
        (500000.0, 5.0, 0.0, 4100000.0, 0.0, -5.0),
        crs="EPSG:32610",
    ).write(str(tif))

    ds = read_sensor("wyvern", str(tif), backend="terrio")
    assert ds["reflectance"].dims == ("y", "x", "wavelength")
    assert ds.sizes["wavelength"] == 23

    out = tmp_path / "wyvern_reg.tif"
    res = sensor_to_image(
        "wyvern", ds, output=str(out), wavelengths=[679, 570], backend="terrio"
    )
    assert res == str(out)
    assert out.exists() and terrio.open_raster(str(out)).shape == (2, 3, 3)

    spec = extract_sensor("wyvern", str(tif), lat=37.046, lon=-123.0, backend="terrio")
    assert spec.dims == ("wavelength",)
    assert spec.sizes["wavelength"] == 23


# ---------------------------------------------------------------------------
# Phase 2: 9-Sensor Parity Tests (terrio vs legacy)
# ---------------------------------------------------------------------------


def test_emit_parity(tmp_path):
    pytest.importorskip("h5netcdf")
    pytest.importorskip("rioxarray")
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import box

    nc = _make_emit_nc(tmp_path / "EMIT_L2A_RFL_001_20240101_001.nc")

    ds_t = read_emit(nc, ortho=True, backend="terrio")
    ds_l = read_emit(nc, ortho=True, backend="legacy")

    assert (
        ds_t["reflectance"].dims
        == ds_l["reflectance"].dims
        == ("latitude", "longitude", "wavelength")
    )
    np.testing.assert_allclose(
        ds_t["reflectance"].values, ds_l["reflectance"].values, equal_nan=True
    )
    np.testing.assert_allclose(ds_t["wavelength"].values, ds_l["wavelength"].values)
    np.testing.assert_allclose(ds_t["fwhm"].values, ds_l["fwhm"].values)
    np.testing.assert_array_equal(
        ds_t["good_wavelengths"].values.astype(bool),
        ds_l["good_wavelengths"].values.astype(bool),
    )
    np.testing.assert_allclose(ds_t["latitude"].values, ds_l["latitude"].values)
    np.testing.assert_allclose(ds_t["longitude"].values, ds_l["longitude"].values)
    np.testing.assert_allclose(ds_t["elev"].values, ds_l["elev"].values, equal_nan=True)
    assert get_crs(ds_t) == "EPSG:4326"
    assert get_transform(ds_t) == get_transform(ds_l)
    assert ds_t.attrs["Orthorectified"] == "True"

    # Unorthorectified parity
    raw_t = read_emit(nc, ortho=False, backend="terrio")
    raw_l = read_emit(nc, ortho=False, backend="legacy")
    assert (
        raw_t["reflectance"].dims
        == raw_l["reflectance"].dims
        == ("downtrack", "crosstrack", "wavelength")
    )
    np.testing.assert_allclose(
        raw_t["reflectance"].values, raw_l["reflectance"].values, equal_nan=True
    )

    # Mask helpers parity
    mask_nc = _make_emit_mask_nc(tmp_path / "EMIT_L2A_MASK_001_20240101_001.nc")
    qm_t = quality_mask(mask_nc, [0, 2], backend="terrio")
    qm_l = quality_mask(mask_nc, [0, 2], backend="legacy")
    np.testing.assert_array_equal(qm_t, qm_l)

    bm_t = band_mask(mask_nc, backend="terrio")
    bm_l = band_mask(mask_nc, backend="legacy")
    np.testing.assert_array_equal(bm_t, bm_l)

    # Masked emit_xarray parity
    masked_t = emit_xarray(nc, ortho=True, qmask=qm_t, backend="terrio")
    masked_l = emit_xarray(nc, ortho=True, qmask=qm_l, backend="legacy")
    np.testing.assert_allclose(
        masked_t["reflectance"].values, masked_l["reflectance"].values, equal_nan=True
    )

    # Pre-ortho spatial crop parity
    poly = gpd.GeoDataFrame(geometry=[box(-118.2, 34.0, -118.0, 34.2)], crs="EPSG:4326")
    crop_t = raw_spatial_crop(
        emit_xarray(nc, ortho=False, backend="terrio"), poly, backend="terrio"
    )
    crop_l = raw_spatial_crop(
        emit_xarray(nc, ortho=False, backend="legacy"), poly, backend="legacy"
    )
    np.testing.assert_allclose(
        crop_t["reflectance"].values, crop_l["reflectance"].values, equal_nan=True
    )
    np.testing.assert_allclose(crop_t["glt_x"].values, crop_l["glt_x"].values)

    # Merge parity
    nc2 = _make_emit_nc(
        tmp_path / "EMIT_L2A_RFL_001_20240101_002.nc", lon_origin=-117.9
    )
    merge_gdf = gpd.GeoDataFrame(
        geometry=[box(-118.2, 34.0, -117.6, 34.2)], crs="EPSG:4326"
    )
    merged_t = merge_emit(
        {
            "a": read_emit(nc, ortho=True, backend="terrio"),
            "b": read_emit(nc2, ortho=True, backend="terrio"),
        },
        merge_gdf,
        backend="terrio",
    )
    merged_l = merge_emit(
        {
            "a": read_emit(nc, ortho=True, backend="legacy"),
            "b": read_emit(nc2, ortho=True, backend="legacy"),
        },
        merge_gdf,
        backend="legacy",
    )
    assert merged_t["reflectance"].shape == merged_l["reflectance"].shape
    np.testing.assert_allclose(
        merged_t["reflectance"].values, merged_l["reflectance"].values, equal_nan=True
    )

    # Export parity: GeoTIFF/COG & NetCDF-4
    tif_t = tmp_path / "emit_t.tif"
    tif_l = tmp_path / "emit_l.tif"
    emit_to_image(
        nc, wavelengths=[650.0, 550.0, 450.0], output=str(tif_t), backend="terrio"
    )
    emit_to_image(
        nc, wavelengths=[650.0, 550.0, 450.0], output=str(tif_l), backend="legacy"
    )
    rt = terrio.open_raster(str(tif_t))
    rl = terrio.open_raster(str(tif_l))
    assert rt.shape == rl.shape == (3, 2, 3)
    np.testing.assert_allclose(rt.read(), rl.read(), equal_nan=True)

    nc_out = tmp_path / "emit_out.nc"
    emit_to_netcdf(nc, str(nc_out), wavelengths=[650.0, 450.0], backend="terrio")
    assert nc_out.exists()
    assert terrio.open_multidim(str(nc_out)).array("/wavelength").shape == (2,)


def test_pace_parity(tmp_path):
    pytest.importorskip("h5netcdf")
    pace_nc = _make_pace_nc(tmp_path / "PACE_OCI.20240501.L2.OC_AOP.V2_0.nc")

    ds_t = read_pace(pace_nc, backend="terrio")
    ds_l = read_pace(pace_nc, backend="legacy")

    assert set(ds_t.data_vars) == set(ds_l.data_vars) == {"Rrs", "chlor_a"}
    assert (
        ds_t["Rrs"].dims == ds_l["Rrs"].dims == ("latitude", "longitude", "wavelength")
    )
    np.testing.assert_allclose(ds_t["Rrs"].values, ds_l["Rrs"].values, equal_nan=True)
    np.testing.assert_allclose(ds_t["wavelength"].values, ds_l["wavelength"].values)
    np.testing.assert_allclose(ds_t["latitude"].values, ds_l["latitude"].values)
    np.testing.assert_allclose(ds_t["longitude"].values, ds_l["longitude"].values)

    # read_pace_aop
    aop_t = read_pace_aop(pace_nc, backend="terrio")
    aop_l = read_pace_aop(pace_nc, backend="legacy")
    assert (
        aop_t["Rrs"].dims
        == aop_l["Rrs"].dims
        == ("number_of_lines", "pixels_per_line", "wavelength_3d")
    )
    np.testing.assert_allclose(aop_t["Rrs"].values, aop_l["Rrs"].values, equal_nan=True)

    # read_pace_bgc
    bgc_t = read_pace_bgc(pace_nc, variable="chlor_a", backend="terrio")
    bgc_l = read_pace_bgc(pace_nc, variable="chlor_a", backend="legacy")
    np.testing.assert_allclose(
        bgc_t["chlor_a"].values, bgc_l["chlor_a"].values, equal_nan=True
    )
    assert (
        bgc_t.attrs.get("title") == bgc_l.attrs.get("title") == "PACE OCI Level-2 Data"
    )

    # read_pace_chla (multi-file)
    chla_files = []
    for day, val in (("20240501", 1.0), ("20240502", 10.0)):
        fp = tmp_path / f"PACE_OCI.{day}.L3m.DAY.CHL.chlor_a.4km.nc"
        xr.Dataset(
            {
                "chlor_a": (
                    ("lat", "lon"),
                    np.full((3, 3), val, dtype=np.float32),
                    {"units": "mg m^-3"},
                )
            },
            coords={"lat": [30.0, 29.0, 28.0], "lon": [-90.0, -89.0, -88.0]},
        ).to_netcdf(fp)
        chla_files.append(str(fp))
    chla_t = read_pace_chla(chla_files, backend="terrio")
    chla_l = read_pace_chla(chla_files, backend="legacy")
    assert chla_t.dims == chla_l.dims == ("lat", "lon", "date")
    np.testing.assert_allclose(chla_t.values, chla_l.values, equal_nan=True)
    assert chla_t.attrs["date"] == chla_l.attrs["date"] == ["2024-05-01", "2024-05-02"]

    # extract_pace + pace_to_image
    spec_t = extract_pace(ds_t, 28.85, -89.85, delta=0.2)
    spec_l = extract_pace(ds_l, 28.85, -89.85, delta=0.2)
    np.testing.assert_allclose(spec_t.values, spec_l.values, equal_nan=True)

    out_tif = tmp_path / "pace_t.tif"
    res = pace_to_image(
        pace_nc, wavelengths=[443.0, 555.0], output=str(out_tif), backend="terrio"
    )
    assert res == str(out_tif)
    assert terrio.open_raster(str(out_tif)).shape == (2, 4, 4)


def test_neon_parity(tmp_path, capsys):
    pytest.importorskip("h5py")
    neon_h5 = _make_neon_h5(tmp_path / "NEON_D17_SOAP_DP3_reflectance.h5")

    ds_t = read_neon(neon_h5, backend="terrio")
    ds_l = read_neon(neon_h5, backend="legacy")

    assert (
        ds_t["reflectance"].dims == ds_l["reflectance"].dims == ("y", "x", "wavelength")
    )
    np.testing.assert_allclose(
        ds_t["reflectance"].values, ds_l["reflectance"].values, equal_nan=True
    )
    np.testing.assert_allclose(ds_t["wavelength"].values, ds_l["wavelength"].values)
    assert get_crs(ds_t) == ds_l.attrs["crs"] == "EPSG:32610"
    assert ds_t.attrs["transform"] == ds_l.attrs["transform"]

    # list_neon_datasets
    list_neon_datasets(neon_h5, backend="terrio")
    out_t = capsys.readouterr().out
    list_neon_datasets(neon_h5, backend="legacy")
    out_l = capsys.readouterr().out
    assert "SITE/Reflectance/Reflectance_Data" in out_t
    assert "SITE/Reflectance/Metadata/Coordinate_System/EPSG Code" in out_t
    assert "SITE/Reflectance/Reflectance_Data" in out_l

    # neon_to_image + extract_neon
    out_tif = tmp_path / "neon_t.tif"
    res = neon_to_image(
        neon_h5, wavelengths=[440.0, 550.0], output=str(out_tif), backend="terrio"
    )
    assert res == str(out_tif)
    assert terrio.open_raster(str(out_tif)).shape == (2, 2, 2)

    spec = extract_neon(ds_t, lat=37.046, lon=-123.0)
    assert spec.dims == ("wavelength",)
    assert spec.sizes["wavelength"] == 3


def test_prisma_parity(tmp_path):
    pytest.importorskip("h5py")
    pytest.importorskip("rioxarray")
    prisma_he5 = _make_prisma_he5(tmp_path / "PRS_L2D_STD_20240101.he5")

    ds_t = read_prisma(prisma_he5, backend="terrio")
    ds_l = read_prisma(prisma_he5, backend="legacy")

    assert (
        ds_t["reflectance"].dims == ds_l["reflectance"].dims == ("y", "x", "wavelength")
    )
    np.testing.assert_allclose(ds_t["wavelength"].values, ds_l["wavelength"].values)
    np.testing.assert_allclose(
        ds_t["reflectance"].values,
        ds_l["reflectance"].values,
        rtol=1e-5,
        atol=1e-5,
        equal_nan=True,
    )
    assert get_crs(ds_t) == ds_l.attrs["crs"] == "EPSG:32610"
    assert get_transform(ds_t) == get_transform(ds_l)

    out_tif = tmp_path / "prisma_t.tif"
    res = prisma_to_image(
        prisma_he5,
        wavelengths=[450.0, 650.0, 1000.0],
        output=str(out_tif),
        backend="terrio",
    )
    assert res == str(out_tif)
    assert terrio.open_raster(str(out_tif)).shape == (3, 3, 3)

    spec = extract_prisma(ds_t, lat=37.046, lon=-123.0, offset=500.0)
    assert spec.dims == ("wavelength",)
    assert spec.sizes["wavelength"] == 4


def test_tanager_parity(tmp_path):
    pytest.importorskip("h5py")
    h5_rad = _make_tanager_h5(
        tmp_path / "20250101_tanager_basic_radiance.h5", "toa_radiance"
    )

    ds_t = read_tanager(h5_rad, backend="terrio")
    ds_l = read_tanager(h5_rad, backend="legacy")

    assert (
        ds_t["toa_radiance"].dims
        == ds_l["toa_radiance"].dims
        == ("wavelength", "y", "x")
    )
    np.testing.assert_allclose(
        ds_t["toa_radiance"].values,
        ds_l["toa_radiance"].values,
        rtol=1e-5,
        equal_nan=True,
    )
    np.testing.assert_allclose(ds_t["wavelength"].values, ds_l["wavelength"].values)
    np.testing.assert_allclose(ds_t["fwhm"].values, ds_l["fwhm"].values)
    np.testing.assert_allclose(ds_t["latitude"].values, ds_l["latitude"].values)
    np.testing.assert_allclose(ds_t["longitude"].values, ds_l["longitude"].values)
    assert ds_t.attrs["product"] == ds_l.attrs["product"] == "basic_radiance"

    # Lazy band slicing parity
    sub_t = read_tanager(h5_rad, bands=[0, 2, 4], backend="terrio")
    sub_l = read_tanager(h5_rad, bands=[0, 2, 4], backend="legacy")
    np.testing.assert_allclose(
        sub_t["toa_radiance"].values,
        sub_l["toa_radiance"].values,
        rtol=1e-5,
        equal_nan=True,
    )
    np.testing.assert_allclose(sub_t["wavelength"].values, sub_l["wavelength"].values)

    # Export + extract
    out_tif = tmp_path / "tanager_t.tif"
    res = tanager_to_image(
        ds_t, wavelengths=[650.0, 550.0, 450.0], output=str(out_tif), backend="terrio"
    )
    assert res == str(out_tif)
    assert terrio.open_raster(str(out_tif)).shape == (3, 4, 4)

    spec = extract_tanager(ds_t, 34.15, -118.15, delta=0.1)
    assert spec.dims == ("wavelength",)


def test_aviris_envi_and_netcdf_parity(tmp_path):
    pytest.importorskip("rioxarray")
    pytest.importorskip("h5netcdf")

    # 1. ENVI (.img + .hdr)
    import rasterio

    raw_path = _make_aviris_envi(tmp_path)
    ds_t = read_aviris(str(raw_path), backend="terrio")
    # localtileserver sets GDAL_DISABLE_READDIR_ON_OPEN=EMPTY_DIR in-process,
    # which prevents GDAL from locating sibling .hdr files unless cleared.
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="FALSE"):
        ds_l = read_aviris(str(raw_path), backend="legacy")

    assert (
        ds_t["reflectance"].dims == ds_l["reflectance"].dims == ("y", "x", "wavelength")
    )
    np.testing.assert_allclose(
        ds_t["reflectance"].values, ds_l["reflectance"].values, equal_nan=True
    )
    np.testing.assert_allclose(ds_t["wavelength"].values, ds_l["wavelength"].values)
    assert get_crs(ds_t) == ds_l.attrs["crs"] == "EPSG:32610"
    assert get_transform(ds_t) == get_transform(ds_l)

    out_tif = tmp_path / "aviris_envi.tif"
    assert aviris_to_image(
        str(raw_path), wavelengths=[650.0, 450.0], output=str(out_tif), backend="terrio"
    ) == str(out_tif)
    assert terrio.open_raster(str(out_tif)).shape == (2, 3, 4)

    # 2. Local NetCDF-4
    av_nc = tmp_path / "AV320250123_RFL_ORT.nc"
    xr.Dataset(
        {
            "reflectance": (
                ("wavelength", "northing", "easting"),
                np.arange(24, dtype=np.float32).reshape(3, 2, 4),
            )
        },
        coords={
            "wavelength": [390.123, 397.456, 404.789],
            "northing": [4100020.0, 4100010.0],
            "easting": [500010.0, 500020.0, 500030.0, 500040.0],
        },
    ).to_netcdf(av_nc)

    nc_t = read_aviris(str(av_nc), chunks=None, backend="terrio")
    nc_l = read_aviris(str(av_nc), chunks=None, backend="legacy")
    assert (
        nc_t["reflectance"].dims == nc_l["reflectance"].dims == ("y", "x", "wavelength")
    )
    np.testing.assert_allclose(
        nc_t["reflectance"].values, nc_l["reflectance"].values, equal_nan=True
    )
    np.testing.assert_allclose(nc_t["wavelength"].values, nc_l["wavelength"].values)

    # 3. Remote HTTP range-backed NetCDF-4 (no fsspec/s3fs needed on terrio)
    class RangeHandler(http.server.SimpleHTTPRequestHandler):
        def do_GET(self):
            file_path = tmp_path / self.path.lstrip("/")
            data = file_path.read_bytes()
            rng = self.headers.get("Range")
            if rng and rng.startswith("bytes="):
                start_s, end_s = rng[6:].split("-", 1)
                start = int(start_s)
                end = int(end_s) if end_s else len(data) - 1
                end = min(end, len(data) - 1)
                chunk = data[start : end + 1]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
                self.send_header("Content-Length", str(len(chunk)))
                self.send_header("Accept-Ranges", "bytes")
                self.end_headers()
                self.wfile.write(chunk)
            else:
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Accept-Ranges", "bytes")
                self.end_headers()
                self.wfile.write(data)

        def do_HEAD(self):
            file_path = tmp_path / self.path.lstrip("/")
            self.send_response(200)
            self.send_header("Content-Length", str(file_path.stat().st_size))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()

        def log_message(self, format, *args):
            return

    server = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), functools.partial(RangeHandler, directory=str(tmp_path))
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}/{av_nc.name}"
        remote_t = read_aviris(url, backend="terrio")
        assert remote_t.attrs["_source_is_remote"] is True
        np.testing.assert_allclose(
            remote_t["reflectance"].values, nc_l["reflectance"].values, equal_nan=True
        )
    finally:
        server.shutdown()
        server.server_close()

    spec = extract_aviris(ds_t, lat=37.046, lon=-123.0)
    assert spec.dims == ("wavelength",)


def test_enmap_parity(tmp_path):
    pytest.importorskip("rioxarray")
    enmap_tif = _make_enmap(tmp_path)

    ds_t = read_enmap(enmap_tif, backend="terrio")
    ds_l = read_enmap(enmap_tif, backend="legacy")

    assert (
        ds_t["reflectance"].dims == ds_l["reflectance"].dims == ("y", "x", "wavelength")
    )
    np.testing.assert_allclose(ds_t["wavelength"].values, ds_l["wavelength"].values)
    np.testing.assert_allclose(
        ds_t["reflectance"].values, ds_l["reflectance"].values, equal_nan=True
    )
    assert get_crs(ds_t) == ds_l.attrs["crs"] == "EPSG:32610"
    assert get_transform(ds_t) == get_transform(ds_l)

    out_tif = tmp_path / "enmap_rgb.tif"
    assert enmap_to_image(enmap_tif, output=str(out_tif), backend="terrio") == str(
        out_tif
    )
    r = terrio.open_raster(str(out_tif))
    assert r.shape == (3, 3, 4)
    # _FillValue == 0 pixel is masked to NaN and scaled reflectance is <= 1.5
    data = r.read()
    assert np.isnan(data[2, 0, 0])
    assert float(np.nanmax(data)) <= 1.5

    spec = extract_enmap(ds_t, lat=37.046, lon=-123.0)
    assert spec.dims == ("wavelength",)


def test_desis_parity(tmp_path):
    pytest.importorskip("rioxarray")
    desis_tif = tmp_path / "DESIS-HSI-L2A-SPECTRAL_IMAGE.tif"
    arr = np.linspace(100.0, 5000.0, 235 * 3 * 4, dtype=np.float32).reshape(235, 3, 4)
    terrio.Raster.from_array(
        arr, (500000.0, 30.0, 0.0, 4100000.0, 0.0, -30.0), crs="EPSG:32610"
    ).write(str(desis_tif))

    # Terrio reads DESIS using embedded wavelength table without network access
    with mock.patch(
        "pandas.read_csv", side_effect=AssertionError("must not fetch CSV")
    ):
        ds_t = read_desis(desis_tif, backend="terrio")

    assert ds_t["reflectance"].dims == ("y", "x", "wavelength")
    assert ds_t.sizes["wavelength"] == 235
    assert get_crs(ds_t) == "EPSG:32610"
    np.testing.assert_allclose(ds_t["reflectance"].values, np.transpose(arr, (1, 2, 0)))

    # Compare against legacy when CSV is mocked to the same 235-band table
    import pandas as pd

    fake_df = pd.DataFrame({"wavelength": ds_t["wavelength"].values})
    with mock.patch("pandas.read_csv", return_value=fake_df):
        ds_l = read_desis(str(desis_tif), backend="legacy")
    np.testing.assert_allclose(ds_t["reflectance"].values, ds_l["reflectance"].values)
    np.testing.assert_allclose(ds_t["wavelength"].values, ds_l["wavelength"].values)
    assert get_transform(ds_t) == get_transform(ds_l)

    out_tif = tmp_path / "desis_t.tif"
    assert desis_to_image(
        desis_tif, wavelengths=[900, 650, 525], output=str(out_tif), backend="terrio"
    ) == str(out_tif)
    assert terrio.open_raster(str(out_tif)).shape == (3, 3, 4)

    spec = extract_desis(ds_t, lat=37.046, lon=-123.0)
    assert spec.dims == ("wavelength",)
    assert spec.sizes["wavelength"] == 235


def test_wyvern_parity(tmp_path):
    pytest.importorskip("rioxarray")
    wyvern_tif = tmp_path / "wyvern_dragonette-001_scene.tif"
    arr = np.linspace(0.05, 0.95, 23 * 3 * 4, dtype=np.float32).reshape(23, 3, 4)
    terrio.Raster.from_array(
        arr, (500000.0, 5.0, 0.0, 4100000.0, 0.0, -5.0), crs="EPSG:32610"
    ).write(str(wyvern_tif))

    # Terrio uses embedded 23-band table without network
    with mock.patch(
        "pandas.read_csv", side_effect=AssertionError("must not fetch CSV")
    ):
        wls_t = get_wyvern_wavelengths(wyvern_tif, backend="terrio")
        ds_t = read_wyvern(wyvern_tif, backend="terrio")

    assert len(wls_t) == 23
    assert ds_t["reflectance"].dims == ("y", "x", "wavelength")
    assert get_crs(ds_t) == "EPSG:32610"

    ds_l = read_wyvern(str(wyvern_tif), wavelength_list=wls_t, backend="legacy")
    np.testing.assert_allclose(ds_t["reflectance"].values, ds_l["reflectance"].values)
    np.testing.assert_allclose(ds_t["wavelength"].values, ds_l["wavelength"].values)
    assert get_transform(ds_t) == get_transform(ds_l)

    out_tif = tmp_path / "wyvern_t.tif"
    assert wyvern_to_image(
        wyvern_tif, wavelengths=[799, 679, 570], output=str(out_tif), backend="terrio"
    ) == str(out_tif)
    assert terrio.open_raster(str(out_tif)).shape == (3, 3, 4)

    spec = extract_wyvern(ds_t, lat=37.046, lon=-123.0)
    assert spec.dims == ("wavelength",)


def test_cloud_to_cog_and_pca_with_terrio(tmp_path):
    pytest.importorskip("sklearn")
    tif = tmp_path / "wyvern_dragonette-001.tif"
    arr = np.random.default_rng(0).uniform(0.1, 0.9, size=(23, 6, 6)).astype(np.float32)
    terrio.Raster.from_array(
        arr, (500000.0, 5.0, 0.0, 4100000.0, 0.0, -5.0), crs="EPSG:32610"
    ).write(str(tif))

    ds = read_wyvern(tif, wavelengths=[799, 679, 570], backend="terrio")
    cog_path = tmp_path / "out_cog.tif"
    to_cog(ds, cog_path, backend="terrio")
    r_cog = terrio.open_raster(str(cog_path))
    assert r_cog.shape == (3, 6, 6)
    assert r_cog.crs == "EPSG:32610"

    pca_out = tmp_path / "pca.tif"
    pca(str(tif), str(pca_out), n_components=3, backend="terrio")
    r_pca = terrio.open_raster(str(pca_out))
    assert r_pca.shape == (3, 6, 6)
    assert r_pca.crs == "EPSG:32610"


def test_pure_terrio_mode_without_legacy_io_packages(tmp_path):
    """Verify HyperCoast reads and exports sensors with legacy C I/O packages blocked."""
    import os
    import subprocess
    import sys

    emit_nc = _make_emit_nc(tmp_path / "EMIT_L2A_RFL_001_pure.nc")
    pace_nc = _make_pace_nc(tmp_path / "PACE_OCI.20240501.L2.OC_AOP.V2_0.nc")
    neon_h5 = _make_neon_h5(tmp_path / "NEON_D17_SOAP_DP3_reflectance.h5")
    prisma_he5 = _make_prisma_he5(tmp_path / "PRS_L2D_STD_20240101.he5")
    tanager_h5 = _make_tanager_h5(tmp_path / "20250101_tanager_basic_radiance.h5")
    aviris_envi = _make_aviris_envi(tmp_path)
    enmap_tif = _make_enmap(tmp_path)
    wyvern_tif = tmp_path / "wyvern_dragonette-001.tif"
    terrio.Raster.from_array(
        np.ones((23, 3, 3), dtype=np.float32) * 0.3,
        (500000.0, 5.0, 0.0, 4100000.0, 0.0, -5.0),
        crs="EPSG:32610",
    ).write(str(wyvern_tif))
    desis_tif = tmp_path / "DESIS-HSI-L2A-SPECTRAL_IMAGE.tif"
    terrio.Raster.from_array(
        np.ones((235, 3, 3), dtype=np.float32) * 1000.0,
        (500000.0, 30.0, 0.0, 4100000.0, 0.0, -30.0),
        crs="EPSG:32610",
    ).write(str(desis_tif))

    script = f"""
import sys
BLOCKED = {{"h5py", "h5netcdf", "netCDF4", "rasterio", "rioxarray", "s3fs", "fsspec"}}
class _Blocker:
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".")[0] in BLOCKED:
            raise ModuleNotFoundError(f"Blocked legacy package: {{fullname}}")
        return None
sys.meta_path.insert(0, _Blocker())

from hypercoast.emit import read_emit, emit_to_image, emit_to_netcdf
from hypercoast.pace import read_pace, pace_to_image
from hypercoast.neon import read_neon, list_neon_datasets, neon_to_image
from hypercoast.prisma import read_prisma, prisma_to_image
from hypercoast.tanager import read_tanager, tanager_to_image
from hypercoast.aviris import read_aviris, aviris_to_image
from hypercoast.enmap import read_enmap, enmap_to_image
from hypercoast.desis import read_desis, desis_to_image
from hypercoast.wyvern import read_wyvern, wyvern_to_image
from hypercoast.registry import get_io_backend

assert get_io_backend() == "terrio"
assert read_emit({str(emit_nc)!r})["reflectance"].shape == (2, 3, 3)
assert emit_to_image({str(emit_nc)!r}, wavelengths=[650, 550, 450], output={str(tmp_path / 'p_emit.tif')!r})
emit_to_netcdf({str(emit_nc)!r}, {str(tmp_path / 'p_emit.nc')!r})
assert read_pace({str(pace_nc)!r})["Rrs"].shape == (4, 4, 3)
assert pace_to_image({str(pace_nc)!r}, wavelengths=[443, 555], output={str(tmp_path / 'p_pace.tif')!r})
assert read_neon({str(neon_h5)!r})["reflectance"].shape == (2, 2, 3)
list_neon_datasets({str(neon_h5)!r})
assert neon_to_image({str(neon_h5)!r}, wavelengths=[440, 550], output={str(tmp_path / 'p_neon.tif')!r})
assert read_prisma({str(prisma_he5)!r})["reflectance"].shape == (3, 3, 4)
assert prisma_to_image({str(prisma_he5)!r}, wavelengths=[450, 650], output={str(tmp_path / 'p_prisma.tif')!r})
assert read_tanager({str(tanager_h5)!r})["toa_radiance"].shape == (6, 4, 4)
assert tanager_to_image({str(tanager_h5)!r}, wavelengths=[450, 550], output={str(tmp_path / 'p_tanager.tif')!r})
assert read_aviris({str(aviris_envi)!r})["reflectance"].shape == (3, 4, 3)
assert aviris_to_image({str(aviris_envi)!r}, wavelengths=[450, 550], output={str(tmp_path / 'p_aviris.tif')!r})
assert read_enmap({str(enmap_tif)!r})["reflectance"].shape == (3, 4, 3)
assert enmap_to_image({str(enmap_tif)!r}, output={str(tmp_path / 'p_enmap.tif')!r})
assert read_desis({str(desis_tif)!r})["reflectance"].shape == (3, 3, 235)
assert desis_to_image({str(desis_tif)!r}, wavelengths=[900, 650, 525], output={str(tmp_path / 'p_desis.tif')!r})
assert read_wyvern({str(wyvern_tif)!r})["reflectance"].shape == (3, 3, 23)
assert wyvern_to_image({str(wyvern_tif)!r}, wavelengths=[799, 679, 570], output={str(tmp_path / 'p_wyvern.tif')!r})
print("PURE_TERRIO_OK")
"""
    child_env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("HYPERCOAST_IO_BACKEND", "HYPERCOAST_BACKEND")
    }
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
        env=child_env,
    )
    assert (
        proc.returncode == 0
    ), f"Pure terrio test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "PURE_TERRIO_OK" in proc.stdout


def test_review_regressions(tmp_path, monkeypatch):
    """Regression checks for spatial subset transforms, option handling, and fallbacks."""
    import io
    import sys
    import warnings

    from affine import Affine
    from terrio import hyperspectral as hs

    from hypercoast.common import open_dataset
    from hypercoast.io_backend import (
        export_to_image,
        write_array_with_terrio,
        write_dataset_netcdf_terrio,
    )
    from hypercoast.pace import pace_chla_to_image

    # 1. Spatial subset transform reflects sliced origin and strided resolution
    wyv = tmp_path / "wyvern_dragonette-001_sub.tif"
    terrio.Raster.from_array(
        np.ones((23, 6, 6), dtype=np.float32),
        (500000.0, 5.0, 0.0, 4100000.0, 0.0, -5.0),
        crs="EPSG:32610",
    ).write(str(wyv))
    ds = read_wyvern(wyv, backend="terrio")
    cropped = ds.isel(y=slice(2, 6), x=slice(1, 5))
    assert get_transform(cropped) == Affine(5.0, 0.0, 500005.0, 0.0, -5.0, 4099990.0)
    strided = ds.isel(y=slice(0, 6, 2), x=slice(0, 6, 2))
    assert get_transform(strided) == Affine(10.0, 0.0, 499997.5, 0.0, -10.0, 4100002.5)

    # 2. Multi-var / extra-coord Dataset is rejected instead of silently truncated
    with pytest.raises(ValueError, match="cannot preserve additional coordinates"):
        write_dataset_netcdf_terrio(ds, tmp_path / "incomplete.nc")

    # 3. emit_to_netcdf preserves existing output and cleans temp files when write fails
    emit_src = _make_emit_nc(tmp_path / "emit_atomic_src.nc")
    out_dir = tmp_path / "atomic_out"
    out_dir.mkdir()
    existing_nc = out_dir / "keep.nc"
    existing_nc.write_bytes(b"existing-data")

    def _fail_partial_write(cube, target_path, *args, **kwargs):
        Path(target_path).write_bytes(b"partial-corrupt")
        raise RuntimeError("simulated disk full")

    monkeypatch.setattr(hs, "to_netcdf", _fail_partial_write)
    with pytest.raises(RuntimeError, match="simulated disk full"):
        emit_to_netcdf(str(emit_src), str(existing_nc), backend="terrio")
    assert existing_nc.read_bytes() == b"existing-data"
    assert [p.name for p in out_dir.glob("*.nc")] == ["keep.nc"]
    monkeypatch.undo()

    # 4. Explicit terrio rejects storage_options and file-like objects in read_aviris
    with pytest.raises(ValueError, match="storage_options"):
        read_aviris(
            "https://example.com/a.nc",
            storage_options={"anon": True},
            backend="terrio",
        )
    with pytest.raises(ValueError, match="File-like"):
        read_aviris(io.BytesIO(b""), backend="terrio")

    # 5. open_dataset re-raises ValueError when explicit engine is supplied
    with pytest.raises(ValueError):
        open_dataset(str(tmp_path / "nope.zarr"), engine="nonexistent_engine")

    # 6. write_array_with_terrio warns on unsupported kwargs
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        write_array_with_terrio(
            ds["reflectance"].isel(wavelength=[0, 1, 2]),
            tmp_path / "warn_test.tif",
            tiled=True,
        )
    assert any("unsupported keyword arguments" in str(w.message) for w in caught)

    # 7. read_pace_chla honors preprocess callback and pace_chla_to_image accepts dtype
    fp = tmp_path / "PACE_OCI.20240501.L3m.DAY.CHL.chlor_a.4km.nc"
    xr.Dataset(
        {
            "chlor_a": (
                ("lat", "lon"),
                np.ones((2, 2), dtype=np.float32),
                {"units": "mg m^-3"},
            )
        },
        coords={"lat": [30.0, 29.0], "lon": [-90.0, -89.0]},
    ).to_netcdf(fp)
    chla = read_pace_chla(
        [str(fp)],
        backend="terrio",
        preprocess=lambda d: d.assign(chlor_a=d["chlor_a"] * 10.0),
    )
    np.testing.assert_allclose(chla.values, np.ones((2, 2, 1), dtype=np.float32))
    out_chla = tmp_path / "chla.tif"
    pace_chla_to_image(chla, output=str(out_chla), dtype="float64", backend="terrio")
    assert out_chla.exists()

    # 8. Wyvern 5-band subset without wavelengths gets numbered-band fallback [1..5]
    wyv5 = tmp_path / "wyvern_subset_5band.tif"
    terrio.Raster.from_array(
        np.ones((5, 3, 3), dtype=np.float32),
        (500000.0, 5.0, 0.0, 4100000.0, 0.0, -5.0),
        crs="EPSG:32610",
    ).write(str(wyv5))
    ds5 = read_wyvern(wyv5, backend="terrio")
    assert ds5.coords["wavelength"].values.tolist() == [1, 2, 3, 4, 5]
    spec5 = extract_wyvern(ds5, lat=37.046, lon=-123.0)
    assert spec5.sizes["wavelength"] == 5

    # 9. open_dataset does not retry with terrio when legacy backend is active
    called_engines = []

    def _fake_open_dataset(path, engine=None, chunks=None, **kwargs):
        called_engines.append(engine)
        raise ValueError("simulated failure")

    set_io_backend("legacy")
    try:
        monkeypatch.setattr(xr, "open_dataset", _fake_open_dataset)
        with pytest.raises(ValueError, match="simulated failure"):
            open_dataset(str(tmp_path / "dummy.nc"))
    finally:
        monkeypatch.undo()
        set_io_backend("terrio")
    assert "terrio" not in called_engines
    assert called_engines == [None, "h5netcdf"]

    # 10. Sliced legacy corner-anchored dataset keeps exact corner origin on terrio export
    envi_path = _make_aviris_envi(tmp_path)
    import rasterio

    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="FALSE"):
        ds_legacy_aviris = read_aviris(envi_path, backend="legacy")
    sliced_legacy = ds_legacy_aviris.isel(x=slice(2, 5), y=slice(1, 4))
    t_orig = get_transform(ds_legacy_aviris)
    t_sliced = get_transform(sliced_legacy)
    assert t_sliced == Affine(
        t_orig.a, 0.0, t_orig.c + 2 * t_orig.a, 0.0, t_orig.e, t_orig.f + 1 * t_orig.e
    )
    sliced_tif = tmp_path / "sliced_legacy_aviris.tif"
    export_to_image(
        sliced_legacy["reflectance"].isel(wavelength=0),
        output=str(sliced_tif),
        backend="terrio",
    )
    r_sliced = terrio.open_raster(str(sliced_tif))
    assert r_sliced.transform == (
        t_orig.c + 2 * t_orig.a,
        t_orig.a,
        0.0,
        t_orig.f + 1 * t_orig.e,
        0.0,
        t_orig.e,
    )

    # 11. Explicit transform governs y-flip in write_array_with_terrio
    arr_asc = xr.DataArray(
        np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
        dims=("y", "x"),
        coords={"y": [10.0, 20.0], "x": [100.0, 110.0]},
    )
    explicit_north_up = Affine(10.0, 0.0, 95.0, 0.0, -10.0, 25.0)
    out_nu = tmp_path / "explicit_north_up.tif"
    write_array_with_terrio(arr_asc, out_nu, transform=explicit_north_up)
    r_nu = terrio.open_raster(str(out_nu))
    np.testing.assert_allclose(r_nu.read()[0], np.array([[1.0, 2.0], [3.0, 4.0]]))
    assert r_nu.transform == (95.0, 10.0, 0.0, 25.0, 0.0, -10.0)

    explicit_south_up = Affine(10.0, 0.0, 95.0, 0.0, 10.0, 5.0)
    out_su = tmp_path / "explicit_south_up.tif"
    write_array_with_terrio(arr_asc, out_su, transform=explicit_south_up)
    r_su = terrio.open_raster(str(out_su))
    np.testing.assert_allclose(r_su.read()[0], np.array([[3.0, 4.0], [1.0, 2.0]]))
    assert r_su.transform == (95.0, 10.0, 0.0, 25.0, 0.0, -10.0)

    # 12. QGIS grouped fallback loaders probe and read PACE/EMIT groups via terrio
    qgis_root = str(Path(__file__).resolve().parents[1] / "qgis_plugin")
    if qgis_root not in sys.path:
        sys.path.insert(0, qgis_root)
    from hypercoast_qgis.hyperspectral_provider import HyperspectralDataset

    pace_src = _make_pace_nc(tmp_path / "pace_qgis_fallback.nc")
    q_emit = HyperspectralDataset(str(emit_src), data_type="EMIT")
    assert (
        q_emit._select_group_engine(
            str(emit_src), ["location", "sensor_band_parameters"]
        )
        == "terrio"
    )
    assert q_emit._load_emit_fallback() is True
    assert q_emit.wavelengths is not None and len(q_emit.wavelengths) == 3

    q_pace = HyperspectralDataset(str(pace_src), data_type="PACE")
    assert (
        q_pace._select_group_engine(
            str(pace_src),
            ["navigation_data", "geophysical_data", "sensor_band_parameters"],
        )
        == "terrio"
    )
    assert q_pace._load_pace_fallback() is True
    assert q_pace.wavelengths is not None and len(q_pace.wavelengths) == 3
