# SPDX-FileCopyrightText: 2026 Qiusheng Wu <giswqs@gmail.com>
# SPDX-FileCopyrightText: 2026 Bingqing Liu
# SPDX-License-Identifier: MIT

"""Public EMIT API and model cache tests."""

import hashlib
import io
from urllib.error import HTTPError, URLError
from zipfile import ZipFile

import pytest

import hypercoast
from hypercoast import emit_water_quality
from hypercoast._emit_inference import assets


@pytest.mark.parametrize(
    ("name", "product"),
    [
        ("predict_emit_water_quality", None),
        ("predict_emit_chla", "chla"),
        ("predict_emit_tss", "tss"),
        ("predict_emit_acdom", "acdom"),
    ],
)
def test_public_prediction_functions(monkeypatch, name, product):
    def fake(l2w, *, output_dir, product=None):
        return l2w, output_dir, product

    monkeypatch.setattr(emit_water_quality, "_predict", fake)
    function = getattr(hypercoast, name)
    assert function is getattr(emit_water_quality, name)
    assert function("scene_L2W.nc") == ("scene_L2W.nc", None, product)
    assert function("scene_L2W.nc", output_dir="out") == (
        "scene_L2W.nc",
        "out",
        product,
    )
    with pytest.raises(TypeError):
        function("scene_L2W.nc", "out")


def test_cache_reuse_and_repair(tmp_path, monkeypatch):
    payload = b"example"
    name = "TSS/scaler.pt"
    mem = io.BytesIO()
    with ZipFile(mem, "w") as z:
        z.writestr(name, payload)
    bundle = mem.getvalue()
    calls = []

    def fetch(url, limit):
        calls.append(url)
        return bundle

    monkeypatch.setenv("HYPERCOAST_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(assets, "_HASHES", {name: hashlib.sha256(payload).hexdigest()})
    monkeypatch.setattr(assets, "_ARCHIVE_HASH", hashlib.sha256(bundle).hexdigest())
    monkeypatch.setattr(assets, "_get", fetch)
    path = assets.get_artifacts() / name
    assert path.read_bytes() == payload
    assets.get_artifacts()
    assert len(calls) == 1
    path.write_bytes(b"changed")
    assets.get_artifacts()
    assert path.read_bytes() == payload
    assert len(calls) == 2


def test_unpublished_release_uses_pinned_source(tmp_path, monkeypatch):
    payload = b"example"
    name = "TSS/scaler.pt"

    def fetch(url, limit):
        if url == assets._RELEASE:
            raise HTTPError(url, 404, "not found", None, None)
        assert url == assets._SOURCE + name
        return payload

    monkeypatch.setenv("HYPERCOAST_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(assets, "_HASHES", {name: hashlib.sha256(payload).hexdigest()})
    monkeypatch.setattr(assets, "_get", fetch)
    assert (assets.get_artifacts() / name).read_bytes() == payload


def test_bad_archive_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setenv("HYPERCOAST_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(assets, "_get", lambda url, limit: b"unexpected")
    with pytest.raises(RuntimeError, match="archive checksum"):
        assets.get_artifacts()
    assert not list(tmp_path.iterdir())


def test_offline_download_gives_clear_error(tmp_path, monkeypatch):
    """A network failure names the cache directory instead of a raw URLError."""

    def offline(url, limit):
        raise URLError("no network")

    monkeypatch.setenv("HYPERCOAST_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(assets, "_get", offline)
    with pytest.raises(RuntimeError, match="HYPERCOAST_CACHE_DIR"):
        assets.get_artifacts()


def test_chla_prediction_end_to_end(tmp_path, monkeypatch):
    """The worker runs on a synthetic L2W and masks invalid pixels."""
    torch = pytest.importorskip("torch")
    nc = pytest.importorskip("netCDF4")
    np = pytest.importorskip("numpy")
    from hypercoast._emit_inference import inference_runtime as runtime

    torch.manual_seed(0)
    bands = runtime.PRODUCT_BANDS["chla"]
    model = runtime._build_model(
        input_dim=len(bands),
        encoder_hidden_dims=[128, 64, 32],
        decoder_hidden_dims=[32, 64, 128],
        use_softplus_output=True,
        device=torch.device("cpu"),
    )
    model_dir = tmp_path / "models"
    (model_dir / "Chl-a").mkdir(parents=True)
    torch.save(model.state_dict(), model_dir / "Chl-a" / "best_model_minloss.pth")
    monkeypatch.setattr(emit_water_quality, "get_artifacts", lambda: model_dir)

    shape = (4, 5)
    rng = np.random.default_rng(0)
    l2w = tmp_path / "scene_L2W.nc"
    with nc.Dataset(l2w, "w") as ds:
        ds.createDimension("y", shape[0])
        ds.createDimension("x", shape[1])
        lat, lon = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), indexing="ij")
        ds.createVariable("lat", "f4", ("y", "x"))[:] = 30 + lat * 0.01
        ds.createVariable("lon", "f4", ("y", "x"))[:] = -90 + lon * 0.01
        for band in bands:
            values = rng.uniform(0.001, 0.002, shape)
            if band == 559:
                values += 0.01  # Rrs(440) <= Rrs(559) keeps the pixel valid
            if band == 440:
                values[0, 0] = 0.5  # Rrs(440) > Rrs(559) masks this pixel
                values[0, 1] = np.nan
            ds.createVariable(f"Rrs_{band}", "f4", ("y", "x"))[:] = values

    out = tmp_path / "out"
    chla = hypercoast.predict_emit_chla(str(l2w), output_dir=str(out))
    assert chla.shape == shape
    assert {"lat", "lon"} <= set(chla.coords)
    assert np.isnan(chla.values[0, :2]).all()
    assert np.isfinite(chla.values.ravel()[2:]).all()
    assert (out / "predictions.nc").is_file()
    assert (out / "predictions.npz").is_file()


def test_existing_output_dir_is_kept(tmp_path, monkeypatch):
    """An existing output_dir raises FileExistsError and is left untouched."""
    pytest.importorskip("netCDF4")
    import netCDF4 as nc

    l2w = tmp_path / "scene_L2W.nc"
    with nc.Dataset(l2w, "w") as ds:
        ds.createDimension("y", 1)
        ds.createDimension("x", 1)
        for name in ("lat", "lon", "Rrs_440"):
            ds.createVariable(name, "f4", ("y", "x"))[:] = 0.0
    out = tmp_path / "out"
    out.mkdir()
    (out / "keep.txt").write_text("keep")
    monkeypatch.setattr(emit_water_quality, "find_spec", lambda name: object())
    monkeypatch.setattr(emit_water_quality, "get_artifacts", lambda: tmp_path)
    with pytest.raises(FileExistsError):
        emit_water_quality.predict_emit_chla(str(l2w), output_dir=str(out))
    assert (out / "keep.txt").read_text() == "keep"
