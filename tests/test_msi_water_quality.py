import hashlib
import io
import os
import pickle
from urllib.error import URLError

import numpy as np
import pytest

from hypercoast import predict_msi_acdom, predict_msi_chla, predict_msi_tss
from hypercoast._msi_inference import assets


@pytest.mark.parametrize(
    "predict", [predict_msi_chla, predict_msi_tss, predict_msi_acdom]
)
def test_msi_functions_reject_missing_input(tmp_path, predict):
    with pytest.raises(FileNotFoundError):
        predict(tmp_path / "scene_L2W.nc")


def test_msi_rejects_l2r_before_downloading_models(tmp_path, monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("an invalid input must not fetch any model files")

    monkeypatch.setattr(assets, "urlopen", unexpected)
    l2r = tmp_path / "scene_L2R.nc"
    l2r.touch()
    with pytest.raises(ValueError, match="L2W"):
        predict_msi_chla(l2r)


def test_verified_msi_model_is_reused_without_network(tmp_path, monkeypatch):
    artifact = "Chl-a/best_model_minloss.pth"
    payload = b"mock immutable model"
    monkeypatch.setitem(assets._HASHES, artifact, hashlib.sha256(payload).hexdigest())
    calls = []

    def fetch(url, timeout):
        calls.append(url)
        return io.BytesIO(payload)

    monkeypatch.setattr(assets, "urlopen", fetch)
    first = assets.get_asset(artifact, tmp_path)
    assert assets.get_asset(artifact, tmp_path).read_bytes() == payload
    assert first.parent.parent.name == assets.MODEL_VERSION
    assert len(calls) == 1


def test_msi_refuses_asset_with_wrong_hash(tmp_path, monkeypatch):
    artifact = "TSS/scaler.pt"
    monkeypatch.setattr(
        assets, "urlopen", lambda *args, **kwargs: io.BytesIO(b"corrupt")
    )
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        assets.get_asset(artifact, tmp_path)
    assert not (tmp_path / assets.MODEL_VERSION / artifact).exists()


def test_msi_refreshes_corrupt_cache(tmp_path, monkeypatch):
    artifact = "aCDOM440/scaler.pt"
    payload = b"correct file"
    monkeypatch.setitem(assets._HASHES, artifact, hashlib.sha256(payload).hexdigest())
    monkeypatch.setattr(assets, "urlopen", lambda *args, **kwargs: io.BytesIO(payload))
    cache = tmp_path / assets.MODEL_VERSION / artifact
    cache.parent.mkdir(parents=True)
    cache.write_bytes(b"damaged file")
    assert assets.get_asset(artifact, tmp_path).read_bytes() == payload


def test_msi_asset_download_handles_short_reads_and_network_error(
    tmp_path, monkeypatch
):
    artifact = "Chl-a/best_model_minloss.pth"
    payload = b"chunked-artifact-payload"
    monkeypatch.setitem(assets._HASHES, artifact, hashlib.sha256(payload).hexdigest())

    class _ShortReader:
        def __init__(self, data):
            self._buf = io.BytesIO(data)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self, size=-1):
            return self._buf.read(3)

    monkeypatch.setattr(
        assets, "urlopen", lambda *args, **kwargs: _ShortReader(payload)
    )
    assert assets.get_asset(artifact, tmp_path).read_bytes() == payload

    def fail_download(*args, **kwargs):
        raise URLError("offline")

    monkeypatch.setattr(assets, "urlopen", fail_download)
    with pytest.raises(RuntimeError, match="Could not download MSI model artifact"):
        assets.get_asset("TSS/scaler.pt", tmp_path)


def test_log_scaler_shift_min_inverse_roundtrip():
    torch = pytest.importorskip("torch")
    from hypercoast._msi_inference.preprocess import LogScaler

    x = torch.tensor([[-2.5], [0.0], [3.25]], dtype=torch.float32)
    scaler = LogScaler(shift_min=True)
    transformed = scaler.fit_transform(x)
    recovered = scaler.inverse_transform(transformed)
    assert torch.allclose(recovered, x, atol=1e-5)


def test_moe_vae_eval_single_row_batch():
    torch = pytest.importorskip("torch")
    from hypercoast._msi_inference.moe_model import MoE_VAE

    torch.manual_seed(0)
    model = MoE_VAE(
        input_dim=6,
        output_dim=1,
        latent_dim=8,
        encoder_hidden_dims=[16],
        decoder_hidden_dims=[16],
        num_experts=4,
        k=2,
        noisy_gating=True,
    )
    model.eval()
    with torch.no_grad():
        out = model(torch.ones((1, 6), dtype=torch.float32))
    pred = out["pred_y"]
    assert pred.shape == (1, 1)
    assert torch.isfinite(pred).all()
    assert pred.abs().sum().item() > 0


def test_scaler_unpickler_rejects_disallowed_globals():
    pytest.importorskip("torch")
    from hypercoast._msi_inference.predict import _ScalerUnpickler

    class _Bad:
        def __reduce__(self):
            return (os.getenv, ("HOME",))

    payload = pickle.dumps(_Bad())
    with pytest.raises(pickle.UnpicklingError, match="Unexpected MSI scaler type"):
        _ScalerUnpickler(io.BytesIO(payload)).load()


def test_msi_preprocess_masks_netcdf_fill_values_and_keeps_band_count(tmp_path):
    pytest.importorskip("torch")
    netcdf4 = pytest.importorskip("netCDF4")
    from hypercoast._msi_inference.model_inference import (
        preprocess_emit_data_minmax,
        preprocess_emit_data_Robust,
    )
    from hypercoast._msi_inference.preprocess import RobustMinMaxScaler

    nc_path = tmp_path / "synthetic_L2W.nc"
    with netcdf4.Dataset(nc_path, "w") as ds:
        ds.createDimension("y", 2)
        ds.createDimension("x", 2)
        lat = ds.createVariable("lat", "f4", ("y", "x"))
        lon = ds.createVariable("lon", "f4", ("y", "x"))
        lat[:] = np.array([[29.0, 29.0], [29.1, 29.1]], dtype=np.float32)
        lon[:] = np.array([[-90.0, -89.9], [-90.0, -89.9]], dtype=np.float32)

        for wave, val in [
            (443, 0.01),
            (492, 0.02),
            (560, 0.03),
            (665, 0.015),
            (704, 0.005),
        ]:
            var = ds.createVariable(
                f"Rrs_{wave}", "f4", ("y", "x"), fill_value=np.float32(-9999.0)
            )
            arr = np.full((2, 2), val, dtype=np.float32)
            arr[0, 0] = -9999.0  # masked pixel with finite fill value
            var[:] = arr

    # Request 6 bands where 740 is missing -> falls back to nearest (704) and preserves 6 slots.
    bands = np.array([443, 492, 560, 665, 704, 740])
    _, rrs_mm, mask_mm, _, _ = preprocess_emit_data_minmax(
        nc_path=str(nc_path),
        full_band_wavelengths=bands,
        use_spectral_mask=False,
    )
    assert rrs_mm.shape == (2, 2, 6)
    assert not mask_mm[0, 0]
    assert int(mask_mm.sum()) == 3
    assert np.isnan(rrs_mm[0, 0]).all()

    import torch

    scaler = RobustMinMaxScaler()
    scaler.fit(torch.tensor([[0.01, 0.02, 0.03, 0.015, 0.005, 0.005]] * 4))
    _, rrs_rb, mask_rb, _, _ = preprocess_emit_data_Robust(
        nc_path=str(nc_path),
        scaler_Rrs=scaler,
        full_band_wavelengths=bands,
        use_spectral_mask=False,
    )
    assert rrs_rb.shape == (2, 2, 6)
    assert not mask_rb[0, 0]
    assert int(mask_rb.sum()) == 3
    assert np.isnan(rrs_rb[0, 0]).all()


def test_eval_singletons_do_not_activate_dummy_experts_or_advance_rng():
    import torch

    from hypercoast._msi_inference.moe_model import MoE_VAE

    class TestExpert(torch.nn.Module):
        def __init__(self, constant):
            super().__init__()
            self.constant = constant
            self.calls = 0

        def forward(self, x):
            self.calls += 1
            torch.randn_like(x)
            return {"pred_y": x.new_full((x.shape[0], 1), self.constant)}

    model = MoE_VAE(
        input_dim=2,
        output_dim=1,
        latent_dim=2,
        encoder_hidden_dims=[2],
        decoder_hidden_dims=[2],
        num_experts=3,
        k=2,
    ).eval()
    model.experts = torch.nn.ModuleList(
        [TestExpert(3.0), TestExpert(40.0), TestExpert(8.0)]
    )
    model.noisy_top_k_gating = lambda x, train: (
        x.new_tensor([[0.6, 0.0, 0.4]]),
        x.new_tensor([1.0, 0.0, 1.0]),
    )
    rng_before = torch.get_rng_state()
    with torch.no_grad():
        prediction = model(torch.tensor([[2.0, 3.0]]))["pred_y"]
    torch.testing.assert_close(prediction, torch.tensor([[5.0]]))
    assert [expert.calls for expert in model.experts] == [1, 0, 1]
    assert torch.equal(torch.get_rng_state(), rng_before)
