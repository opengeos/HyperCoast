import hashlib
import io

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
