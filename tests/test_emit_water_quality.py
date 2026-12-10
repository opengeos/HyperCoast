# SPDX-FileCopyrightText: 2026 Qiusheng Wu <giswqs@gmail.com>
# SPDX-FileCopyrightText: 2026 Bingqing Liu
# SPDX-License-Identifier: MIT

"""Public EMIT API and model cache tests."""

import hashlib
import io
from urllib.error import HTTPError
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
