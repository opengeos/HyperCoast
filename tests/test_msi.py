# SPDX-FileCopyrightText: 2026 Bingqing Liu
#
# SPDX-License-Identifier: MIT

"""Tests for the Copernicus Sentinel-2 MSI downloader."""

from unittest.mock import MagicMock, Mock
from zipfile import ZipFile

import pytest

from hypercoast import download_msi
from hypercoast import msi

SCENE = "S2A_MSIL1C_20240928T163051_N0511_R083_T15RYP_20240928T200938"
PRODUCT = "f493009b-cce9-4e9c-ab01-5bde4037344f"


def test_download_resolves_exact_scene(monkeypatch, tmp_path):
    catalogue = Mock()
    catalogue.json.return_value = {
        "value": [{"Name": f"{SCENE}.SAFE", "Id": PRODUCT}]
    }
    get = Mock(return_value=catalogue)
    monkeypatch.setattr(msi.requests, "get", get)

    def save_archive(url, token, path):
        assert url.endswith(f"({PRODUCT})/$value")
        assert token == "test-token"
        with ZipFile(path, "w") as zipped:
            zipped.writestr(f"{SCENE}.SAFE/manifest.safe", "<manifest/>")

    monkeypatch.setattr(msi, "_download_archive", save_archive)
    directory = download_msi(SCENE, tmp_path, access_token="test-token")
    assert directory.name == f"{SCENE}.SAFE"
    assert (directory / "manifest.safe").is_file()
    assert get.call_args.kwargs["params"]["$filter"] == f"Name eq '{SCENE}.SAFE'"
    # The second call does not require a token and makes no catalogue request.
    assert download_msi(f"{SCENE}.SAFE", tmp_path) == directory
    get.assert_called_once()


def test_invalid_scene_is_not_queried(monkeypatch, tmp_path):
    get = Mock()
    monkeypatch.setattr(msi.requests, "get", get)
    with pytest.raises(ValueError, match="Level-1C"):
        download_msi("../" + SCENE, tmp_path)
    get.assert_not_called()


def test_archive_cannot_escape_staging(tmp_path):
    archive = tmp_path / "unsafe.zip"
    with ZipFile(archive, "w") as zipped:
        zipped.writestr(f"{SCENE}.SAFE/../not-a-product", "bad")
    with pytest.raises(ValueError, match="Unexpected path"):
        msi._extract_safe(archive, tmp_path, f"{SCENE}.SAFE")
    assert not (tmp_path / "not-a-product").exists()


def test_bearer_token_is_not_sent_to_unexpected_host(monkeypatch, tmp_path):
    redirect = MagicMock()
    redirect.__enter__.return_value = redirect
    redirect.is_redirect = True
    redirect.headers = {"Location": "https://untrusted.example/archive"}
    get = Mock(return_value=redirect)
    monkeypatch.setattr(msi.requests, "get", get)
    with pytest.raises(ValueError, match="Unexpected Copernicus download redirect"):
        msi._download_archive(msi._DOWNLOAD, "test-token", tmp_path / "archive.zip")
    get.assert_called_once()
