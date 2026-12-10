# SPDX-FileCopyrightText: 2026 Bingqing Liu
#
# SPDX-License-Identifier: MIT

"""Tests for the Copernicus Sentinel-2 MSI downloader."""

from unittest.mock import MagicMock, Mock
from zipfile import ZipFile

import pytest

from hypercoast import download_msi, msi

SCENE = "S2A_MSIL1C_20240928T163051_N0511_R083_T15RYP_20240928T200938"
PRODUCT = "f493009b-cce9-4e9c-ab01-5bde4037344f"


def test_download_resolves_exact_scene(monkeypatch, tmp_path):
    catalogue = Mock()
    catalogue.json.return_value = {"value": [{"Name": f"{SCENE}.SAFE", "Id": PRODUCT}]}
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


def _response(status, headers, chunks=()):
    """Build a mocked streaming response usable as a context manager.

    Args:
        status: HTTP status code.
        headers: Response headers.
        chunks: Body chunks returned by iter_content.

    Returns:
        A MagicMock that mimics a requests.Response.
    """
    response = MagicMock()
    response.__enter__.return_value = response
    response.status_code = status
    response.is_redirect = status in (301, 302, 303, 307, 308)
    response.headers = headers
    response.iter_content.return_value = list(chunks)
    return response


def test_download_follows_trusted_redirect_and_saves_bytes(monkeypatch, tmp_path):
    redirect = _response(302, {"Location": "/odata/v1/Products(x)/$zip"})
    body = _response(200, {"Content-Length": "6"}, [b"abc", b"def"])
    get = Mock(side_effect=[redirect, body])
    monkeypatch.setattr(msi.requests, "get", get)
    archive = tmp_path / "archive.zip"
    msi._download_archive(f"{msi._DOWNLOAD}(x)/$value", "test-token", archive)
    assert archive.read_bytes() == b"abcdef"
    assert get.call_count == 2
    assert (
        get.call_args.args[0]
        == "https://download.dataspace.copernicus.eu/odata/v1/Products(x)/$zip"
    )
    for call in get.call_args_list:
        assert call.kwargs["headers"] == {"Authorization": "Bearer test-token"}
        assert call.kwargs["allow_redirects"] is False


def test_truncated_download_is_rejected(monkeypatch, tmp_path):
    body = _response(200, {"Content-Length": "10"}, [b"abc"])
    monkeypatch.setattr(msi.requests, "get", Mock(return_value=body))
    with pytest.raises(ValueError, match="Incomplete Copernicus download"):
        msi._download_archive(msi._DOWNLOAD, "test-token", tmp_path / "a.zip")


def test_corrupt_archive_has_clear_error(tmp_path):
    archive = tmp_path / "bad.zip"
    archive.write_bytes(b"not a zip")
    with pytest.raises(ValueError, match="not a valid zip"):
        msi._extract_safe(archive, tmp_path, f"{SCENE}.SAFE")


def test_incomplete_existing_safe_is_not_overwritten(monkeypatch, tmp_path):
    (tmp_path / f"{SCENE}.SAFE").mkdir()
    get = Mock()
    monkeypatch.setattr(msi.requests, "get", get)
    with pytest.raises(FileExistsError, match="Incomplete SAFE"):
        download_msi(SCENE, tmp_path, access_token="test-token")
    get.assert_not_called()


def test_corrupt_member_payload_has_clear_error(tmp_path):
    archive = tmp_path / "crc.zip"
    payload = b"<manifest-payload/>"
    with ZipFile(archive, "w") as zipped:
        zipped.writestr(f"{SCENE}.SAFE/manifest.safe", payload)
    data = bytearray(archive.read_bytes())
    data[data.index(payload)] ^= 0xFF
    archive.write_bytes(bytes(data))
    with pytest.raises(ValueError, match="not a valid zip"):
        msi._extract_safe(archive, tmp_path / "staging", f"{SCENE}.SAFE")


def test_concurrent_download_of_same_scene_returns_existing(monkeypatch, tmp_path):
    monkeypatch.setattr(msi, "_product_id", lambda name: PRODUCT)

    def save_archive(url, token, path):
        # Another call finishes the same scene while this one downloads.
        finished = tmp_path / f"{SCENE}.SAFE"
        finished.mkdir()
        (finished / "manifest.safe").write_text("<manifest/>")
        with ZipFile(path, "w") as zipped:
            zipped.writestr(f"{SCENE}.SAFE/manifest.safe", "<manifest/>")
            zipped.writestr(f"{SCENE}.SAFE/extra.xml", "<extra/>")

    monkeypatch.setattr(msi, "_download_archive", save_archive)
    directory = download_msi(SCENE, tmp_path, access_token="test-token")
    assert directory == tmp_path / f"{SCENE}.SAFE"
    assert (directory / "manifest.safe").is_file()
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".msi-")]


def test_redirect_without_location_is_rejected(monkeypatch, tmp_path):
    monkeypatch.setattr(msi.requests, "get", Mock(return_value=_response(302, {})))
    with pytest.raises(ValueError, match="no Location header"):
        msi._download_archive(msi._DOWNLOAD, "test-token", tmp_path / "a.zip")
