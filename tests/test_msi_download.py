# SPDX-FileCopyrightText: 2026 Bingqing Liu
#
# SPDX-License-Identifier: MIT

import io
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from hypercoast import download_msi_l2a, msi_download

PRODUCT = "S2A_MSIL2A_20241006T191251_N0511_R056_T10TCL_20241007T004150.SAFE"


class Download:
    is_redirect = False

    def __init__(self, data):
        self.data = data

    def raise_for_status(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def iter_content(self, **_):
        yield self.data


@pytest.mark.parametrize("bad_zip", [False, True])
def test_copernicus_l2a(tmp_path, monkeypatch, bad_zip):
    binary = io.BytesIO()
    with ZipFile(binary, "w") as archive:
        member = "../bad.xml" if bad_zip else f"{PRODUCT}/MTD_MSIL2A.xml"
        archive.writestr(member, "<product/>")
    calls = []

    def get(url, **kwargs):
        calls.append(url)
        if url == msi_download.CATALOGUE:
            assert kwargs["params"]["$filter"] == f"Name eq '{PRODUCT}'"
            assert "headers" not in kwargs
            return SimpleNamespace(
                raise_for_status=lambda: None,
                json=lambda: {
                    "value": [
                        {
                            "Id": "845b00bd-a364-4597-afbe-361fd7450d29",
                            "Name": PRODUCT,
                            "Online": True,
                        }
                    ]
                },
            )
        if url.startswith("https://download.dataspace.copernicus.eu/"):
            assert kwargs["headers"]["Authorization"] == "Bearer test-token"
            return Redirect()
        assert url == "https://archive.example.test/signed"
        assert kwargs["headers"] == {}
        return Download(binary.getvalue())

    class Redirect(Download):
        is_redirect = True
        headers = {"Location": "https://archive.example.test/signed"}

        def __init__(self):
            super().__init__(b"")

    monkeypatch.setattr(msi_download.requests, "get", get)
    if bad_zip:
        with pytest.raises(ValueError, match="Unexpected path"):
            download_msi_l2a(PRODUCT, tmp_path, access_token="test-token")
        assert not list(tmp_path.iterdir())
    else:
        result = download_msi_l2a(PRODUCT, tmp_path, access_token="test-token")
        assert (result / "MTD_MSIL2A.xml").is_file()
        assert download_msi_l2a(PRODUCT, tmp_path) == result
    assert len(calls) == 3


def test_rejects_l1c(tmp_path):
    with pytest.raises(ValueError, match="Level-2A"):
        download_msi_l2a(PRODUCT.replace("MSIL2A", "MSIL1C"), tmp_path)


def test_non_zip_response(tmp_path, monkeypatch):
    """Report a clear error when the download is not a ZIP archive."""

    def get(url, **kwargs):
        if url == msi_download.CATALOGUE:
            return SimpleNamespace(
                raise_for_status=lambda: None,
                json=lambda: {
                    "value": [
                        {
                            "Id": "845b00bd-a364-4597-afbe-361fd7450d29",
                            "Name": PRODUCT,
                        }
                    ]
                },
            )
        return Download(b"<html>error</html>")

    monkeypatch.setattr(msi_download.requests, "get", get)
    with pytest.raises(ValueError, match="ZIP archive"):
        download_msi_l2a(PRODUCT, tmp_path, access_token="test-token")
    assert not list(tmp_path.iterdir())
