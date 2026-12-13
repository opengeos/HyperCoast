# SPDX-FileCopyrightText: 2026 Bingqing Liu
#
# SPDX-License-Identifier: MIT

"""PlanetScope order download tests with mocked HTTP."""

from unittest.mock import Mock

import pytest

from hypercoast import planetscope as ps

ORDER = "0f829fb1-1fcc-4c83-896c-0c40f59be510"
SCENE = "20230207_143613_03_241c"
SR = SCENE + "_3B_AnalyticMS_SR_8b.tif"
MASK = SCENE + "_3B_udm2.tif"
TIFF_HEADER = b"II*\0" + b"sample"


class Response:
    def __init__(self, payload=None, status=200, headers=None, body=TIFF_HEADER):
        self.payload = payload
        self.status_code = status
        self.headers = headers or {}
        self.body = body

    def raise_for_status(self):
        if self.status_code >= 400:
            exc = ps.requests.HTTPError(response=self)
            raise exc

    def json(self):
        return self.payload

    def iter_content(self, chunk_size):
        yield self.body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def order():
    return {
        "state": "success",
        "products": [{"item_type": "PSScene", "product_bundle": "analytic_8b_sr_udm2"}],
        "_links": {
            "results": [
                {
                    "delivery": "success",
                    "name": f"{ORDER}/PSScene/{name}",
                    "location": f"https://api.planet.com/compute/ops/download/?token={i}",
                }
                for i, name in enumerate([SR, MASK, SCENE + "_3B_Visual.tif"])
            ]
        },
    }


def test_downloads_sr_and_udm2_without_forwarding_key(monkeypatch, tmp_path):
    replies = [
        Response(order()),
        Response(status=307, headers={"Location": "https://storage.googleapis.com/xx"}),
        Response(headers={"Content-Length": str(len(TIFF_HEADER))}),
        Response(),
    ]
    client = Mock(side_effect=replies)
    monkeypatch.setattr(ps.requests, "get", client)
    paths = ps.download_planetscope_sr(ORDER, tmp_path, api_key="fake-key")
    assert paths[SCENE] == {
        "reflectance": tmp_path / ORDER / SR,
        "udm2": tmp_path / ORDER / MASK,
    }
    assert all(file.read_bytes() == TIFF_HEADER for file in paths[SCENE].values())
    assert client.call_count == 4
    assert client.call_args_list[0].kwargs["auth"] == ("fake-key", "")
    assert all(
        call.kwargs["auth"] is ps._unsigned for call in client.call_args_list[1:]
    )
    assert all(
        call.kwargs["allow_redirects"] is False for call in client.call_args_list
    )
    assert client.call_args_list[2].args[0] == "https://storage.googleapis.com/xx"


def test_incomplete_order_and_wrong_product_do_not_download(monkeypatch, tmp_path):
    info = order()
    info["state"] = "running"
    get = Mock(return_value=Response(info))
    monkeypatch.setattr(ps.requests, "get", get)
    with pytest.raises(RuntimeError, match="existing successful"):
        ps.download_planetscope_sr(ORDER, tmp_path, api_key="fake-key")
    assert get.call_count == 1
    assert not list(tmp_path.iterdir())


def test_preserves_existing_files(monkeypatch, tmp_path):
    get = Mock(return_value=Response(order()))
    monkeypatch.setattr(ps.requests, "get", get)
    dest = tmp_path / ORDER / SR
    dest.parent.mkdir()
    dest.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        ps.download_planetscope_sr(ORDER, tmp_path, api_key="fake-key")
    assert dest.read_bytes() == b"existing"
    assert get.call_count == 1


@pytest.mark.parametrize(
    "asset,exception,match",
    [
        (
            Response(status=302, headers={"Location": "http://untrusted.invalid/"}),
            ValueError,
            "HTTPS",
        ),
        (Response(headers={"Content-Length": "999"}), RuntimeError, "truncated"),
        (Response(headers={"Content-Length": "bogus"}), RuntimeError, "truncated"),
        (Response(body=b"not a tiff"), ValueError, "TIFF"),
        (Response(status=403), RuntimeError, r"\(403\)"),
        (Response(status=302), RuntimeError, "without a location"),
    ],
)
def test_invalid_download_never_publishes(
    monkeypatch, tmp_path, asset, exception, match
):
    get = Mock(side_effect=[Response(order()), asset])
    monkeypatch.setattr(ps.requests, "get", get)
    with pytest.raises(exception, match=match):
        ps.download_planetscope_sr(ORDER, tmp_path, api_key="fake-key")
    assert not list(tmp_path.rglob("*.tif"))
    assert not list(tmp_path.rglob(".planet-*"))


def test_clipped_scene_does_not_use_unclipped_mask(monkeypatch, tmp_path):
    info = order()
    info["_links"]["results"][0][
        "name"
    ] = f"{ORDER}/PSScene/{SCENE}_3B_AnalyticMS_SR_8b_clip.tif"
    get = Mock(return_value=Response(info))
    monkeypatch.setattr(ps.requests, "get", get)
    with pytest.raises(ValueError, match="matching UDM2"):
        ps.download_planetscope_sr(ORDER, tmp_path, api_key="fake-key")
    assert get.call_count == 1


def test_rejects_four_band_order_before_downloading(monkeypatch, tmp_path):
    info = order()
    info["products"][0]["product_bundle"] = "analytic_sr_udm2"
    sr4 = SCENE + "_3B_AnalyticMS_SR.tif"
    info["_links"]["results"][0]["name"] = f"{ORDER}/PSScene/{sr4}"
    get = Mock(return_value=Response(info))
    monkeypatch.setattr(ps.requests, "get", get)
    with pytest.raises(ValueError, match="analytic_8b_sr_udm2"):
        ps.download_planetscope_sr(ORDER, tmp_path, api_key="fake-key")
    assert get.call_count == 1
    assert not list(tmp_path.iterdir())


def _zip(path):
    from zipfile import ZipFile

    with ZipFile(path, "w") as archive:
        archive.writestr(f"PSScene/{SR}", TIFF_HEADER)
        archive.writestr(f"PSScene/{SCENE}_3B_AnalyticMS_SR.tif", TIFF_HEADER)
        archive.writestr(f"nested/PSScene/{MASK}", TIFF_HEADER)
        archive.writestr("../../not_a_selected_file.txt", b"ignore")
    return path


def test_unpack_existing_zip(tmp_path):
    source = _zip(tmp_path / "planet.zip")
    output = tmp_path / "unpacked"
    paths = ps.unpack_planetscope_sr(source, output)
    assert paths[SCENE] == {"reflectance": output / SR, "udm2": output / MASK}
    assert sorted(x.name for x in output.iterdir()) == sorted([SR, MASK])
    with pytest.raises(FileExistsError):
        ps.unpack_planetscope_sr(source, output)


def test_download_existing_zip(monkeypatch, tmp_path):
    source = _zip(tmp_path / "planet.zip")
    info = order()
    info["_links"]["results"] = [
        {
            "name": f"{ORDER}/archive.zip",
            "delivery": "success",
            "location": "https://api.planet.com/compute/ops/download/?token=mock",
        }
    ]
    calls = Mock(side_effect=[Response(info), Response(body=source.read_bytes())])
    monkeypatch.setattr(ps.requests, "get", calls)
    paths = ps.download_planetscope_sr(ORDER, tmp_path / "data", api_key="fake")
    assert paths[SCENE]["reflectance"].read_bytes() == TIFF_HEADER
    assert paths[SCENE]["udm2"].read_bytes() == TIFF_HEADER
    assert calls.call_count == 2
    assert calls.call_args_list[1].kwargs["auth"] is ps._unsigned


def test_bad_archive_does_not_publish_any_assets(tmp_path):
    from zipfile import ZipFile

    source = tmp_path / "bad.zip"
    with ZipFile(source, "w") as archive:
        archive.writestr(SR, TIFF_HEADER)
        archive.writestr(MASK, b"not a TIFF")
    output = tmp_path / "unpacked"
    with pytest.raises(ValueError, match="TIFF"):
        ps.unpack_planetscope_sr(source, output)
    assert not list(output.iterdir())


def test_multiple_archives_report_unsupported_without_fetching(monkeypatch, tmp_path):
    info = order()
    info["_links"]["results"] = [
        {"name": f"bundle-{i}.zip", "location": f"https://api.planet.com/{i}"}
        for i in range(2)
    ]
    calls = Mock(return_value=Response(info))
    monkeypatch.setattr(ps.requests, "get", calls)
    with pytest.raises(ValueError, match="Expected one delivered ZIP"):
        ps.download_planetscope_sr(ORDER, tmp_path / "data", api_key="fake")
    assert calls.call_count == 1
    assert not list(tmp_path.iterdir())


def test_signed_asset_does_not_use_netrc(monkeypatch):
    monkeypatch.setattr(
        ps.requests.sessions, "get_netrc_auth", lambda *a: ("hidden", "pw")
    )
    with ps.requests.Session() as session:
        unsigned = session.prepare_request(
            ps.requests.Request(
                "GET", "https://api.planet.com/download", auth=ps._unsigned
            )
        )
        automatic = session.prepare_request(
            ps.requests.Request("GET", "https://api.planet.com/download")
        )
    assert "Authorization" not in unsigned.headers
    assert automatic.headers["Authorization"].startswith("Basic ")


def test_publish_falls_back_without_hard_links(monkeypatch, tmp_path):
    def no_links(src, dst):
        raise OSError("hard links unsupported")

    monkeypatch.setattr(ps.os, "link", no_links)
    source = _zip(tmp_path / "planet.zip")
    output = tmp_path / "unpacked"
    paths = ps.unpack_planetscope_sr(source, output)
    assert paths[SCENE]["udm2"].read_bytes() == TIFF_HEADER
    with pytest.raises(FileExistsError):
        ps.unpack_planetscope_sr(source, output)
