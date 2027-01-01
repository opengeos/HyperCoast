# SPDX-FileCopyrightText: 2026 Bingqing Liu
#
# SPDX-License-Identifier: MIT

from datetime import datetime, timezone

import numpy as np
import pytest

from hypercoast import s2_planetscope as pairing


def polygon(left=0, right=1):
    return {
        "type": "Polygon",
        "coordinates": [[[left, 0], [right, 0], [right, 1], [left, 1], [left, 0]]],
    }


def planet(scene, timestamp, cloud=0, geometry=None):
    return {
        "id": scene,
        "geometry": geometry or polygon(),
        "properties": {"acquired": timestamp, "cloud_percent": cloud},
    }


def s2(name, timestamp, cloud=0, geometry=None):
    return {
        "Name": name,
        "ContentDate": {"Start": timestamp},
        "Attributes": [{"Name": "cloudCover", "Value": cloud}],
        "GeoFootprint": geometry or polygon(),
    }


def test_pairs_require_same_local_date_shared_area_and_cloud_limit(monkeypatch):
    monkeypatch.setattr(
        pairing,
        "_planet_items",
        lambda *a: [
            planet("good", "2025-01-02T00:10:00Z"),
            planet("bad-cloud", "2025-01-02T00:05:00Z", 11),
            planet("disjoint", "2025-01-02T00:05:00Z", geometry=polygon(0.8, 1)),
        ],
    )
    monkeypatch.setattr(
        pairing,
        "_s2_items",
        lambda *a: [
            s2("near", "2025-01-01T23:55:00Z", geometry=polygon(0, 0.75)),
            s2("cloudy", "2025-01-02T00:00:00Z", 12),
            s2("different-local-day", "2025-01-02T05:02:00Z"),
            s2("later", "2025-01-02T02:10:00Z", geometry=polygon(0, 0.75)),
        ],
    )
    kw = dict(api_key="test", date_timezone="America/New_York", max_cloud_cover=10)
    out = pairing.search_s2_planetscope_pairs(
        (0, 0, 1, 1), ("2025-01-01", "2025-01-02"), **kw
    )
    assert [x["s2_product"] for x in out] == ["near", "later"]
    assert all(x["date"] == "2025-01-01" and x["planet_id"] == "good" for x in out)
    assert out[0]["time_gap_hours"] == 0.25
    assert out[0]["overlap_fraction"] == pytest.approx(0.75, abs=0.001)
    assert out[0]["quality_status"] == "catalog_candidate"


def test_planet_metadata_units_and_pagination_auth_guard(monkeypatch):
    import requests

    assert pairing._planet_cloud({"cloud_cover": 0.15}) == 15
    assert pairing._planet_cloud({"cloud_cover": 1.0}) == 100
    assert pairing._planet_cloud({"cloud_percent": 0.8}) == 0.8
    assert pairing._planet_cloud({"cloud_cover": 0.008}) == 0.8
    assert pairing._planet_cloud({"cloud_percent": 0, "cloud_cover": 0.5}) == 0
    assert pairing._planet_cloud({"cloud_cover": 50}) is None
    calls = []

    class Response:
        status_code = 200

        def raise_for_status(self):
            pass

        def json(self):
            return {"features": [], "_links": {"_next": "https://outside.example/page"}}

    def request(method, url, **kwargs):
        calls.append((method, url, kwargs))
        return Response()

    monkeypatch.setattr(requests, "request", request)
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    with pytest.raises(RuntimeError, match="Unexpected"):
        list(pairing._planet_items(polygon(), start, start, "test", 3))
    assert len(calls) == 1 and calls[0][0] == "POST"
    assert calls[0][2]["allow_redirects"] is False


def test_existing_order_must_match_before_download(monkeypatch, tmp_path):
    import requests

    class Response:
        status_code = 200

        def raise_for_status(self):
            pass

        def json(self):
            return {
                "state": "success",
                "products": [
                    {
                        "item_type": "PSScene",
                        "product_bundle": "analytic_8b_sr_udm2",
                        "item_ids": ["correct"],
                    }
                ],
            }

    monkeypatch.setattr(requests, "get", lambda *a, **k: Response())
    calls = []
    monkeypatch.setattr(
        pairing, "download_msi_l2a", lambda *a, **k: calls.append(a) or tmp_path
    )
    monkeypatch.setattr(
        pairing,
        "download_planetscope_sr",
        lambda *a, **k: calls.append("planet")
        or {
            "correct": {
                "reflectance": tmp_path / "ps.tif",
                "udm2": tmp_path / "qa.tif",
            },
        },
    )
    order = "12345678-1234-1234-1234-123456789012"
    with pytest.raises(ValueError, match="Pair must contain"):
        pairing.download_s2_planetscope_pair({}, order, api_key="test")
    assert not calls
    with pytest.raises(ValueError, match="only the selected"):
        pairing.download_s2_planetscope_pair(
            {"planet_id": "wrong", "s2_product": "tile"}, order, api_key="test"
        )
    assert not calls
    assert (
        pairing.download_s2_planetscope_pair(
            {"planet_id": "correct", "s2_product": "tile"}, order, api_key="test"
        )["udm2"].name
        == "qa.tif"
    )
    assert calls[0] == "planet"
    calls.clear()
    monkeypatch.setattr(pairing, "download_planetscope_sr", lambda *a, **k: {})
    with pytest.raises(RuntimeError, match="did not contain"):
        pairing.download_s2_planetscope_pair(
            {"planet_id": "correct", "s2_product": "tile"}, order, api_key="test"
        )
    assert not calls


def test_invalid_timezone():
    """An invalid IANA timezone is reported as an invalid argument."""
    with pytest.raises(ValueError, match="Unknown timezone"):
        pairing.search_s2_planetscope_pairs(
            (0, 0, 1, 1),
            ("2025-01-01", "2025-01-02"),
            api_key="test",
            date_timezone="Not/AZone",
        )


def test_mask_screen_requires_glint_review_and_detects_small_cloud(tmp_path):
    rio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin

    safe = tmp_path / "S2.SAFE"
    r20 = safe / "GRANULE/tile/IMG_DATA/R20m"
    r20.mkdir(parents=True)
    scl = r20 / "tile_SCL_20m.jp2"
    qa = tmp_path / "udm2.tif"

    def raster(path, values, resolution):
        with rio.open(
            path,
            "w",
            driver="GTiff",
            count=values.shape[0],
            height=values.shape[1],
            width=values.shape[2],
            crs="EPSG:4326",
            dtype="uint8",
            transform=from_origin(0, 1, resolution, resolution),
        ) as f:
            f.write(values)

    raster(scl, np.full((1, 4, 4), 6, dtype="uint8"), 0.25)
    values = np.zeros((8, 16, 16), dtype="uint8")
    values[0] = 1
    raster(qa, values, 0.0625)
    bbox = (0.10, 0.10, 0.90, 0.90)
    assert (
        pairing.assess_s2_planetscope_quality(safe, qa, bbox)["status"]
        == "needs_glint_review"
    )
    assert (
        pairing.assess_s2_planetscope_quality(safe, qa, bbox, glint_free=True)["status"]
        == "accepted"
    )
    assert (
        pairing.assess_s2_planetscope_quality(safe, qa, bbox, glint_free=False)[
            "status"
        ]
        == "rejected_glint"
    )
    values[0, 7, 7] = 0
    values[5, 7, 7] = 1
    raster(qa, values, 0.0625)
    out = pairing.assess_s2_planetscope_quality(safe, qa, bbox, glint_free=True)
    assert out["status"] == "rejected_mask" and out["masked_scl_pixels"] == 1

    values[0] = 1
    raster(qa, values[:, :, :8], 0.0625)
    partial = pairing.assess_s2_planetscope_quality(safe, qa, bbox)
    assert partial["status"] == "insufficient_coverage"
    assert 0 < partial["common_coverage"] < 0.95
