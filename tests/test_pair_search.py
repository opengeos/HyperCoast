"""Tests for EMIT and Sentinel-2 pair search with mocked catalog responses."""

import pytest

from hypercoast import pair_search


def box_geojson(left, bottom, right, top):
    """Return a GeoJSON polygon mapping for a lon/lat rectangle.

    Args:
        left: West longitude.
        bottom: South latitude.
        right: East longitude.
        top: North latitude.

    Returns:
        A GeoJSON Polygon mapping.
    """
    ring = [[left, bottom], [right, bottom], [right, top], [left, top]]
    return {"type": "Polygon", "coordinates": [ring + [ring[0]]]}


def emit():
    """Return a mocked CMR EMIT granule entry."""
    return {
        "id": "G123-LPCLOUD",
        "title": "E-title",
        "producer_granule_id": "E-product",
        "time_start": "2024-01-01T23:00:00Z",
        "cloud_cover": "19.4",
        "polygons": [["0 0 0 0.75 1 0.75 1 0 0 0"]],
    }


def s2(id_, left, right, hour, cloud=None):
    """Return a mocked Copernicus Sentinel-2 product record."""
    return {
        "Id": id_,
        "Name": f"{id_}.SAFE",
        "ContentDate": {"Start": hour},
        "GeoFootprint": box_geojson(left, 0, right, 1),
        "Attributes": [{"Name": "cloudCover", "Value": cloud}],
    }


def test_matching_real_shared_footprint_time_halo_and_product_level(monkeypatch):
    requests = []

    def query(url, params, timeout, headers=None):
        requests.append((url, params, headers))
        if url == pair_search._CMR:
            return {"feed": {"entry": [emit()]}}, {}
        return {
            "value": [
                s2("disjoint", 0.8, 1, "2024-01-01T23:06:00Z", 0),
                s2("second", 0, 1, "2024-01-02T01:00:00Z"),
                s2("first", 0.5, 1, "2024-01-02T00:00:00Z", "28"),
                s2("too-far", 0, 1, "2024-01-02T05:00:00Z", 0),
            ]
        }, {}

    monkeypatch.setattr(pair_search, "_get_json", query)
    out = pair_search.search_emit_s2_pairs(
        (0, 0, 1, 1),
        ("2024-01-01", "2024-01-01"),
        level="L1B",
        max_time_gap_hours=3,
    )
    assert [x["s2_id"] for x in out] == ["first", "second"]
    assert out[0]["emit_product"] == "E-product"
    assert out[0]["s2_product"] == "first.SAFE"
    assert out[0]["emit_cloud_cover"] == 19.4
    assert out[0]["s2_cloud_cover"] == 28 and out[1]["s2_cloud_cover"] is None
    assert out[0]["time_gap_hours"] == 1
    assert 0.249 < out[0]["overlap_fraction"] < 0.251
    assert 0.749 < out[1]["overlap_fraction"] < 0.751
    assert out[0]["overlap_km2"] > 1000
    assert out[0]["s2_level"] == "L1C"
    assert requests[0][1]["short_name"] == "EMITL1BRAD"
    assert requests[0][1]["version"] == "002"
    assert "23:59:59.999999Z" in requests[0][1]["temporal"]
    assert "S2MSI1C" in requests[1][1]["$filter"]
    assert "2024-01-02T02:00:00Z" in requests[1][1]["$filter"]
    filtered = pair_search.search_emit_s2_pairs(
        (0, 0, 1, 1),
        ("2024-01-01", "2024-01-01"),
        max_time_gap_hours=3,
        min_overlap_fraction=0.4,
        limit=1,
    )
    assert [x["s2_id"] for x in filtered] == ["second"]
    assert filtered[0]["emit_level"] == filtered[0]["s2_level"] == "L2A"


def test_pagination_before_rank_and_rejects_duplicate_matches(monkeypatch):
    second_page = pair_search.CATALOGUE + "?$skip=100"

    def query(url, params, timeout, headers=None):
        if url == pair_search._CMR:
            if headers:
                assert headers == {"CMR-Search-After": "cursor"}
                return {"feed": {"entry": [emit()]}}, {}
            return {"feed": {"entry": [emit()] * 1000}}, {"CMR-Search-After": "cursor"}
        if url == second_page:
            assert params is None
            return {"value": [s2("best", 0, 1, "2024-01-01T23:01:00Z")]}, {}
        return {
            "value": [s2("later", 0, 1, "2024-01-02T03:00:00Z")],
            "@odata.nextLink": second_page,
        }, {}

    monkeypatch.setattr(pair_search, "_get_json", query)
    out = pair_search.search_emit_s2_pairs(
        (0, 0, 1, 1),
        ("2024-01-01", "2024-01-01"),
        limit=1,
    )
    assert [x["s2_id"] for x in out] == ["best"]


def test_cloud_limit_checks_both_sensors_before_ranking(monkeypatch):
    emit_scenes = [
        dict(emit(), id="E-clear", cloud_cover=13),
        dict(emit(), id="E-cloudy", cloud_cover=60),
        dict(emit(), id="E-at-limit", cloud_cover=25),
        dict(emit(), id="E-missing", cloud_cover=None),
    ]
    s2_scenes = [
        s2("S-cloudy", 0, 1, "2024-01-01T23:01:00Z", 90),
        s2("S-missing", 0, 1, "2024-01-01T23:02:00Z"),
        s2("S-at-limit", 0, 1, "2024-01-01T23:03:00Z", 25),
        s2("S-clear", 0, 1, "2024-01-01T23:04:00Z", "24.9"),
    ]

    def query(url, params, timeout, headers=None):
        if url == pair_search._CMR:
            return {"feed": {"entry": emit_scenes}}, {}
        return {"value": s2_scenes}, {}

    monkeypatch.setattr(pair_search, "_get_json", query)
    args = (0, 0, 1, 1), ("2024-01-01", "2024-01-01")
    pairs = pair_search.search_emit_s2_pairs(*args, max_cloud_cover=25, limit=1)
    assert [(p["emit_id"], p["s2_id"]) for p in pairs] == [("E-clear", "S-clear")]
    pairs = pair_search.search_emit_s2_pairs(*args, max_cloud_cover=30)
    assert len(pairs) == 4
    assert pair_search.search_emit_s2_pairs(*args, max_cloud_cover=0) == []


@pytest.mark.parametrize(
    "kwargs",
    [
        {"bbox": (1, 0, 0, 1)},
        {"bbox": (0, 0, 1)},
        {"temporal": ("2024-01-02", "2024-01-01")},
        {"temporal": (1, 2)},
        {"level": "L3"},
        {"limit": 0},
        {"max_time_gap_hours": "48"},
        {"max_time_gap_hours": -1},
        {"min_overlap_fraction": None},
        {"min_overlap_fraction": 2},
        {"max_cloud_cover": True},
        {"max_cloud_cover": 101},
    ],
)
def test_invalid_arguments_raise_value_error(kwargs):
    args = {"bbox": (0, 0, 1, 1), "temporal": ("2024-01-01", "2024-01-01")}
    args.update(kwargs)
    with pytest.raises(ValueError):
        pair_search.search_emit_s2_pairs(**args)


def test_emit_footprint_unwraps_antimeridian_and_keeps_holes():
    item = {
        "polygons": [
            [
                "0 179 0 -179 2 -179 2 179 0 179",
                "0.5 179.5 0.5 -179.5 1.5 -179.5 1.5 179.5 0.5 179.5",
            ]
        ]
    }
    geom = pair_search._emit_footprint(item, 179.5)
    shell, hole = geom["coordinates"][0]
    assert sorted({x for x, _ in shell}) == [179, 181]
    assert sorted({x for x, _ in hole}) == [179.5, 180.5]
    assert pair_search._emit_footprint({"polygons": []}, 0) is None


def test_hole_reduces_overlap(monkeypatch):
    # CMR rings are "lat lon" pairs: a unit square with its western half
    # (lon 0 to 0.5) cut out as a hole.
    holed = dict(
        emit(),
        polygons=[["0 0 1 0 1 1 0 1 0 0", "0 0 0 0.5 1 0.5 1 0 0 0"]],
    )

    def query(url, params, timeout, headers=None):
        if url == pair_search._CMR:
            return {"feed": {"entry": [holed]}}, {}
        return {"value": [s2("all", 0, 1, "2024-01-01T23:00:00Z")]}, {}

    monkeypatch.setattr(pair_search, "_get_json", query)
    out = pair_search.search_emit_s2_pairs((0, 0, 1, 1), ("2024-01-01", "2024-01-01"))
    assert 0.49 < out[0]["overlap_fraction"] < 0.51


def test_repeated_cmr_token_and_error_payload_raise(monkeypatch):
    def repeating(url, params, timeout, headers=None):
        return {"feed": {"entry": [emit()] * 1000}}, {"CMR-Search-After": "same"}

    monkeypatch.setattr(pair_search, "_get_json", repeating)
    with pytest.raises(RuntimeError, match="fresh pagination token"):
        pair_search.search_emit_s2_pairs((0, 0, 1, 1), ("2024-01-01", "2024-01-01"))

    def error(url, params, timeout, headers=None):
        return {"errors": ["bad query"]}, {}

    monkeypatch.setattr(pair_search, "_get_json", error)
    with pytest.raises(RuntimeError, match="bad query"):
        pair_search.search_emit_s2_pairs((0, 0, 1, 1), ("2024-01-01", "2024-01-01"))


def test_get_json_rejects_plain_http():
    with pytest.raises(RuntimeError, match="non-HTTPS"):
        pair_search._get_json("http://example.com", None, 1)


def test_compact_date_end_covers_whole_day():
    end = pair_search._utc("20241006", end=True)
    assert pair_search._iso(end) == "2024-10-06T23:59:59.999999Z"
    midnight = pair_search._utc("2024-10-06T00:00:00", end=True)
    assert pair_search._iso(midnight) == "2024-10-06T00:00:00Z"


@pytest.mark.parametrize("hours", [1e12, 18_000_000])
def test_huge_time_gap_raises_value_error(monkeypatch, hours):
    def query(url, params, timeout, headers=None):
        return {"feed": {"entry": [emit()]}}, {}

    monkeypatch.setattr(pair_search, "_get_json", query)
    with pytest.raises(ValueError, match="too large"):
        pair_search.search_emit_s2_pairs(
            (0, 0, 1, 1), ("2024-01-01", "2024-01-01"), max_time_gap_hours=hours
        )


def test_incomplete_records_are_skipped(monkeypatch):
    no_time = dict(emit(), id="E-no-time")
    del no_time["time_start"]
    no_start = s2("no-start", 0, 1, "2024-01-01T23:00:00Z")
    del no_start["ContentDate"]

    def query(url, params, timeout, headers=None):
        if url == pair_search._CMR:
            return {"feed": {"entry": [no_time, emit()]}}, {}
        return {"value": [no_start, s2("ok", 0, 1, "2024-01-01T23:00:00Z")]}, {}

    monkeypatch.setattr(pair_search, "_get_json", query)
    out = pair_search.search_emit_s2_pairs((0, 0, 1, 1), ("2024-01-01", "2024-01-01"))
    assert [(p["emit_id"], p["s2_id"]) for p in out] == [("G123-LPCLOUD", "ok")]


def test_s2_footprint_is_unwrapped_near_antimeridian(monkeypatch):
    near_dateline = dict(emit(), polygons=[["0 179 0 180 1 180 1 179 0 179"]])
    wrapped = s2("wrapped", 0, 1, "2024-01-01T23:00:00Z")
    # The same area as longitudes 179.5 to 180.5, given on the far side.
    wrapped["GeoFootprint"] = box_geojson(-180.5, 0, -179.5, 1)

    def query(url, params, timeout, headers=None):
        if url == pair_search._CMR:
            return {"feed": {"entry": [near_dateline]}}, {}
        return {"value": [wrapped]}, {}

    monkeypatch.setattr(pair_search, "_get_json", query)
    out = pair_search.search_emit_s2_pairs(
        (179, 0, 180, 1), ("2024-01-01", "2024-01-01")
    )
    assert [p["s2_id"] for p in out] == ["wrapped"]
    assert 0.49 < out[0]["overlap_fraction"] < 0.51


def test_only_time_matched_scenes_are_intersected(monkeypatch):
    built = []
    original = pair_search._layer

    def spy(features):
        built.append([props for props, _ in features])
        return original(features)

    def query(url, params, timeout, headers=None):
        if url == pair_search._CMR:
            return {"feed": {"entry": [emit()]}}, {}
        return {
            "value": [
                s2("near", 0, 1, "2024-01-01T23:30:00Z"),
                s2("far", 0, 1, "2024-01-03T23:00:00Z"),
            ]
        }, {}

    monkeypatch.setattr(pair_search, "_get_json", query)
    monkeypatch.setattr(pair_search, "_layer", spy)
    out = pair_search.search_emit_s2_pairs(
        (0, 0, 1, 1), ("2024-01-01", "2024-01-01"), max_time_gap_hours=3
    )
    assert [p["s2_id"] for p in out] == ["near"]
    assert [{"s": 0}] in built and not any({"s": 1} in b for b in built)
