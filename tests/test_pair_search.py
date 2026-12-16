from shapely.geometry import box, mapping

from hypercoast import pair_search


def emit():
    return {
        "id": "G123-LPCLOUD", "title": "E-title",
        "producer_granule_id": "E-product",
        "time_start": "2024-01-01T23:00:00Z", "cloud_cover": "19.4",
        "polygons": [["0 0 0 0.75 1 0.75 1 0 0 0"]],
    }


def s2(id_, left, right, hour, cloud=None):
    return {
        "Id": id_, "Name": f"{id_}.SAFE",
        "ContentDate": {"Start": hour},
        "GeoFootprint": mapping(box(left, 0, right, 1)),
        "Attributes": [{"Name": "cloudCover", "Value": cloud}],
    }


def test_matching_real_shared_footprint_time_halo_and_product_level(monkeypatch):
    requests = []

    def query(url, params, timeout, headers=None):
        requests.append((url, params, headers))
        if url == pair_search._CMR:
            return {"feed": {"entry": [emit()]}}, {}
        return {"value": [
            s2("disjoint", 0.8, 1, "2024-01-01T23:06:00Z", 0),
            s2("second", 0, 1, "2024-01-02T01:00:00Z"),
            s2("first", 0.5, 1, "2024-01-02T00:00:00Z", "28"),
            s2("too-far", 0, 1, "2024-01-02T05:00:00Z", 0),
        ]}, {}

    monkeypatch.setattr(pair_search, "_get_json", query)
    out = pair_search.search_emit_s2_pairs(
        (0, 0, 1, 1), ("2024-01-01", "2024-01-01"),
        level="L1B", max_time_gap_hours=3,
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
        (0, 0, 1, 1), ("2024-01-01", "2024-01-01"),
        max_time_gap_hours=3, min_overlap_fraction=0.4, limit=1,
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
        (0, 0, 1, 1), ("2024-01-01", "2024-01-01"), limit=1,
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
