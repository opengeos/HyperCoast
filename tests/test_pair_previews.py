from io import BytesIO

import pytest

from hypercoast import pair_previews

plt = pytest.importorskip("matplotlib.pyplot")
pytest.importorskip("requests")
Image = pytest.importorskip("PIL.Image")

EMIT = "https://data.lpdaac.earthdatacloud.nasa.gov/lp-prod-public/mock.png"
NASA_CDN = "https://d1nklfio7vscoe.cloudfront.net/lp-prod-public.s3.us-west-2.amazonaws.com/mock.png"
S2 = "https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/mock.jpg"


def row(s2_product="Exact.SAFE", level="L2A"):
    return {
        "emit_id": "G123-LPCLOUD",
        "emit_datetime": "2025-01-01T12:00:00Z",
        "s2_datetime": "2025-01-01T13:00:00Z",
        "s2_product": s2_product,
        "emit_level": level,
        "s2_level": level,
        "time_gap_hours": 1,
    }


def test_preview_explicit_product_and_cached_lookups(monkeypatch):
    import requests

    buf = BytesIO()
    Image.new("RGB", (2, 2), "green").save(buf, format="PNG")
    calls = []

    class Response:
        status_code = 200
        is_redirect = False
        content = buf.getvalue()

        def __init__(self, data):
            self.data = data

        def raise_for_status(self):
            pass

        def json(self):
            return self.data

    def request(url, **kwargs):
        calls.append(url)
        assert kwargs["allow_redirects"] is False
        if url == pair_previews._CMR:
            return Response({"feed": {"entry": [{"links": [{"href": EMIT}]}]}})
        if url == pair_previews._STAC:
            return Response(
                {
                    "features": [
                        {
                            "properties": {"s2:product_uri": "Wrong.SAFE"},
                            "assets": {
                                "thumbnail": {
                                    "href": "https://not-planet.example/a.jpg"
                                }
                            },
                        },
                        {
                            "properties": {"s2:product_uri": "Exact.SAFE"},
                            "assets": {"thumbnail": {"href": S2}},
                        },
                    ]
                }
            )
        if url == EMIT:
            redirect = Response({})
            redirect.status_code = 303
            redirect.is_redirect = True
            redirect.headers = {"Location": NASA_CDN}
            return redirect
        assert url in (NASA_CDN, S2)
        return Response({})

    monkeypatch.setattr(requests, "get", request)
    fig = pair_previews.plot_emit_s2_pair_previews(
        [row(), row("Missing.SAFE")], (0, 0, 1, 1)
    )
    assert [len(ax.images) for ax in fig.axes] == [1, 1, 1, 0]
    assert len(fig.axes[-1].texts) == 1
    assert calls.count(EMIT) == calls.count(NASA_CDN) == calls.count(S2) == 1
    plt.close(fig)


def test_no_results_and_wrong_level():
    fig = pair_previews.plot_emit_s2_pair_previews([], (0, 0, 1, 1))
    assert "No matching pairs" in fig.texts[0].get_text()
    plt.close(fig)
    with pytest.raises(ValueError, match="Level-2A"):
        pair_previews.plot_emit_s2_pair_previews([row(level="L1B")], (0, 0, 1, 1))
