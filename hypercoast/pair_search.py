# SPDX-FileCopyrightText: 2026 Bingqing Liu
#
# SPDX-License-Identifier: MIT

"""Match EMIT and Sentinel-2 acquisitions from their public catalog footprints."""

import json
import math
from datetime import datetime, timedelta, timezone
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

from .msi_download import CATALOGUE

_CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
_LEVELS = {"L2A": ("EMITL2ARFL", "S2MSI2A", "L2A"),
           "L1B": ("EMITL1BRAD", "S2MSI1C", "L1C")}


def _get_json(url, params, timeout, headers=None):
    if params:
        url += "?" + urlencode(params)
    request = Request(url, headers=headers or {})
    with urlopen(request, timeout=timeout) as response:
        return json.load(response), response.headers


def _utc(value, *, end=False):
    if not isinstance(value, str):
        raise ValueError("Use ISO-8601 date or datetime strings.")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("Use ISO-8601 date or datetime strings.") from exc
    if end and len(value) == 10:
        parsed += timedelta(days=1) - timedelta(microseconds=1)
    return parsed.replace(tzinfo=parsed.tzinfo or timezone.utc).astimezone(timezone.utc)


def _iso(value):
    return value.isoformat().replace("+00:00", "Z")


def _cloud(value):
    try:
        result = float(value)
    except (ValueError, TypeError):
        return None
    return result if 0 <= result <= 100 else None


def _emit_items(short_name, version, bounds, start, end, timeout):
    params = {
        "short_name": short_name, "version": version,
        "bounding_box": ",".join(map(str, bounds)),
        "temporal": f"{_iso(start)},{_iso(end)}", "page_size": 1000,
        "sort_key[]": "start_date",
    }
    token, seen = None, set()
    while True:
        data, headers = _get_json(
            _CMR, params, timeout,
            {"CMR-Search-After": token} if token else None,
        )
        items = data["feed"]["entry"]
        yield from items
        token = headers.get("CMR-Search-After")
        if len(items) < params["page_size"]:
            return
        if not token or token in seen:
            raise RuntimeError("NASA CMR did not provide a fresh pagination token.")
        seen.add(token)


def _s2_items(product_type, aoi, start, end, timeout):
    query = (
        "Collection/Name eq 'SENTINEL-2' and "
        f"ContentDate/Start ge {_iso(start)} and ContentDate/Start le {_iso(end)} and "
        f"OData.CSC.Intersects(area=geography'SRID=4326;{aoi.wkt}') and "
        "Attributes/OData.CSC.StringAttribute/any(a:a/Name eq 'productType' "
        f"and a/OData.CSC.StringAttribute/Value eq '{product_type}')"
    )
    url = CATALOGUE
    params = {"$filter": query, "$orderby": "ContentDate/Start asc",
              "$top": 100, "$expand": "Attributes"}
    seen = set()
    while url:
        if url in seen:
            raise RuntimeError("Copernicus returned a repeating pagination link.")
        seen.add(url)
        body, _ = _get_json(url, params, timeout)
        yield from body["value"]
        url = body.get("@odata.nextLink")
        params = None
        if url:
            next_url, root = urlsplit(url), urlsplit(CATALOGUE)
            if (next_url.scheme, next_url.netloc, next_url.path) != (
                root.scheme, root.netloc, root.path
            ):
                raise RuntimeError("Unexpected Copernicus pagination URL.")


def _unwrap(x, origin):
    return (x - origin + 180) % 360 - 180 + origin


def _emit_footprint(item, origin, polygon, union):
    # CMR legacy JSON serializes polygons as flat latitude/longitude pairs.
    shapes = []
    for part in item.get("polygons", []):
        rings = [list(map(float, line.split())) for line in part]
        corners = [
            [(_unwrap(lon, origin), lat) for lat, lon in zip(ring[::2], ring[1::2])]
            for ring in rings
        ]
        if corners and len(corners[0]) >= 4:
            shapes.append(polygon(corners[0], corners[1:]).buffer(0))
    return union(shapes)


def search_emit_s2_pairs(
    bbox, temporal, *, level="L2A", emit_version="002",
    max_time_gap_hours=48, min_overlap_fraction=0.0, max_cloud_cover=None,
    limit=20, timeout=60,
):
    """Find time-matched EMIT and Sentinel-2 scenes with shared AOI coverage.

    Args:
        bbox: West, south, east, north in WGS84 degrees. Split AOIs that cross
            the antimeridian into separate calls.
        temporal: Inclusive EMIT start/end ISO dates or datetimes. Date-only
            end bounds include the whole UTC day; naive datetimes are UTC.
            Sentinel-2 search extends both bounds by the time tolerance.
        level: "L2A" pairs EMIT reflectance with Sentinel-2 L2A; "L1B"
            pairs EMIT radiance with Sentinel-2 L1C top-of-atmosphere
            reflectance. These are different measured quantities.
        emit_version: NASA collection version, defaults to "002".
        max_time_gap_hours: Maximum absolute start-time separation.
        min_overlap_fraction: Minimum joint footprint fraction of the AOI.
        max_cloud_cover: Optional exclusive upper limit (0–100 percent)
            for scene-wide catalog cloud cover on both sensors. When set,
            scenes with missing or invalid cloud metadata are excluded.
        limit: Maximum number of ranked matches, or None for all matches.
        timeout: Timeout in seconds per catalog request.

    Returns:
        A list of dictionaries with NASA and Copernicus identifiers, catalog
        start times, the absolute time gap in hours, joint footprint overlap
        in square kilometers and as a fraction of the AOI, and scene-wide
        cloud percentages (None when absent). Rank: shortest gap, then
        greatest overlap. Overlap is geometric, not clear or valid pixels;
        scene-wide cloud values do not quantify clouds in the overlap.

    Note:
        Catalog access is public; no login or download is performed.
        Requires Shapely and pyproj, available in HyperCoast's cloud extra.
    """
    try:
        from pyproj import CRS, Transformer
        from shapely.geometry import Polygon, box, shape
        from shapely.ops import transform, unary_union
    except ImportError as exc:
        raise ImportError("Pair search requires hypercoast[cloud] (Shapely and pyproj).") from exc

    try:
        bounds = tuple(map(float, bbox))
        west, south, east, north = bounds
    except (TypeError, ValueError) as exc:
        raise ValueError("bbox must contain four numeric coordinates.") from exc
    if not (-180 <= west < east <= 180 and east - west < 180
            and -90 <= south < north <= 90):
        raise ValueError("bbox must be a valid, non-antimeridian WGS84 rectangle.")
    if not isinstance(temporal, (tuple, list)) or len(temporal) != 2:
        raise ValueError("temporal must contain two ordered bounds.")
    start, end = _utc(temporal[0]), _utc(temporal[1], end=True)
    if start > end:
        raise ValueError("temporal must contain two ordered bounds.")
    if level not in _LEVELS:
        raise ValueError("level must be 'L2A' or 'L1B'.")
    if not math.isfinite(max_time_gap_hours) or max_time_gap_hours < 0:
        raise ValueError("max_time_gap_hours must be finite and nonnegative.")
    if not 0 <= min_overlap_fraction <= 1:
        raise ValueError("min_overlap_fraction must be between 0 and 1.")
    if max_cloud_cover is not None:
        max_cloud_cover = _cloud(max_cloud_cover)
        if max_cloud_cover is None:
            raise ValueError("max_cloud_cover must be between 0 and 100 percent.")
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("limit must be a positive integer or None.")
    gap = timedelta(hours=max_time_gap_hours)
    emit_type, s2_type, s2_level = _LEVELS[level]
    origin = (west + east) / 2
    aoi = box(west, south, east, north)
    # Use a local equal-area projection for ranking; clip footprints to the
    # AOI in geographic coordinates before projection.
    local = CRS.from_proj4(
        f"+proj=laea +lat_0={(south+north)/2} +lon_0={origin} "
        "+datum=WGS84 +units=m +no_defs"
    )
    project = Transformer.from_crs(4326, local, always_xy=True).transform
    area = transform(project, aoi).area

    emits = []
    for item in _emit_items(emit_type, str(emit_version), bounds, start, end, timeout):
        emit_cloud = _cloud(item.get("cloud_cover"))
        if max_cloud_cover is not None and (emit_cloud is None or emit_cloud >= max_cloud_cover):
            continue
        footprint = _emit_footprint(item, origin, Polygon, unary_union).intersection(aoi)
        t = _utc(item["time_start"])
        if not footprint.is_empty and footprint.area > 0 and start <= t <= end:
            emits.append((item, t, footprint, emit_cloud))
    if not emits:
        return []

    start_s2 = min(e[1] for e in emits) - gap
    end_s2 = max(e[1] for e in emits) + gap
    results, seen = [], set()
    for s2 in _s2_items(s2_type, aoi, start_s2, end_s2, timeout):
        geo = s2.get("GeoFootprint")
        if not geo:
            continue
        s2_foot = shape(geo).buffer(0).intersection(aoi)
        if s2_foot.is_empty or not s2_foot.area:
            continue
        s2_time = _utc(s2["ContentDate"]["Start"])
        s2_cloud = next(
            (_cloud(a.get("Value")) for a in s2.get("Attributes", [])
             if a.get("Name") == "cloudCover"), None,
        )
        if max_cloud_cover is not None and (s2_cloud is None or s2_cloud >= max_cloud_cover):
            continue
        for emit, emit_time, emit_foot, emit_cloud in emits:
            delta = abs(s2_time - emit_time)
            identity = (emit["id"], s2["Id"])
            if delta > gap or identity in seen:
                continue
            shared = emit_foot.intersection(s2_foot)
            if shared.is_empty or shared.area <= 0:
                continue
            shared_area = transform(project, shared).area
            fraction = min(shared_area / area, 1.0)
            if not fraction > 0 or fraction < min_overlap_fraction:
                continue
            seen.add(identity)
            results.append({
                "emit_id": emit["id"],
                "emit_product": emit.get("producer_granule_id") or emit["title"],
                "emit_level": level,
                "emit_datetime": _iso(emit_time),
                "emit_cloud_cover": emit_cloud,
                "s2_id": s2["Id"],
                "s2_product": s2["Name"],
                "s2_level": s2_level,
                "s2_datetime": _iso(s2_time),
                "s2_cloud_cover": s2_cloud,
                "time_gap_hours": delta.total_seconds() / 3600,
                "overlap_fraction": fraction,
                "overlap_km2": shared_area / 1e6,
            })
    results.sort(key=lambda n: (n["time_gap_hours"], -n["overlap_fraction"],
                                n["emit_product"], n["s2_product"]))
    return results[:limit]
