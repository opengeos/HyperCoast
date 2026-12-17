# SPDX-FileCopyrightText: 2026 Bingqing Liu
#
# SPDX-License-Identifier: MIT

"""Match EMIT and Sentinel-2 acquisitions from their public catalog footprints."""

import math
import numbers
from datetime import date, datetime, timedelta, timezone
from urllib.parse import urlsplit

from .msi_download import CATALOGUE

_CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
_LEVELS = {
    "L2A": ("EMITL2ARFL", "S2MSI2A", "L2A"),
    "L1B": ("EMITL1BRAD", "S2MSI1C", "L1C"),
}
_USER_AGENT = "hypercoast-pair-search"
# Densify footprints to about 1 km steps before projecting, so the local
# equal-area projection measures the curved geographic boundary.
_DENSIFY_DEGREES = 0.01


def _get_json(url, params, timeout, headers=None):
    """Fetch a JSON document from an HTTPS catalog endpoint.

    Args:
        url: The HTTPS URL to request.
        params: Query parameters, or None when ``url`` already carries them.
        timeout: Request timeout in seconds.
        headers: Extra request headers.

    Returns:
        A tuple of the decoded JSON body and the response headers.

    Raises:
        RuntimeError: If the URL is not HTTPS, or the request or decoding
            fails.
    """
    import requests

    if urlsplit(url).scheme != "https":
        raise RuntimeError(f"Refusing a non-HTTPS catalog URL: {url}")
    request_headers = {"User-Agent": _USER_AGENT, **(headers or {})}
    try:
        response = requests.get(
            url, params=params, headers=request_headers, timeout=timeout
        )
        response.raise_for_status()
        return response.json(), response.headers
    except (requests.RequestException, ValueError) as exc:
        host = urlsplit(url).netloc
        raise RuntimeError(f"Catalog request to {host} failed: {exc}") from exc


def _utc(value, *, end=False):
    """Parse an ISO-8601 date or datetime string as an aware UTC datetime.

    Args:
        value: The date or datetime string; naive values are UTC.
        end: Extend a date-only value to the last microsecond of that day.

    Returns:
        The timezone-aware UTC datetime.

    Raises:
        ValueError: If ``value`` is not an ISO-8601 string.
    """
    if not isinstance(value, str):
        raise ValueError("Use ISO-8601 date or datetime strings.")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("Use ISO-8601 date or datetime strings.") from exc
    try:
        date.fromisoformat(value)
        date_only = True
    except ValueError:
        date_only = False
    if end and date_only:
        parsed += timedelta(days=1) - timedelta(microseconds=1)
    return parsed.replace(tzinfo=parsed.tzinfo or timezone.utc).astimezone(timezone.utc)


def _iso(value):
    """Format a UTC datetime as an ISO-8601 string with a ``Z`` suffix.

    Args:
        value: An aware UTC datetime.

    Returns:
        The formatted string.
    """
    return value.isoformat().replace("+00:00", "Z")


def _cloud(value):
    """Return a catalog cloud percentage, or None when missing or invalid.

    Args:
        value: The raw catalog value.

    Returns:
        The percentage as a float in [0, 100], or None.
    """
    if isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (ValueError, TypeError):
        return None
    return result if 0 <= result <= 100 else None


def _number(name, value):
    """Validate a real, finite number argument.

    Args:
        name: The argument name used in the error message.
        value: The value to check.

    Returns:
        The value as a float.

    Raises:
        ValueError: If ``value`` is not a finite real number.
    """
    if (
        isinstance(value, bool)
        or not isinstance(value, numbers.Real)
        or not math.isfinite(value)
    ):
        raise ValueError(f"{name} must be a finite number.")
    return float(value)


def _emit_items(short_name, version, bounds, start, end, timeout):
    """Yield EMIT granule entries from NASA CMR, following pagination.

    Args:
        short_name: The CMR collection short name.
        version: The collection version.
        bounds: West, south, east, north in WGS84 degrees.
        start: Start of the temporal range (aware UTC datetime).
        end: End of the temporal range (aware UTC datetime).
        timeout: Request timeout in seconds.

    Yields:
        CMR granule entries in legacy JSON form.

    Raises:
        RuntimeError: If CMR returns an error or a stale pagination token.
    """
    params = {
        "short_name": short_name,
        "version": version,
        "bounding_box": ",".join(map(str, bounds)),
        "temporal": f"{_iso(start)},{_iso(end)}",
        "page_size": 1000,
        "sort_key[]": "start_date",
    }
    token = None
    seen = set()
    while True:
        data, headers = _get_json(
            _CMR,
            params,
            timeout,
            {"CMR-Search-After": token} if token else None,
        )
        items = (data.get("feed") or {}).get("entry")
        if items is None:
            raise RuntimeError(f"NASA CMR returned no granule feed: {data}")
        yield from items
        token = headers.get("CMR-Search-After")
        if len(items) < params["page_size"]:
            return
        if not token or token in seen:
            raise RuntimeError("NASA CMR did not provide a fresh pagination token.")
        seen.add(token)


def _s2_items(product_type, aoi_wkt, start, end, timeout):
    """Yield Sentinel-2 products from the Copernicus catalog, following pages.

    Args:
        product_type: The Copernicus product type, such as ``S2MSI2A``.
        aoi_wkt: The search area as WGS84 WKT.
        start: Earliest sensing start (aware UTC datetime).
        end: Latest sensing start (aware UTC datetime).
        timeout: Request timeout in seconds.

    Yields:
        Copernicus OData product records with their attributes expanded.

    Raises:
        RuntimeError: If the catalog returns an error or an unexpected or
            repeating pagination link.
    """
    query = (
        "Collection/Name eq 'SENTINEL-2' and "
        f"ContentDate/Start ge {_iso(start)} and ContentDate/Start le {_iso(end)} and "
        f"OData.CSC.Intersects(area=geography'SRID=4326;{aoi_wkt}') and "
        "Attributes/OData.CSC.StringAttribute/any(a:a/Name eq 'productType' "
        f"and a/OData.CSC.StringAttribute/Value eq '{product_type}')"
    )
    url = CATALOGUE
    params = {
        "$filter": query,
        "$orderby": "ContentDate/Start asc",
        "$top": 100,
        "$expand": "Attributes",
    }
    seen = set()
    while url:
        if url in seen:
            raise RuntimeError("Copernicus returned a repeating pagination link.")
        seen.add(url)
        body, _ = _get_json(url, params, timeout)
        items = body.get("value")
        if items is None:
            raise RuntimeError(f"Copernicus returned no product list: {body}")
        yield from items
        url = body.get("@odata.nextLink")
        params = None
        if url:
            next_url, root = urlsplit(url), urlsplit(CATALOGUE)
            if (next_url.scheme, next_url.netloc, next_url.path) != (
                root.scheme,
                root.netloc,
                root.path,
            ):
                raise RuntimeError("Unexpected Copernicus pagination URL.")


def _unwrap(x, origin):
    """Shift a longitude to within 180 degrees of ``origin``.

    Args:
        x: The longitude in degrees.
        origin: The reference longitude in degrees.

    Returns:
        The equivalent longitude closest to ``origin``.
    """
    return (x - origin + 180) % 360 - 180 + origin


def _unwrap_coordinates(coords, origin):
    """Unwrap the longitudes of nested GeoJSON coordinates around ``origin``.

    Args:
        coords: A GeoJSON position or a nested list of positions.
        origin: The reference longitude in degrees.

    Returns:
        The coordinates with every longitude within 180 degrees of ``origin``.
    """
    if coords and isinstance(coords[0], numbers.Real):
        return [_unwrap(float(coords[0]), origin), *coords[1:]]
    return [_unwrap_coordinates(c, origin) for c in coords]


def _emit_footprint(item, origin):
    """Convert a CMR granule's polygons to a GeoJSON MultiPolygon.

    CMR legacy JSON serializes each ring as flat "lat lon lat lon ..." text.

    Args:
        item: A CMR granule entry.
        origin: Reference longitude used to unwrap antimeridian crossings.

    Returns:
        A GeoJSON MultiPolygon mapping, or None when the entry has no usable
        polygon.
    """
    polygons = []
    for part in item.get("polygons") or []:
        rings = []
        for line in part:
            values = list(map(float, line.split()))
            ring = [
                [_unwrap(lon, origin), lat]
                for lat, lon in zip(values[::2], values[1::2])
            ]
            if ring and ring[0] != ring[-1]:
                ring.append(ring[0])
            rings.append(ring)
        if rings and len(rings[0]) >= 4:
            polygons.append(rings)
    if not polygons:
        return None
    return {"type": "MultiPolygon", "coordinates": polygons}


def _layer(features):
    """Build a repaired terrio layer from (properties, geometry) pairs.

    Args:
        features: Pairs of a properties dict and a GeoJSON geometry mapping.

    Returns:
        A ``terrio.Layer`` in WGS84 with invalid geometries repaired.
    """
    import terrio

    collection = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "properties": props, "geometry": geom}
            for props, geom in features
        ],
    }
    return terrio.make_valid(terrio.Layer.from_geojson(collection))


def _areas(layer, crs, fields):
    """Sum projected polygon areas per attribute combination.

    Args:
        layer: A WGS84 ``terrio.Layer``.
        crs: The equal-area PROJ string to measure in.
        fields: Attribute names that identify a footprint or pair.

    Returns:
        A dict from the tuple of ``fields`` values to the area in square
        meters.
    """
    import terrio

    if not layer.to_geojson()["features"]:
        return {}
    projected = terrio.segmentize(layer, _DENSIFY_DEGREES).to_crs(crs)
    columns = ", ".join(fields)
    result = terrio.sql(
        projected,
        f"SELECT {columns}, ST_Area(geometry) AS area FROM {projected.name}",
    )
    totals = {}
    for feature in result.to_geojson()["features"]:
        props = feature["properties"]
        key = tuple(props[f] for f in fields)
        totals[key] = totals.get(key, 0.0) + (props["area"] or 0.0)
    return totals


def search_emit_s2_pairs(
    bbox,
    temporal,
    *,
    level="L2A",
    emit_version="002",
    max_time_gap_hours=48,
    min_overlap_fraction=0.0,
    max_cloud_cover=None,
    limit=20,
    timeout=60,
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
        max_cloud_cover: Optional exclusive upper limit (0-100 percent)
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

    Raises:
        ValueError: If an argument is invalid.
        RuntimeError: If a catalog request fails or returns an error.

    Note:
        Catalog access is public; no login or download is performed.
        Footprint geometry uses terrio, a core HyperCoast dependency.
    """
    import terrio

    try:
        bounds = tuple(map(float, bbox))
        west, south, east, north = bounds
    except (TypeError, ValueError) as exc:
        raise ValueError("bbox must contain four numeric coordinates.") from exc
    if not (
        -180 <= west < east <= 180 and east - west < 180 and -90 <= south < north <= 90
    ):
        raise ValueError("bbox must be a valid, non-antimeridian WGS84 rectangle.")
    if not isinstance(temporal, (tuple, list)) or len(temporal) != 2:
        raise ValueError("temporal must contain two ordered bounds.")
    start, end = _utc(temporal[0]), _utc(temporal[1], end=True)
    if start > end:
        raise ValueError("temporal must contain two ordered bounds.")
    if level not in _LEVELS:
        raise ValueError("level must be 'L2A' or 'L1B'.")
    max_time_gap_hours = _number("max_time_gap_hours", max_time_gap_hours)
    if max_time_gap_hours < 0:
        raise ValueError("max_time_gap_hours must be finite and nonnegative.")
    min_overlap_fraction = _number("min_overlap_fraction", min_overlap_fraction)
    if not 0 <= min_overlap_fraction <= 1:
        raise ValueError("min_overlap_fraction must be between 0 and 1.")
    if max_cloud_cover is not None:
        max_cloud_cover = _cloud(max_cloud_cover)
        if max_cloud_cover is None:
            raise ValueError("max_cloud_cover must be between 0 and 100 percent.")
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("limit must be a positive integer or None.")

    try:
        gap = timedelta(hours=max_time_gap_hours)
    except OverflowError as exc:
        raise ValueError("max_time_gap_hours is too large.") from exc
    emit_type, s2_type, s2_level = _LEVELS[level]
    origin = (west + east) / 2
    aoi_ring = [[west, south], [east, south], [east, north], [west, north]]
    aoi_ring.append(aoi_ring[0])
    aoi_wkt = "POLYGON((" + ", ".join(f"{x} {y}" for x, y in aoi_ring) + "))"
    aoi = _layer([({"aoi": 0}, {"type": "Polygon", "coordinates": [aoi_ring]})])
    # Rank in a local equal-area projection centred on the AOI.
    local = (
        f"+proj=laea +lat_0={(south + north) / 2} +lon_0={origin} "
        "+datum=WGS84 +units=m +no_defs"
    )
    aoi_area = _areas(aoi, local, ["aoi"])[(0,)]

    emits, emit_features, emit_ids = [], [], set()
    for item in _emit_items(emit_type, str(emit_version), bounds, start, end, timeout):
        emit_cloud = _cloud(item.get("cloud_cover"))
        if max_cloud_cover is not None and (
            emit_cloud is None or emit_cloud >= max_cloud_cover
        ):
            continue
        if not item.get("id") or not item.get("time_start"):
            continue
        t = _utc(item["time_start"])
        footprint = _emit_footprint(item, origin)
        if footprint is None or not start <= t <= end or item["id"] in emit_ids:
            continue
        emit_ids.add(item["id"])
        emit_features.append(({"e": len(emits)}, footprint))
        emits.append((item, t, emit_cloud))
    if not emits:
        return []
    emit_clip = terrio.layer_algebra(
        _layer(emit_features),
        aoi,
        "intersection",
        keep_lower_dimension_geometries=False,
        input_prefix="",
        method_prefix="aoi_",
    )
    covered = {key[0] for key, a in _areas(emit_clip, local, ["e"]).items() if a > 0}
    if not covered:
        return []

    try:
        start_s2 = min(emits[i][1] for i in covered) - gap
        end_s2 = max(emits[i][1] for i in covered) + gap
    except OverflowError as exc:
        raise ValueError("max_time_gap_hours is too large.") from exc
    scenes, s2_features, s2_ids = [], [], set()
    for s2 in _s2_items(s2_type, aoi_wkt, start_s2, end_s2, timeout):
        geo = s2.get("GeoFootprint")
        s2_start = (s2.get("ContentDate") or {}).get("Start")
        if not geo or not s2.get("Id") or not s2_start or s2["Id"] in s2_ids:
            continue
        s2_cloud = next(
            (
                _cloud(a.get("Value"))
                for a in s2.get("Attributes", [])
                if a.get("Name") == "cloudCover"
            ),
            None,
        )
        if max_cloud_cover is not None and (
            s2_cloud is None or s2_cloud >= max_cloud_cover
        ):
            continue
        s2_ids.add(s2["Id"])
        # Unwrap like the EMIT footprints so tiles near the antimeridian
        # line up with the AOI.
        geo = dict(geo, coordinates=_unwrap_coordinates(geo["coordinates"], origin))
        s2_features.append(({"s": len(scenes)}, geo))
        scenes.append((s2, _utc(s2_start), s2_cloud))
    if not scenes:
        return []
    clipped = {}
    for feature in emit_clip.to_geojson()["features"]:
        clipped.setdefault(feature["properties"]["e"], []).append(feature)
    pair_areas = {}
    for e in sorted(covered):
        # Intersect only Sentinel-2 scenes inside this scene's time window, so
        # long searches do not build geometry for pairs years apart.
        candidates = [
            i for i, scene in enumerate(scenes) if abs(scene[1] - emits[e][1]) <= gap
        ]
        if not candidates:
            continue
        emit_layer = terrio.Layer.from_geojson(
            {
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "properties": {"e": e},
                        "geometry": f["geometry"],
                    }
                    for f in clipped[e]
                ],
            }
        )
        # The EMIT side is already clipped to the AOI, so this is the joint
        # footprint inside the AOI.
        shared = terrio.layer_algebra(
            emit_layer,
            _layer([s2_features[i] for i in candidates]),
            "intersection",
            keep_lower_dimension_geometries=False,
            input_prefix="",
            method_prefix="",
        )
        pair_areas.update(_areas(shared, local, ["e", "s"]))

    results = []
    for (e, s), shared_area in pair_areas.items():
        emit, emit_time, emit_cloud = emits[e]
        s2, s2_time, s2_cloud = scenes[s]
        delta = abs(s2_time - emit_time)
        fraction = min(shared_area / aoi_area, 1.0)
        if delta > gap or not fraction > 0 or fraction < min_overlap_fraction:
            continue
        results.append(
            {
                "emit_id": emit["id"],
                "emit_product": (
                    emit.get("producer_granule_id") or emit.get("title") or emit["id"]
                ),
                "emit_level": level,
                "emit_datetime": _iso(emit_time),
                "emit_cloud_cover": emit_cloud,
                "s2_id": s2["Id"],
                "s2_product": s2.get("Name") or s2["Id"],
                "s2_level": s2_level,
                "s2_datetime": _iso(s2_time),
                "s2_cloud_cover": s2_cloud,
                "time_gap_hours": delta.total_seconds() / 3600,
                "overlap_fraction": fraction,
                "overlap_km2": shared_area / 1e6,
            }
        )
    results.sort(
        key=lambda n: (
            n["time_gap_hours"],
            -n["overlap_fraction"],
            n["emit_product"],
            n["s2_product"],
        )
    )
    return results[:limit]
