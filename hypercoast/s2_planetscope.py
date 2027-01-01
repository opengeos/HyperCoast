# SPDX-FileCopyrightText: 2026 Bingqing Liu
#
# SPDX-License-Identifier: MIT
"""Find same-day Sentinel-2 and eight-band PlanetScope scenes."""

import os
from collections import defaultdict
from datetime import date, datetime, time, timezone
from pathlib import Path
from urllib.parse import urljoin, urlsplit
from uuid import UUID
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .msi_download import download_msi_l2a
from .pair_search import (
    _areas,
    _cloud,
    _iso,
    _layer,
    _number,
    _s2_items,
    _unwrap_coordinates,
    _utc,
)
from .planetscope import download_planetscope_sr

_PLANET = "https://api.planet.com"
_SEARCH = f"{_PLANET}/data/v1/quick-search"
_BUNDLE = "analytic_8b_sr_udm2"


def _planet_items(geometry, start, stop, api_key, timeout):
    """Yield authorized eight-band Planet catalog items without ordering.

    Args:
        geometry: GeoJSON AOI polygon.
        start: Inclusive UTC start datetime.
        stop: Inclusive UTC end datetime.
        api_key: Planet Data API key.
        timeout: Request timeout in seconds.

    Yields:
        Planet PSScene catalog item dictionaries.
    """
    import requests

    filters = [
        {"type": "GeometryFilter", "field_name": "geometry", "config": geometry},
        {
            "type": "DateRangeFilter",
            "field_name": "acquired",
            "config": {"gte": _iso(start), "lte": _iso(stop)},
        },
        {
            "type": "StringInFilter",
            "field_name": "quality_category",
            "config": ["standard"],
        },
        {"type": "AssetFilter", "config": ["ortho_analytic_8b_sr"]},
        {"type": "AssetFilter", "config": ["ortho_udm2"]},
        {"type": "PermissionFilter", "config": ["assets:download"]},
    ]
    payload = {
        "item_types": ["PSScene"],
        "filter": {"type": "AndFilter", "config": filters},
    }
    url, seen = _SEARCH, set()
    while url:
        target = urlsplit(url)
        if (
            target.scheme != "https"
            or target.netloc != "api.planet.com"
            or not target.path.startswith("/data/v1/")
            or url in seen
        ):
            raise RuntimeError("Unexpected or repeated Planet Data API page URL.")
        seen.add(url)
        response = requests.request(
            "POST" if payload is not None else "GET",
            url,
            json=payload,
            auth=(api_key, ""),
            allow_redirects=False,
            timeout=timeout,
        )
        response.raise_for_status()
        if response.status_code != 200:
            raise RuntimeError("Planet Data API did not return a search result.")
        page = response.json()
        if not isinstance(page.get("features"), list):
            raise RuntimeError("Planet Data API returned a malformed result.")
        yield from page["features"]
        next_page = (page.get("_links") or {}).get("_next")
        url, payload = urljoin(url, next_page) if next_page else None, None


def _planet_cloud(properties):
    """Return Planet scene cloud cover as a percentage.

    Args:
        properties: Planet PSScene catalog properties.

    Returns:
        Cloud percentage, or None if missing or invalid. The documented
        cloud_cover field is a fraction in [0, 1]; cloud_percent is [0, 100].
    """
    if properties.get("cloud_percent") is not None:
        return _cloud(properties["cloud_percent"])
    fraction = _cloud(properties.get("cloud_cover"))
    return fraction * 100 if fraction is not None and fraction <= 1 else None


def search_s2_planetscope_pairs(
    bbox,
    dates,
    *,
    api_key=None,
    date_timezone="UTC",
    max_time_gap_hours=24,
    min_overlap_fraction=0.5,
    max_cloud_cover=10,
    limit=20,
    timeout=60,
):
    """Return same-day Sentinel-2 L2A and PlanetScope eight-band SR candidates.

    Args:
        bbox: WGS84 west, south, east, north. Antimeridian boxes are unsupported.
        dates: Two inclusive ISO calendar dates, interpreted in date_timezone.
        api_key: Planet Data API key, or set PL_API_KEY.
        date_timezone: IANA timezone defining "same day" (UTC by default).
        max_time_gap_hours: Additional absolute cap, at most 24 hours.
        min_overlap_fraction: Minimum joint footprint fraction of the bbox.
        max_cloud_cover: Maximum whole-scene cloud percentage for each sensor.
            Zero requires reported zero; None disables the scene-cloud filter.
        limit: Maximum number of pairs, or None to return all.
        timeout: Timeout in seconds per catalog request.

    Returns:
        Candidate dictionaries ordered by time gap, then shared area. No cloud
        mask or sunglint check is performed on pixels at this stage. The result
        does not order, activate, or download Planet assets. Search requires terrio.
    """
    import terrio

    try:
        west, south, east, north = map(float, bbox)
        start_date, end_date = map(date.fromisoformat, dates)
    except (TypeError, ValueError) as exc:
        raise ValueError("Supply a WGS84 bbox and two YYYY-MM-DD dates.") from exc
    if not (
        -180 <= west < east <= 180
        and east - west < 180
        and -90 <= south < north <= 90
        and start_date <= end_date
    ):
        raise ValueError("Invalid bbox or date range.")
    gap = _number("max_time_gap_hours", max_time_gap_hours)
    overlap = _number("min_overlap_fraction", min_overlap_fraction)
    if not (0 <= gap <= 24 and 0 <= overlap <= 1):
        raise ValueError("Use a gap of 0-24 hours and an overlap fraction of 0-1.")
    if max_cloud_cover is not None:
        max_cloud_cover = _number("max_cloud_cover", max_cloud_cover)
        if not 0 <= max_cloud_cover <= 100:
            raise ValueError("max_cloud_cover must be a percentage from 0 to 100.")
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("limit must be a positive integer or None.")
    api_key = api_key or os.environ.get("PL_API_KEY")
    if not api_key:
        raise ValueError("Set PL_API_KEY or pass a Planet Data API key.")
    timeout = _number("timeout", timeout)
    if timeout <= 0:
        raise ValueError("timeout must be positive.")
    try:
        tz = ZoneInfo(date_timezone)
    except (ZoneInfoNotFoundError, TypeError, ValueError) as exc:
        raise ValueError(f"Unknown timezone: {date_timezone!r}") from exc
    start = datetime.combine(start_date, time.min, tz).astimezone(timezone.utc)
    stop = datetime.combine(end_date, time.max, tz).astimezone(timezone.utc)
    ring = [[west, south], [east, south], [east, north], [west, north], [west, south]]
    geom = {"type": "Polygon", "coordinates": [ring]}
    wkt = "POLYGON((" + ", ".join(f"{x} {y}" for x, y in ring) + "))"
    local = (
        f"+proj=laea +lat_0={(south + north) / 2} +lon_0={(west + east) / 2} "
        "+datum=WGS84 +units=m +no_defs"
    )
    aoi = _layer([({"aoi": 0}, geom)])
    aoi_area = _areas(aoi, local, ["aoi"])[(0,)]

    def allowed(cloud):
        return max_cloud_cover is None or (
            cloud is not None and cloud <= max_cloud_cover
        )

    def intersection(first, second):
        return terrio.layer_algebra(
            first,
            second,
            "intersection",
            keep_lower_dimension_geometries=False,
            input_prefix="",
            method_prefix="",
        )

    def normalize(g):
        return dict(
            g, coordinates=_unwrap_coordinates(g["coordinates"], (west + east) / 2)
        )

    s2_by_date, seen_s2 = defaultdict(list), set()
    for item in _s2_items("S2MSI2A", wkt, start, stop, timeout):
        product, geometry = item.get("Name"), item.get("GeoFootprint")
        timestamp = (item.get("ContentDate") or {}).get("Start")
        cloud = next(
            (
                _cloud(a.get("Value"))
                for a in item.get("Attributes", [])
                if a.get("Name") == "cloudCover"
            ),
            None,
        )
        if (
            not product
            or not geometry
            or not timestamp
            or product in seen_s2
            or not allowed(cloud)
        ):
            continue
        acquired = _utc(timestamp)
        if start <= acquired <= stop:
            seen_s2.add(product)
            s2_by_date[acquired.astimezone(tz).date()].append(
                (product, normalize(geometry), acquired, cloud)
            )
    if not s2_by_date:
        return []

    results, seen_planet = [], set()
    for item in _planet_items(geom, start, stop, api_key, timeout):
        scene, geometry = item.get("id"), item.get("geometry")
        props = item.get("properties") or {}
        cloud = _planet_cloud(props)
        if (
            not scene
            or not geometry
            or scene in seen_planet
            or not props.get("acquired")
            or not allowed(cloud)
        ):
            continue
        acquired = _utc(props["acquired"])
        if not start <= acquired <= stop:
            continue
        day = acquired.astimezone(tz).date()
        candidates = [
            s
            for s in s2_by_date[day]
            if abs((s[2] - acquired).total_seconds()) <= 3600 * gap
        ]
        if not candidates:
            continue
        seen_planet.add(scene)
        ps = intersection(_layer([({"ps": 0}, normalize(geometry))]), aoi)
        if not ps.to_geojson()["features"]:
            continue
        shared = intersection(
            ps, _layer([({"s2": i}, x[1]) for i, x in enumerate(candidates)])
        )
        for (i,), area in _areas(shared, local, ["s2"]).items():
            fraction = min(area / aoi_area, 1.0)
            if area <= 0 or fraction < overlap:
                continue
            s2_name, _, s2_time, s2_cloud = candidates[i]
            results.append(
                {
                    "date": day.isoformat(),
                    "planet_id": scene,
                    "s2_product": s2_name,
                    "planet_datetime": _iso(acquired),
                    "s2_datetime": _iso(s2_time),
                    "time_gap_hours": abs((s2_time - acquired).total_seconds()) / 3600,
                    "overlap_fraction": fraction,
                    "planet_cloud_cover": cloud,
                    "s2_cloud_cover": s2_cloud,
                    "quality_status": "catalog_candidate",
                }
            )
    results.sort(
        key=lambda x: (
            x["time_gap_hours"],
            -x["overlap_fraction"],
            x["planet_id"],
            x["s2_product"],
        )
    )
    return results[:limit]


def download_s2_planetscope_pair(
    pair, planet_order_id, out_dir="data", *, api_key=None, access_token=None
):
    """Download the selected pair, using a pre-existing single-scene Planet order.

    The order must already have succeeded with the matching PSScene and an
    eight-band SR/UDM2 bundle. No paid orders or asset activations are created.
    Args:
        pair: Candidate mapping with planet_id and s2_product.
        planet_order_id: ID of the already delivered single-scene order.
        out_dir: Directory for the existing ordered assets and SAFE.
        api_key: Planet Orders API key.
        access_token: Copernicus Data Space token.

    Returns:
        Mapping with Sentinel-2 SAFE, PlanetScope reflectance, and UDM2 paths.
    """
    import requests

    api_key = api_key or os.environ.get("PL_API_KEY")
    if not api_key:
        raise ValueError("Set PL_API_KEY or pass a Planet Orders API key.")
    order_id = str(UUID(str(planet_order_id)))
    try:
        planet_id, s2_product = pair["planet_id"], pair["s2_product"]
    except (KeyError, TypeError) as exc:
        raise ValueError("Pair must contain planet_id and s2_product.") from exc
    if not all(isinstance(value, str) and value for value in (planet_id, s2_product)):
        raise ValueError("Pair must contain nonempty planet_id and s2_product.")
    response = requests.get(
        f"{_PLANET}/compute/ops/orders/v2/{order_id}",
        auth=(api_key, ""),
        timeout=30,
        allow_redirects=False,
    )
    response.raise_for_status()
    if response.status_code != 200:
        raise RuntimeError("Planet did not return order metadata.")
    order = response.json()
    products = order.get("products", [])
    if (
        order.get("state") != "success"
        or len(products) != 1
        or products[0].get("item_type") != "PSScene"
        or products[0].get("product_bundle") != _BUNDLE
        or products[0].get("item_ids") != [planet_id]
    ):
        raise ValueError(
            "Provide the delivered eight-band SR/UDM2 order for only the selected Planet scene."
        )
    out_dir = Path(out_dir)
    assets = download_planetscope_sr(order_id, out_dir=out_dir, api_key=api_key)
    if planet_id not in assets:
        raise RuntimeError(
            "The completed order did not contain the selected Planet scene."
        )
    s2 = download_msi_l2a(s2_product, out_dir=out_dir, access_token=access_token)
    return {"s2_safe": s2, **assets[planet_id]}


def assess_s2_planetscope_quality(
    s2_safe, udm2, bbox, *, glint_free=None, min_common_coverage=0.95
):
    """Screen the shared AOI using S2 SCL and Planet UDM2; require glint review.

    S2 clouds, cirrus, cloud shadow, and snow/ice fail screening. For Planet,
    any observed non-clear UDM2 pixel contributing to an S2 quality pixel
    fails screening. Pixels unobserved in either sensor count against common
    coverage. SCL classes 0, 1, 2 and 7 (no data, saturated/defective,
    dark area, unclassified) are conservatively excluded from common
    observed coverage. This checks the masks, not ground truth.

    Args:
        s2_safe: Extracted S2 L2A SAFE containing one 20 m SCL image.
        udm2: Matching eight-band PlanetScope UDM2/UDM2.1 GeoTIFF.
        bbox: West, south, east, north in WGS84.
        glint_free: Pass True only after visually reviewing both acquisitions
            over the study area. False rejects, and None leaves glint unreviewed.
        min_common_coverage: Required observed fraction of the study area.

    Returns:
        Coverage and screen counts on the S2 SCL grid, and a quality status.
        Requires HyperCoast's legacy extra (rasterio).
    """
    import numpy as np
    import rasterio
    from rasterio.features import geometry_mask
    from rasterio.warp import Resampling, reproject, transform_bounds, transform_geom
    from rasterio.windows import Window, bounds, from_bounds

    if glint_free is not None and type(glint_free) is not bool:
        raise ValueError("glint_free must be True, False, or None.")
    minimum = _number("min_common_coverage", min_common_coverage)
    if not 0 <= minimum <= 1:
        raise ValueError("min_common_coverage must be between 0 and 1.")
    west, south, east, north = map(float, bbox)
    if not (-180 <= west < east <= 180 and -90 <= south < north <= 90):
        raise ValueError("Supply a valid, non-antimeridian WGS84 bbox.")
    ring = [[west, south], [east, south], [east, north], [west, north], [west, south]]
    geom = {"type": "Polygon", "coordinates": [ring]}
    matches = sorted(Path(s2_safe).glob("GRANULE/*/IMG_DATA/R20m/*_SCL_20m.jp2"))
    if len(matches) != 1:
        raise ValueError("Expected one 20 m SCL file in the extracted Sentinel-2 SAFE.")

    def covering_window(extent, transform):
        w = from_bounds(*extent, transform=transform)
        x, y = int(np.floor(w.col_off)), int(np.floor(w.row_off))
        return Window(
            x,
            y,
            int(np.ceil(w.col_off + w.width)) - x,
            int(np.ceil(w.row_off + w.height)) - y,
        )

    with rasterio.open(matches[0]) as scl, rasterio.open(udm2) as qa:
        if qa.count != 8:
            raise ValueError("Expected an eight-band Planet UDM2 or UDM2.1 raster.")
        w = covering_window(
            transform_bounds("EPSG:4326", scl.crs, west, south, east, north),
            scl.transform,
        )
        if w.width * w.height > 20_000_000:
            raise ValueError("Select a smaller AOI for the mask screen.")
        # Read only native pixels and explicitly fill areas outside the tile.
        # A boundless read may introduce a VRT even for an in-bounds window.
        scl_data = np.zeros((int(w.height), int(w.width)), dtype=scl.dtypes[0])
        scl_limits = Window(0, 0, scl.width, scl.height)
        if rasterio.windows.intersect(w, scl_limits):
            overlap = w.intersection(scl_limits)
            row = int(overlap.row_off - w.row_off)
            col = int(overlap.col_off - w.col_off)
            data = scl.read(1, window=overlap)
            scl_data[row : row + data.shape[0], col : col + data.shape[1]] = data
        grid = scl.window_transform(w)
        inside = geometry_mask(
            [transform_geom("EPSG:4326", scl.crs, geom)],
            out_shape=scl_data.shape,
            transform=grid,
            invert=True,
        )
        total = int(inside.sum())
        if total == 0:
            raise ValueError("AOI has no Sentinel-2 SCL pixel centers.")
        extent = transform_bounds(scl.crs, qa.crs, *bounds(w, scl.transform))
        qwin = covering_window(extent, qa.transform)
        limits = Window(0, 0, qa.width, qa.height)
        planet_valid = np.zeros(scl_data.shape, dtype="uint8")
        planet_bad = np.zeros_like(planet_valid)
        if rasterio.windows.intersect(qwin, limits):
            # One-pixel zero padding prevents partial footprints at the UDM2
            # edge from becoming valid after minimum resampling.
            qwin = qwin.intersection(limits)
            padded = Window(
                qwin.col_off - 1, qwin.row_off - 1, qwin.width + 2, qwin.height + 2
            )
            overlap = padded.intersection(limits)
            row = int(overlap.row_off - padded.row_off)
            col = int(overlap.col_off - padded.col_off)
            clear, flags = qa.read([1, 8], window=overlap)
            observed = (flags & 1) == 0
            for observed_src, target, method in (
                (observed, planet_valid, Resampling.min),
                (observed & (clear != 1), planet_bad, Resampling.max),
            ):
                source = np.zeros(
                    (int(padded.height), int(padded.width)), dtype="uint8"
                )
                h, width = observed_src.shape
                source[row : row + h, col : col + width] = observed_src
                reproject(
                    source,
                    target,
                    src_transform=qa.window_transform(padded),
                    src_crs=qa.crs,
                    dst_transform=grid,
                    dst_crs=scl.crs,
                    # Keep binary zero (clear or not observed) distinct from
                    # warp NoData. GDAL can replace a valid value equal to
                    # dst_nodata with a neighbor, turning zero into one.
                    src_nodata=255,
                    dst_nodata=255,
                    resampling=method,
                )
    s2_clear = np.isin(scl_data, (4, 5, 6))
    s2_bad = np.isin(scl_data, (3, 8, 9, 10, 11))
    common = inside & (s2_clear | s2_bad) & (planet_valid == 1)
    bad = common & (s2_bad | (planet_bad == 1))
    coverage = int(common.sum()) / total
    n_bad = int(bad.sum())
    if n_bad or glint_free is False:
        status = "rejected_glint" if glint_free is False else "rejected_mask"
    elif coverage < minimum or not common.any():
        status = "insufficient_coverage"
    else:
        status = "accepted" if glint_free is True else "needs_glint_review"
    return {
        "status": status,
        "aoi_scl_pixels": total,
        "common_scl_pixels": int(common.sum()),
        "common_coverage": coverage,
        "masked_scl_pixels": n_bad,
        "glint_reviewed_clear": glint_free,
    }


def read_s2_planetscope_reflectance(paths, bbox):
    """Read only the study area and return georeferenced reflectance for both sensors.

    Args:
        paths: Mapping with s2_safe, reflectance, and udm2 from the pair downloader.
        bbox: WGS84 west, south, east, north bounds.

    Returns:
        Sentinel-2 MSI and PlanetScope DataArrays ordered band, y, x. MSI
        uses a 20 m nearest-neighbor grid; PlanetScope uses its delivered grid
        and masks unobserved pixels without hiding cloud-covered observations.
    """
    import rioxarray  # noqa: F401
    from affine import Affine

    from .msi_l2a import read_msi_l2a
    from .planetscope_reader import read_planetscope_sr

    bands = (
        "B01",
        "B02",
        "B03",
        "B04",
        "B05",
        "B06",
        "B07",
        "B08",
        "B8A",
        "B09",
        "B11",
        "B12",
    )
    msi = read_msi_l2a(
        paths["s2_safe"],
        bands=bands,
        target_resolution=20,
        bounds=bbox,
        backend="legacy",
    )
    planet = read_planetscope_sr(
        paths["reflectance"],
        paths["udm2"],
        mask="observed",
        bounds=bbox,
        backend="legacy",
    )

    def georeference(array, dataset):
        return (
            array.rio.write_crs(dataset.attrs["crs"])
            .rio.write_transform(Affine(*dataset.attrs["transform"]))
            .rio.write_nodata(float("nan"))
        )

    return georeference(msi[list(bands)].to_array(dim="band"), msi), georeference(
        planet.reflectance, planet
    )


def plot_s2_planetscope_rgb(msi, planet, bbox, *, vmin=0.0, vmax=0.2):
    """Plot calibrated RGB of both sensors on one geographic view for QA.

    Args:
        msi: Sentinel-2 MSI reflectance DataArray with named bands.
        planet: PlanetScope reflectance DataArray with named bands.
        bbox: WGS84 west, south, east, north bounds.
        vmin: Lower shared linear reflectance display limit.
        vmax: Upper shared linear reflectance display limit.

    Returns:
        Matplotlib Figure. Regridding here is only for display, not fusion.
    """
    from math import isfinite

    import matplotlib.pyplot as plt
    import numpy as np
    import rioxarray  # noqa: F401
    from rasterio.transform import from_bounds
    from rasterio.warp import transform_bounds

    if not (isfinite(vmin) and isfinite(vmax) and vmin < vmax):
        raise ValueError("Set finite display limits with vmin less than vmax.")
    left, bottom, right, top = transform_bounds("EPSG:4326", "EPSG:3857", *bbox)
    dx, dy = right - left, top - bottom
    if not dx > 0 or not dy > 0:
        raise ValueError("Supply a nonempty WGS84 bounding box.")
    scale = 900 / max(dx, dy)
    shape = (max(1, round(dy * scale)), max(1, round(dx * scale)))
    grid = from_bounds(left, bottom, right, top, shape[1], shape[0])
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
    for ax, array, bands, name in zip(
        axes,
        (msi, planet),
        (("B04", "B03", "B02"), ("red", "green", "blue")),
        ("Sentinel-2 MSI", "PlanetScope"),
    ):
        rgb = array.sel(band=list(bands)).rio.reproject(
            "EPSG:3857", transform=grid, shape=shape
        )
        values = np.moveaxis(rgb.values, 0, -1)
        stretched = np.clip((values - vmin) / (vmax - vmin), 0, 1)
        rgba = np.dstack((np.nan_to_num(stretched), np.isfinite(values).all(axis=-1)))
        ax.imshow(rgba, extent=(left, right, bottom, top))
        ax.set_title(name)
        ax.set_axis_off()
    return fig


def map_multispectral_reflectance(
    reflectance, rgb_bands, *, layer_name, vmin=0.0, vmax=0.2
):
    """Create a HyperCoast RGB map with full-band reflectance on clicks.

    Args:
        reflectance: Georeferenced DataArray in band, y, x order with named bands.
        rgb_bands: Three band names in red, green, blue order.
        layer_name: Map layer name.
        vmin: Lower linear reflectance display limit.
        vmax: Upper linear reflectance display limit.

    Returns:
        HyperCoast Map with the standard Spectral tool. The embedded preview
        does not need a local tile server, and values come from the input array.
    """
    import base64
    from io import BytesIO
    from math import isfinite

    import numpy as np
    import rioxarray  # noqa: F401
    from ipyleaflet import ImageOverlay
    from PIL import Image
    from rasterio.warp import transform_bounds

    from .hypercoast import Map

    if not (isfinite(vmin) and isfinite(vmax) and vmin < vmax):
        raise ValueError("Set finite display limits with vmin less than vmax.")
    if len(rgb_bands) != 3 or len(set(rgb_bands)) != 3:
        raise ValueError("Choose three distinct bands in RGB order.")
    if reflectance.rio.crs is None or reflectance.dims != ("band", "y", "x"):
        raise ValueError("Supply georeferenced reflectance in band, y, x order.")
    rgb = reflectance.sel(band=list(rgb_bands))
    pixel = max(abs(v) for v in rgb.rio.resolution())
    if rgb.rio.crs.is_geographic:
        # Approximate display resolution only; spectral values use the source grid.
        pixel *= 111320
    resolution = max(pixel, max(rgb.rio.width * pixel, rgb.rio.height * pixel) / 1100)
    rgb = rgb.rio.reproject("EPSG:3857", resolution=resolution)
    west, south, east, north = transform_bounds(
        rgb.rio.crs, "EPSG:4326", *rgb.rio.bounds()
    )
    values = np.moveaxis(rgb.values, 0, -1)
    stretched = np.nan_to_num(np.clip((values - vmin) / (vmax - vmin), 0, 1))
    rgba = np.dstack((stretched, np.isfinite(values).all(axis=-1)))
    buffer = BytesIO()
    Image.fromarray((rgba * 255).astype("uint8")).save(buffer, format="PNG")
    url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
    bounds = ((south, west), (north, east))
    layer = ImageOverlay(url=url, bounds=bounds, name=layer_name)
    m = Map()
    m.add_basemap("SATELLITE")
    m.add(layer)
    if not hasattr(m, "cog_layer_dict"):
        m.cog_layer_dict = {}
    band_numbers = np.arange(1, reflectance.sizes["band"] + 1)
    ds = (
        reflectance.assign_coords(band=band_numbers)
        .transpose("y", "x", "band")
        .to_dataset(name="data")
    )
    m.cog_layer_dict[layer_name] = {
        "hyper": "XARRAY",
        "xds": ds,
        "layer": layer,
        "reflectance_overlay": True,
        "band_names": reflectance.band.values,
    }
    m.fit_bounds(bounds)
    m.add("spectral")
    return m
