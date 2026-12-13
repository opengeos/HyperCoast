# SPDX-FileCopyrightText: 2026 Bingqing Liu
#
# SPDX-License-Identifier: MIT

"""Read-only download of already delivered PlanetScope scene products."""

from __future__ import annotations

import errno
import os
import re
import shutil
import tempfile
from pathlib import Path
from urllib.parse import urljoin, urlsplit
from uuid import UUID
from zipfile import ZipFile

try:  # requests is unavailable in Pyodide; only downloads need it.
    import requests
except ImportError:  # pragma: no cover
    requests = None  # type: ignore[assignment]

_ORDERS = "https://api.planet.com/compute/ops/orders/v2"
_SCENE = r"(?P<scene>\d{8}_\d{6}_\d{2}_[a-z0-9]+)"
_SR = re.compile(
    rf"{_SCENE}_3B_AnalyticMS_SR_8b(?P<clip>_clip)?\.tiff?",
    re.IGNORECASE,
)
_MASK = re.compile(rf"{_SCENE}_3B_udm2(?P<clip>_clip)?\.tiff?", re.IGNORECASE)
_BUNDLE = "analytic_8b_sr_udm2"
_REDIRECTS = {301, 302, 303, 307, 308}


def _delivery_host(url):
    """Check that a delivery URL points at a Planet or cloud storage host.

    This is a coarse guard: the Planet credential is never sent to delivery
    hosts and every payload is checked as a TIFF or ZIP, so it narrows where
    data comes from rather than forming a trust boundary.

    Args:
        url: Signed delivery URL returned by the Orders API.

    Raises:
        ValueError: If the URL is not plain HTTPS to an expected host.
    """
    parsed = urlsplit(url)
    host = parsed.hostname or ""
    if (
        parsed.scheme != "https"
        or parsed.username is not None
        or parsed.password is not None
        or parsed.port not in (None, 443)
        or not (
            host == "api.planet.com"
            or host == "storage.googleapis.com"
            or host.endswith(".storage.googleapis.com")
            or host.endswith(".amazonaws.com")
        )
    ):
        raise ValueError("Planet returned an unsupported HTTPS delivery address.")


def _publish(staged, output):
    """Publish a staged file without replacing an existing output.

    A hard link is atomic and fails if the output exists. Filesystems without
    hard links (FAT/exFAT, some network or container mounts) fall back to a
    rename after an existence check.

    Args:
        staged: Fully written temporary file.
        output: Final output path.

    Raises:
        FileExistsError: If the output already exists.
    """
    try:
        os.link(staged, output)
    except FileExistsError:
        raise
    except OSError as exc:
        # Real write failures are not a missing hard-link feature.
        if exc.errno in (errno.ENOSPC, errno.EROFS, errno.EACCES, errno.EDQUOT):
            raise
        # Not atomic: a concurrent writer could land between the check and
        # the rename, which only matters on filesystems without hard links.
        if output.exists():
            raise FileExistsError(output) from None
        os.replace(staged, output)


def _unsigned(request):
    """Suppress requests' ambient netrc authentication for signed assets.

    Args:
        request: The prepared request.

    Returns:
        The request, unchanged and without an Authorization header.
    """
    return request


def _save_asset(url, output, *, archive=False):
    """Stream a signed URL without sending the account credential to delivery hosts.

    Args:
        url: Signed delivery URL.
        output: Destination path; must not exist yet.
        archive: Skip the TIFF signature check for a ZIP delivery.

    Returns:
        The output path.

    Raises:
        FileExistsError: If the output already exists.
        ValueError: If the host is unexpected or the payload is not a TIFF.
        RuntimeError: If the download fails, is empty or is truncated.
    """
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    try:
        with tempfile.TemporaryDirectory(dir=output.parent, prefix=".planet-") as tmp:
            staged = Path(tmp) / output.name
            for _ in range(8):
                _delivery_host(url)
                with requests.get(
                    url,
                    auth=_unsigned,
                    stream=True,
                    allow_redirects=False,
                    timeout=(15, 120),
                ) as response:
                    if response.status_code in _REDIRECTS:
                        location = response.headers.get("Location")
                        if not location:
                            raise RuntimeError(
                                "Planet returned a redirect without a location."
                            )
                        url = urljoin(url, location)
                        continue
                    response.raise_for_status()
                    if response.status_code != 200:
                        raise RuntimeError("Planet did not return a complete asset.")
                    with staged.open("xb") as file:
                        for block in response.iter_content(chunk_size=1024 * 1024):
                            if block:
                                file.write(block)
                    size = staged.stat().st_size
                    if not size:
                        raise RuntimeError("Planet returned an empty asset.")
                    length = response.headers.get("Content-Length")
                    if length and not response.headers.get("Content-Encoding"):
                        if not length.isdigit() or size != int(length):
                            raise RuntimeError("Planet returned a truncated asset.")
                    with staged.open("rb") as file:
                        if not archive and file.read(4) not in (
                            b"II*\0",
                            b"MM\0*",
                            b"II+\0",
                            b"MM\0+",
                        ):
                            raise ValueError("Planet did not return a TIFF asset.")
                    # A simultaneous download must never replace a completed file.
                    _publish(staged, output)
                    return output
            raise RuntimeError("Planet returned too many delivery redirects.")
    except requests.RequestException as exc:
        status = exc.response.status_code if exc.response is not None else "network"
        # Requests errors can include the temporary download token in their URLs.
        raise RuntimeError(f"Planet asset download failed ({status}).") from None


def download_planetscope_sr(order_id, out_dir="data", *, api_key=None):
    """Download reflectance and matching UDM2 TIFFs from a completed Planet order.

    This function never creates an order, activates assets, or changes account state.
    Use an already delivered direct-download PSScene order (individual TIFFs or one ZIP) with the
    8-band `analytic_8b_sr_udm2` product bundle. Composites and
    cloud-only deliveries are not supported. It does not apply atmospheric correction.

    Args:
        order_id: UUID of an existing Planet Orders API order.
        out_dir: Local directory. Original filenames are kept under the order ID.
        api_key: Planet API key. Defaults to the PL_API_KEY environment variable.

    Returns:
        A mapping from scene ID to `{"reflectance": Path, "udm2": Path}`.

    Raises:
        ImportError: If `requests` is not installed.
        ValueError: If no API key is set, the order lacks the 8-band bundle,
            or the delivery has no matched SR and UDM2 pairs.
        RuntimeError: If the order is not successful or a download fails.
        FileExistsError: If an output file already exists.
    """
    if requests is None:
        raise ImportError("Downloading PlanetScope orders requires requests.")
    order_id = str(UUID(str(order_id)))
    api_key = api_key or os.environ.get("PL_API_KEY")
    if not api_key:
        raise ValueError("Set PL_API_KEY or pass a Planet API key.")
    r = requests.get(
        f"{_ORDERS}/{order_id}", auth=(api_key, ""), allow_redirects=False, timeout=30
    )
    r.raise_for_status()
    if r.status_code != 200:
        raise RuntimeError("Planet did not return order metadata.")
    order = r.json()
    if order.get("state") != "success":
        raise RuntimeError(
            "Enter an existing successful order; this helper does not create, "
            "activate, or wait for orders."
        )
    if not any(
        x.get("item_type") == "PSScene" and x.get("product_bundle") == _BUNDLE
        for x in order.get("products", [])
    ):
        raise ValueError(f"Order does not include the PSScene {_BUNDLE} bundle.")

    results = [
        item
        for item in order.get("_links", {}).get("results", [])
        if item.get("delivery", "success") == "success" and item.get("location")
    ]
    archives = [
        item for item in results if item.get("name", "").lower().endswith(".zip")
    ]
    dest = Path(out_dir) / order_id
    if archives:
        if len(archives) != 1:
            raise ValueError("Expected one delivered ZIP for this Planet order.")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            dir=dest.parent, prefix=".planet-order-"
        ) as tmp:
            zip_path = Path(tmp) / "delivery.zip"
            _save_asset(archives[0]["location"], zip_path, archive=True)
            return unpack_planetscope_sr(zip_path, dest)
    selected = _select_pairs(
        [(item.get("name", "").split("/")[-1], item["location"]) for item in results],
    )
    paths = _paths(selected, dest)
    for scene, pair in selected.items():
        for key, (_, location) in pair.items():
            _save_asset(location, paths[scene][key])
    return paths


def _select_pairs(entries):
    """Pair 8-band SR TIFFs with their UDM2 TIFFs by scene ID.

    Args:
        entries: Iterable of `(basename, reference)` tuples.

    Returns:
        A mapping from scene ID to `{"reflectance": (name, ref), "udm2": (name, ref)}`.

    Raises:
        ValueError: If a scene is ambiguous, none is found, or a mask is missing.
    """
    selected = {}
    masks = {}
    for name, reference in entries:
        sr = _SR.fullmatch(name)
        mask = _MASK.fullmatch(name)
        if sr:
            target, match = selected, sr
        elif mask:
            target, match = masks, mask
        else:
            continue
        key = match["scene"].lower()
        if key in target:
            raise ValueError(f"Ambiguous order delivery for PlanetScope scene {key}.")
        target[key] = (name, reference, bool(match["clip"]))
    if not selected:
        raise ValueError(
            "No directly downloadable 8-band surface-reflectance scene TIFFs."
        )
    if any(
        scene not in masks or masks[scene][2] != selected[scene][2]
        for scene in selected
    ):
        raise ValueError(
            "At least one delivered reflectance scene lacks matching UDM2."
        )
    return {
        scene: {"reflectance": item[:2], "udm2": masks[scene][:2]}
        for scene, item in selected.items()
    }


def _paths(pairs, dest):
    """Map selected pairs to output paths and refuse existing files.

    Args:
        pairs: Output of `_select_pairs`.
        dest: Output directory.

    Returns:
        A mapping from scene ID to `{"reflectance": Path, "udm2": Path}`.

    Raises:
        FileExistsError: If any output file already exists.
    """
    paths = {
        scene: {key: dest / pair[0] for key, pair in files.items()}
        for scene, files in pairs.items()
    }
    for pair in paths.values():
        for file in pair.values():
            if file.exists():
                raise FileExistsError(file)
    return paths


def unpack_planetscope_sr(archive, out_dir="data"):
    """Extract original 8-band SR and matching UDM2 TIFFs from an existing Planet ZIP.

    This operation is local and requires no Planet account. Only matched,
    original-filename TIFFs are exported. The ZIP is not changed.

    Args:
        archive: Path to a delivered Planet ZIP.
        out_dir: Output directory for the extracted TIFFs.

    Returns:
        A mapping from scene ID to `{"reflectance": Path, "udm2": Path}`.

    Raises:
        ValueError: If pairs are missing or a member is not a TIFF.
        FileExistsError: If an output file already exists.
    """
    with ZipFile(archive) as package:
        entries = [
            (info.filename.rsplit("/", 1)[-1], info)
            for info in package.infolist()
            if not info.is_dir()
        ]
        selected = _select_pairs(entries)
        dest = Path(out_dir)
        paths = _paths(selected, dest)
        dest.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest, prefix=".planet-") as tmp:
            for pair in selected.values():
                for name, member in pair.values():
                    # Never extract archive paths; only a validated flat basename.
                    stage = Path(tmp) / name
                    with package.open(member) as src, stage.open("xb") as dst:
                        signature = src.read(4)
                        if signature not in (b"II*\0", b"MM\0*", b"II+\0", b"MM\0+"):
                            raise ValueError("Planet ZIP member is not a TIFF asset.")
                        dst.write(signature)
                        shutil.copyfileobj(src, dst, length=1024 * 1024)
            for pair in paths.values():
                for output in pair.values():
                    _publish(Path(tmp) / output.name, output)
    return paths
