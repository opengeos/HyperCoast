# SPDX-FileCopyrightText: 2026 Bingqing Liu
# SPDX-License-Identifier: MIT

"""Download and verify the immutable artifacts before model deserialization."""

import hashlib
import io
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError, URLError
from urllib.request import urlopen
from zipfile import ZipFile

MODEL_VERSION = "emit-model-v1"
_RELEASE = "https://github.com/opengeos/HyperCoast/releases/download/emit-model-v1/emit-model-v1.zip"
# The exact public source snapshot also lets a fork PR run before upstream publishes the asset.
_SOURCE = "https://raw.githubusercontent.com/bingqing-liu/Coastal-Water-Quality/06fe425b5e06362b2aa89c48c5eac083b8e2742e/emit/workflow/model/"
_ARCHIVE_HASH = "3771a49425f896a04716da44b6be47dbb499f6da006d00bed9715178c6d2e028"
_HASHES = {
    "Chl-a/best_model_minloss.pth": "bde4e609b9fa8c8041127166ca6888d5666aa9950d07da5e64c9111a301b8117",
    "TSS/best_model_minloss.pth": "d5dee691cfa3e5c54d2d3198dcb7df0aa64be5cbb7cbeeba7aa60ef048b650a7",
    "TSS/scaler.pt": "b8f998983a17367d2ec647d1a3d33b9ecfbbcf730d39c54af8bf252a093039f1",
    "TSS/scalers_Rrs_real.pkl": "059468214442c165da534702d6e259ea1302bba7aa6455a643a507f369fa32ff",
    "aCDOM440/best_model_minloss.pth": "45aa48a33c04cb5ccdb1e7fb4997eea66b23560ba62b64e2c22433ca2aa3d728",
    "aCDOM440/scaler.pt": "6cd0c8749faa27f114f5e60b959c011f9bf031c1ed2d25f14b8c0224a4ed56c5",
    "aCDOM440/scalers_Rrs_real.pkl": "9158ed66f7d96880a155280b9bb5a0af16d79ac3844819224be69adc1fb66a4f",
}


def _sha(data):
    """Return the SHA-256 hex digest of ``data``.

    Args:
        data (bytes): The bytes to hash.

    Returns:
        str: The hex digest.
    """
    return hashlib.sha256(data).hexdigest()


def _get(url, limit):
    """Download ``url``, refusing a response larger than ``limit`` bytes.

    Args:
        url (str): The URL to fetch.
        limit (int): The largest accepted response size in bytes.

    Returns:
        bytes: The response body.
    """
    with urlopen(url, timeout=60) as response:
        data = response.read(limit + 1)
    if len(data) > limit:
        raise RuntimeError(f"Unexpected EMIT model asset size: {url}")
    return data


def _write_verified(path, data, expected):
    """Atomically write ``data`` to ``path`` after checking its digest.

    Args:
        path (Path): Destination file.
        data (bytes): File contents.
        expected (str): Expected SHA-256 hex digest.

    Raises:
        RuntimeError: If the digest of ``data`` does not match.
    """
    if _sha(data) != expected:
        raise RuntimeError(f"EMIT model artifact checksum mismatch: {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as out:
        tmp = Path(out.name)
        out.write(data)
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def get_artifacts():
    """Return the verified v1 cache, refreshing missing or damaged files.

    The models are unpickled after this check, so the cache directory
    (``HYPERCOAST_CACHE_DIR`` or ``~/.cache/hypercoast``) must be writable
    only by trusted users.

    Returns:
        Path: The cache directory holding the verified model files.
    """
    cache = (
        Path(
            os.environ.get(
                "HYPERCOAST_CACHE_DIR", Path.home() / ".cache" / "hypercoast"
            )
        )
        / MODEL_VERSION
    )
    missing = {
        name: digest
        for name, digest in _HASHES.items()
        if not (cache / name).is_file() or _sha((cache / name).read_bytes()) != digest
    }
    if not missing:
        return cache
    try:
        try:
            bundle = _get(_RELEASE, 2_000_000)
        except HTTPError as error:
            if error.code != 404:
                raise
            # Until the release asset is published, fetch the same pinned files
            # from the upstream commit; every file is checked against _HASHES.
            for name, digest in missing.items():
                _write_verified(cache / name, _get(_SOURCE + name, 1_000_000), digest)
            return cache
    except URLError as error:
        raise RuntimeError(
            f"Could not download the EMIT model files ({error}). Check the network "
            f"connection, or place the verified files under {cache}; set "
            "HYPERCOAST_CACHE_DIR to use another cache root."
        ) from error
    if _sha(bundle) != _ARCHIVE_HASH:
        raise RuntimeError("EMIT model archive checksum mismatch")
    with ZipFile(io.BytesIO(bundle)) as archive:
        for name, digest in missing.items():
            _write_verified(cache / name, archive.read(name), digest)
    return cache
