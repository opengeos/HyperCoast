# SPDX-FileCopyrightText: 2026 Bingqing Liu
# SPDX-License-Identifier: MIT
# Inference-only adaptation of bingqing-liu/Coastal-Water-Quality (678598f).
"""Resolve and verify the pinned original MSI weights and fitted scalers."""

import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import URLError
from urllib.request import urlopen

MODEL_VERSION = "msi-model-v1"
_MAX_ARTIFACT_BYTES = 2_000_000
_CHUNK_SIZE = 65_536
_SOURCE = "https://raw.githubusercontent.com/bingqing-liu/S2-Water-Quality/76baa0251594d284fad2160548949524573ee10e/model/"
_HASHES = {
    "aCDOM440/best_model_minloss.pth": "2d04ac06fd9c5bc182954deb705c6f1b30065cb32457095e23f20fdea00bfe24",
    "aCDOM440/scaler.pt": "ca238bd17eecf11beffb1fa72d9fe7fd0eca055e42c451690c04433ac37467e8",
    "aCDOM440/scalers_Rrs_real.pkl": "3e0aeb6cf5f40f4b3d18fdad3e588f71c71528ee98cbfc1bc999a23f8a30d81f",
    "Chl-a/best_model_minloss.pth": "2c1eb61c77063a15e59cb49f13e55997e4ecffe2af96ba18c3d274ce6fdda1d7",
    "TSS/best_model_minloss.pth": "9cafdc3b5e667c097139de7b9083c02c4fe19628683c77e27ff80594a46482cb",
    "TSS/scaler.pt": "07bc2b094929bdb8d83b85fb2f5b5e60330e66b892b8316c7dab83ff05b0f898",
    "TSS/scalers_Rrs_real.pkl": "673b337875437f76ffc4ad5fd15e75c54a500ccd9ba0cbc810a060e6d9f9a09d",
}


def get_asset(name, cache_dir=None):
    """Return the atomically cached file, checking SHA-256 on every use."""
    expected = _HASHES[name]
    if cache_dir is None:
        cache_dir = os.environ.get(
            "HYPERCOAST_CACHE_DIR", Path.home() / ".cache" / "hypercoast"
        )
    cache_root = Path(cache_dir)
    destination = cache_root / MODEL_VERSION / name
    if (
        destination.is_file()
        and hashlib.sha256(destination.read_bytes()).hexdigest() == expected
    ):
        return destination
    chunks = []
    total = 0
    try:
        with urlopen(_SOURCE + name, timeout=60) as response:
            while True:
                chunk = response.read(_CHUNK_SIZE)
                if not chunk:
                    break
                total += len(chunk)
                if total > _MAX_ARTIFACT_BYTES:
                    raise RuntimeError(
                        f"MSI model artifact exceeds {_MAX_ARTIFACT_BYTES} bytes: {name}"
                    )
                chunks.append(chunk)
    except (URLError, OSError) as exc:
        raise RuntimeError(
            f"Could not download MSI model artifact {name!r} into {cache_root}: {exc}"
        ) from exc
    data = b"".join(chunks)
    if hashlib.sha256(data).hexdigest() != expected:
        raise RuntimeError(f"MSI model artifact checksum mismatch: {name}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return destination
