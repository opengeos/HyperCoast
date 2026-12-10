# SPDX-FileCopyrightText: 2026 Bingqing Liu
# SPDX-License-Identifier: MIT
# Model artifacts attributed to Coastal-Water-Quality at 06fe425.

"""Fetch and verify the pinned public PACE pretrained-model bundle."""

import hashlib
import os
import tempfile
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

_SOURCE = (
    "https://raw.githubusercontent.com/bingqing-liu/Coastal-Water-Quality/"
    "06fe425b5e06362b2aa89c48c5eac083b8e2742e/pace/workflow/models"
)
_VERSION = "pace-model-v1"
_HASHES = {
    "acdom/best_model_minloss.pth": "fcb6325733617a211c8ee76ef2f31f20e030cbeb8de25b4de07c1be0e6af35dc",
    "acdom/scaler.pt": "21d52c3070e012ea5b50d21b627ab3f398151d740cd14a49479eb6890f4c1c16",
    "acdom/scalers_Rrs_real.pkl": "4dd342fa00166b94fd284d11e305d8caa745a3f0b51e38e88248bed413a24d25",
    "chl-a/best_model_minloss.pth": "b9bb3d6f955ff970c7d5ee756d6c1b3a391762fd89ae2b4d1233753cbd5833ae",
    "pace_input_inventory.json": "7584a03c071d23040dcad61ee11aca6b85633d92bb9a750d5df44d0cbdd46e27",
    "tss/best_model_minloss.pth": "7e5884c2b019a789624ef2f176a5029a3432d2bf714abdd207cf0b256667cbdf",
    "tss/scaler.pt": "11e7b72f88b9359c1c609d61bf1cf1faf8768fb28c8d43e1b5457ba716cc2fdb",
    "tss/scalers_Rrs_real.pkl": "83ae67c25614ad6e7febc56ecb2c47d13a82aee2db2df9ad2c56e4e6487f6651",
}


def _valid(path, checksum):
    return path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == checksum


def get_artifacts():
    """Return the versioned cache, checking each original model and scaler."""
    home = Path(
        os.environ.get("HYPERCOAST_CACHE_DIR", Path.home() / ".cache" / "hypercoast")
    )
    cache = home.expanduser() / _VERSION
    for name, checksum in _HASHES.items():
        target = cache / name
        if _valid(target, checksum):
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            with urlopen(f"{_SOURCE}/{name}", timeout=60) as response:
                data = response.read(3_000_001)
        except URLError as error:
            raise RuntimeError(
                f"Could not download PACE model artifact: {name}"
            ) from error
        if len(data) > 3_000_000:
            raise ValueError(f"Unexpected PACE model artifact size: {name}")
        if hashlib.sha256(data).hexdigest() != checksum:
            raise ValueError(f"PACE model checksum mismatch: {name}")
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
        try:
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
    return cache
