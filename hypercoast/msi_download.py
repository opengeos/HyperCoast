# SPDX-FileCopyrightText: 2026 Bingqing Liu
#
# SPDX-License-Identifier: MIT

"""Download an original Sentinel-2 Level-2A SAFE from Copernicus Data Space."""

import os
import re
import tempfile
from pathlib import Path, PurePosixPath
from urllib.parse import urljoin, urlparse
from uuid import UUID
from zipfile import BadZipFile, ZipFile

try:  # requests is unavailable in Pyodide; only downloads need it.
    import requests
except ImportError:  # pragma: no cover - exercised in WASM builds
    requests = None  # type: ignore[assignment]

HOST = "dataspace.copernicus.eu"
CATALOGUE = f"https://catalogue.{HOST}/odata/v1/Products"


def download_msi_l2a(product, out_dir=".", *, access_token=None):
    """Download a Sentinel-2 MSI Level-2A SAFE from Copernicus Data Space.

    This downloads the official Level-2A surface reflectance product, not
    Level-1C or an ACOLITE Level-2 water-leaving reflectance product.

    Args:
        product: Full Copernicus product name ending in `.SAFE`.
        out_dir: Directory for the extracted SAFE.
        access_token: Copernicus access token. Defaults to the
            `CDSE_ACCESS_TOKEN` environment variable. Not needed when the
            local SAFE already contains its Level-2A metadata.

    Returns:
        pathlib.Path: The extracted or existing SAFE directory.

    Raises:
        ValueError: If the product name, catalogue match, token or archive is
            invalid.
        FileExistsError: If an incomplete SAFE already exists in `out_dir`.
        RuntimeError: If the product is offline or a redirect is invalid.
        ImportError: If `requests` is not installed.

    Note:
        See [Copernicus token generation](https://documentation.dataspace.copernicus.eu/APIs/Token.html).
    """
    product = str(product)
    if not re.fullmatch(r"S2[A-Z]_MSIL2A_[A-Za-z0-9_]+\.SAFE", product):
        raise ValueError(
            "Use a complete Sentinel-2 MSI Level-2A product name ending in .SAFE."
        )
    data = Path(out_dir).expanduser()
    safe = data / product
    if (safe / "MTD_MSIL2A.xml").is_file():
        return safe
    if safe.exists():
        raise FileExistsError(f"Incomplete SAFE already exists: {safe}")
    access_token = access_token or os.environ.get("CDSE_ACCESS_TOKEN")
    if not access_token:
        raise ValueError("Provide a Copernicus access token or set CDSE_ACCESS_TOKEN.")
    if requests is None:
        raise ImportError("Downloading Sentinel-2 L2A requires requests.")
    data.mkdir(parents=True, exist_ok=True)
    r = requests.get(
        CATALOGUE,
        params={"$filter": f"Name eq '{product}'", "$select": "Id,Name,Online"},
        timeout=60,
    )
    r.raise_for_status()
    matches = r.json()["value"]
    if len(matches) != 1 or matches[0]["Name"] != product:
        raise ValueError(
            f"Expected one exact Copernicus match for {product}; found {len(matches)}."
        )
    if matches[0].get("Online") is False:
        raise RuntimeError("This product is not online in Copernicus Data Space.")
    product_id = UUID(matches[0]["Id"])
    headers = {"Authorization": f"Bearer {access_token}"}
    url = f"https://download.{HOST}/odata/v1/Products({product_id})/$value"
    with tempfile.TemporaryDirectory(dir=data, prefix=".sentinel2-") as tmp:
        tmp = Path(tmp)
        zip_path = tmp / "product.zip"
        for _ in range(8):
            host = urlparse(url)
            if host.scheme != "https" or not host.hostname:
                raise RuntimeError("Copernicus returned an invalid download redirect.")
            allowed = host.hostname == HOST or host.hostname.endswith("." + HOST)
            with requests.get(
                url,
                headers=headers if allowed else {},
                stream=True,
                allow_redirects=False,
                timeout=(30, 180),
            ) as stream:
                if 300 <= stream.status_code < 400:
                    location = stream.headers.get("Location")
                    if not location:
                        raise RuntimeError(
                            "Copernicus returned an invalid download redirect."
                        )
                    url = urljoin(url, location)
                    continue
                stream.raise_for_status()
                with zip_path.open("wb") as out:
                    for chunk in stream.iter_content(chunk_size=1024 * 1024):
                        out.write(chunk)
                break
        else:
            raise RuntimeError("Copernicus download redirected too many times.")
        try:
            archive = ZipFile(zip_path)
        except BadZipFile as exc:
            raise ValueError(
                "Copernicus did not return a ZIP archive; check the access token."
            ) from exc
        with archive:
            for name in archive.namelist():
                item = PurePosixPath(name)
                if (
                    "\\" in name
                    or ":" in name
                    or item.is_absolute()
                    or ".." in item.parts
                    or not item.parts
                    or item.parts[0] != product
                ):
                    raise ValueError(f"Unexpected path in the Copernicus ZIP: {name}")
            archive.extractall(tmp)
        extracted = tmp / product
        if not (extracted / "MTD_MSIL2A.xml").is_file():
            raise ValueError("The download is missing Sentinel-2 Level-2A metadata.")
        if safe.exists():
            raise FileExistsError(safe)
        extracted.rename(safe)
    return safe
