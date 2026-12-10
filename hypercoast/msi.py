# SPDX-FileCopyrightText: 2026 Bingqing Liu
#
# SPDX-License-Identifier: MIT

"""Download Sentinel-2 MSI Level-1C products from Copernicus Data Space."""

import os
import re
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from urllib.parse import urljoin, urlsplit
from uuid import UUID
from zipfile import ZipFile

import requests

_CATALOGUE = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
_DOWNLOAD = "https://download.dataspace.copernicus.eu/odata/v1/Products"
_TOKEN = (
    "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/"
    "protocol/openid-connect/token"
)
_SCENE = re.compile(r"S2[A-Z]_MSIL1C_\d{8}T\d{6}_N\d{4}_R\d{3}_T[A-Z0-9]{5}_\d{8}T\d{6}")


def _product_id(name: str) -> UUID:
    response = requests.get(
        _CATALOGUE,
        params={"$filter": f"Name eq '{name}'", "$select": "Id,Name", "$top": 2},
        timeout=30,
    )
    response.raise_for_status()
    matches = [row for row in response.json()["value"] if row["Name"] == name]
    if len(matches) != 1:
        raise ValueError(f"Expected one Copernicus catalogue match for {name}.")
    return UUID(matches[0]["Id"])


def _access_token() -> str:
    token = os.environ.get("CDSE_ACCESS_TOKEN")
    if token:
        return token
    user, password = os.environ.get("CDSE_USERNAME"), os.environ.get("CDSE_PASSWORD")
    if not user or not password:
        raise ValueError(
            "Set CDSE_ACCESS_TOKEN or configure CDSE_USERNAME and CDSE_PASSWORD."
        )
    response = requests.post(
        _TOKEN,
        data={
            "client_id": "cdse-public",
            "grant_type": "password",
            "username": user,
            "password": password,
        },
        timeout=30,
    )
    response.raise_for_status()
    return response.json()["access_token"]


def _download_archive(url: str, token: str, archive: Path) -> None:
    for _ in range(6):
        destination = urlsplit(url)
        if (
            destination.scheme != "https"
            or destination.hostname
            not in {"download.dataspace.copernicus.eu", "zipper.dataspace.copernicus.eu"}
            or destination.username is not None
            or destination.port not in (None, 443)
        ):
            raise ValueError("Unexpected Copernicus download redirect.")
        with requests.get(
            url,
            headers={"Authorization": f"Bearer {token}"},
            stream=True,
            timeout=(30, 180),
            allow_redirects=False,
        ) as response:
            if response.is_redirect:
                url = urljoin(url, response.headers["Location"])
                continue
            response.raise_for_status()
            if response.status_code != 200:
                raise ValueError("Copernicus did not return a complete product.")
            with archive.open("wb") as stream:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    stream.write(chunk)
            return
    raise ValueError("Too many Copernicus download redirects.")


def _extract_safe(archive: Path, staging: Path, name: str) -> Path:
    with ZipFile(archive) as zipped:
        for member in zipped.infolist():
            parts = PurePosixPath(member.filename).parts
            if (
                not parts
                or parts[0] != name
                or ".." in parts
                or "\\" in member.filename
                or ":" in member.filename
            ):
                raise ValueError("Unexpected path in the Copernicus product archive.")
        zipped.extractall(staging)
    path = staging / name
    if not (path / "manifest.safe").is_file():
        raise ValueError("The downloaded SAFE does not contain its manifest.")
    return path


def download_msi(
    scene_name: str, out_dir: str | Path = ".", *, access_token: str | None = None
) -> Path:
    """Download one Sentinel-2 MSI Level-1C scene by its full product name.

    Args:
        scene_name: Copernicus product name, with or without the .SAFE suffix.
        out_dir: Directory in which to store the extracted SAFE product.
        access_token: Optional Copernicus Data Space bearer token. Otherwise,
            read CDSE_ACCESS_TOKEN or CDSE_USERNAME and CDSE_PASSWORD from the
            environment. No credentials are needed if the SAFE already exists.

    Returns:
        Path to the extracted .SAFE directory.

    This function only downloads data. It does not run atmospheric correction
    or water-quality inference.
    """
    stem = scene_name.strip().removesuffix(".SAFE")
    if not _SCENE.fullmatch(stem):
        raise ValueError("Enter a full Sentinel-2 MSI Level-1C product name.")
    name = f"{stem}.SAFE"
    root = Path(out_dir).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    result = root / name
    if (result / "manifest.safe").is_file():
        return result
    if result.exists() or result.is_symlink():
        raise FileExistsError(f"Incomplete SAFE already exists: {result}")

    product = _product_id(name)
    token = access_token or _access_token()
    with TemporaryDirectory(prefix=".msi-", dir=root) as folder:
        staging = Path(folder)
        archive = staging / "product.zip"
        _download_archive(f"{_DOWNLOAD}({product})/$value", token, archive)
        _extract_safe(archive, staging, name).rename(result)
    return result
