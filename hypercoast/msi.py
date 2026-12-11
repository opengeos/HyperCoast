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
from zipfile import BadZipFile, ZipFile

try:
    import requests
except ImportError:
    requests = None  # type: ignore[assignment]

_CATALOGUE = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
_DOWNLOAD = "https://download.dataspace.copernicus.eu/odata/v1/Products"
_TOKEN = (
    "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/"
    "protocol/openid-connect/token"
)
_SCENE = re.compile(
    r"S2[A-Z]_MSIL1C_\d{8}T\d{6}_N\d{4}_R\d{3}_T[A-Z0-9]{5}_\d{8}T\d{6}"
)


def _product_id(name: str) -> UUID:
    """Look up the Copernicus catalogue ID of a product.

    Args:
        name: Full product name, including the .SAFE suffix.

    Returns:
        The product's catalogue UUID.

    Raises:
        ValueError: If the catalogue does not return exactly one match.
    """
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
    """Return a Copernicus Data Space bearer token from the environment.

    Returns:
        CDSE_ACCESS_TOKEN if set, otherwise a token obtained with
        CDSE_USERNAME and CDSE_PASSWORD.

    Raises:
        ValueError: If no credentials are configured.
    """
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
    """Stream a product archive to disk, following trusted redirects only.

    Args:
        url: Copernicus download URL of the product.
        token: Bearer token sent to the Copernicus download hosts.
        archive: Path of the zip file to write.

    Raises:
        ValueError: On a redirect to an untrusted host, too many redirects,
            a non-200 response or a truncated download.
    """
    for _ in range(6):
        destination = urlsplit(url)
        if (
            destination.scheme != "https"
            or destination.hostname
            not in {
                "download.dataspace.copernicus.eu",
                "zipper.dataspace.copernicus.eu",
            }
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
            written = 0
            with archive.open("wb") as stream:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    stream.write(chunk)
                    written += len(chunk)
            # Content-Length counts encoded bytes, so only compare it when
            # the body was not compressed in transit.
            expected = response.headers.get("Content-Length", "")
            encoding = response.headers.get("Content-Encoding", "identity")
            if (
                expected.isdigit()
                and encoding.lower() == "identity"
                and written != int(expected)
            ):
                raise ValueError(
                    f"Incomplete Copernicus download: received {written} of "
                    f"{expected} bytes."
                )
            return
    raise ValueError("Too many Copernicus download redirects.")


def _extract_safe(archive: Path, staging: Path, name: str) -> Path:
    """Validate and extract a SAFE product archive.

    Args:
        archive: Path of the downloaded zip file.
        staging: Directory to extract into.
        name: Expected top-level .SAFE directory name.

    Returns:
        Path to the extracted .SAFE directory.

    Raises:
        ValueError: If the archive is not a valid zip, contains unexpected
            paths, or lacks the SAFE manifest.
    """
    try:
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
                    raise ValueError(
                        "Unexpected path in the Copernicus product archive."
                    )
            zipped.extractall(staging)
    except BadZipFile as error:
        # Raised on open for a broken archive and during extraction for a
        # member whose payload fails its CRC check.
        raise ValueError(
            "The Copernicus download is not a valid zip archive."
        ) from error
    path = staging / name
    if not (path / "manifest.safe").is_file():
        raise ValueError("The downloaded SAFE does not contain its manifest.")
    return path


def download_msi(
    scene_name: str, out_dir: str | Path = ".", *, access_token: str | None = None
) -> Path:
    """Download one Sentinel-2 MSI Level-1C scene by its full product name.

    This function only downloads data. It does not run atmospheric correction
    or water-quality inference.

    Args:
        scene_name: Copernicus product name, with or without the .SAFE suffix.
        out_dir: Directory in which to store the extracted SAFE product.
        access_token: Optional Copernicus Data Space bearer token. Otherwise,
            read CDSE_ACCESS_TOKEN or CDSE_USERNAME and CDSE_PASSWORD from the
            environment. No credentials are needed if the SAFE already exists.

    Returns:
        Path to the extracted .SAFE directory.

    Raises:
        ValueError: If the name is invalid, credentials are missing, or the
            catalogue lookup, download or archive validation fails.
        FileExistsError: If an incomplete SAFE directory already exists.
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
        try:
            _extract_safe(archive, staging, name).rename(result)
        except OSError:
            # A concurrent call may have finished the same scene first.
            if not (result / "manifest.safe").is_file():
                raise
    return result


def read_msi_l2w(filepath, wavelengths=None, **kwargs):
    """Read native Rrs (sr^-1) from an ACOLITE Sentinel-2 L2W NetCDF.

    Args:
        filepath (str or Path): Path to an ACOLITE MSI L2W NetCDF file.
        wavelengths (list, optional): Wavelengths in nm to select. Pass
            ``method="nearest"`` to select the nearest nominal bands instead
            of exact matches. Defaults to all available Rrs bands.
        **kwargs: Other options passed to ``read_emit_l2w``, such as
            ``method``, ``backend`` and ``chunks``.

    Returns:
        xarray.Dataset: Dataset with an ``Rrs`` variable on a ``wavelength``
        axis (nm) and 2-D ``lat``/``lon`` coordinates on the native grid.

    Raises:
        ValueError: If the file holds no Rrs bands or a requested
            wavelength is unavailable.
    """
    from .emit import read_emit_l2w

    return read_emit_l2w(filepath, wavelengths=wavelengths, **kwargs)


def extract_msi_l2w(dataset, latitude, longitude, **kwargs):
    """Extract native Sentinel-2 L2W Rrs at the nearest geolocated pixel.

    Missing reflectance is not replaced or interpolated.

    Args:
        dataset (xarray.Dataset or str): Dataset from ``read_msi_l2w`` or a
            path to an ACOLITE MSI L2W NetCDF file.
        latitude (float): Latitude of the point in decimal degrees.
        longitude (float): Longitude of the point in decimal degrees.
        **kwargs: Other options passed to ``extract_emit_l2w``, such as
            ``return_plot``, ``xlim``, ``figsize``, ``max_distance_m``
            (default 130) and ``backend`` for paths.

    Returns:
        xarray.DataArray: The native Rrs spectrum (sr^-1) at the nearest
        pixel, or xarray's plot result when ``return_plot=True``.

    Raises:
        ValueError: If the coordinates are invalid, geolocation is missing,
            or no pixel center lies within ``max_distance_m``.
    """
    from .emit import extract_emit_l2w

    return extract_emit_l2w(dataset, latitude, longitude, **kwargs)
