# SPDX-FileCopyrightText: 2026 Bingqing Liu
#
# SPDX-License-Identifier: MIT

"""Optional bridge to the Coastal Water Quality PACE inference backend."""

from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from xarray import DataArray, Dataset


_BACKEND_SOURCE = '"git+https://github.com/bingqing-liu/Coastal-Water-Quality.git"'
_BACKEND_INSTALL = f"python -m pip install {_BACKEND_SOURCE}"
_BACKEND_UPGRADE = f"python -m pip install --upgrade {_BACKEND_SOURCE}"


def _predict(
    method: str,
    aop_file: str | Path,
    model_dir: str | Path | None,
    output_dir: str | Path | None,
) -> "DataArray | Dataset":
    """Dispatch a PACE prediction to the optional Coastal Water Quality backend.

    Args:
        method: Backend prediction function name.
        aop_file: Local PACE Level-2 AOP NetCDF path.
        model_dir: Optional local model bundle override. If omitted, use the
            configured COASTAL_WATER_QUALITY_PACE_MODELS directory, or the
            pretrained models bundled with Coastal Water Quality.
        output_dir: Optional new directory for NetCDF output.

    Returns:
        The native-swath predictions returned by the backend.

    Raises:
        ImportError: The backend or requested prediction function is unavailable.
    """
    try:
        backend = import_module("coastal_water_quality")
    except ModuleNotFoundError as exc:
        if exc.name != "coastal_water_quality":
            raise
        raise ImportError(
            "PACE inference requires the optional Coastal Water Quality backend. "
            f"Install it with {_BACKEND_INSTALL}."
        ) from exc
    function = getattr(backend, method, None)
    if function is None:
        raise ImportError(
            f"The installed Coastal Water Quality backend does not provide {method}; "
            f"Upgrade it with {_BACKEND_UPGRADE}."
            " After installing or upgrading, restart Python or the notebook kernel."
        )
    return function(aop_file, model_dir=model_dir, output_dir=output_dir)


def predict_pace_water_quality(
    aop_file: str | Path,
    *,
    model_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> "Dataset":
    """Run three pretrained models on native NASA PACE OCI L2 AOP pixels.

    Args:
        aop_file: Local Level-2 AOP NetCDF file with Rrs. SFREFL is not an input.
        model_dir: Optional local model bundle override. If omitted, use the
            configured COASTAL_WATER_QUALITY_PACE_MODELS directory, or the
            pretrained models bundled with Coastal Water Quality.
        output_dir: Optional new directory for the output NetCDF. Must not
            already exist.

    Returns:
        An xarray dataset containing chla, tss, and acdom (440 nm), with
        native two-dimensional latitude and longitude coordinates.

    Raises:
        ImportError: The optional backend is missing or does not expose this
            prediction function.
    """
    return cast(
        "Dataset",
        _predict("predict_pace_water_quality", aop_file, model_dir, output_dir),
    )


def predict_pace_chla(
    aop_file: str | Path,
    *,
    model_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> "DataArray":
    """Predict only chlorophyll-a (mg m-3) on the native PACE AOP swath.

    Args:
        aop_file: Local NASA PACE OCI Level-2 AOP NetCDF containing Rrs,
            not an SFREFL product.
        model_dir: Optional local model bundle override. If omitted, use the
            configured COASTAL_WATER_QUALITY_PACE_MODELS directory, or the
            pretrained models bundled with Coastal Water Quality.
        output_dir: Optional new directory for the output NetCDF. Must not
            already exist.

    Returns:
        An xarray.DataArray with chlorophyll-a (mg m-3) and native two-dimensional
        latitude and longitude coordinates.

    Raises:
        ImportError: The optional Coastal Water Quality backend is missing
            or does not expose this prediction function.
    """
    return cast(
        "DataArray", _predict("predict_pace_chla", aop_file, model_dir, output_dir)
    )


def predict_pace_tss(
    aop_file: str | Path,
    *,
    model_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> "DataArray":
    """Predict only total suspended solids (g m-3) on the native PACE AOP swath.

    Args:
        aop_file: Local NASA PACE OCI Level-2 AOP NetCDF containing Rrs,
            not an SFREFL product.
        model_dir: Optional local model bundle override. If omitted, use the
            configured COASTAL_WATER_QUALITY_PACE_MODELS directory, or the
            pretrained models bundled with Coastal Water Quality.
        output_dir: Optional new directory for the output NetCDF. Must not
            already exist.

    Returns:
        An xarray.DataArray with total suspended solids (g m-3) and native two-dimensional
        latitude and longitude coordinates.

    Raises:
        ImportError: The optional Coastal Water Quality backend is missing
            or does not expose this prediction function.
    """
    return cast(
        "DataArray", _predict("predict_pace_tss", aop_file, model_dir, output_dir)
    )


def predict_pace_acdom(
    aop_file: str | Path,
    *,
    model_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> "DataArray":
    """Predict only aCDOM at 440 nm (m-1) on the native PACE AOP swath.

    Args:
        aop_file: Local NASA PACE OCI Level-2 AOP NetCDF containing Rrs,
            not an SFREFL product.
        model_dir: Optional local model bundle override. If omitted, use the
            configured COASTAL_WATER_QUALITY_PACE_MODELS directory, or the
            pretrained models bundled with Coastal Water Quality.
        output_dir: Optional new directory for the output NetCDF. Must not
            already exist.

    Returns:
        An xarray.DataArray with aCDOM at 440 nm (m-1) and native two-dimensional
        latitude and longitude coordinates.

    Raises:
        ImportError: The optional Coastal Water Quality backend is missing
            or does not expose this prediction function.
    """
    return cast(
        "DataArray", _predict("predict_pace_acdom", aop_file, model_dir, output_dir)
    )
