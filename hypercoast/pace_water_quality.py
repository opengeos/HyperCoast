# SPDX-FileCopyrightText: 2026 Bingqing Liu
#
# SPDX-License-Identifier: MIT

"""Optional bridge to the Coastal Water Quality PACE inference backend."""

from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from xarray import DataArray, Dataset


_BACKEND_INSTALL_HINT = (
    "From the HyperCoast checkout, run "
    '`python -m pip install -e "../Coastal-Water-Quality[pace]"` '
    "with a PACE-enabled Coastal Water Quality checkout in the sibling directory. "
    "See the PACE water-quality documentation for setup."
)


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
        model_dir: Optional local pretrained model directory.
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
            + _BACKEND_INSTALL_HINT
        ) from exc
    function = getattr(backend, method, None)
    if function is None:
        raise ImportError(
            f"The installed Coastal Water Quality backend does not provide {method}; "
            + _BACKEND_INSTALL_HINT
            + " After installing or upgrading, restart Python or the notebook kernel."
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
        model_dir: Local pretrained PACE model bundle. If omitted, use the
            configured COASTAL_WATER_QUALITY_PACE_MODELS directory.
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
        model_dir: Pretrained PACE model directory. Defaults to the directory
            configured by COASTAL_WATER_QUALITY_PACE_MODELS.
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
        model_dir: Pretrained PACE model directory. Defaults to the directory
            configured by COASTAL_WATER_QUALITY_PACE_MODELS.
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
        model_dir: Pretrained PACE model directory. Defaults to the directory
            configured by COASTAL_WATER_QUALITY_PACE_MODELS.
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
