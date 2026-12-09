"""Optional bridge to the Coastal Water Quality PACE inference backend."""

from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from xarray import DataArray, Dataset


_BACKEND_INSTALL_HINT = (
    "From the HyperCoast checkout, run "
    '`python -m pip install -e "../Coastal-Water-Quality[pace]"` '
    "with a PACE-enabled Coastal Water Quality checkout in the sibling directory. "
    "See the PACE water-quality documentation for setup."
)


def _predict(method, aop_file, model_dir, output_dir):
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
        output_dir: Optional new folder for the predictions NetCDF.

    Returns:
        An xarray dataset containing chla, tss, and acdom (440 nm), with
        native two-dimensional latitude and longitude coordinates.
    """
    return _predict("predict_pace_water_quality", aop_file, model_dir, output_dir)


def predict_pace_chla(
    aop_file: str | Path,
    *,
    model_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> "DataArray":
    """Predict only chlorophyll-a (mg m-3) on the native PACE AOP swath."""
    return _predict("predict_pace_chla", aop_file, model_dir, output_dir)


def predict_pace_tss(
    aop_file: str | Path,
    *,
    model_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> "DataArray":
    """Predict only total suspended solids (g m-3) on the native PACE AOP swath."""
    return _predict("predict_pace_tss", aop_file, model_dir, output_dir)


def predict_pace_acdom(
    aop_file: str | Path,
    *,
    model_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> "DataArray":
    """Predict only aCDOM at 440 nm (m-1) on the native PACE AOP swath."""
    return _predict("predict_pace_acdom", aop_file, model_dir, output_dir)
