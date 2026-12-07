# SPDX-FileCopyrightText: 2026 Bingqing Liu
# SPDX-FileCopyrightText: 2026 Qiusheng Wu <giswqs@gmail.com>
#
# SPDX-License-Identifier: MIT

"""Optional bridge to the Coastal Water Quality pretrained EMIT models.

All four functions accept a local ACOLITE EMIT Level-2 Water NetCDF file. The
pretrained models live in the Coastal Water Quality repository, which is an
optional dependency. Install it with:

    pip install "git+https://github.com/bingqing-liu/Coastal-Water-Quality.git"
"""

from importlib import import_module

_BACKEND = "coastal_water_quality"
_SOURCE = '"git+https://github.com/bingqing-liu/Coastal-Water-Quality.git"'
_INSTALL = f"pip install {_SOURCE}"
# pip keeps an installed git package whose version string is unchanged, so an
# upgrade has to force the reinstall. --no-deps leaves torch and the other
# dependencies alone.
_UPGRADE = f"pip install --force-reinstall --no-deps {_SOURCE}"


def _predict(name: str, l2w: str, output_dir: str | None):
    """Call a prediction function of the Coastal Water Quality backend.

    Args:
        name (str): Name of the backend function to call.
        l2w (str): Path to a local ACOLITE EMIT Level-2 Water NetCDF file.
        output_dir (str | None): New directory in which to save the
            prediction files, or None to keep the results in memory only.

    Returns:
        xarray.Dataset | xarray.DataArray: The result of the backend function.

    Raises:
        ImportError: If the backend is not installed, or is too old to
            provide the requested function.
    """
    try:
        backend = import_module(_BACKEND)
    except ModuleNotFoundError as error:
        if error.name != _BACKEND:
            raise
        raise ImportError(
            f"Install the Coastal Water Quality inference backend with {_INSTALL}."
        ) from error
    function = getattr(backend, name, None)
    if function is None:
        raise ImportError(
            f"The installed Coastal Water Quality backend does not provide {name}. "
            f"Upgrade it with {_UPGRADE}, then restart Python (or the notebook "
            "kernel) so the new version is loaded."
        )
    return function(l2w, output_dir=output_dir)


def predict_emit_water_quality(l2w: str, *, output_dir: str | None = None):
    """Predict Chl-a, TSS and aCDOM(440) from an ACOLITE EMIT L2W file.

    Args:
        l2w (str): Path to a local ACOLITE EMIT Level-2 Water NetCDF file
            containing the ``Rrs_*`` variables. NASA EMIT Level-2A surface
            reflectance is not an accepted input.
        output_dir (str, optional): Directory in which to save
            ``predictions.nc`` and ``predictions.npz``. It must not already
            exist. Defaults to None, which keeps the results in memory only.

    Returns:
        xarray.Dataset: The ``chla`` (mg m-3), ``tss`` (g m-3) and ``acdom``
            (m-1) variables on the native EMIT swath, with ``lat`` and
            ``lon`` coordinates.

    Raises:
        ImportError: If the Coastal Water Quality backend is not installed.
    """
    return _predict("predict_emit_water_quality", l2w, output_dir)


def predict_emit_chla(l2w: str, *, output_dir: str | None = None):
    """Predict chlorophyll-a from an ACOLITE EMIT L2W file.

    Args:
        l2w (str): Path to a local ACOLITE EMIT Level-2 Water NetCDF file.
        output_dir (str, optional): New directory in which to save the
            prediction files. Defaults to None.

    Returns:
        xarray.DataArray: Chlorophyll-a concentration (mg m-3) with ``lat``
            and ``lon`` coordinates.

    Raises:
        ImportError: If the Coastal Water Quality backend is not installed.
    """
    return _predict("predict_emit_chla", l2w, output_dir)


def predict_emit_tss(l2w: str, *, output_dir: str | None = None):
    """Predict total suspended solids from an ACOLITE EMIT L2W file.

    Args:
        l2w (str): Path to a local ACOLITE EMIT Level-2 Water NetCDF file.
        output_dir (str, optional): New directory in which to save the
            prediction files. Defaults to None.

    Returns:
        xarray.DataArray: Total suspended solids (g m-3) with ``lat`` and
            ``lon`` coordinates.

    Raises:
        ImportError: If the Coastal Water Quality backend is not installed.
    """
    return _predict("predict_emit_tss", l2w, output_dir)


def predict_emit_acdom(l2w: str, *, output_dir: str | None = None):
    """Predict aCDOM(440) from an ACOLITE EMIT L2W file.

    Args:
        l2w (str): Path to a local ACOLITE EMIT Level-2 Water NetCDF file.
        output_dir (str, optional): New directory in which to save the
            prediction files. Defaults to None.

    Returns:
        xarray.DataArray: CDOM absorption coefficient at 440 nm (m-1) with
            ``lat`` and ``lon`` coordinates.

    Raises:
        ImportError: If the Coastal Water Quality backend is not installed.
    """
    return _predict("predict_emit_acdom", l2w, output_dir)
