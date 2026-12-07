"""Optional bridge to the Coastal Water Quality pretrained EMIT models.

All four functions accept a local ACOLITE EMIT Level-2 Water NetCDF.
Install the backend with:
    pip install "git+https://github.com/bingqing-liu/Coastal-Water-Quality.git"
"""

from importlib import import_module


def _predict(name, l2w, output_dir):
    try:
        backend = import_module("coastal_water_quality")
    except ModuleNotFoundError as error:
        if error.name != "coastal_water_quality":
            raise
        raise ImportError(
            'Install the Coastal Water Quality inference backend with '
            'pip install "git+https://github.com/bingqing-liu/Coastal-Water-Quality.git".'
        ) from error
    return getattr(backend, name)(l2w, output_dir=output_dir)


def predict_emit_water_quality(l2w, *, output_dir=None):
    """Return all three EMIT products as a geolocated xarray.Dataset."""
    return _predict("predict_emit_water_quality", l2w, output_dir)


def predict_emit_chla(l2w, *, output_dir=None):
    """Return EMIT chlorophyll-a (mg m-3) as a geolocated DataArray."""
    return _predict("predict_emit_chla", l2w, output_dir)


def predict_emit_tss(l2w, *, output_dir=None):
    """Return EMIT total suspended solids (g m-3) as a geolocated DataArray."""
    return _predict("predict_emit_tss", l2w, output_dir)


def predict_emit_acdom(l2w, *, output_dir=None):
    """Return EMIT aCDOM(440) (m-1) as a geolocated DataArray."""
    return _predict("predict_emit_acdom", l2w, output_dir)
