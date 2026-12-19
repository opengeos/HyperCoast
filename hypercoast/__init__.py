# SPDX-FileCopyrightText: 2024 Qiusheng Wu <giswqs@gmail.com>
#
# SPDX-License-Identifier: MIT

"""Top-level package for HyperCoast."""

__author__ = """Qiusheng Wu"""
__email__ = "giswqs@gmail.com"
__version__ = "0.29.0"


from . import ml
from .hypercoast import *

try:
    from . import moe_vae
except ImportError:
    moe_vae = None

from ._pace_water_quality_viz import viz_pace_water_quality
from .annotation import open_geotiff_annotator
from .benthic_training import train_benthic_labels
from .emit import extract_emit_l2w
from .emit_water_quality import (
    predict_emit_acdom,
    predict_emit_chla,
    predict_emit_tss,
    predict_emit_water_quality,
)
from .msi import download_msi, extract_msi_l2w, read_msi_l2w
from .msi_download import download_msi_l2a
from .msi_l2a import read_msi_l2a
from .msi_water_quality import predict_msi_acdom, predict_msi_chla, predict_msi_tss
from .pace_water_quality import (
    predict_pace_acdom,
    predict_pace_chla,
    predict_pace_tss,
    predict_pace_water_quality,
)
from .pair_previews import plot_emit_s2_pair_previews
from .pair_rgb import plot_emit_s2_rgb
from .pair_search import search_emit_s2_pairs
from .planetscope import download_planetscope_sr, unpack_planetscope_sr
from .planetscope_reader import read_planetscope_sr
from .raster_fusion import fuse_aligned_rasters
from .s2_planetscope import (
    assess_s2_planetscope_quality,
    download_s2_planetscope_pair,
    map_multispectral_reflectance,
    plot_s2_planetscope_rgb,
    read_s2_planetscope_reflectance,
    search_s2_planetscope_pairs,
)
from .water_mask import apply_water_mask

__all__ = [name for name in globals() if not name.startswith("_")]
