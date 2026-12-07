# SPDX-FileCopyrightText: 2024 Qiusheng Wu <giswqs@gmail.com>
#
# SPDX-License-Identifier: MIT

"""Top-level package for HyperCoast."""

__author__ = """Qiusheng Wu"""
__email__ = "giswqs@gmail.com"
__version__ = "0.28.0"


from . import ml
from .hypercoast import *

try:
    from . import moe_vae
except ImportError:
    moe_vae = None

from .emit_water_quality import (
    predict_emit_water_quality,
    predict_emit_chla,
    predict_emit_tss,
    predict_emit_acdom,
)

__all__ = [name for name in globals() if not name.startswith("_")]
