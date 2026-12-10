# SPDX-FileCopyrightText: 2026 Bingqing Liu
# SPDX-License-Identifier: CC-BY-4.0
# Adapted from bingqing-liu/Coastal-Water-Quality (06fe425), emit/preprocess.py.

"""EMIT-specific ACOLITE launch and L2W result discovery."""

import os
import subprocess
from pathlib import Path

EMIT_SETTINGS = """\
polygon=None
limit=None
atmospheric_correction=True
l2w_parameters=Rrs_*
rgb_rhot=True
rgb_rhos=True
map_l2w=True
l2w_mask=True
l2w_mask_water_parameters=True
l2w_mask_wave=1600
l2w_mask_threshold=0.1
l2w_mask_cirrus=True
l2w_mask_cirrus_wave=1014
l2w_mask_cirrus_threshold=0.12
l2w_mask_high_toa=True
l2w_mask_high_toa_threshold=10
l2w_mask_negative_rhow=True
l2w_mask_negative_wave_range=420,730
l2w_mask_smooth=True
"""

_SCRUB_PREFIXES = ("CONDA", "GDAL_", "PROJ_", "PYTHON", "QT_", "TCL_", "TK_")
_SCRUB_NAMES = {"LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH", "QTDIR"}


def run_emit_l2w(acolite_location, settings_file, input_file, out_dir, verbose):
    """Run ACOLITE on an EMIT L1B scene with the validated L2W settings.

    Args:
        acolite_location (str | Path): ACOLITE install folder or the path to the
            ACOLITE executable itself.
        settings_file (str | Path | None): Optional settings template. It must
            not set ``inputfile`` or ``output``. Defaults to ``EMIT_SETTINGS``.
        input_file (str | Path): Path to an ``EMIT_L1B_RAD_*.nc`` file whose
            matching ``EMIT_L1B_OBS_*.nc`` file sits in the same folder.
        out_dir (str | Path): Output folder. It must not exist yet.
        verbose (bool): If True, stream ACOLITE output to the console;
            otherwise write it to ``acolite.log`` in ``out_dir``.

    Returns:
        str: Path to the single L2W NetCDF file ACOLITE produced.

    Raises:
        ValueError: If the inputs or the settings template are invalid.
        FileNotFoundError: If the OBS file or the ACOLITE executable is missing.
        FileExistsError: If ``out_dir`` already exists.
        RuntimeError: If ACOLITE fails or does not produce exactly one L2W file.
    """
    if not input_file or not out_dir:
        raise ValueError("EMIT L2W mode requires input_file and a new out_dir.")
    rad = Path(input_file).expanduser().resolve()
    if (
        not rad.is_file()
        or not rad.name.startswith("EMIT_L1B_RAD_")
        or rad.suffix != ".nc"
    ):
        raise ValueError("Supply an existing EMIT_L1B_RAD_*.nc file.")
    obs = rad.with_name(rad.name.replace("EMIT_L1B_RAD_", "EMIT_L1B_OBS_", 1))
    if not obs.is_file():
        raise FileNotFoundError(f"Matching observation file not found: {obs.name}")

    location = Path(acolite_location).expanduser().resolve()
    name = "acolite.exe" if os.name == "nt" else "acolite"
    candidates = (location, location / "dist" / "acolite" / name, location / name)
    executable = next((p for p in candidates if p.is_file()), None)
    if executable is None:
        raise FileNotFoundError(f"ACOLITE executable not found at {location}")

    template = (
        Path(settings_file).expanduser().read_text(encoding="utf-8-sig")
        if settings_file is not None
        else EMIT_SETTINGS
    )
    for line in template.splitlines():
        if line.partition("=")[0].strip().lower() in {"inputfile", "output"}:
            raise ValueError(
                "Set input_file and out_dir in run_acolite(), not in the template."
            )
    out = Path(out_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=False)
    settings = out / "run_settings.txt"
    settings.write_text(f"inputfile={rad}\noutput={out}\n{template}", encoding="utf-8")

    # ACOLITE ships as a frozen (PyInstaller) app with its own Python, GDAL,
    # PROJ and Qt/Tk. Variables inherited from a conda or QGIS session (for
    # example PYTHONPATH, PYTHONHOME, GDAL_DATA, PROJ_LIB, QT_PLUGIN_PATH or
    # LD_LIBRARY_PATH) can make it load mismatched libraries, so drop them.
    env = os.environ.copy()
    for key in list(env):
        if key.startswith(_SCRUB_PREFIXES) or key in _SCRUB_NAMES:
            env.pop(key, None)
    if os.name == "nt":
        windows = Path(env.get("SYSTEMROOT", r"C:\Windows"))
        env["PATH"] = os.pathsep.join((str(windows / "System32"), str(windows)))
    command = [str(executable), "--cli", "--settings", str(settings)]
    try:
        if verbose:
            result = subprocess.run(
                command, cwd=executable.parent, env=env, check=False
            )
        else:
            with open(out / "acolite.log", "w", encoding="utf-8") as handle:
                result = subprocess.run(
                    command,
                    cwd=executable.parent,
                    env=env,
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
    except OSError as error:
        raise RuntimeError(
            f"Could not launch ACOLITE at {executable}: {error}. "
            f"Remove {out} before retrying."
        ) from error
    if result.returncode != 0:
        detail = "" if verbose else f" See {out / 'acolite.log'} for its output."
        raise RuntimeError(
            f"ACOLITE exited with status {result.returncode}.{detail} "
            f"Remove {out} before retrying."
        )
    products = sorted(out.glob("*_L2W.nc"))
    if len(products) != 1:
        raise RuntimeError(
            f"Expected exactly one ACOLITE L2W in {out}, found {len(products)}. "
            f"Remove {out} before retrying."
        )
    return str(products[0])
