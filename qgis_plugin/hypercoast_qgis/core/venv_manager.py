# -*- coding: utf-8 -*-
"""
HyperCoast QGIS Plugin - Virtual Environment Manager

Creates and manages an isolated virtual environment for installing
the plugin's Python dependencies without modifying QGIS's built-in
Python environment.

Uses a standalone Python interpreter and uv for reliable, fast
installation across all platforms (including Windows where
sys.executable may point to qgis-bin.exe).

SPDX-FileCopyrightText: 2024 Qiusheng Wu <giswqs@gmail.com>
SPDX-License-Identifier: MIT
"""

import importlib
import importlib.machinery
import importlib.metadata
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import warnings

from qgis.core import Qgis, QgsMessageLog

CACHE_DIR = os.path.expanduser("~/.qgis_hypercoast")
VENV_DIR = os.path.join(CACHE_DIR, "venv")
_DLL_DIR_HANDLES = []
_ADDED_DLL_DIRS = set()
# Host-loaded packages whose swap to the venv copy failed in this process.
# Retrying cannot succeed (the compiled modules stay loaded), so skip it.
_KEPT_HOST_PACKAGES = set()


def _log(message, level=Qgis.MessageLevel.Info):
    """Log a message to the QGIS message log.

    Args:
        message: The message to log.
        level: The log level (Qgis.MessageLevel.Info, Qgis.MessageLevel.Warning, Qgis.MessageLevel.Critical).
    """
    QgsMessageLog.logMessage(str(message), "HyperCoast", level=level)


def _configure_windows_dll_paths(site_packages):
    """Ensure Windows DLL lookup prefers venv package directories."""
    if platform.system() != "Windows":
        return

    add_dll_directory = getattr(os, "add_dll_directory", None)
    if add_dll_directory is None:
        return

    candidates = [
        os.path.join(VENV_DIR, "Library", "bin"),
        os.path.join(VENV_DIR, "Scripts"),
        site_packages,
        os.path.join(site_packages, "h5py"),
        os.path.join(site_packages, "h5py.libs"),
        os.path.join(site_packages, "netCDF4"),
        os.path.join(site_packages, "netCDF4.libs"),
        os.path.join(site_packages, "numpy.libs"),
        os.path.join(site_packages, "scipy.libs"),
    ]

    # Also add QGIS host Library/bin (conda env) for HDF5/PROJ/GDAL DLLs
    exe_dir = os.path.dirname(sys.executable)
    qgis_lib_bin = os.path.join(os.path.dirname(exe_dir), "bin")
    if os.path.isdir(qgis_lib_bin):
        candidates.append(qgis_lib_bin)
    # Also the directory containing qgis.exe itself
    if os.path.isdir(exe_dir):
        candidates.append(exe_dir)

    # Prepend to PATH so child processes also prefer these directories.
    path_entries = os.environ.get("PATH", "").split(os.pathsep)
    normalized_path = [os.path.normcase(p) for p in path_entries if p]
    prepend = []

    for directory in candidates:
        if not os.path.isdir(directory):
            continue
        norm_dir = os.path.normcase(directory)
        if norm_dir not in normalized_path:
            prepend.append(directory)
            normalized_path.insert(0, norm_dir)

        if norm_dir in _ADDED_DLL_DIRS:
            continue
        try:
            handle = add_dll_directory(directory)
            _DLL_DIR_HANDLES.append(handle)  # keep alive for process lifetime
            _ADDED_DLL_DIRS.add(norm_dir)
            _log(f"Added DLL directory: {directory}")
        except Exception as e:
            _log(
                f"Failed to add DLL directory {directory}: {e}",
                Qgis.MessageLevel.Warning,
            )

    if prepend:
        os.environ["PATH"] = os.pathsep.join(prepend + path_entries)
        _log(f"Prepended {len(prepend)} venv DLL paths to PATH")


def _preload_venv_dlls(site_packages):
    """Pre-load DLLs from venv .libs directories using ctypes.

    On Windows, pip wheels built by delvewheel bundle shared libraries with
    uniquely-hashed filenames in .libs/ directories.  Pre-loading them via
    ctypes ensures they are resolved before any conflicting DLLs that the
    host environment (e.g. QGIS's conda HDF5) may have already loaded.

    Must be called AFTER ``_configure_windows_dll_paths`` so that
    ``os.add_dll_directory`` entries are in place for transitive dependency
    resolution.

    Args:
        site_packages: Path to the venv site-packages directory.
    """
    if platform.system() != "Windows":
        return

    import ctypes

    libs_dir_names = (
        "h5py.libs",
        "h5py",
        "netCDF4.libs",
        "netCDF4",
        "numpy.libs",
        "scipy.libs",
    )

    loaded = 0
    failed = []
    for name in libs_dir_names:
        libs_dir = os.path.join(site_packages, name)
        if not os.path.isdir(libs_dir):
            continue
        try:
            dll_files = sorted(
                f for f in os.listdir(libs_dir) if f.lower().endswith(".dll")
            )
        except OSError:
            continue

        for dll_file in dll_files:
            dll_path = os.path.join(libs_dir, dll_file)
            try:
                ctypes.WinDLL(dll_path)
                loaded += 1
            except OSError as exc:
                failed.append((dll_file, str(exc)))

    if loaded:
        _log(f"Pre-loaded {loaded} venv DLL(s) via ctypes")
    if failed:
        names = ", ".join(f[0] for f in failed[:5])
        _log(
            f"Could not pre-load {len(failed)} DLL(s): {names}",
            Qgis.MessageLevel.Warning,
        )


def _configure_proj_data(site_packages):
    """Set PROJ_DATA so the venv's rasterio/pyproj can find proj.db.

    The venv's pyproj bundles its own PROJ database inside the wheel.
    When loaded inside the QGIS process the PROJ C library may not
    know where this database lives, causing ``proj_create: no database
    context specified`` errors.  Even when PROJ_DATA is already set
    (by QGIS), it may point to a different PROJ version causing
    ``DATABASE.LAYOUT.VERSION`` mismatches.  We always prefer the
    venv's pyproj bundled database to match the venv's PROJ library.

    Args:
        site_packages: Path to the venv site-packages directory.
    """
    # Always prefer the venv's pyproj bundled proj data, even if PROJ_DATA
    # is already set, because QGIS's PROJ database may be a different
    # version than the venv's pyproj/rasterio PROJ library.
    venv_candidates = [
        os.path.join(site_packages, "pyproj", "proj_dir", "share", "proj"),
        os.path.join(site_packages, "pyproj", "data"),
    ]

    for candidate in venv_candidates:
        proj_db = os.path.join(candidate, "proj.db")
        if os.path.isfile(proj_db):
            os.environ["PROJ_DATA"] = candidate
            _log(f"Set PROJ_DATA={candidate}")
            return

    # If venv doesn't have its own proj.db, leave any existing value
    if os.environ.get("PROJ_DATA") or os.environ.get("PROJ_LIB"):
        return

    # Try QGIS / system locations as last resort
    fallback = []
    if platform.system() == "Windows":
        exe_dir = os.path.dirname(sys.executable)
        # conda: Library/bin/qgis.exe → Library/share/proj
        fallback.append(os.path.join(os.path.dirname(exe_dir), "share", "proj"))
    else:
        fallback.extend(["/usr/share/proj", "/usr/local/share/proj"])

    for candidate in fallback:
        proj_db = os.path.join(candidate, "proj.db")
        if os.path.isfile(proj_db):
            os.environ["PROJ_DATA"] = candidate
            _log(f"Set PROJ_DATA={candidate} (system fallback)")
            return

    _log("Could not locate proj.db for PROJ_DATA", Qgis.MessageLevel.Warning)


def _get_qgis_site_packages():
    """Return the QGIS host environment's site-packages path, or None.

    Works for QGIS installed via conda (miniconda/mambaforge) or OSGeo4W
    by walking up from ``sys.executable`` or ``sys._base_prefix``.
    """
    if platform.system() != "Windows":
        return None

    # Conda-based QGIS: sys._base_prefix → <env>/Library
    base = getattr(sys, "_base_prefix", None) or sys.prefix
    # Typical conda layout: <env>/Lib/site-packages
    candidate = os.path.join(base, "Lib", "site-packages")
    if os.path.isdir(candidate):
        return candidate

    # Try parent of Library/bin (conda: sys.executable is Library/bin/qgis.exe)
    exe_dir = os.path.dirname(sys.executable)
    env_root = os.path.dirname(os.path.dirname(exe_dir))  # up from Library/bin
    candidate = os.path.join(env_root, "Lib", "site-packages")
    if os.path.isdir(candidate):
        return candidate

    return None


# ---------------------------------------------------------------------------
# Conda environment detection
# ---------------------------------------------------------------------------


def is_conda_env():
    """Check whether the current Python process is running inside a Conda env.

    Detection prefers the ``CONDA_PREFIX`` environment variable that ``conda
    activate`` sets, then falls back to looking for the ``conda-meta``
    directory under ``sys.prefix`` (which Conda creates for every environment
    it manages). Either signal is sufficient.

    Returns:
        bool: True if a Conda environment is detected.
    """
    if os.environ.get("CONDA_PREFIX"):
        return True
    if os.path.isdir(os.path.join(sys.prefix, "conda-meta")):
        return True
    return False


def _get_package_version_from_current_env(package_name):
    """Get a package version from the currently active Python environment.

    Uses ``importlib.metadata`` so any package installed into the running
    interpreter (Conda env, system site-packages, etc.) is detected without
    needing the venv site-packages on ``sys.path``.

    Args:
        package_name: Distribution name (e.g. ``"numpy"``).

    Returns:
        str or None: Version string, or None if the distribution is missing.
    """
    try:
        return importlib.metadata.version(package_name)
    except importlib.metadata.PackageNotFoundError:
        return None
    except Exception:
        return None


def _check_requirements_in_current_env(plugin_dir):
    """Check requirements.txt against packages in the current Python env.

    Mirrors the dict shape returned by :func:`check_packages` so the settings
    dock can render Conda-env results with the same table renderer.

    Args:
        plugin_dir: Path to the plugin directory containing requirements.txt.

    Returns:
        list: List of dicts with keys ``package``, ``required``, ``installed``,
        ``status`` (``"ok"``, ``"missing"``, or ``"outdated"``), and ``spec``.
    """
    requirements = _parse_requirements(plugin_dir)
    results = []

    for req in requirements:
        pkg_name = req["package"]
        installed_ver = _get_package_version_from_current_env(pkg_name)

        if installed_ver is None:
            status = "missing"
        elif _version_satisfies(installed_ver, req["operator"], req["version"]):
            status = "ok"
        else:
            status = "outdated"

        results.append(
            {
                "package": pkg_name,
                "required": f"{req['operator']}{req['version']}",
                "installed": installed_ver,
                "status": status,
                "spec": req["spec"],
            }
        )

    return results


def using_conda_env_with_deps(plugin_dir):
    """Return True when running in a Conda env that already provides all deps.

    When this is True, the plugin must skip its bundled venv entirely. Doing
    otherwise causes ``ensure_venv_packages_available`` to swap ``numpy`` /
    ``matplotlib`` out from under modules that QGIS pre-loaded from the Conda
    env, producing the ``RecursionError`` reported in issue #247.

    Recomputed on every call so that the Settings dock's ``Refresh Status``
    button (and any in-process ``conda install`` the user runs alongside QGIS)
    immediately picks up the new state. The check is just a handful of
    ``importlib.metadata`` lookups, so the cost is negligible.

    Args:
        plugin_dir: Path to the plugin directory containing requirements.txt.

    Returns:
        bool: True only if a Conda env is active AND every requirement in
        requirements.txt resolves to an installed, version-satisfying package.
    """
    if not is_conda_env():
        return False

    statuses = _check_requirements_in_current_env(plugin_dir)
    if not statuses:
        # No requirements parsed; treat as "not satisfied" so we do not
        # silently skip venv setup based on an empty requirements file.
        return False

    return all(s["status"] == "ok" for s in statuses)


def _try_qgis_h5py_fallback():
    """Try importing h5py from QGIS's host environment on Windows.

    When the venv's pip-installed h5py fails due to HDF5 DLL conflicts,
    QGIS's own conda environment may ship a compatible h5py that links
    against the HDF5 already loaded in the process.

    Returns:
        True if h5py was successfully imported from QGIS, False otherwise.
    """
    if platform.system() != "Windows":
        return False

    qgis_sp = _get_qgis_site_packages()
    if qgis_sp is None:
        _log("QGIS site-packages not found for h5py fallback", Qgis.MessageLevel.Info)
        return False

    h5py_dir = os.path.join(qgis_sp, "h5py")
    if not os.path.isdir(h5py_dir):
        _log(f"No h5py in QGIS site-packages: {qgis_sp}", Qgis.MessageLevel.Info)
        return False

    # Remove any failed h5py entries from sys.modules
    to_remove = [k for k in sys.modules if k == "h5py" or k.startswith("h5py.")]
    for k in to_remove:
        del sys.modules[k]

    # Temporarily add QGIS site-packages and try importing
    added = qgis_sp not in sys.path
    if added:
        sys.path.append(qgis_sp)

    try:
        importlib.invalidate_caches()
        mod = importlib.import_module("h5py")
        version = getattr(mod, "__version__", "unknown")
        mod_file = getattr(mod, "__file__", "<unknown>")
        _log(
            f"h5py imported from QGIS environment: {version} ({mod_file})",
            Qgis.MessageLevel.Info,
        )
        return True
    except Exception as exc:
        _log(f"QGIS h5py fallback also failed: {exc}", Qgis.MessageLevel.Info)
        # Clean up failed import
        to_remove = [k for k in sys.modules if k == "h5py" or k.startswith("h5py.")]
        for k in to_remove:
            del sys.modules[k]
        if added:
            try:
                sys.path.remove(qgis_sp)
            except ValueError:
                pass
        return False


def run_in_venv(script, timeout=120):
    """Run a Python script in the venv's interpreter as a subprocess.

    On Windows the QGIS process has HDF5 DLLs that conflict with the
    venv's pip-installed h5py.  Running h5py / hypercoast code in a
    separate process avoids the conflict because the venv's Python loads
    its own HDF5 DLLs without interference.

    Args:
        script: Python source code to execute.
        timeout: Maximum seconds to wait for the subprocess.

    Returns:
        A tuple ``(returncode, stdout, stderr)``.
    """
    python_path = get_venv_python_path()
    if not os.path.isfile(python_path):
        return -1, "", f"venv python not found: {python_path}"

    env = _get_clean_env_for_venv()
    kwargs = _get_subprocess_kwargs()

    try:
        result = subprocess.run(
            [python_path, "-c", script],
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
            **kwargs,
        )
        return result.returncode, result.stdout, result.stderr
    except subprocess.TimeoutExpired:
        return -2, "", f"Timed out after {timeout}s"
    except Exception as exc:
        return -1, "", str(exc)


# ---------------------------------------------------------------------------
# Environment helpers
# ---------------------------------------------------------------------------


def _get_clean_env_for_venv():
    """Create a clean environment dict for subprocess calls.

    Strips QGIS-specific variables that would interfere with the
    standalone Python or venv operations.

    Returns:
        A dict of environment variables.
    """
    env = os.environ.copy()

    vars_to_remove = [
        "PYTHONPATH",
        "PYTHONHOME",
        "VIRTUAL_ENV",
        "QGIS_PREFIX_PATH",
        "QGIS_PLUGINPATH",
        "PROJ_DATA",
        "PROJ_LIB",
        "GDAL_DATA",
        "GDAL_DRIVER_PATH",
    ]
    for var in vars_to_remove:
        env.pop(var, None)

    env["PYTHONIOENCODING"] = "utf-8"
    return env


def _get_subprocess_kwargs():
    """Get platform-specific subprocess kwargs.

    On Windows, suppresses the console window that would otherwise pop up
    for each subprocess invocation.

    Returns:
        A dict of keyword arguments for subprocess.run / subprocess.Popen.
    """
    if platform.system() == "Windows":
        return {"creationflags": subprocess.CREATE_NO_WINDOW}
    return {}


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------


def get_venv_python_path(venv_dir=None):
    """Get the path to the Python executable inside the venv.

    Args:
        venv_dir: Optional venv directory path. Defaults to VENV_DIR.

    Returns:
        The absolute path to the venv Python executable.
    """
    if venv_dir is None:
        venv_dir = VENV_DIR
    if platform.system() == "Windows":
        primary = os.path.join(venv_dir, "Scripts", "python.exe")
        if os.path.isfile(primary):
            return primary
        fallback = os.path.join(venv_dir, "Scripts", "python3.exe")
        if os.path.isfile(fallback):
            return fallback
        return primary  # Return expected path even if missing
    path = os.path.join(venv_dir, "bin", "python3")
    if os.path.isfile(path):
        return path
    return os.path.join(venv_dir, "bin", "python")


def get_venv_pip_path(venv_dir=None):
    """Get the path to pip inside the venv.

    Args:
        venv_dir: Optional venv directory path. Defaults to VENV_DIR.

    Returns:
        The absolute path to the venv pip executable.
    """
    if venv_dir is None:
        venv_dir = VENV_DIR
    if platform.system() == "Windows":
        return os.path.join(venv_dir, "Scripts", "pip.exe")
    return os.path.join(venv_dir, "bin", "pip")


def get_venv_site_packages(venv_dir=None):
    """Get the path to the site-packages directory inside the venv.

    Args:
        venv_dir: Optional venv directory path. Defaults to VENV_DIR.

    Returns:
        The path to the venv site-packages directory, or None if not found.
    """
    if venv_dir is None:
        venv_dir = VENV_DIR

    if platform.system() == "Windows":
        sp = os.path.join(venv_dir, "Lib", "site-packages")
        return sp if os.path.isdir(sp) else None

    # On Unix, detect the actual Python version directory in the venv
    lib_dir = os.path.join(venv_dir, "lib")
    if not os.path.isdir(lib_dir):
        return None
    for entry in sorted(os.listdir(lib_dir), reverse=True):
        if entry.startswith("python"):
            sp = os.path.join(lib_dir, entry, "site-packages")
            if os.path.isdir(sp):
                return sp
    return None


def venv_exists(venv_dir=None):
    """Check if the virtual environment exists.

    Args:
        venv_dir: Optional venv directory path. Defaults to VENV_DIR.

    Returns:
        True if the venv Python executable exists.
    """
    return os.path.exists(get_venv_python_path(venv_dir))


# ---------------------------------------------------------------------------
# System Python resolution
# ---------------------------------------------------------------------------


def _is_python_executable_name(path):
    """Return True when a path name looks like a Python interpreter."""
    name = os.path.basename(path).lower()
    if name.endswith(".exe"):
        name = name[:-4]
    if name in ("python", "python3"):
        return True
    if not name.startswith("python"):
        return False
    suffix = name[6:]
    if "-" in suffix:
        return False
    return suffix.isdigit() or (
        suffix.count(".") == 1 and all(part.isdigit() for part in suffix.split("."))
    )


def _is_macos_qgis_app_bundle_python(path):
    """Return True for unsafe Python launchers in QGIS.app/Contents/MacOS."""
    if not (platform.system() == "Darwin" or sys.platform == "darwin"):
        return False
    parts = os.path.abspath(path).split(os.sep)
    for idx, part in enumerate(parts):
        lower = part.lower()
        if not (lower.startswith("qgis") and lower.endswith(".app")):
            continue
        if idx + 2 >= len(parts):
            return False
        if parts[idx + 1].lower() != "contents" or parts[idx + 2].lower() != "macos":
            return False
        name = os.path.basename(path).lower()
        return name.startswith("qgis") or _is_python_executable_name(path)
    return False


def _find_python_executable():
    """Find a working Python executable for venv creation.

    On QGIS Windows, sys.executable may point to qgis-bin.exe rather than
    a Python interpreter.  This function searches for the actual Python
    executable using multiple strategies.

    Returns:
        Path to a Python executable.

    Raises:
        RuntimeError: If no usable Python executable is found.
    """
    if platform.system() != "Windows":
        if _is_macos_qgis_app_bundle_python(sys.executable):
            raise RuntimeError(
                "QGIS app-bundle Python is not safe for creating virtual "
                "environments; use uv-managed Python instead."
            )
        return sys.executable

    # Strategy 1: Check if sys.executable is already Python
    if _is_python_executable_name(sys.executable):
        return sys.executable

    # Strategy 2: Use sys._base_prefix to find the Python installation.
    base_prefix = getattr(sys, "_base_prefix", None) or sys.prefix
    python_in_prefix = os.path.join(base_prefix, "python.exe")
    if os.path.isfile(python_in_prefix):
        return python_in_prefix

    # Strategy 3: Look for python.exe next to sys.executable
    exe_dir = os.path.dirname(sys.executable)
    for name in ("python.exe", "python3.exe"):
        candidate = os.path.join(exe_dir, name)
        if os.path.isfile(candidate):
            return candidate

    # Strategy 4: Walk up from sys.executable to find apps/Python3x/python.exe
    parent = os.path.dirname(exe_dir)
    apps_dir = os.path.join(parent, "apps")
    if os.path.isdir(apps_dir):
        best_candidate = None
        best_version_num = -1
        for entry in os.listdir(apps_dir):
            lower_entry = entry.lower()
            if not lower_entry.startswith("python"):
                continue
            suffix = lower_entry.removeprefix("python")
            digits = "".join(ch for ch in suffix if ch.isdigit())
            if not digits:
                continue
            try:
                version_num = int(digits)
            except ValueError:
                continue
            candidate = os.path.join(apps_dir, entry, "python.exe")
            if os.path.isfile(candidate) and version_num > best_version_num:
                best_version_num = version_num
                best_candidate = candidate
        if best_candidate:
            return best_candidate

    # Strategy 5: Use shutil.which as last resort
    for name in ("python3", "python"):
        which_python = shutil.which(name)
        if which_python and _is_python_executable_name(which_python):
            return which_python

    raise RuntimeError(
        f"Could not find a Python interpreter for venv creation; "
        f"sys.executable is {sys.executable}"
    )


def _get_system_python():
    """Get the path to the Python executable for creating venvs.

    Uses the standalone Python downloaded by python_manager if available.
    On Windows, falls back to QGIS's bundled Python using multi-strategy
    detection (handles qgis-bin.exe, apps/Python3x/, etc.).

    Returns:
        The path to a usable Python executable.

    Raises:
        RuntimeError: If no usable Python is found.
    """
    from .python_manager import get_standalone_python_path, standalone_python_exists

    if standalone_python_exists():
        python_path = get_standalone_python_path()
        _log(f"Using standalone Python: {python_path}")
        return python_path

    # Fallback: find QGIS's bundled Python (critical on Windows where
    # sys.executable may be qgis-bin.exe)
    python_path = _find_python_executable()
    if python_path and os.path.isfile(python_path):
        _log(
            f"Standalone Python unavailable, using system Python: {python_path}",
            Qgis.MessageLevel.Warning,
        )
        return python_path

    raise RuntimeError(
        "Python standalone not installed. "
        "Please click 'Install Dependencies' to download Python automatically."
    )


# ---------------------------------------------------------------------------
# Venv creation
# ---------------------------------------------------------------------------


def _cleanup_partial_venv(venv_dir):
    """Remove a partially-created venv directory.

    Args:
        venv_dir: The venv directory to remove.
    """
    if os.path.exists(venv_dir):
        try:
            shutil.rmtree(venv_dir, ignore_errors=True)
            _log(f"Cleaned up partial venv: {venv_dir}")
        except Exception:
            _log(
                f"Could not clean up partial venv: {venv_dir}",
                Qgis.MessageLevel.Warning,
            )


def create_venv(venv_dir=None, progress_callback=None):
    """Create a virtual environment using uv (preferred) or stdlib venv.

    When uv is available, uses ``uv venv`` which is faster and does not
    require pip to be bootstrapped inside the venv.  Falls back to
    ``python -m venv`` + ``ensurepip`` when uv is not available.

    Args:
        venv_dir: Optional venv directory path. Defaults to VENV_DIR.
        progress_callback: Function called with (percent, message).

    Returns:
        A tuple of (success: bool, message: str).
    """
    if venv_dir is None:
        venv_dir = VENV_DIR

    _log(f"Creating virtual environment at: {venv_dir}")

    if progress_callback:
        progress_callback(10, "Creating virtual environment...")

    system_python = None
    python_lookup_error = ""
    try:
        system_python = _get_system_python()
    except RuntimeError as exc:
        python_lookup_error = str(exc)
    if python_lookup_error and system_python is None:
        _log(
            "Python lookup failed; falling back to uv-managed Python if "
            f"available: {python_lookup_error}",
            Qgis.MessageLevel.Warning,
        )
    if system_python:
        _log(f"Using Python: {system_python}")

    from .uv_manager import get_uv_path, uv_exists

    use_uv = uv_exists()

    if use_uv:
        uv_path = get_uv_path()
        uv_python = (
            system_python or f"{sys.version_info.major}.{sys.version_info.minor}"
        )
        cmd = [uv_path, "venv"]
        if system_python is None:
            cmd.append("--managed-python")
        cmd += ["--python", uv_python, venv_dir]
        _log("Creating venv with uv")
    else:
        if system_python is None:
            return (
                False,
                python_lookup_error
                + "\nuv is required when QGIS does not expose a usable Python "
                "interpreter for venv creation.",
            )
        cmd = [system_python, "-m", "venv", venv_dir]
        _log("Creating venv with stdlib venv")

    try:
        env = _get_clean_env_for_venv()
        kwargs = _get_subprocess_kwargs()

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=120,
            env=env,
            **kwargs,
        )

        if result.returncode == 0:
            _log("Virtual environment created successfully", Qgis.MessageLevel.Success)

            # When using stdlib venv, ensure pip is available
            if not use_uv:
                pip_path = get_venv_pip_path(venv_dir)
                if not os.path.exists(pip_path):
                    _log("pip not found in venv, bootstrapping with ensurepip...")
                    python_in_venv = get_venv_python_path(venv_dir)
                    ensurepip_cmd = [
                        python_in_venv,
                        "-m",
                        "ensurepip",
                        "--upgrade",
                    ]
                    try:
                        ensurepip_result = subprocess.run(
                            ensurepip_cmd,
                            capture_output=True,
                            text=True,
                            timeout=120,
                            env=env,
                            **kwargs,
                        )
                        if ensurepip_result.returncode == 0:
                            _log(
                                "pip bootstrapped via ensurepip",
                                Qgis.MessageLevel.Success,
                            )
                        else:
                            err = ensurepip_result.stderr or ensurepip_result.stdout
                            _log(
                                f"ensurepip failed: {err[:200]}",
                                Qgis.MessageLevel.Warning,
                            )
                            _cleanup_partial_venv(venv_dir)
                            return False, f"Failed to bootstrap pip: {err[:200]}"
                    except Exception as e:
                        _log(f"ensurepip exception: {e}", Qgis.MessageLevel.Warning)
                        _cleanup_partial_venv(venv_dir)
                        return False, f"Failed to bootstrap pip: {str(e)[:200]}"

            if progress_callback:
                progress_callback(20, "Virtual environment created")
            return True, "Virtual environment created"
        else:
            error_msg = (
                result.stderr or result.stdout or f"Return code {result.returncode}"
            )
            _log(f"Failed to create venv: {error_msg}", Qgis.MessageLevel.Critical)
            _cleanup_partial_venv(venv_dir)
            return False, f"Failed to create venv: {error_msg[:200]}"

    except subprocess.TimeoutExpired:
        _log("Virtual environment creation timed out", Qgis.MessageLevel.Critical)
        _cleanup_partial_venv(venv_dir)
        return False, "Virtual environment creation timed out"
    except FileNotFoundError:
        missing_executable = cmd[0] if cmd else system_python
        _log(
            f"Venv creation executable not found: {missing_executable}",
            Qgis.MessageLevel.Critical,
        )
        return False, f"Executable not found: {missing_executable}"
    except Exception as e:
        _log(f"Exception during venv creation: {str(e)}", Qgis.MessageLevel.Critical)
        _cleanup_partial_venv(venv_dir)
        return False, f"Error: {str(e)[:200]}"


# ---------------------------------------------------------------------------
# Requirements parsing (from requirements.txt)
# ---------------------------------------------------------------------------


def _parse_requirements(plugin_dir):
    """Parse requirements.txt from the plugin directory.

    Args:
        plugin_dir: Path to the plugin directory containing requirements.txt.

    Returns:
        list: List of dicts with keys: package, operator, version, spec.
    """
    req_path = os.path.join(plugin_dir, "requirements.txt")
    requirements = []

    if not os.path.isfile(req_path):
        _log(f"requirements.txt not found at {req_path}")
        return requirements

    with open(req_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            # Parse "package>=version" or "package==version" or just "package"
            match = re.match(r"^([a-zA-Z0-9_-]+)\s*(>=|==|<=|!=|>|<)?\s*(.+)?$", line)
            if match:
                requirements.append(
                    {
                        "package": match.group(1),
                        "operator": match.group(2) or ">=",
                        "version": match.group(3) or "0",
                        "spec": line,
                    }
                )

    return requirements


def _parse_version(v):
    """Parse a version string into a tuple of integers.

    Args:
        v: Version string like "1.2.3".

    Returns:
        tuple: Tuple of integers, e.g. (1, 2, 3).
    """
    parts = re.findall(r"\d+", v)
    return tuple(int(p) for p in parts)


def _version_satisfies(installed, operator, required):
    """Check if an installed version satisfies a version requirement.

    Args:
        installed: Installed version string.
        operator: Comparison operator (>=, ==, >, etc.).
        required: Required version string.

    Returns:
        bool: True if the requirement is satisfied.
    """
    try:
        inst = _parse_version(installed)
        req = _parse_version(required)
        if operator == ">=":
            return inst >= req
        elif operator == "==":
            return inst == req
        elif operator == ">":
            return inst > req
        elif operator == "<=":
            return inst <= req
        elif operator == "<":
            return inst < req
        elif operator == "!=":
            return inst != req
    except Exception:
        pass
    return True


# ---------------------------------------------------------------------------
# Package version checking
# ---------------------------------------------------------------------------


def check_packages(plugin_dir):
    """Check which packages from requirements.txt are installed in the venv.

    When the plugin is running inside any Conda environment, the lookup is
    delegated to the current Python environment instead of the venv
    site-packages. This keeps the settings dock display in sync with what the
    plugin actually imports at runtime, even when only some requirements are
    satisfied by Conda (in which case the venv may not exist yet, and the
    venv-based lookup would otherwise report every package as missing).

    Args:
        plugin_dir: Path to the plugin directory containing requirements.txt.

    Returns:
        list: List of dicts with keys: package, required, installed, status, spec.
            status is one of: "ok", "missing", "outdated".
    """
    if is_conda_env():
        return _check_requirements_in_current_env(plugin_dir)

    requirements = _parse_requirements(plugin_dir)
    site_packages = get_venv_site_packages()
    results = []

    for req in requirements:
        pkg_name = req["package"]
        installed_ver = None
        status = "missing"

        # Try to find the package in venv's site-packages
        if site_packages and os.path.isdir(site_packages):
            try:
                installed_ver = _get_package_version_from_venv(pkg_name, site_packages)
            except Exception:
                installed_ver = None

        if installed_ver is not None:
            if _version_satisfies(installed_ver, req["operator"], req["version"]):
                status = "ok"
            else:
                status = "outdated"

        results.append(
            {
                "package": pkg_name,
                "required": f"{req['operator']}{req['version']}",
                "installed": installed_ver,
                "status": status,
                "spec": req["spec"],
            }
        )

    return results


def _get_package_version_from_venv(package_name, site_packages):
    """Get a package's version from the venv's site-packages.

    Checks both .dist-info and .egg-info directories, then falls back
    to running ``pip show`` in the venv as a last resort.

    Args:
        package_name: Name of the package.
        site_packages: Path to the site-packages directory.

    Returns:
        str: Version string, or None if not found.
    """
    # Normalize package name for metadata lookup
    normalized = re.sub(r"[-_.]+", "_", package_name).lower()

    if not os.path.isdir(site_packages):
        return None

    for entry in os.listdir(site_packages):
        # Handle both .dist-info and .egg-info directories
        if entry.endswith(".dist-info"):
            suffix = ".dist-info"
        elif entry.endswith(".egg-info"):
            suffix = ".egg-info"
        else:
            continue

        # Strip suffix, then split name from version
        stem = entry[: -len(suffix)]
        match = re.match(r"^(.+?)-(\d.*)$", stem)
        if not match:
            continue
        entry_name = match.group(1)
        entry_version = match.group(2)
        entry_normalized = re.sub(r"[-_.]+", "_", entry_name).lower()
        if entry_normalized == normalized:
            # Read authoritative version from METADATA file (.dist-info)
            metadata_path = os.path.join(site_packages, entry, "METADATA")
            if os.path.isfile(metadata_path):
                with open(metadata_path, "r", encoding="utf-8") as f:
                    for mline in f:
                        if mline.startswith("Version:"):
                            return mline.split(":", 1)[1].strip()
            # Read from PKG-INFO (.egg-info)
            pkg_info_path = os.path.join(site_packages, entry, "PKG-INFO")
            if os.path.isfile(pkg_info_path):
                with open(pkg_info_path, "r", encoding="utf-8") as f:
                    for mline in f:
                        if mline.startswith("Version:"):
                            return mline.split(":", 1)[1].strip()
            # Fall back to version from directory name
            return entry_version

    # Fallback: use pip show via subprocess
    return _pip_show_version(package_name)


def _pip_show_version(package_name):
    """Get a package version by running pip show in the venv.

    Args:
        package_name: Name of the package.

    Returns:
        str: Version string, or None if not found.
    """
    python_path = get_venv_python_path()
    if not os.path.isfile(python_path):
        return None

    try:
        env = _get_clean_env_for_venv()
        kwargs = _get_subprocess_kwargs()

        result = subprocess.run(
            [python_path, "-m", "pip", "show", package_name],
            capture_output=True,
            text=True,
            env=env,
            timeout=30,
            **kwargs,
        )
        if result.returncode == 0 and result.stdout:
            for line in result.stdout.splitlines():
                if line.startswith("Version:"):
                    return line.split(":", 1)[1].strip()
    except Exception:
        pass

    return None


# ---------------------------------------------------------------------------
# Package installation
# ---------------------------------------------------------------------------


def _is_ssl_error(stderr):
    """Check if a pip error is SSL-related.

    Args:
        stderr: The stderr output from pip.

    Returns:
        True if the error is SSL-related.
    """
    ssl_markers = ["ssl", "certificate", "CERTIFICATE_VERIFY_FAILED"]
    lower = stderr.lower()
    return any(m.lower() in lower for m in ssl_markers)


def _is_network_error(stderr):
    """Check if a pip error is network-related.

    Args:
        stderr: The stderr output from pip.

    Returns:
        True if the error is network-related.
    """
    network_markers = [
        "ConnectionError",
        "connection refused",
        "connection reset",
        "timed out",
        "RemoteDisconnected",
        "NewConnectionError",
    ]
    return any(m.lower() in stderr.lower() for m in network_markers)


def _run_install_subprocess(
    cmd, env, kwargs, timeout, progress_callback=None, cancel_check=None
):
    """Run an install command with progress polling and cancellation support.

    Uses Popen with temporary files for stdout/stderr to avoid pipe buffer
    deadlocks on Windows (where pipe buffers are small and can fill up when
    installing many packages).

    Args:
        cmd: The command list to execute.
        env: Environment dict for the subprocess.
        kwargs: Additional subprocess kwargs.
        timeout: Timeout in seconds.
        progress_callback: Optional callback for progress updates (percent, msg).
        cancel_check: Optional function that returns True to cancel.

    Returns:
        A tuple of (returncode: int, stdout: str, stderr: str).
            returncode is -1 if cancelled, -2 if timed out.
    """
    # Use temporary files instead of pipes to avoid deadlock on Windows.
    # Pipe buffers are small (~4-64KB) and fill up when uv/pip produces
    # verbose output for many packages, causing the subprocess to block.
    stdout_file = tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace")
    stderr_file = tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace")

    try:
        proc = subprocess.Popen(
            cmd,
            stdout=stdout_file,
            stderr=stderr_file,
            env=env,
            **kwargs,
        )
        start = time.time()
        poll_interval = 2  # seconds
        while True:
            try:
                proc.wait(timeout=poll_interval)
                break
            except subprocess.TimeoutExpired:
                pass

            # Check cancellation
            if cancel_check and cancel_check():
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                return -1, "", "Installation cancelled by user."

            # Check overall timeout
            elapsed = time.time() - start
            if elapsed >= timeout:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                return -2, "", f"Timed out after {timeout // 60} minutes."

            # Emit intermediate progress (25-85% range based on elapsed time)
            if progress_callback:
                fraction = min(elapsed / timeout, 1.0)
                percent = int(25 + fraction * 60)
                progress_callback(percent, "Installing packages...")

        # Read output from temporary files
        stdout_file.seek(0)
        stderr_file.seek(0)
        stdout = stdout_file.read()
        stderr = stderr_file.read()
        return proc.returncode, stdout, stderr

    finally:
        stdout_file.close()
        stderr_file.close()


def _run_install(
    cmd,
    env,
    kwargs,
    timeout=600,
    progress_callback=None,
    cancel_check=None,
    installer="pip",
):
    """Run a pip/uv install command with retry logic.

    Args:
        cmd: The command list to execute.
        env: Environment dict for the subprocess.
        kwargs: Additional subprocess kwargs.
        timeout: Timeout in seconds.
        progress_callback: Optional callback for progress updates (percent, msg).
        cancel_check: Optional function that returns True to cancel.
        installer: "pip" or "uv", used for retry flags and logging.

    Returns:
        A tuple of (success: bool, error_message: str).
    """
    try:
        returncode, stdout, stderr = _run_install_subprocess(
            cmd,
            env,
            kwargs,
            timeout,
            progress_callback,
            cancel_check,
        )

        if returncode == -1:
            return False, "Installation cancelled."
        if returncode == -2:
            return False, f"Installation timed out after {timeout // 60} minutes."
        if returncode == 0:
            return True, ""

        stderr = stderr or stdout or ""

        # Retry on SSL errors
        if _is_ssl_error(stderr):
            if installer == "uv":
                ssl_flags = [
                    "--allow-insecure-host",
                    "pypi.org",
                    "--allow-insecure-host",
                    "files.pythonhosted.org",
                ]
            else:
                ssl_flags = [
                    "--trusted-host",
                    "pypi.org",
                    "--trusted-host",
                    "files.pythonhosted.org",
                ]
            _log(
                f"SSL error installing dependencies via {installer}, "
                f"retrying with trusted hosts",
                Qgis.MessageLevel.Warning,
            )
            retry_cmd = cmd + ssl_flags
            returncode, stdout, retry_stderr = _run_install_subprocess(
                retry_cmd,
                env,
                kwargs,
                timeout,
                progress_callback,
                cancel_check,
            )
            if returncode == -1:
                return False, "Installation cancelled."
            if returncode == 0:
                return True, ""
            stderr = retry_stderr or stderr

        # Retry on network errors with a delay
        if _is_network_error(stderr):
            _log(
                f"Network error installing dependencies via {installer}, "
                f"retrying in 5s...",
                Qgis.MessageLevel.Warning,
            )
            time.sleep(5)
            returncode, stdout, retry_stderr = _run_install_subprocess(
                cmd,
                env,
                kwargs,
                timeout,
                progress_callback,
                cancel_check,
            )
            if returncode == -1:
                return False, "Installation cancelled."
            if returncode == 0:
                return True, ""
            stderr = retry_stderr or stderr

        # Classify the error for a user-friendly message
        return False, _classify_pip_error(stderr)

    except FileNotFoundError:
        if installer == "uv":
            return False, "uv executable not found."
        return False, "Python executable not found in virtual environment."
    except Exception as e:
        return False, f"Unexpected error installing dependencies: {str(e)}"


def _classify_pip_error(stderr):
    """Classify a pip/uv error into a user-friendly message.

    Args:
        stderr: The stderr output from pip/uv.

    Returns:
        A user-friendly error message string.
    """
    stderr_lower = stderr.lower()

    if "no matching distribution" in stderr_lower:
        return (
            "A required package was not found. "
            "Check your internet connection and try again."
        )
    if "permission" in stderr_lower or "denied" in stderr_lower:
        return (
            "Permission denied installing dependencies. "
            "Try running QGIS as administrator."
        )
    if "no space left" in stderr_lower:
        return "Not enough disk space to install dependencies."

    return f"Failed to install dependencies: {stderr[:300]}"


def install_dependencies(plugin_dir, progress_callback=None, cancel_check=None):
    """Install dependencies from requirements.txt into the virtual environment.

    Uses uv when available for significantly faster installation,
    falling back to pip otherwise.  Installs all packages in a single
    batch for efficiency.

    Args:
        plugin_dir: Path to the plugin directory containing requirements.txt.
        progress_callback: Function called with (percent, message).
        cancel_check: Function that returns True if operation should be cancelled.

    Returns:
        A tuple of (success: bool, message: str).
    """
    requirements = _parse_requirements(plugin_dir)
    if not requirements:
        return False, "No requirements found in requirements.txt"

    python_path = get_venv_python_path()
    if not os.path.exists(python_path):
        return False, "Virtual environment Python not found"

    env = _get_clean_env_for_venv()
    kwargs = _get_subprocess_kwargs()

    from .uv_manager import get_uv_path, uv_exists

    use_uv = uv_exists()
    if use_uv:
        uv_path = get_uv_path()
        _log("Installing dependencies with uv")
    else:
        _log("Installing dependencies with pip")

    # On Windows, skip h5py from the venv install when QGIS's host
    # environment already provides it.  The pip-installed h5py bundles
    # its own HDF5 DLLs which conflict with the HDF5 already loaded by
    # the QGIS process, causing "DLL load failed" at runtime.  Using
    # QGIS's h5py avoids the conflict entirely.
    if platform.system() == "Windows":
        qgis_sp = _get_qgis_site_packages()
        if qgis_sp and os.path.isdir(os.path.join(qgis_sp, "h5py")):
            skipped = [r for r in requirements if r["package"].lower() == "h5py"]
            if skipped:
                requirements = [
                    r for r in requirements if r["package"].lower() != "h5py"
                ]
                _log(
                    "Skipping h5py venv install (QGIS host h5py available)",
                    Qgis.MessageLevel.Info,
                )

    # Build the full list of package specs for batch installation
    pkg_specs = [req["spec"] for req in requirements]
    pkg_names = [req["package"] for req in requirements]
    total = len(requirements)

    if cancel_check and cancel_check():
        return False, "Installation cancelled."

    # Scale timeout with number of packages (600s per package)
    timeout = 600 * total

    if progress_callback:
        progress_callback(20, f"Installing {', '.join(pkg_names[:3])}...")

    if use_uv:
        cmd = [
            uv_path,
            "pip",
            "install",
            "--python",
            python_path,
            "--upgrade",
        ] + pkg_specs
        success, error_msg = _run_install(
            cmd,
            env,
            kwargs,
            timeout=timeout,
            progress_callback=progress_callback,
            cancel_check=cancel_check,
            installer="uv",
        )
    else:
        cmd = [
            python_path,
            "-m",
            "pip",
            "install",
            "--upgrade",
            "--prefer-binary",
            "--disable-pip-version-check",
            "--no-warn-script-location",
        ] + pkg_specs
        success, error_msg = _run_install(
            cmd,
            env,
            kwargs,
            timeout=timeout,
            progress_callback=progress_callback,
            cancel_check=cancel_check,
            installer="pip",
        )

    if not success:
        return False, error_msg

    _log(f"Installed {total} package(s)", Qgis.MessageLevel.Success)

    if progress_callback:
        progress_callback(90, "All packages installed")

    return True, f"Successfully installed {total} package(s)"


# ---------------------------------------------------------------------------
# Runtime integration
# ---------------------------------------------------------------------------


def ensure_venv_packages_available(plugin_dir=None):
    """Make venv packages importable by adding site-packages to sys.path.

    This prepends the venv's site-packages to sys.path, giving it priority
    over QGIS's bundled packages. Also clears stale entries from sys.modules
    for packages that QGIS may bundle (like numpy).

    When the plugin is running inside a Conda env that already provides every
    requirement, this is a no-op: the function returns True without touching
    ``sys.path`` or ``sys.modules``. Mutating either would invalidate the
    ``numpy`` and ``matplotlib`` instances QGIS pre-loaded from the Conda env,
    causing the ``RecursionError`` reported in issue #247.

    Args:
        plugin_dir: Optional path to the plugin directory containing
            requirements.txt, used for the Conda short-circuit. When omitted,
            the short-circuit is skipped and the venv flow runs as before.

    Returns:
        True if venv packages (or Conda env packages) are available.
    """
    if plugin_dir is not None and using_conda_env_with_deps(plugin_dir):
        _log("Conda environment detected; skipping venv activation")
        return True

    if not venv_exists():
        python_path = get_venv_python_path()
        _log(
            f"Venv does not exist: expected Python at {python_path}",
            Qgis.MessageLevel.Warning,
        )
        return False

    site_packages = get_venv_site_packages()
    if site_packages is None:
        _log(f"Venv site-packages not found in: {VENV_DIR}", Qgis.MessageLevel.Warning)
        return False

    _configure_windows_dll_paths(site_packages)
    _preload_venv_dlls(site_packages)
    _configure_proj_data(site_packages)

    if site_packages not in sys.path:
        # Insert at 0 so venv packages shadow QGIS-bundled numpy/pandas
        sys.path.insert(0, site_packages)
        _log(f"Added venv site-packages to sys.path: {site_packages}")

    # On Windows when h5py is provided by QGIS's host env, ensure QGIS's
    # site-packages is on sys.path so h5py can be imported from there.
    if platform.system() == "Windows":
        qgis_sp = _get_qgis_site_packages()
        if qgis_sp and os.path.isdir(os.path.join(qgis_sp, "h5py")):
            if qgis_sp not in sys.path:
                sys.path.append(qgis_sp)
                _log(f"Added QGIS site-packages for h5py: {qgis_sp}")

    # On Windows, h5py may intentionally come from QGIS's host env to
    # avoid HDF5 DLL conflicts.  Do NOT clear it from sys.modules.
    h5py_from_qgis = False
    if platform.system() == "Windows":
        qgis_sp = _get_qgis_site_packages()
        if qgis_sp and os.path.isdir(os.path.join(qgis_sp, "h5py")):
            h5py_from_qgis = True

    # Clear stale module cache entries for key packages that QGIS may bundle.
    # This is especially important on Windows, where a preloaded QGIS package
    # can shadow the plugin venv package and break dataset backends.
    refresh_list = [
        "numpy",
        "pandas",
        "xarray",
        "h5netcdf",
        "netCDF4",
        "scipy",
        "rasterio",
        "rioxarray",
        "pyproj",
        "leafmap",
        "matplotlib",
    ]
    if not h5py_from_qgis:
        refresh_list.append("h5py")
    _refresh_modules(refresh_list)

    # Invalidate import caches so Python re-scans directories
    importlib.invalidate_caches()

    # Runtime import diagnostics (helps debug "installed but not importable"
    # cases on Windows, e.g., h5py backend errors).
    _log(f"Runtime Python executable: {sys.executable}")
    if platform.system() == "Windows":
        _log(f"Windows runtime sys.path[0:3]: {sys.path[:3]}")

    import_ok = set()
    import_failed = {}
    for module_name in [
        "numpy",
        "xarray",
        "h5py",
        "h5netcdf",
        "netCDF4",
        "hypercoast",
    ]:
        try:
            mod = importlib.import_module(module_name)
            version = getattr(mod, "__version__", "unknown")
            mod_file = getattr(mod, "__file__", "<built-in>")
            _log(
                f"Runtime import OK: {module_name} {version} ({mod_file})",
                Qgis.MessageLevel.Info,
            )
            import_ok.add(module_name)
        except Exception as e:
            import_failed[module_name] = e

    # On Windows, h5py often fails due to HDF5 DLL version conflicts with
    # QGIS's host environment.  Try falling back to QGIS's own h5py.
    if "h5py" in import_failed and platform.system() == "Windows":
        _log(
            f"Venv h5py failed ({import_failed['h5py']}); " "trying QGIS host h5py...",
            Qgis.MessageLevel.Info,
        )
        if _try_qgis_h5py_fallback():
            import_ok.add("h5py")
            del import_failed["h5py"]
            # Re-attempt hypercoast now that h5py is available
            if "hypercoast" in import_failed:
                # Clear stale hypercoast modules so it re-imports with h5py
                to_remove = [
                    k
                    for k in sys.modules
                    if k == "hypercoast" or k.startswith("hypercoast.")
                ]
                for k in to_remove:
                    del sys.modules[k]
                try:
                    importlib.invalidate_caches()
                    mod = importlib.import_module("hypercoast")
                    version = getattr(mod, "__version__", "unknown")
                    mod_file = getattr(mod, "__file__", "<built-in>")
                    _log(
                        f"Runtime import OK: hypercoast {version} ({mod_file})",
                        Qgis.MessageLevel.Info,
                    )
                    import_ok.add("hypercoast")
                    del import_failed["hypercoast"]
                except Exception as exc:
                    import_failed["hypercoast"] = exc

    # Log remaining failures
    for module_name, exc in import_failed.items():
        is_dll_conflict = (
            platform.system() == "Windows"
            and module_name in ("h5py", "hypercoast")
            and "netCDF4" in import_ok
        )
        if is_dll_conflict:
            _log(
                f"Runtime import skipped: {module_name} "
                f"(host DLL conflict; netCDF4 fallback available)",
                Qgis.MessageLevel.Info,
            )
        else:
            _log(
                f"Runtime import FAILED: {module_name} -> {exc}",
                Qgis.MessageLevel.Warning,
            )

    return True


def _import_check_in_venv(module_name):
    """Check whether a module can be imported by the venv's Python."""
    python_path = get_venv_python_path()
    if not os.path.isfile(python_path):
        return False, f"venv python not found: {python_path}"

    env = _get_clean_env_for_venv()
    kwargs = _get_subprocess_kwargs()

    code = (
        "import importlib,sys\n"
        "name=sys.argv[1]\n"
        "m=importlib.import_module(name)\n"
        "v=getattr(m,'__version__','unknown')\n"
        "f=getattr(m,'__file__','<built-in>')\n"
        "print(f'{name} {v} {f}')\n"
    )

    try:
        result = subprocess.run(
            [python_path, "-c", code, module_name],
            capture_output=True,
            text=True,
            env=env,
            timeout=30,
            **kwargs,
        )
    except Exception as e:
        return False, str(e)

    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "unknown error").strip()
        return False, detail

    return True, (result.stdout or "").strip()


def _is_in_dir(mod, directory):
    """Return True if a module's file lives under ``directory``.

    Args:
        mod: A module object.
        directory: Directory path to test against.

    Returns:
        bool: True when the module's ``__file__`` is inside ``directory``
        (compared case-insensitively on Windows).
    """
    mod_file = getattr(mod, "__file__", "") or ""
    if not mod_file:
        return False
    prefix = os.path.normcase(os.path.join(os.path.abspath(directory), ""))
    return os.path.normcase(os.path.abspath(mod_file)).startswith(prefix)


def _is_extension_module(mod):
    """Return True if a module was loaded from a compiled extension file.

    Args:
        mod: A module object.

    Returns:
        bool: True for ``.pyd`` / ``.so`` modules.
    """
    mod_file = (getattr(mod, "__file__", "") or "").lower()
    return mod_file.endswith(tuple(importlib.machinery.EXTENSION_SUFFIXES))


def _package_modules(module_name):
    """Return the sys.modules entries for a package and its submodules.

    Args:
        module_name: Top-level package name.

    Returns:
        dict: Mapping of module name to module object.
    """
    prefix = module_name + "."
    return {
        key: mod
        for key, mod in list(sys.modules.items())
        if key == module_name or key.startswith(prefix)
    }


def _swap_failure(module_name, host_extensions, site_packages):
    """Import a package from the venv and check its compiled parts.

    A compiled extension module that is already loaded in the process cannot
    be replaced by another copy: Python (pybind11 modules in particular)
    hands back the module that is already loaded. Swapping a package such as
    Matplotlib out from under QGIS then produces a hybrid with the venv's
    Python files and QGIS's compiled ``ft2font``, which fails with errors
    like ``cannot import name 'CharacterCodeType'`` when the versions differ.

    Args:
        module_name: Top-level package name.
        host_extensions: Names of the compiled submodules QGIS had loaded.
        site_packages: Path to the venv site-packages directory.

    Returns:
        str or None: A description of the failure, or None when every
        compiled submodule now comes from the venv.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            importlib.import_module(module_name)
        except Exception as exc:
            return f"import failed: {exc}"
        for name in host_extensions:
            try:
                mod = importlib.import_module(name)
            except ModuleNotFoundError as exc:
                if exc.name == name:
                    continue  # submodule does not exist in the venv's version
                return f"{name} import failed: {exc}"
            except Exception as exc:
                return f"{name} import failed: {exc}"
            if not _is_in_dir(mod, site_packages):
                return f"{name} still loads from {getattr(mod, '__file__', '?')}"
    return None


def _refresh_modules(module_names):
    """Replace host-loaded packages with the venv's copies, when that is safe.

    Packages loaded from outside the venv (typically by QGIS itself) are
    removed from ``sys.modules`` so the next import picks up the venv's
    site-packages. Pure-Python packages swap cleanly. A package whose
    compiled extension modules are already loaded is imported from the venv
    straight away and checked (see :func:`_swap_failure`), because such a
    module cannot be replaced in a running process.

    The swap is all or nothing: if any compiled package cannot be swapped,
    ``sys.modules`` is put back exactly as it was, so QGIS's own NumPy,
    Matplotlib, etc. keep working together. Keeping one host package while
    swapping another would pair compiled code with the wrong NumPy (for
    example QGIS's Matplotlib with the venv's NumPy 2). A failed swap is
    remembered, and later calls keep the host packages without retrying.

    Not thread-safe: it briefly removes packages from ``sys.modules``. It runs
    once at venv activation, before the plugin starts any worker threads that
    import these packages.

    Args:
        module_names: Top-level package names to refresh.
    """
    site_packages = get_venv_site_packages()
    if not site_packages:
        return

    host_loaded = [
        name
        for name in module_names
        if name in sys.modules and not _is_in_dir(sys.modules[name], site_packages)
    ]
    if not host_loaded:
        return
    # Keyed by package name on purpose: the host's compiled modules stay
    # loaded for the life of the process, so no later attempt (even after
    # the venv is rebuilt) can succeed. The whole set stays with the host,
    # keeping it consistent; a QGIS restart is needed to use the venv copies.
    if _KEPT_HOST_PACKAGES.intersection(host_loaded):
        return

    snapshot = dict(sys.modules)
    host_extensions = {}
    for name in host_loaded:
        modules = _package_modules(name)
        host_extensions[name] = sorted(
            key for key, mod in modules.items() if _is_extension_module(mod)
        )
        for key in modules:
            del sys.modules[key]

    importlib.invalidate_caches()
    failure = None
    for name in host_loaded:
        if host_extensions[name]:
            failure = _swap_failure(name, host_extensions[name], site_packages)
            if failure:
                failure = f"{name}: {failure}"
                break

    if failure is None:
        for name in host_loaded:
            _log(f"Cleared stale module {name} from sys.modules")
        return

    # Undo only what this attempt imported: the refreshed package trees and
    # anything loaded from the venv (e.g. the venv's contourpy pulled in by
    # its matplotlib). Unrelated modules imported meanwhile are kept.
    prefixes = tuple(name + "." for name in host_loaded)
    for key, mod in list(sys.modules.items()):
        if key in snapshot:
            continue
        if (
            key in host_loaded
            or key.startswith(prefixes)
            or _is_in_dir(mod, site_packages)
        ):
            del sys.modules[key]
    sys.modules.update(
        {
            key: mod
            for key, mod in snapshot.items()
            if key in host_loaded or key.startswith(prefixes)
        }
    )
    importlib.invalidate_caches()
    _KEPT_HOST_PACKAGES.update(host_loaded)
    kept = ", ".join(
        f"{name} {getattr(snapshot[name], '__version__', '')}".strip()
        for name in host_loaded
    )
    _log(
        f"Keeping the packages QGIS already loaded ({kept}): compiled modules "
        f"loaded in this process cannot be replaced by the venv copies "
        f"({failure}). Other packages still load from the venv.",
        Qgis.MessageLevel.Warning,
    )


# ---------------------------------------------------------------------------
# Status checking
# ---------------------------------------------------------------------------


def get_venv_status(plugin_dir):
    """Check the overall status of the virtual environment.

    When the plugin is running inside a Conda env that already provides every
    requirement, the venv is unnecessary and is reported as ready without
    inspection.

    Args:
        plugin_dir: Path to the plugin directory containing requirements.txt.

    Returns:
        tuple: (is_ready: bool, message: str)
    """
    if using_conda_env_with_deps(plugin_dir):
        return True, "Using Conda environment"

    if not venv_exists():
        return False, "Dependencies not installed"

    site_packages = get_venv_site_packages()
    if not site_packages or not os.path.isdir(site_packages):
        return False, "Virtual environment incomplete"

    # On Windows, h5py may be provided by QGIS's host env instead of the venv
    # to avoid HDF5 DLL conflicts (see install_dependencies).
    h5py_from_qgis = False
    if platform.system() == "Windows":
        qgis_sp = _get_qgis_site_packages()
        if qgis_sp and os.path.isdir(os.path.join(qgis_sp, "h5py")):
            h5py_from_qgis = True

    # Quick check: verify key packages exist
    requirements = _parse_requirements(plugin_dir)
    for req in requirements:
        pkg_name = req["package"]
        if h5py_from_qgis and pkg_name.lower() == "h5py":
            continue  # h5py comes from QGIS host env
        version = _get_package_version_from_venv(pkg_name, site_packages)
        if version is None:
            return False, f"Missing package: {pkg_name}"

    # Import smoke test in the venv runtime catches cases where metadata exists
    # but imports fail (e.g., h5py backend issues on Windows).
    smoke_test_modules = [
        "numpy",
        "xarray",
        "h5netcdf",
        "netCDF4",
        "hypercoast",
    ]
    if not h5py_from_qgis:
        smoke_test_modules.insert(2, "h5py")
    for module_name in smoke_test_modules:
        ok, detail = _import_check_in_venv(module_name)
        if not ok:
            return False, f"Import check failed for {module_name}: {detail[:240]}"
        _log(f"Venv import OK: {detail}", Qgis.MessageLevel.Info)

    return True, "Ready"


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def create_venv_and_install(plugin_dir, progress_callback=None, cancel_check=None):
    """Complete installation: download Python + download uv + create venv + install.

    Progress breakdown:
        0-35%: Download Python standalone
        35-40%: Download uv package installer
        40-50%: Create virtual environment
        50-90%: Install packages
        90-100%: Verify

    Args:
        plugin_dir: Path to the plugin directory containing requirements.txt.
        progress_callback: Function called with (percent, message).
        cancel_check: Function that returns True if operation should be cancelled.

    Returns:
        A tuple of (success: bool, message: str).
    """
    from .python_manager import download_python_standalone, standalone_python_exists
    from .uv_manager import download_uv
    from .uv_manager import uv_exists as _uv_exists

    if using_conda_env_with_deps(plugin_dir):
        msg = "Using Conda environment, no venv needed."
        _log(msg, Qgis.MessageLevel.Success)
        if progress_callback:
            progress_callback(100, msg)
        return True, msg

    start_time = time.time()

    # Step 1: Download Python standalone if needed (0-35%)
    if not standalone_python_exists():
        _log("Downloading Python standalone...")

        def python_progress(percent, msg):
            if progress_callback:
                progress_callback(int(percent * 0.35), msg)

        success, msg = download_python_standalone(
            progress_callback=python_progress,
            cancel_check=cancel_check,
        )

        if not success:
            # Fallback: use QGIS's bundled Python
            fallback = _find_python_executable()
            if fallback and os.path.isfile(fallback):
                _log(
                    f"Standalone download failed, using system Python: {fallback}",
                    Qgis.MessageLevel.Warning,
                )
            else:
                return False, f"Failed to download Python: {msg}"

        if cancel_check and cancel_check():
            return False, "Installation cancelled"
    else:
        _log("Python standalone already installed")
        if progress_callback:
            progress_callback(35, "Python standalone ready")

    # Step 1b: Download uv package installer if needed (35-40%)
    if not _uv_exists():
        _log("Downloading uv package installer...")

        def uv_progress(percent, msg):
            if progress_callback:
                progress_callback(35 + int(percent * 0.05), msg)

        success, msg = download_uv(
            progress_callback=uv_progress,
            cancel_check=cancel_check,
        )

        if not success:
            # Non-fatal: fall back to pip
            _log(
                f"uv download failed ({msg}), will use pip instead",
                Qgis.MessageLevel.Warning,
            )
        else:
            _log("uv package installer ready")

        if cancel_check and cancel_check():
            return False, "Installation cancelled"
    else:
        _log("uv already installed")
        if progress_callback:
            progress_callback(40, "uv ready")

    # Step 2: Create venv if needed (40-50%)
    if venv_exists():
        _log("Virtual environment already exists")
        if progress_callback:
            progress_callback(50, "Virtual environment ready")
    else:

        def venv_progress(percent, msg):
            if progress_callback:
                progress_callback(40 + int(percent * 0.10), msg)

        success, msg = create_venv(progress_callback=venv_progress)
        if not success:
            return False, msg

        if cancel_check and cancel_check():
            return False, "Installation cancelled"

    # Step 3: Install dependencies (50-90%)
    def deps_progress(percent, msg):
        if progress_callback:
            # Map 20-90 range from install_dependencies to 50-90
            mapped = 50 + int((percent - 20) * (40.0 / 70.0))
            progress_callback(min(mapped, 90), msg)

    success, msg = install_dependencies(
        plugin_dir,
        progress_callback=deps_progress,
        cancel_check=cancel_check,
    )

    if not success:
        return False, msg

    # Step 4: Verify (90-100%)
    if progress_callback:
        progress_callback(95, "Verifying installation...")

    is_ready, status_msg = get_venv_status(plugin_dir)
    if not is_ready:
        if progress_callback:
            progress_callback(100, f"Verification failed: {status_msg}")
        return False, f"Verification failed: {status_msg}"

    # Make packages available
    ensure_venv_packages_available(plugin_dir)

    elapsed = time.time() - start_time
    if elapsed >= 60:
        minutes, seconds = divmod(int(elapsed), 60)
        elapsed_str = f"{minutes}:{seconds:02d}"
    else:
        elapsed_str = f"{elapsed:.1f}s"

    if progress_callback:
        progress_callback(100, f"All dependencies installed in {elapsed_str}")

    _log(
        f"All dependencies installed and verified in {elapsed_str}",
        Qgis.MessageLevel.Success,
    )
    return True, f"All dependencies installed successfully in {elapsed_str}"


# ---------------------------------------------------------------------------
# Cleanup
# ---------------------------------------------------------------------------


def remove_venv():
    """Remove the virtual environment directory.

    Returns:
        tuple: (success: bool, message: str)
    """
    if not os.path.exists(VENV_DIR):
        return True, "No virtual environment to remove"

    try:
        shutil.rmtree(VENV_DIR)
        _log("Virtual environment removed")
        return True, "Virtual environment removed successfully"
    except Exception as e:
        return False, f"Failed to remove virtual environment: {str(e)}"


def cleanup_old_venv_directories():
    """Remove old versioned venv directories (venv_py3.x) from previous layout.

    The plugin now uses a single ``venv/`` directory.  This helper removes
    leftover ``venv_py*`` directories created by earlier versions.

    Returns:
        A list of removed directory paths.
    """
    removed = []

    if not os.path.exists(CACHE_DIR):
        return removed

    try:
        for entry in os.listdir(CACHE_DIR):
            if entry.lower().startswith("venv_py"):
                old_path = os.path.join(CACHE_DIR, entry)
                if os.path.isdir(old_path):
                    try:
                        shutil.rmtree(old_path)
                        _log(f"Cleaned up old venv: {old_path}")
                        removed.append(old_path)
                    except Exception as e:
                        _log(
                            f"Failed to remove old venv {old_path}: {e}",
                            Qgis.MessageLevel.Warning,
                        )
    except Exception as e:
        _log(f"Error scanning for old venvs: {e}", Qgis.MessageLevel.Warning)

    return removed
