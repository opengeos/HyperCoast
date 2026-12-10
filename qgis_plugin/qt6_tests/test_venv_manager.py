"""Tests for QGIS plugin virtual environment runtime integration."""

import importlib.machinery
import sys
import types

import pytest
from hypercoast_qgis.core import venv_manager


def test_ensure_venv_packages_available_refreshes_matplotlib(monkeypatch, tmp_path):
    """Venv activation should clear stale Matplotlib modules."""
    site_packages = str(tmp_path / "site-packages")
    refreshed_modules = []

    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(venv_manager, "using_conda_env_with_deps", lambda _: False)
    monkeypatch.setattr(venv_manager, "venv_exists", lambda: True)
    monkeypatch.setattr(venv_manager, "get_venv_site_packages", lambda: site_packages)
    monkeypatch.setattr(venv_manager, "_configure_windows_dll_paths", lambda _: None)
    monkeypatch.setattr(venv_manager, "_preload_venv_dlls", lambda _: None)
    monkeypatch.setattr(venv_manager, "_configure_proj_data", lambda _: None)
    monkeypatch.setattr(venv_manager, "_refresh_modules", refreshed_modules.extend)
    monkeypatch.setattr(venv_manager.platform, "system", lambda: "Linux")

    def fake_import_module(module_name):
        """Return a minimal imported module for runtime diagnostics."""
        module = types.ModuleType(module_name)
        module.__version__ = "1.0"
        module.__file__ = f"{site_packages}/{module_name}/__init__.py"
        return module

    monkeypatch.setattr(venv_manager.importlib, "import_module", fake_import_module)

    assert venv_manager.ensure_venv_packages_available("/tmp/plugin")
    assert "matplotlib" in refreshed_modules


EXT = importlib.machinery.EXTENSION_SUFFIXES[0]


def _fake_module(name, path):
    """Build a module object that claims to live at ``path``.

    Args:
        name: Module name.
        path: Value for ``__file__``.

    Returns:
        types.ModuleType: The module.
    """
    module = types.ModuleType(name)
    module.__file__ = str(path)
    return module


@pytest.fixture
def host_and_venv(monkeypatch, tmp_path):
    """Load a fake host package and give the venv its own copy of it.

    The host copy of ``hcfakepkg`` has a compiled ``_ext`` submodule loaded,
    like QGIS's Matplotlib with its ``ft2font`` extension.

    Yields:
        tuple: (venv site-packages path, dict of the host modules).
    """
    host = tmp_path / "host"
    site_packages = tmp_path / "venv" / "site-packages"
    (site_packages / "hcfakepkg").mkdir(parents=True)
    (site_packages / "hcfakepure").mkdir()
    (site_packages / "hcfakepure" / "__init__.py").write_text("")

    host_modules = {
        "hcfakepkg": _fake_module("hcfakepkg", host / "hcfakepkg" / "__init__.py"),
        "hcfakepkg._ext": _fake_module(
            "hcfakepkg._ext", host / "hcfakepkg" / f"_ext{EXT}"
        ),
        "hcfakepure": _fake_module("hcfakepure", host / "hcfakepure" / "__init__.py"),
    }
    for name, module in host_modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(sys, "path", [str(site_packages)] + sys.path)
    monkeypatch.setattr(
        venv_manager, "get_venv_site_packages", lambda: str(site_packages)
    )
    monkeypatch.setattr(venv_manager, "_KEPT_HOST_PACKAGES", set())
    yield site_packages, host_modules
    for name in [k for k in sys.modules if k.startswith(("hcfake", "hcnewdep"))]:
        del sys.modules[name]


def test_refresh_modules_swaps_when_venv_extensions_load(host_and_venv):
    """A package whose compiled parts load from the venv is swapped in."""
    site_packages, _ = host_and_venv
    (site_packages / "hcfakepkg" / "__init__.py").write_text("")
    (site_packages / "hcfakepkg" / "_ext.py").write_text("")

    venv_manager._refresh_modules(["hcfakepure", "hcfakepkg"])

    assert str(site_packages) in sys.modules["hcfakepkg"].__file__
    assert str(site_packages) in sys.modules["hcfakepkg._ext"].__file__
    assert "hcfakepure" not in sys.modules  # pure Python: cleared for re-import


def test_refresh_modules_keeps_host_when_extension_is_reused(host_and_venv):
    """A venv copy that gets the host's compiled module rolls everything back.

    This is the QGIS case: the venv's Matplotlib 3.11 imports ``ft2font`` and
    receives QGIS's already-loaded 3.10 module, so the venv copy cannot work.
    """
    site_packages, host_modules = host_and_venv
    (site_packages / "hcnewdep.py").write_text("")
    (site_packages / "hcfakepkg" / "__init__.py").write_text(
        "import sys\n"
        "import hcnewdep\n"
        "sys.modules[__name__ + '._ext'] = sys.modules['hcfakehost_ext']\n"
    )
    sys.modules["hcfakehost_ext"] = host_modules["hcfakepkg._ext"]

    venv_manager._refresh_modules(["hcfakepure", "hcfakepkg"])

    for name, module in host_modules.items():
        assert sys.modules[name] is module
    assert "hcnewdep" not in sys.modules  # imported during the attempt


def test_refresh_modules_keeps_host_when_venv_import_fails(host_and_venv):
    """A venv copy that fails to import (e.g. NumPy loaded twice) is undone."""
    site_packages, host_modules = host_and_venv
    (site_packages / "hcfakepkg" / "__init__.py").write_text(
        "raise ImportError('cannot load module more than once per process')\n"
    )

    venv_manager._refresh_modules(["hcfakepkg"])

    assert sys.modules["hcfakepkg"] is host_modules["hcfakepkg"]
    assert sys.modules["hcfakepkg._ext"] is host_modules["hcfakepkg._ext"]


def test_refresh_modules_rollback_keeps_unrelated_imports(host_and_venv, tmp_path):
    """Rollback leaves modules imported from elsewhere (e.g. another thread)."""
    site_packages, host_modules = host_and_venv
    (site_packages / "hcfakepkg" / "__init__.py").write_text(
        "import sys, types\n"
        f"m = types.ModuleType('hcfakeother'); m.__file__ = {str(tmp_path / 'o.py')!r}\n"
        "sys.modules['hcfakeother'] = m\n"
        "raise ImportError('boom')\n"
    )

    venv_manager._refresh_modules(["hcfakepkg"])

    assert sys.modules["hcfakepkg"] is host_modules["hcfakepkg"]
    assert "hcfakeother" in sys.modules


def test_refresh_modules_does_not_retry_failed_swap(host_and_venv, monkeypatch):
    """After a failed swap, later calls keep the host copy without retrying."""
    site_packages, host_modules = host_and_venv
    (site_packages / "hcfakepkg" / "__init__.py").write_text("raise ImportError('x')\n")
    venv_manager._refresh_modules(["hcfakepkg"])

    attempts = []
    monkeypatch.setattr(
        venv_manager, "_swap_failure", lambda *args: attempts.append(args)
    )
    venv_manager._refresh_modules(["hcfakepkg"])

    assert attempts == []
    assert sys.modules["hcfakepkg"] is host_modules["hcfakepkg"]
