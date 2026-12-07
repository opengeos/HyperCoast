# SPDX-FileCopyrightText: 2026 Qiusheng Wu <giswqs@gmail.com>
#
# SPDX-License-Identifier: MIT

"""Tests for the optional EMIT water-quality prediction bridge."""

import sys
import types

import pytest

import hypercoast
from hypercoast import emit_water_quality

FUNCTIONS = (
    "predict_emit_water_quality",
    "predict_emit_chla",
    "predict_emit_tss",
    "predict_emit_acdom",
)


def _fake_backend(names):
    """Return a stand-in backend module that records how it was called.

    Args:
        names (Iterable[str]): Names of the prediction functions to provide.

    Returns:
        types.ModuleType: A module whose functions return their own name and
            the arguments they received.
    """
    module = types.ModuleType("coastal_water_quality")
    for name in names:

        def function(l2w, *, output_dir=None, _name=name):
            return _name, l2w, output_dir

        setattr(module, name, function)
    return module


@pytest.mark.parametrize("name", FUNCTIONS)
def test_exported_at_top_level(name):
    """Each prediction function is reachable from the package namespace."""
    assert getattr(hypercoast, name) is getattr(emit_water_quality, name)


@pytest.mark.parametrize("name", FUNCTIONS)
def test_forwards_to_matching_backend_function(monkeypatch, name):
    """Each function passes its arguments to the backend function of the same name."""
    monkeypatch.setitem(sys.modules, "coastal_water_quality", _fake_backend(FUNCTIONS))
    function = getattr(emit_water_quality, name)

    assert function("scene_L2W.nc") == (name, "scene_L2W.nc", None)
    assert function("scene_L2W.nc", output_dir="out") == (name, "scene_L2W.nc", "out")


def test_output_dir_is_keyword_only(monkeypatch):
    """A positional output directory is rejected."""
    monkeypatch.setitem(sys.modules, "coastal_water_quality", _fake_backend(FUNCTIONS))

    with pytest.raises(TypeError):
        emit_water_quality.predict_emit_chla("scene_L2W.nc", "out")


def test_missing_backend_gives_install_hint(monkeypatch):
    """Without the backend, the error says how to install it."""
    # A None entry makes the import machinery raise ModuleNotFoundError.
    monkeypatch.setitem(sys.modules, "coastal_water_quality", None)

    with pytest.raises(ImportError, match="pip install"):
        emit_water_quality.predict_emit_chla("scene_L2W.nc")


def test_backend_missing_dependency_is_not_masked(monkeypatch):
    """A missing dependency of the backend surfaces as itself, not as an install hint."""

    def fail(name):
        raise ModuleNotFoundError("No module named 'torch'", name="torch")

    monkeypatch.setattr(emit_water_quality, "import_module", fail)

    with pytest.raises(ModuleNotFoundError, match="torch"):
        emit_water_quality.predict_emit_chla("scene_L2W.nc")


def test_outdated_backend_gives_upgrade_hint(monkeypatch):
    """A backend without the requested function asks for an upgrade."""
    monkeypatch.setitem(
        sys.modules, "coastal_water_quality", _fake_backend(["predict_emit_chla"])
    )

    with pytest.raises(ImportError, match="install --upgrade"):
        emit_water_quality.predict_emit_tss("scene_L2W.nc")
