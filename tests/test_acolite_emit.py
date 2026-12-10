# SPDX-FileCopyrightText: 2026 Bingqing Liu
# SPDX-License-Identifier: MIT

"""Test the optional EMIT workflow at the public ACOLITE entry point."""

from pathlib import Path

import pytest

import hypercoast
from hypercoast import _acolite_emit


def _input(tmp_path):
    rad = tmp_path / "EMIT_L1B_RAD_test.nc"
    rad.touch()
    return rad


def test_emit_l2w_settings_and_return(tmp_path, monkeypatch):
    rad = _input(tmp_path)
    (tmp_path / "EMIT_L1B_OBS_test.nc").touch()
    binary = tmp_path / "app with spaces" / "acolite.exe"
    binary.parent.mkdir()
    binary.touch()
    out = tmp_path / "ACOLITE output"

    def run(command, **kwargs):
        assert command[:3] == [str(binary), "--cli", "--settings"]
        settings = Path(command[3]).read_text()
        assert (
            settings == f"inputfile={rad}\noutput={out}\n" + _acolite_emit.EMIT_SETTINGS
        )
        assert kwargs["cwd"] == binary.parent
        (out / "test_L2W.nc").touch()

    monkeypatch.setattr(_acolite_emit.subprocess, "run", run)
    result = hypercoast.run_acolite(binary, input_file=rad, out_dir=out, emit_l2w=True)
    assert result == str(out / "test_L2W.nc")
    with pytest.raises(FileExistsError):
        hypercoast.run_acolite(binary, input_file=rad, out_dir=out, emit_l2w=True)


def test_missing_obs_fails_before_processing(tmp_path):
    with pytest.raises(FileNotFoundError, match="Matching observation"):
        hypercoast.run_acolite(
            tmp_path,
            input_file=_input(tmp_path),
            out_dir=tmp_path / "out",
            emit_l2w=True,
        )


def test_legacy_call_still_returns_none(tmp_path, monkeypatch):
    import subprocess

    called = []
    monkeypatch.setattr(
        subprocess, "run", lambda command, **kwargs: called.append(command)
    )
    assert hypercoast.run_acolite(str(tmp_path), out_dir=str(tmp_path / "out")) is None
    assert len(called) == 1
