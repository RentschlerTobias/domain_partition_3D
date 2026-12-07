import os
import sys
from pathlib import Path

import pytest

from hexdp import backends


@pytest.fixture(autouse=True)
def _fresh_probe():
    backends._probe.cache_clear()
    yield
    backends._probe.cache_clear()


def _binary(directory, name="HexMeshing"):
    directory.mkdir(parents=True, exist_ok=True)
    p = directory / name
    p.write_text("#!/bin/sh\n")
    p.chmod(0o755)
    return p


def test_hexmeshing_bin_wins_and_its_path_is_reported(tmp_path, monkeypatch):
    exe = _binary(tmp_path / "patched")
    monkeypatch.setenv("HEXMESHING_BIN", str(exe))
    r = backends._probe("algohex")
    assert r["ok"] and Path(r["path"]) == exe and r["how"] == "$HEXMESHING_BIN"
    assert "notes" not in r


def test_path_find_is_reported_with_the_hexmeshing_bin_hint(tmp_path, monkeypatch):
    exe = _binary(tmp_path / "bin")
    monkeypatch.delenv("HEXMESHING_BIN", raising=False)
    monkeypatch.setenv("PATH", os.pathsep.join([str(exe.parent), "/usr/bin", "/bin"]))
    r = backends._probe("algohex")
    assert r["ok"] and Path(r["path"]) == exe and r["how"] == "PATH"
    assert "PATH" in r["notes"] and "$HEXMESHING_BIN" in r["notes"]


def test_a_set_but_missing_hexmeshing_bin_is_named(monkeypatch):
    monkeypatch.setenv("HEXMESHING_BIN", "/nonexistent/HexMeshing")
    r = backends._probe("algohex")
    assert not r["ok"] and "$HEXMESHING_BIN=/nonexistent/HexMeshing" in r["why"]


# _occ_python(): $HEXDP_OCC_PYTHON (if it exists and is executable) -> this interpreter if it imports
# OCC.Core.TopoDS -> the legacy dtOO interpreter if it exists -> RuntimeError. The env var is trusted as-is:
# the resolver does not run it, so /bin/sh suffices as an existing, executable interpreter.

def test_occ_python_prefers_env_var(monkeypatch):
    monkeypatch.setenv("HEXDP_OCC_PYTHON", "/bin/sh")
    assert backends._occ_python() == "/bin/sh"


def test_occ_python_falls_back_to_interpreter(monkeypatch):
    pytest.importorskip("OCC.Core.TopoDS")
    monkeypatch.delenv("HEXDP_OCC_PYTHON", raising=False)
    result = backends._occ_python()
    assert result in (sys.executable, backends._OCC_LEGACY_PYTHON)
    if result == backends._OCC_LEGACY_PYTHON:
        assert Path(result).exists()


def test_occ_python_raises_without_occ(monkeypatch):
    monkeypatch.delenv("HEXDP_OCC_PYTHON", raising=False)
    monkeypatch.setattr(backends, "_current_python_imports_occ", lambda: False)
    monkeypatch.setattr(backends, "_OCC_LEGACY_PYTHON", "/nonexistent/venv-dtoo/bin/python")
    with pytest.raises(RuntimeError, match="HEXDP_OCC_PYTHON"):
        backends._occ_python()


def test_no_sandbox_literal():
    source = Path(backends.__file__).read_text()
    assert "/sandbox" not in source
