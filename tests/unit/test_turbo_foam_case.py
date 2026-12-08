"""turbo_foam exporter: cellZones, optional checkMesh, stable polyMesh path."""
import json

import pytest

pytest.importorskip("gmsh")

from hexdp import registry  # noqa: E402
from hexdp.quality import check_mesh_openfoam as cmo  # noqa: E402
from hexdp.strategies.turbo import foam  # noqa: E402
from hexdp.strategies.turbo.layout2d import Counts  # noqa: E402
from tests.unit.test_turbo_passage import make_passage  # noqa: E402


def test_cell_zone_format(tmp_path):
    (tmp_path / "constant" / "polyMesh").mkdir(parents=True)
    t = foam.write_cell_zone(tmp_path, "runner", 5).read_text()
    assert "class       regIOobject;" in t and "object      cellZones;" in t and "format      ascii;" in t
    assert t[t.index("\n1\n(") :].split()[:3] == ["1", "(", "runner"]
    assert "type            cellZone;" in t
    labels = t.split("List<label> 5", 1)[1].split("(", 1)[1].split(")", 1)[0].split()
    assert labels == ["0", "1", "2", "3", "4"]


@pytest.fixture(scope="module")
def bs(tmp_path_factory):
    from hexdp.strategies.turbo.build import TurboParams, build_passage

    brep = make_passage(tmp_path_factory.mktemp("foam") / "passage.brep")
    prm = TurboParams(topology="c5", counts=Counts(n_le=8, n_side=10, n_te=6, n_r=6), n_span=4, smooth_iters=200)
    return build_passage(brep, None, prm)[0]


def _write(bs, tmp_path, **params):
    ex = registry.load("exporters", "turbo_foam")
    (tmp_path / "out").mkdir(exist_ok=True)
    p = {"keep": False, "zone": "", "check": "auto", **params}
    return ex.write(bs, tmp_path / "out" / "turbo_foam", p, None)


def test_keep_zone_and_unchecked(bs, tmp_path, monkeypatch):
    monkeypatch.setattr(cmo, "FOAM_BASHRC", str(tmp_path / "no_bashrc"))
    with pytest.warns(UserWarning, match="checkMesh skipped"):
        out = _write(bs, tmp_path, keep=True, zone="runner")
    poly = tmp_path / "out" / "turbo_foam" / "constant" / "polyMesh"
    assert poly in out and (tmp_path / "out" / "turbo_foam.json") in out
    rep = json.loads((tmp_path / "out" / "turbo_foam.json").read_text())
    assert rep["checked"] is False and rep["mesh_ok"] is None
    n_cells = int(sum(((G.shape[0] - 1) * (G.shape[1] - 1) * (G.shape[2] - 1)) for G in bs.grids))
    z = (poly / "cellZones").read_text()
    assert f"List<label> {n_cells}" in z
    assert len(z.split("List<label>", 1)[1].split("(", 1)[1].split(")", 1)[0].split()) == n_cells
    assert (poly / "boundary").exists() and (poly / "owner").exists()


def test_no_keep_and_never(bs, tmp_path):
    out = _write(bs, tmp_path, check="never")
    assert [p.name for p in out] == ["turbo_foam.json"]
    assert not (tmp_path / "out" / "turbo_foam").exists()


def test_always_raises_when_missing(bs, tmp_path, monkeypatch):
    monkeypatch.setattr(cmo, "FOAM_BASHRC", str(tmp_path / "no_bashrc"))
    with pytest.raises(cmo.MeshCheckError):
        _write(bs, tmp_path, check="always")


def test_auto_checkmesh_failure_recorded(bs, tmp_path, monkeypatch):
    monkeypatch.setattr(cmo, "foam_available", lambda: True)

    def boom(case, timeout=0):
        raise cmo.MeshCheckError("checkMesh failed: FOAM FATAL")

    monkeypatch.setattr(cmo, "run_checkmesh", boom)
    with pytest.warns(UserWarning, match="checkMesh failed"):
        _write(bs, tmp_path, check="auto")
    rep = json.loads((tmp_path / "out" / "turbo_foam.json").read_text())
    assert rep["checked"] is True and rep["mesh_ok"] is False and "FOAM FATAL" in rep["error"]
    with pytest.raises(cmo.MeshCheckError):
        _write(bs, tmp_path, check="always")


@pytest.mark.parametrize("zone", ["1a", "a b", "a/b", "a-b", "a\n"])
def test_bad_zone_rejected(bs, tmp_path, zone):
    with pytest.raises(ValueError, match="zone"):
        _write(bs, tmp_path, zone=zone, check="never")
