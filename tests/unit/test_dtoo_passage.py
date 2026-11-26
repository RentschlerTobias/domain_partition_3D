"""dtoo_passage: generic part (roles, periodic check, outputs, failure classes), sampler boxes and CLI argument
handling. The OCC tests skip when pythonOCC is not importable; nothing here needs dtOO."""
import json
import math

import numpy as np
import pytest

from hexdp.blocks.dtoo_passage import ROLES, PassageError, cli, core, sampler

# ---------------------------------------------------------------------------------------------- CLI arguments


def test_cli_rejects_unknown_machine_and_part():
    with pytest.raises(SystemExit):
        cli.main(["--machine", "nope", "--part", "gv", "-", "--out", "x"])
    with pytest.raises(SystemExit):
        cli.main(["--machine", "canada", "--part", "hub", "-", "--out", "x"])
    with pytest.raises(SystemExit):
        cli.main(["--machine", "canada", "--part", "gv"])             # params and --out missing


def test_cli_sample_validates_n(tmp_path):
    assert cli.main(["sample", "--machine", "radmer", "--n", "0", "--seed", "1", "--out", str(tmp_path)]) == 2
    with pytest.raises(SystemExit):
        cli.main(["sample", "--machine", "canada", "--seed", "1", "--out", str(tmp_path)])      # --n missing


def test_adapter_lookup():
    from hexdp.blocks import dtoo_passage as dp
    with pytest.raises(ValueError):
        dp.adapter("tistos")


# ---------------------------------------------------------------------------------------------- sampler
def _fake_canada_case(tmp_path):
    state = ('<root><state label="E1_12685">'
             '<constValue label="cV_gv_a" value="2.0"/><constValue label="cV_gv_z" value="0.0"/>'
             '<constValue label="cV_ru_b" value="-1.0"/><constValue label="cV_ru_nBlades" value="15"/>'
             '<constValue label="cV_r_1_dt_hub_1" value="0.5"/><constValue label="cV_r_2_dt_hub_1" value="0.5"/>'
             '<constValue label="cV_gv_clip" value="1.0"/><constValue label="cV_gv_nElem" value="10"/>'
             '<constValue label="cV_other" value="3"/></state></root>')
    (tmp_path / "E1_12685.xml").write_text(state)
    (tmp_path / "xml").mkdir()
    (tmp_path / "xml" / "x.xml").write_text('<r><constValue label="cV_gv_clip" min="0.95" max="5"/></r>')
    (tmp_path / "machine.xml").write_text("<machine/>")
    return tmp_path


def test_canada_box_and_samples(tmp_path):
    pytest.importorskip("scipy")
    case = _fake_canada_case(tmp_path)
    labels, lo, hi, c = sampler.canada_box(case)
    assert labels == ["cV_gv_a", "cV_gv_clip", "cV_gv_z", "cV_r_1_dt_hub_1", "cV_r_2_dt_hub_1", "cV_ru_b"]
    d = dict(zip(labels, zip(lo, hi)))
    assert d["cV_gv_a"] == pytest.approx((1.8, 2.2))
    assert d["cV_gv_z"] == pytest.approx((-0.033, 0.033))
    assert d["cV_gv_clip"] == pytest.approx((0.95, 1.1))               # slider bound clips, 10 % side kept
    rows, _ = sampler.canada_samples(16, 7, case)
    assert len(rows) == 16 and "cV_ru_nBlades" not in rows[0] and "cV_gv_nElem" not in rows[0]
    for r in rows:
        assert r["cV_r_1_dt_hub_1"] >= r["cV_r_2_dt_hub_1"]
        assert 1.8 <= r["cV_gv_a"] <= 2.2 and -1.1 <= r["cV_ru_b"] <= -0.9
    assert rows == sampler.canada_samples(16, 7, case)[0]               # deterministic in the seed


def test_radmer_samples_box():
    pytest.importorskip("scipy")
    d = {"configMeas": {"d_inlet": 2.0, "angle_hub0": 0.0},
         "configGuideVane": {"label": "gv", "nBlades": 24, "adjustRadius": False, "alpha_1": [-1.0, 0.5]},
         "configRunner": {"label": "ru", "nBlades": 15, "t_le": [0.02, 0.018]}}
    rows, box = sampler.radmer_samples(32, 3, d)
    for r in rows:
        assert 1.8 <= r["configMeas"]["d_inlet"] <= 2.2 and r["configMeas"]["angle_hub0"] == 0.0
        assert 21 <= r["configGuideVane"]["nBlades"] <= 27 and 12 <= r["configRunner"]["nBlades"] <= 18
        a = r["configGuideVane"]["alpha_1"]
        assert a[0] / -1.0 == pytest.approx(a[1] / 0.5, abs=1e-4)       # one factor for all list entries
        assert "label" not in r["configGuideVane"] and "adjustRadius" not in r["configGuideVane"]
    assert {r["configGuideVane"]["nBlades"] for r in rows} == set(range(21, 28))     # integers cover the range
    assert "configGuideVane.nBlades" in box


# ---------------------------------------------------------------------------------------------- generic part (OCC)
import importlib.util

needs_occ = pytest.mark.skipif(importlib.util.find_spec("OCC") is None, reason="pythonOCC not importable")


def hollow_sector(n=6, r0=1.0, r1=2.0, h=0.5):
    from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeCylinder
    from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt
    ax = gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1))
    ang = 2 * math.pi / n
    outer = BRepPrimAPI_MakeCylinder(ax, r1, h, ang).Shape()
    inner = BRepPrimAPI_MakeCylinder(ax, r0, h, ang).Shape()
    return BRepAlgoAPI_Cut(outer, inner).Shape()


def side_roles(solid, n, swap=False):
    """periodic_a = the planar side at phi = 0, periodic_b = the side at 2 pi / n; others hub / shroud / inlet / outlet."""
    from OCC.Core.BRepGProp import brepgprop
    from OCC.Core.GProp import GProp_GProps
    roles, other = [], iter(["hub", "shroud", "inlet", "outlet"])
    for f in core.faces_of(solid):
        p = GProp_GProps()
        brepgprop.SurfaceProperties(f, p)
        c = p.CentreOfMass()
        phi = math.atan2(c.Y(), c.X())
        if abs(c.Z() - 0.25) < 1e-9 and abs(phi) < 1e-9 or abs(phi - 2 * math.pi / n) < 1e-9 and abs(c.Z() - 0.25) < 1e-9:
            side_b = abs(phi) > 1e-9
            roles.append("periodic_b" if side_b != swap else "periodic_a")
        else:
            roles.append(next(other))
    return roles


@needs_occ
def test_periodic_check_finds_angle_and_sign():
    pytest.importorskip("scipy")
    s = hollow_sector(6)
    roles = side_roles(s, 6)
    assert sorted(roles).count("periodic_a") == 1 and sorted(roles).count("periodic_b") == 1
    per = core.periodic_check(s, roles, 6)
    assert per["angle_deg"] == pytest.approx(60.0) and per["max_dev"] < 1e-6 and per["area_ratio"] == pytest.approx(1)
    per = core.periodic_check(s, side_roles(s, 6, swap=True), 6)       # labels swapped -> opposite rotation
    assert per["angle_deg"] == pytest.approx(-60.0)
    assert core.periodic_check(s, roles, 7)["max_dev"] > 0.05            # wrong blade count is detected


@needs_occ
def test_pick_passage_needs_all_roles():
    s = hollow_sector(6)
    full = side_roles(s, 6)
    with pytest.raises(PassageError) as ex:
        core.pick_passage([s], lambda c: full)                          # no blade, no ...
    assert ex.value.kind == "no_passage"


@needs_occ
def test_run_passage_reports_missing_roles_and_writes_files(tmp_path):
    pytest.importorskip("scipy")
    s = hollow_sector(6)
    roles = side_roles(s, 6)

    class Fake:
        name = "fake"

        def build(self, part, params, out):
            return core.Passage(s, roles, 6, info={"extra": 1})
    rep = core.run_passage(Fake(), "gv", {"a": 1}, tmp_path / "o")
    assert rep["status"] == "invalid" and "roles" in rep["detail"] and rep["extra"] == 1 and rep["valid"]
    for f in ("passage.brep", "passage.step", "roles.json", "params.json", "passage_roles.vtu", "report.json"):
        assert (tmp_path / "o" / f).exists(), f
    rj = json.loads((tmp_path / "o" / "roles.json").read_text())
    assert rj["roles"]["periodic_a"] and rj["periodic"]["angle_deg"] == pytest.approx(60.0)
    assert rj["periodic"]["axis_dir"] == [0.0, 0.0, 1.0] and rj["n_faces"] == len(roles)
    import xml.etree.ElementTree as ET
    root = ET.parse(tmp_path / "o" / "passage_roles.vtu").getroot()
    assert int(root.find(".//Piece").get("NumberOfCells")) > 0


@needs_occ
def test_run_passage_classifies_failures(tmp_path):
    class Boom:
        name = "boom"

        def build(self, part, params, out):
            raise PassageError("dtoo", "(!md.converged())")

    rep = core.run_passage(Boom(), "ru", {}, tmp_path / "o")
    assert rep["status"] == "dtoo" and "converged" in rep["detail"]
    assert json.loads((tmp_path / "o" / "report.json").read_text())["status"] == "dtoo"
    assert set(ROLES) == {"blade", "hub", "shroud", "inlet", "outlet", "periodic_a", "periodic_b"}
