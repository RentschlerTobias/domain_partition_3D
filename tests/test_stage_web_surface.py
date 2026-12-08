"""`surface` of the stage web payloads: turbo layers (revolution) and meridional sections (placed at phi)."""
import json
from pathlib import Path

import numpy as np
import pytest

from hexdp.contracts import Context
from hexdp.io.stage_web import build_stage_web
from hexdp.strategies.sweep.plugin import sweep_steps

QUADS = np.array([[0, 1, 2, 3]])


def test_no_surface_unchanged():
    w = build_stage_web(1, "m", "l", quads=(np.array([[0, 0], [1, 0], [1, 1], [0, 1.]]), QUADS))
    assert "surface" not in w and np.asarray(w["quads_2d"]["points"]).shape == (4, 2)


def test_turbo_layer_surface():
    P = np.array([[1, 0, 0], [1, 1, 0], [1, 1, 1], [1, 0, 1.]])
    surf = {"kind": "revolution", "span": 0.5, "label": "mid"}
    w = build_stage_web(1, "turbo_passage", "layer2d_mid", quads=(P, QUADS), surface=surf)
    assert w["surface"] == surf and w["schema"] == "hydroai.stage_web/v1"
    pts = np.asarray(w["quads_2d"]["points"])
    assert pts.shape == (4, 3)
    assert np.allclose(pts[:, 1], P[:, 2]) and np.allclose(pts[:, 2], -P[:, 1])      # (x, z, -y)


@pytest.mark.parametrize("phi", [0.0, 30.0, 45.0, 135.0])
def test_meridional_section_at_phi(phi):
    rz = np.array([[2, 0], [3, 0], [3, 1], [2, 1.]])
    w = build_stage_web(1, "sweep", "layout2d_phi", quads=(rz, QUADS), surface={"kind": "meridional", "phi_deg": phi})
    assert w["surface"] == {"kind": "meridional", "phi_deg": phi}
    pts = np.asarray(w["quads_2d"]["points"])
    assert pts.shape == (4, 3)
    x, y, z = pts[:, 0], -pts[:, 2], pts[:, 1]               # back to the CAD frame
    assert np.allclose(np.hypot(x, y), rz[:, 0], atol=1e-5)
    assert np.allclose(np.degrees(np.arctan2(y, x)), phi if phi <= 180 else phi - 360, atol=1e-4)
    assert np.allclose(z, rz[:, 1])


def _vtk(path, phi_name):
    path.write_text("# vtk DataFile Version 3.0\nlayout2d\nASCII\nDATASET UNSTRUCTURED_GRID\n"
                    "POINTS 4 double\n2 0 0\n3 0 0\n3 1 0\n2 1 0\nCELLS 1 5\n4 0 1 2 3\nCELL_TYPES 1\n9\n"
                    "CELL_DATA 1\nSCALARS block int 1\nLOOKUP_TABLE default\n7\n")


def test_sweep_steps_one_web_per_section(tmp_path):
    for n in ("00", "45", "90"):
        _vtk(tmp_path / f"layout2d_phi{n}.vtk", n)
    ctx = Context(tmp_path, save_stages="blocks")
    sweep_steps(ctx, "sweep", tmp_path, phi0=-10.0)
    st = tmp_path / "stages"
    webs = sorted(st.glob("*layout2d_phi*.web.json"))
    assert [w.name for w in webs] == [f"0{i}_sweep_layout2d_phi{n}.web.json" for i, n in ((2, "00"), (3, "45"), (4, "90"))]
    w = json.loads(webs[1].read_text())
    assert w["surface"] == {"kind": "meridional", "phi_deg": 35.0}
    assert w["quads_2d"]["block_ids"] == [7]
    pts = np.asarray(w["quads_2d"]["points"])
    assert np.allclose(np.hypot(pts[:, 0], pts[:, 2]), [2, 3, 3, 2], atol=1e-5)


def test_sweep_steps_use_snapped_phi0_and_decimal_names(tmp_path):
    _vtk(tmp_path / "layout2d_phi12.5.vtk", "")
    ctx = Context(tmp_path, save_stages="blocks")
    sweep_steps(ctx, "sweep", tmp_path, phi0=-9.7)      # e.g. frame.json phi0_deg, 0.3 deg off sector_start -10
    w = json.loads(next((tmp_path / "stages").glob("*layout2d_phi12p5.web.json")).read_text())
    assert w["surface"]["phi_deg"] == pytest.approx(2.8)


def test_sweep_run_snaps_phi0_before_steps(tmp_path, monkeypatch):
    import hexdp.strategies.sweep.plugin as pl
    (tmp_path / "sections").mkdir()
    (tmp_path / "sections" / "frame.json").write_text(json.dumps({"phi0_deg": -9.7}))
    (tmp_path / "sweep_tfi_blocks.vtk").write_text("x")
    seen = []
    monkeypatch.setattr(pl, "sector_start", lambda f, m: -10.0)
    monkeypatch.setattr(pl, "prepare_sections_and_layout", lambda *a, **k: None)
    monkeypatch.setattr(pl, "sweep_steps", lambda ctx, m, d, phi0=0.0: seen.append(phi0))
    monkeypatch.setattr(pl, "rotate_vtk_about_z", lambda a, b, phi: b)
    monkeypatch.setattr(pl, "read_blocks_vtk", lambda p: type("B", (), {"meta": {}})())
    pl.SweepStrategy().run(type("G", (), {"path": "x"})(), [], {"phi_max": 90.0, "h2d": 1, "a_core": 1},
                           Context(tmp_path, save_stages="blocks"))
    assert seen == [-9.7]


REAL = Path("/work/repos/cases/hexdp_agent/runs/sweep_cd654393")


@pytest.mark.skipif(not (REAL / "layout2d_phi45.vtk").exists(), reason="real sweep run not available")
def test_real_sweep_section(tmp_path):
    ctx = Context(tmp_path, save_stages="blocks")
    sweep_steps(ctx, "sweep", REAL)
    w = json.loads(next((tmp_path / "stages").glob("*layout2d_phi45.web.json")).read_text())
    pts = np.asarray(w["quads_2d"]["points"])
    assert pts.shape[1] == 3 and w["surface"]["phi_deg"] == 45.0
    assert np.allclose(np.arctan2(-pts[:, 2], pts[:, 0]), np.radians(45), atol=1e-4) or (pts[:, 0] == 0).any()
