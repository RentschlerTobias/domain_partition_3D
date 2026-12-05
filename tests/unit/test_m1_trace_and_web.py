"""Milestone 1 data contract: `Context.step` writes browser stage payloads
(`stages/NN_<method>_<label>.web.json`, schema `hydroai.stage_web/v1`) and real-time `trace.jsonl`
events (contract v1) - the same files serve the live SSE tail and the deterministic replay.

Covered here: the trace / stage contract of `Context.step`, the viewer coordinate transform
`(x, y, z) -> (x, z, -y)`, the payload parts (blocks, edges, patches, quads_2d, sheet_highlight),
the knowledge cards of `knowledge/meshing/*.yaml`, and a full `run_case` on the synthetic turbo
passage (turbo_passage c5 / o4w + block_opt) with the `mesh.json` manifest."""

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from hexdp.contracts import Context, default_knowledge_for
from hexdp.core.blockstructure import HEX_EDGES, OFF, BlockStructure
from hexdp.io.stage_web import build_stage_web, to_web_xyz, write_stage_web

KNOWLEDGE = Path(__file__).resolve().parents[2] / "knowledge" / "meshing"
CARD_IDS = {"turbo_topology_selection", "periodicity_and_wake_cut", "span_layer_stacking",
            "block_vertex_optimization", "dual_sheet_collapse", "scaled_jacobian_gate",
            "sector_and_sweep_blocking"}


def _cube():
    return BlockStructure(points=OFF.astype(float), blocks=np.arange(8)[None, :])


def _trace_lines(ws):
    return [json.loads(line) for line in (Path(ws) / "trace.jsonl").read_text().splitlines() if line.strip()]


# ---------------------------------------------------------------------------- trace.jsonl
def test_step_writes_web_payload_index_and_trace(tmp_path):
    ctx = Context(tmp_path, save_stages="blocks")
    ctx.step("turbo_passage", "result", _cube(), title="Turbo result",
             metrics={"blocks": 1, "min_sj": 1.0, "inverted": 0}, knowledge="scaled_jacobian_gate")
    ctx.step("block_opt", "result", _cube(), title="Block optimization result",
             metrics={"blocks": 1, "blocks_before": 1, "min_sj": 1.0, "min_sj_before": 1.0, "inverted": 0},
             knowledge="block_vertex_optimization")
    idx = json.loads((tmp_path / "stages" / "index.json").read_text())
    assert idx[0]["web"] == "stages/01_turbo_passage_result.web.json"
    assert "01_turbo_passage_result.web.json" in idx[0]["files"]   # educational steps list the web payload
    assert (tmp_path / "stages" / "01_turbo_passage_result.web.json").exists()
    assert (tmp_path / "stages" / "02_block_opt_result.web.json").exists()
    lines = _trace_lines(tmp_path)
    assert [ln["seq"] for ln in lines] == [1, 2]                   # contract v1: seq counts up per run
    for ln in lines:
        assert ln["v"] == 1 and ln["stage"] == "mesh" and ln["t"] > 0
        assert ln["run_id"] == tmp_path.name
        assert set(ln) == {"v", "seq", "t", "run_id", "stage", "event", "title", "metrics", "view", "detail", "knowledge"}
    ev = lines[0]
    assert ev["event"] == "turbo_passage.result" and ev["title"] == "Turbo result"
    assert ev["metrics"]["blocks"] == 1 and ev["knowledge"] == "scaled_jacobian_gate"
    assert ev["view"]["stage_web"] == "stages/01_turbo_passage_result.web.json"
    assert ev["detail"]["method"] == "turbo_passage" and ev["detail"]["label"] == "result"


def test_trace_seq_continues_an_existing_run(tmp_path):
    """axmach may have written events 1..4 before hexdp: the numbering continues at 5."""
    with (tmp_path / "trace.jsonl").open("w") as fh:
        for i in range(1, 5):
            fh.write(json.dumps({"v": 1, "seq": i, "t": 0.0, "run_id": "r", "stage": "geometry",
                                 "event": f"axmach.build.{i}", "title": "e", "metrics": {}, "view": None,
                                 "detail": {}, "knowledge": None}) + "\n")
    ctx = Context(tmp_path, save_stages="blocks", run_id="r")
    rec = ctx.emit_trace("hexdp.test", title="continued")
    assert rec["seq"] == 5 and rec["run_id"] == "r"
    ctx.emit_trace("hexdp.test2")
    assert [ln["seq"] for ln in _trace_lines(tmp_path)[-2:]] == [5, 6]


def test_trace_io_failure_is_a_note(tmp_path):
    ctx = Context(tmp_path, save_stages="off", trace_path=tmp_path)   # a directory: write must fail
    assert ctx.emit_trace("hexdp.x") is None
    assert any(d.stage == "trace" for d in ctx.decisions)


# ---------------------------------------------------------------------------- web payload
def test_web_payload_transform_blocks_edges_patches():
    p = build_stage_web(1, "sweep", "result", blocks=_cube())
    assert p["schema"] == "hydroai.stage_web/v1" and p["step"] == 1
    assert p["axis"] == "+Y" and p["cad_to_web"] == "[x, z, -y]"
    b = p["blocks"][0]
    assert b["id"] == 0 and b["inverted"] is False and b["sj"] == pytest.approx(1.0, abs=1e-6)
    assert len(b["corners"]) == 8 and b["edges_idx"] == [list(e) for e in HEX_EDGES]
    assert b["corners"][2] == [1.0, 0.0, -1.0]                 # CAD (1, 1, 0) -> web (x, z, -y)
    assert b["center"] == [0.5, 0.5, -0.5]
    assert p["summary"] == {"n_blocks": 1, "n_vertices": 8, "min_sj": 1.0, "mean_sj": 1.0, "inverted": 0}
    assert len(p["edges"]) == 12 and all(len(e["pts"]) == 2 for e in p["edges"])
    assert all(e["boundary"] for e in p["edges"])
    assert sum(len(pt["quads"]) for pt in p["patches"]) == 6
    for pt in p["patches"]:
        assert isinstance(pt["role"], str) and pt["role"]
    assert p["quads_2d"] is None and p["sheet_highlight"] is None
    assert to_web_xyz([1.0, 2.0, 3.0]) == [1.0, 3.0, -2.0]


def test_web_payload_curved_edges_are_subsampled():
    bs = _cube()
    t = np.linspace(0, 1, 40)
    bs.edge_curves[frozenset((0, 1))] = np.stack([t, np.zeros(40), t * 0], 1)   # 40 samples
    p = build_stage_web(1, "sweep", "result", blocks=bs)
    curved = [e for e in p["edges"] if len(e["pts"]) > 2]
    assert curved and max(len(e["pts"]) for e in p["edges"]) <= 17


def test_web_payload_quads_2d_and_sheet_highlight(tmp_path):
    pts = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    p = build_stage_web(1, "turbo_passage", "layer2d_hub", quads=(pts, [[0, 1, 2, 3]], [7]))
    assert p["quads_2d"]["points"] == [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
    assert p["quads_2d"]["quads"] == [[0, 1, 2, 3]] and p["quads_2d"]["block_ids"] == [7]
    assert p["blocks"] == [] and p["edges"] == [] and p["patches"] == []
    hl = {"sheet_id": 3, "status": "collapsed",
          "quads": [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]]],
          "dual_loop": [[0.0, 0.0, 0.0], [1.0, 1.0, 0.0]]}
    out = tmp_path / "s.web.json"
    p = write_stage_web(out, 2, "block_collapse", "collapse1", blocks=_cube(), sheet_highlight=hl)
    assert out.exists() and json.loads(out.read_text())["sheet_highlight"]["sheet_id"] == 3
    sh = p["sheet_highlight"]
    assert sh["status"] == "collapsed"
    assert sh["dual_loop"] == [[0.0, 0.0, 0.0], [1.0, 0.0, -1.0]]
    assert sh["quads"][0][2] == [1.0, 0.0, -1.0]


def test_web_payload_from_coarse_hex_vtk(tmp_path):
    """block_collapse stages come from a coarse hex VTK of its subprocess (files, no BlockStructure)."""
    from hexdp.io.stage_vtk import write_coarse_vtk

    f = tmp_path / "baseline_h0.0_coarse.vtk"
    write_coarse_vtk(_cube(), f, "baseline")
    p = build_stage_web(1, "block_collapse", "baseline", files=[f, tmp_path / "missing.vtk"])
    assert p is not None and p["method"] == "block_collapse"
    assert p["summary"]["n_blocks"] == 1 and p["summary"]["min_sj"] == pytest.approx(1.0, abs=1e-6)
    assert p["summary"]["inverted"] == 0 and len(p["blocks"]) == 1
    assert len(p["edges"]) == 12
    assert sum(len(pt["quads"]) for pt in p["patches"]) == 6
    assert all(pt["role"] == "boundary" for pt in p["patches"])
    assert build_stage_web(1, "block_collapse", "baseline", files=[tmp_path / "missing.vtk"]) is None


def test_off_writes_no_trace(tmp_path):
    ctx = Context(tmp_path, save_stages="off")
    ctx.step("m", "result", _cube())
    assert not (tmp_path / "trace.jsonl").exists() and not (tmp_path / "stages").exists()


# ---------------------------------------------------------------------------- knowledge cards
def test_knowledge_cards_load_and_are_complete():
    files = sorted(KNOWLEDGE.glob("*.yaml"))
    assert files, f"no knowledge cards in {KNOWLEDGE}"
    found = set()
    for f in files:
        data = yaml.safe_load(f.read_text())
        for key in ("id", "topic", "applies_to", "title", "explanation", "equations", "rule",
                    "questions", "check", "level"):
            assert key in data, f"{f.name} lacks '{key}'"
        assert data["applies_to"] == ["mesh"]
        assert data["title"] and data["explanation"] and data["rule"]
        assert isinstance(data["equations"], list) and data["equations"]
        assert isinstance(data["questions"], list) and data["questions"]
        assert set(data["check"]) <= {"value", "min", "max"}
        found.add(data["id"])
    assert found == CARD_IDS
    # every method maps to a card that exists
    for m in ("turbo_passage", "turbo_sector", "sweep", "phi_sweep", "block_opt", "block_collapse", "gate_block_opt"):
        assert default_knowledge_for(m) in found


# ---------------------------------------------------------------------------- run_case integration
CASE = """
name: {name}
geometry: {geom}
strategy:
  - name: turbo_passage
    params:
      topology: {topology}
      n_le: 16
      n_side: 20
      n_te: 10
      n_r: 12
      n_span: 6
      smooth_iters: 2000
ops:
  - name: block_opt
    params:
      iterations: 25
      time_limit: 20.0
exporters: []
workspace: {ws}
save_stages: blocks
"""


def make_passage(path, pitch_deg=60.0):
    """Synthetic annular blade passage (see tests/unit/test_turbo_passage.py)."""
    gmsh = pytest.importorskip("gmsh")
    import numpy as _np

    gmsh.initialize(interruptible=False)
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        gmsh.clear()
        occ = gmsh.model.occ
        outer = occ.addCylinder(0, 0, -1, 0, 0, 3, 2.0)
        inner = occ.addCylinder(0, 0, -1, 0, 0, 3, 1.0)
        occ.rotate([(3, outer), (3, inner)], 0, 0, 0, 0, 0, 1, _np.pi)
        ring, _ = occ.cut([(3, outer)], [(3, inner)])
        h = _np.radians(pitch_deg / 2)
        box = occ.addBox(0, -3, 0, 3, 6, 1)
        cut1 = occ.addBox(0, 0, -1, 4, 4, 3)
        occ.rotate([(3, cut1)], 0, 0, 0, 0, 0, 1, h)
        cut2 = occ.addBox(0, -4, -1, 4, 4, 3)
        occ.rotate([(3, cut2)], 0, 0, 0, 0, 0, 1, -h)
        wedge, _ = occ.cut([(3, box)], [(3, cut1), (3, cut2)])
        sector, _ = occ.intersect(ring, wedge)
        blade = occ.addCylinder(0.5, 0, 0.5, 2.0, 0, 0, 0.18)
        occ.dilate([(3, blade)], 0, 0, 0.5, 1.0, 0.35, 1.0)
        occ.rotate([(3, blade)], 0, 0, 0.5, 1, 0, 0, _np.radians(20))
        passage, _ = occ.cut(sector, [(3, blade)])
        occ.synchronize()
        gmsh.write(str(path))
    finally:
        gmsh.finalize()
    return path


@pytest.mark.parametrize("topology,n_blocks", [("c5", 5), ("o4w", 4)])
def test_run_case_turbo_with_block_opt(tmp_path, topology, n_blocks):
    pytest.importorskip("gmsh")
    pytest.importorskip("OCC")                       # the passage build needs pythonOCC
    pytest.importorskip("torch")                     # block_opt optimises with torch
    from hexdp.pipeline.case import load_case
    from hexdp.pipeline.runner import run_case

    geom = make_passage(tmp_path / "passage.brep")
    f = tmp_path / f"case_{topology}.yaml"
    f.write_text(CASE.format(name=f"t_{topology}", geom=geom, topology=topology,
                             ws=tmp_path / f"run_{topology}"))
    case = load_case(f)
    report = run_case(case)
    assert report["state"] == "done", report.get("error")
    ws = case.workspace

    # mesh.json manifest
    mesh = json.loads((ws / "mesh.json").read_text())
    assert mesh["schema"] == "hydroai.mesh/v1" and mesh["case"] == f"t_{topology}"
    assert mesh["status"] == "done" and mesh["accepted"] is True
    assert mesh["strategy"] == "turbo_passage" and mesh["ops"] == ["block_opt"]
    assert mesh["metrics"]["inverted"] == 0 and mesh["metrics"]["min_sj"] >= 0.05
    assert mesh["metrics"]["blocks"] == n_blocks
    assert mesh["trace_jsonl"] == "trace.jsonl" and mesh["stages_index"] == "stages/index.json"
    assert mesh["final_stage_web"] and (ws / mesh["final_stage_web"]).exists()
    assert mesh["blocks_json"] == "blocks.json" and (ws / "blocks.json").exists()
    assert mesh["wall_s"] > 0

    # trace.jsonl: educational events, valid knowledge cards, existing stage views
    lines = _trace_lines(ws)
    assert [ln["seq"] for ln in lines] == list(range(1, len(lines) + 1))
    events = {ln["event"] for ln in lines}
    for ev in ("turbo_passage.roles_analysed", "turbo_passage.span_stacking", "turbo_passage.quality_gate",
               "block_opt.baseline", "block_opt.progress", "block_opt.result", "turbo_passage.result",
               "hexdp.completed"):
        assert ev in events, f"missing {ev} in {sorted(events)}"
    assert any(e.startswith("turbo_passage.layer2d_") for e in events)
    for ln in lines:
        if ln["knowledge"] is not None:
            assert ln["knowledge"] in CARD_IDS, ln["event"]
        view = ln.get("view") or {}
        if view.get("stage_web"):
            assert (ws / view["stage_web"]).exists(), view["stage_web"]
        if view.get("stage_json"):
            assert (ws / view["stage_json"]).exists(), view["stage_json"]

    # the layer layouts and the result steps carry web payloads with quality numbers
    web = json.loads((ws / mesh["final_stage_web"]).read_text())
    assert web["schema"] == "hydroai.stage_web/v1" and web["summary"]["inverted"] == 0
    assert web["summary"]["min_sj"] >= 0.05 and web["summary"]["n_blocks"] == n_blocks
    layer = next(ln for ln in lines if ln["event"].startswith("turbo_passage.layer2d_"))
    lw = json.loads((ws / layer["view"]["stage_web"]).read_text())
    assert lw["quads_2d"] and lw["quads_2d"]["quads"] and lw["quads_2d"]["block_ids"]
