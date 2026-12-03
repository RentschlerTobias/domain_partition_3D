"""HydroAI integration (hexdp.hydroai): provenance nodes, web previews, the dataset library, the plugin manifest.
None of it needs HydroAI installed."""

import json
import tomllib
from pathlib import Path

import meshio
import numpy as np
import pytest

from hexdp.hydroai import components as C
from hexdp.hydroai import library as LIB
from hexdp.hydroai import node as N
from hexdp.hydroai import preview as PV
from hexdp.pipeline.case import CaseError, _target

PKG = Path(N.__file__).parent


def two_hexes(block=(0, 1)):
    """Two unit cubes side by side along x (VTK node order), with a block id per cell."""
    P = np.array([[x, y, z] for z in (0, 1) for y in (0, 1) for x in (0, 1, 2)], float)
    def at(x, y, z):
        return x + 3 * y + 6 * z
    hexes = [[at(i, 0, 0), at(i + 1, 0, 0), at(i + 1, 1, 0), at(i, 1, 0), at(i, 0, 1), at(i + 1, 0, 1), at(i + 1, 1, 1), at(i, 1, 1)] for i in (0, 1)]
    return meshio.Mesh(P, [("hexahedron", np.array(hexes))], cell_data={"block": [np.array(block, float)]})


# ---------------------------------------------------------------- node
def test_node_id_is_stable_and_order_free():
    a = N.node_id("mesh", {"params": N.params_hash({"x": 1.0, "y": 2}), "workflow": "w"})
    b = N.node_id("mesh", {"workflow": "w", "params": N.params_hash({"y": 2, "x": 1.0 + 1e-15})})
    assert a == b and a.startswith("mesh:")
    assert N.node_id("mesh", {"workflow": "v", "params": "p"}) != N.node_id("mesh", {"workflow": "w", "params": "p"})
    with pytest.raises(ValueError):
        N.node_id("thing", {})


def test_node_write_read_and_check(tmp_path):
    n = N.make_node("mesh", {"w": 1}, component="runner", kind="cfd", inputs=[{"id": "geometry:abc", "role": "passage"}],
                    outputs=["out/vtk.vtk"], status="accepted", metrics={"min_sj": 0.2})
    assert N.check_node(n) == []
    N.write_node(tmp_path, n)
    assert N.read_node(tmp_path) == n
    bad = {**n, "inputs": [{"role": "x"}]}
    assert N.check_node(bad) == ["inputs[0] needs an id"]
    with pytest.raises(ValueError):
        N.write_node(tmp_path, bad)


def test_relevant_parameters_per_component():
    params = {"meridian.z[station=inlet]": 0.0, "runner.n_blades": 5, "guide_vane.n_blades": 8, "draft_tube.n_rings": 0}
    assert C.relevant("runner", params) == {"meridian.z[station=inlet]": 0.0, "runner.n_blades": 5}
    assert C.hydroai_component("draft_tube_round") == ("draft_tube", "cfd")
    assert C.hydroai_component("runner_solid") == ("runner", "mech")
    # changing the guide vane does not change the runner's identity
    p2 = {**params, "guide_vane.n_blades": 9}
    assert N.params_hash(C.relevant("runner", params)) == N.params_hash(C.relevant("runner", p2))


# ---------------------------------------------------------------- preview
def test_preview_of_a_block_structure_keeps_every_face(tmp_path):
    pv = PV.build(two_hexes())
    assert pv["stats"]["hexahedra"] == 2 and pv["stats"]["boundary_faces"] == 12   # few cells: every face
    assert len(pv["idx"]) == 12 * 2 * 3 and len(pv["pos"]) == 12 * 4
    assert np.allclose(pv["scalars"]["sj"], 1.0) and pv["stats"]["min_sj"] == pytest.approx(1.0)
    assert set(np.unique(pv["scalars"]["block"])) == {0.0, 1.0}
    assert len(pv["lines"]) // 2 == 20                                               # 20 distinct edges of two cubes
    meta = PV.write(pv, tmp_path, "m")
    raw = (tmp_path / "m.bin").read_bytes()
    a = {x["name"]: x for x in meta["arrays"]}
    pos = np.frombuffer(raw, np.float32, a["pos"]["count"], a["pos"]["offset"]).reshape(-1, 3)
    assert np.array_equal(pos, pv["pos"]) and meta["counts"]["triangles"] == 24
    assert json.loads((tmp_path / "m.json").read_text())["scalars"]["block"] == {"kind": "category"}


def test_preview_of_a_fine_mesh_keeps_the_boundary(monkeypatch):
    monkeypatch.setattr(PV, "ALL_FACES_BELOW", 0)
    pv = PV.build(two_hexes())
    assert pv["stats"]["boundary_faces"] == 10                                       # the shared face is inside


def test_preview_of_quads_and_lines():
    P = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
    m = meshio.Mesh(P, [("quad", np.array([[0, 1, 2, 3]])), ("line", np.array([[0, 1], [1, 2]]))],
                    cell_data={"block": [np.array([3.0]), np.array([4.0, 4.0])]})
    pv = PV.build(m)
    assert len(pv["idx"]) == 6 and "sj" not in pv["scalars"]
    assert pv["scalars"]["block"][-1] == 4.0 and len(pv["lines"]) == 2 * (4 + 2)


# ---------------------------------------------------------------- library
def dataset(tmp_path):
    wf = tmp_path / "workflows" / "runner" / "rp"
    (wf / "runs" / "rp_s01" / "out").mkdir(parents=True)
    (wf / "runs" / "rp_s01" / "stages").mkdir()
    (wf / "runs" / "rp_s02").mkdir(parents=True)
    (wf / "workflow.yaml").write_text("name: rp_${sample}\nstrategy: [{name: turbo_passage}]\nops: [gate_block_opt]\nexporters: [vtk]\n"
                                      "origin: {hexdp: 0.1.0}\n")
    (wf / "summary.csv").write_text("sample,state,accepted,valid,min_sj_fine,blocks,fine_cells,time_s,strategy,stages,warnings,error\n"
                                    "s01,done,True,True,0.5,2,2,1.0,turbo_passage,ok,0,\ns02,failed,False,False,,,,2.0,turbo_passage,bad,0,\n")
    meshio.write(str(wf / "runs" / "rp_s01" / "out" / "vtk.vtk"), two_hexes())
    meshio.write(str(wf / "runs" / "rp_s01" / "stages" / "01_turbo_passage_result.vtk"), two_hexes((0, 0)))
    (wf / "runs" / "rp_s01" / "stages" / "index.json").write_text(json.dumps([{"n": 1, "method": "turbo_passage", "label": "result",
                                                                               "files": ["01_turbo_passage_result.vtk"]}]))
    for s, beta in (("s01", 60.0), ("s02", 62.0)):
        d = tmp_path / "samples" / "runner" / s
        d.mkdir(parents=True)
        (d / "params.json").write_text(json.dumps({"runner.blade.beta_out[span=0.5]": beta, "guide_vane.n_blades": 8, "meridian.z[station=inlet]": -2.5}))
    return tmp_path / "workflows", tmp_path / "samples"


def test_library_nodes_edges_and_previews(tmp_path):
    wfs, samples = dataset(tmp_path)
    out = tmp_path / "project" / "meshes" / "library"
    idx = LIB.build_library(wfs, samples, out, previews="first", log=lambda *_: None)
    w = idx["workflows"][0]
    assert (w["component"], w["kind"], w["runs"], w["accepted"]) == ("runner", "cfd", 2, 1)
    assert w["strategy"] == ["turbo_passage"] and w["ops"] == ["gate_block_opt"]
    geo = [n for n in idx["nodes"] if n["type"] == "geometry"]
    mesh = {n["sample"]: n for n in idx["nodes"] if n["type"] == "mesh"}
    assert len(geo) == 2 and all(N.check_node(n) == [] for n in idx["nodes"])
    s1 = mesh["s01"]
    assert s1["status"] == "accepted" and s1["metrics"]["min_sj"] == 0.5 and mesh["s02"]["status"] == "failed"
    assert "guide_vane.n_blades" not in s1["params"]                                  # only what the runner depends on
    assert s1["inputs"] == [{"id": next(g["id"] for g in geo if g["sample"] == "s01"), "role": "passage"}]
    assert s1["preview"] and mesh["s02"]["preview"] is None                           # first accepted run only
    pdir = out / s1["preview"]
    assert (pdir / "mesh.json").is_file() and (pdir / "mesh.bin").is_file()
    steps = json.loads((pdir / "stages.json").read_text())
    assert [s["label"] for s in steps] == ["result", "final mesh"] and (pdir / steps[0]["preview"]).is_file()
    # a second build keeps the previews and gives the same ids
    idx2 = LIB.build_library(wfs, samples, out, previews="none", log=lambda *_: None)
    assert {n["id"] for n in idx2["nodes"]} == {n["id"] for n in idx["nodes"]}
    assert next(n for n in idx2["nodes"] if n.get("sample") == "s01" and n["type"] == "mesh")["preview"] == s1["preview"]


# ---------------------------------------------------------------- workflow target, manifest
def test_workflow_target_block():
    assert _target(None) == {}
    assert _target({"component": "runner"}) == {"component": "runner", "kind": "cfd"}
    for bad in ({"kind": "cfd"}, {"component": "runner", "kind": "fluid"}, "runner"):
        with pytest.raises(CaseError):
            _target(bad)


def test_repo_axmach_workflows_name_their_target():
    import yaml
    root = Path(__file__).resolve().parents[2] / "workflows"
    for f in sorted(root.glob("axmach_*.yaml")):
        t = yaml.safe_load(f.read_text())["target"]
        assert t["component"] in ("guide_vane", "runner", "draft_tube", "farfield") and t["kind"] in ("cfd", "mech"), f.name


def test_plugin_manifest_points_at_existing_modules():
    m = tomllib.loads((PKG / "hydroai-plugin.toml").read_text())
    assert m["name"] == "hexdp" and m["stage"] == "mesh"
    mods = [m["parts"]["module"], *(p["module"] for p in m["panes"])]
    assert all((PKG / mod).is_file() for mod in mods)
    for c in m["commands"]:
        assert c["run"].startswith("python -m hexdp.hydroai.")
