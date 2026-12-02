"""Steps of a workflow for a step-by-step view: Context.step writes stages/ (blocks JSON, coarse VTK, linked files,
index.json) only with save_stages = 'blocks'."""

import json

import numpy as np

from hexdp.contracts import Context
from hexdp.core.blockstructure import OFF, BlockStructure
from hexdp.io.stage_vtk import coarse_edges, write_coarse_vtk


def _cube():
    return BlockStructure(points=OFF.astype(float), blocks=np.arange(8)[None, :])


def test_off_writes_nothing(tmp_path):
    ctx = Context(tmp_path, save_stages="off")
    ctx.step("m", "result", _cube())
    assert not (tmp_path / "stages").exists()


def test_steps_in_order(tmp_path):
    ctx = Context(tmp_path, save_stages="blocks")
    f = tmp_path / "own.vtk"
    f.write_text("x")
    ctx.step("sweep", "layout2d", files=[f, tmp_path / "missing.vtk"], note="2D")
    ctx.step("sweep", "result", _cube())
    ctx.step("turbo", "layer2d_hub", quads=(np.array([[0, 0], [1, 0], [1, 1], [0, 1]]), [[0, 1, 2, 3]]))
    idx = json.loads((tmp_path / "stages" / "index.json").read_text())
    assert [s["n"] for s in idx] == [1, 2, 3]
    assert idx[0]["files"] == ["01_sweep_layout2d__own.vtk"]
    assert idx[1]["blocks"] == 1 and set(idx[1]["files"]) == {"02_sweep_result.json", "02_sweep_result.vtk"}
    for s in idx:
        for name in s["files"]:
            assert (tmp_path / "stages" / name).exists()
    assert BlockStructure.load(tmp_path / "stages" / "02_sweep_result.json").n_blocks == 1


def test_coarse_vtk_edges(tmp_path):
    bs = _cube()
    assert len(coarse_edges(bs)) == 12
    k = frozenset((0, 1))
    bs.edge_curves[k] = np.array([[0, 0, 0], [0.5, -0.1, 0], [1, 0, 0]], float)
    E = coarse_edges(bs)
    assert max(len(e) for e in E) == 3
    write_coarse_vtk(bs, tmp_path / "c.vtk")
    txt = (tmp_path / "c.vtk").read_text()
    assert "CELL_TYPES 14" in txt          # 1 hex + 11 straight edges + 2 segments of the curved one


def test_step_failure_is_a_note(tmp_path):
    ctx = Context(tmp_path, save_stages="blocks")
    ctx.step("m", "bad", blocks=object())  # not a block structure: noted, not raised
    assert any(d.stage == "stages" for d in ctx.decisions)
