"""wall_first_cell: first node distance off the wall faces, per role; manifest key."""
import numpy as np

from hexdp.core.blockstructure import FaceInfo
from hexdp.core.geometry import PatchRole
from hexdp.io.blocks_vtk import from_grids
from hexdp.io.wall_distance import wall_first_cell


def _block(n=4):
    xs = np.array([0, 0.01, 0.03, 0.07, 0.15])     # graded in x
    ys = zs = np.linspace(0, 1, n + 1)
    X = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), -1)
    ids = np.arange(X[..., 0].size).reshape(X.shape[:3])
    return from_grids(X.reshape(-1, 3), [ids])


def test_exact_spacing():
    bs = _block()
    fm = bs.faces()
    f0 = next(k for k, u in fm.items() if u == [(0, 0, 0)])    # x = 0
    f1 = next(k for k, u in fm.items() if u == [(0, 0, 1)])    # x = 0.15
    f2 = next(k for k, u in fm.items() if u == [(0, 1, 0)])    # y = 0 : spacing 0.25
    bs.face_info[f0] = FaceInfo(PatchRole.WALL, 1)
    bs.face_info[f1] = FaceInfo(PatchRole.WALL, 2)
    bs.face_info[f2] = FaceInfo(PatchRole.INLET, None)
    bs.meta["surface_names"] = {1: "hub", 2: "blade"}
    d = wall_first_cell(bs)
    assert set(d) == {"hub", "blade"}
    assert np.isclose(d["hub"]["min"], 0.01) and np.isclose(d["hub"]["max"], 0.01) and np.isclose(d["hub"]["mean"], 0.01)
    assert np.isclose(d["blade"]["mean"], 0.08)


def test_no_grids_empty():
    bs = _block()
    bs.grids = None
    assert wall_first_cell(bs) == {}


def test_manifest_key(tmp_path):
    from types import SimpleNamespace

    from hexdp.pipeline.runner import _mesh_manifest

    bs = _block()
    f0 = next(k for k, u in bs.faces().items() if u == [(0, 0, 0)])
    bs.face_info[f0] = FaceInfo(PatchRole.WALL, 1)
    bs.meta["surface_names"] = {1: "hub"}
    case = SimpleNamespace(name="c", geometry="g", roles=None)
    ctx = SimpleNamespace(steps=[], workspace=tmp_path)
    m = _mesh_manifest(case, {"state": "done"}, ctx, {}, 0.0, bs=bs)
    assert np.isclose(m["wall_first_cell"]["hub"]["min"], 0.01)
    assert "wall_first_cell" not in _mesh_manifest(case, {"state": "done"}, ctx, {}, 0.0)


def test_sheared_block_gives_normal_height():
    xs = np.linspace(0, 1, 4)
    ys = zs = np.linspace(0, 1, 4)
    X = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), -1)
    X[..., 1] += 0.5 * X[..., 0]          # shear: grid lines along x tilt in y; wall x=0 stays the plane x=0
    ids = np.arange(X[..., 0].size).reshape(X.shape[:3])
    bs = from_grids(X.reshape(-1, 3), [ids])
    f0 = next(k for k, u in bs.faces().items() if u == [(0, 0, 0)])
    bs.face_info[f0] = FaceInfo(PatchRole.WALL, 1)
    bs.meta["surface_names"] = {1: "hub"}
    d = wall_first_cell(bs)["hub"]
    assert np.isclose(d["min"], 1 / 3) and np.isclose(d["max"], 1 / 3)     # edge length would be sqrt(1+0.25)/3
