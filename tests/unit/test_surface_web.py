"""out/surface.web.json: fine boundary quads by role (hydroai.surface_web/v1)."""

import json

import numpy as np

from hexdp import registry
from hexdp.core.blockstructure import FaceInfo, Interface
from hexdp.core.geometry import PatchRole
from hexdp.io.blocks_vtk import from_grids
from hexdp.io.surface_web import SCHEMA, surface_payload, write_surface_web


def _two_blocks(n=4):
    """Two n^3 blocks side by side along x, sharing the face x=1."""
    xs = np.linspace(0, 2, 2 * n + 1)
    ys = zs = np.linspace(0, 1, n + 1)
    X = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), -1)
    ids = np.arange(X[..., 0].size).reshape(X.shape[:3])
    return from_grids(X.reshape(-1, 3), [ids[: n + 1], ids[n:]])


def test_counts_and_roles():
    n = 4
    bs = _two_blocks(n)
    bnd = bs.boundary_faces()
    assert len(bnd) == 10
    # name the x=0 face of block 0 via a surface tag, mark two faces as a periodic pair
    f_in = next(k for k, u in bs.faces().items() if u == [(0, 0, 0)])
    bs.face_info[f_in] = FaceInfo(PatchRole.INLET, 7)
    bs.meta["surface_names"] = {7: "inlet_ring"}
    fa = next(k for k, u in bs.faces().items() if u == [(0, 1, 0)])
    fb = next(k for k, u in bs.faces().items() if u == [(0, 1, 1)])
    bs.face_info[fa] = bs.face_info[fb] = FaceInfo(PatchRole.PERIODIC, None)
    bs.interfaces.append(Interface("periodic", [fa], [fb]))
    d = surface_payload(bs)
    assert d["schema"] == SCHEMA and d["summary"]["fine"]
    assert d["summary"]["quads"] == d["summary"]["quads_full"] == 10 * n * n
    roles = d["summary"]["roles"]
    assert roles == {"boundary": 7 * n * n, "inlet_ring": n * n, "periodic_a": n * n, "periodic_b": n * n}
    pts = np.array(d["points"]).reshape(-1, 3)
    idx = np.concatenate([p["quads"] for p in d["patches"]])
    assert idx.min() == 0 and idx.max() == len(pts) - 1
    # viewer frame (x, z, -y): the inlet face x=0 stays at x=0
    inlet = next(p for p in d["patches"] if p["role"] == "inlet_ring")
    assert np.allclose(pts[inlet["quads"], 0], 0.0)


def test_stride_caps_quads():
    bs = _two_blocks(8)
    d = surface_payload(bs, max_quads=200)
    s = d["summary"]
    assert s["quads_full"] == 10 * 64 and s["stride"] == 2 and s["quads"] == 10 * 16


def test_exporter_registered(tmp_path):
    ex = registry.load("exporters", "surface")
    (tmp_path / "out").mkdir()
    out = ex.write(_two_blocks(2), tmp_path / "out" / "surface", {"max_quads": 1000}, None)
    assert out[0].name == "surface.web.json"
    assert json.loads(out[0].read_text())["summary"]["quads"] == 40
