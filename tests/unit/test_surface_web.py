"""out/surface.web.json: fine boundary quads by role (hydroai.surface_web/v1)."""

import json

import numpy as np

from hexdp import registry
from hexdp.core.blockstructure import FaceInfo, Interface
from hexdp.core.geometry import PatchRole
from hexdp.io.blocks_vtk import from_grids
from hexdp.io.surface_web import SCHEMA, surface_payload, write_surface_web
from hexdp.strategies.phi_sweep.patches import Labels, write_sidecar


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


# ------------------------------------------------------- phi_sweep patch names (sidecar)
def _fine_boundary_quads(bs):
    """Every fine boundary quad of bs, as surface_payload builds them (all faces, stride 1)."""
    out = []
    for key, users in bs.faces().items():
        if len(users) != 1:
            continue
        b, ax, sd = users[0]
        G = bs.grids[b]
        sel = [slice(None)] * 3
        sel[ax] = -1 if sd else 0
        F = G[tuple(sel)]
        out.append(np.stack([F[:-1, :-1], F[1:, :-1], F[1:, 1:], F[:-1, 1:]], -1).reshape(-1, 4))
    return np.vstack(out)


def _labels_for(bs, name_of):
    """A hand-made Labels over every fine boundary quad of bs (name from the quad's corner coordinates)."""
    quads = _fine_boundary_quads(bs)
    names = sorted({name_of(q) for q in quads})
    idx = np.array([names.index(name_of(q)) for q in quads])
    rep = {"counts": {n: int(c) for n, c in zip(names, np.bincount(idx, minlength=len(names)))},
           "cad_faces": {}, "sector_planes": {}, "thin_walls": [], "flowframe_patches": {},
           "max_dist": 0.0, "p99_dist": 0.0}
    return Labels(names, ["patch"] * len(names), ["wall"] * len(names), idx, np.zeros(len(quads)), rep,
                  keys=np.sort(quads, axis=1))


def _with_sidecar(bs, tmp_path, name_of, pts=None):
    ws = tmp_path / "ws"
    (ws / "cgrid").mkdir(parents=True, exist_ok=True)
    write_sidecar(ws, np.asarray(bs.fine_points, float) if pts is None else pts,
                  _fine_boundary_quads(bs), _labels_for(bs, name_of))
    bs.meta["patches"] = str(ws / "cgrid" / "patches.json")
    return ws


def _x_names(bs):
    return lambda q: ("inlet" if np.all(bs.fine_points[q][:, 0] < 1e-9) else "wall")


def test_patch_names_from_sidecar(tmp_path):
    bs = _two_blocks(4)
    _with_sidecar(bs, tmp_path, _x_names(bs))
    d = surface_payload(bs)
    assert d["summary"]["roles"] == {"inlet": 16, "wall": 144}      # 10 faces * 4 * 4 quads
    pts = np.array(d["points"]).reshape(-1, 3)
    inlet = next(p for p in d["patches"] if p["role"] == "inlet")
    assert len(inlet["quads"]) == 4 * 16 and np.allclose(pts[np.asarray(inlet["quads"]), 0], 0.0)


def test_patch_names_with_stride(tmp_path):
    bs = _two_blocks(8)
    _with_sidecar(bs, tmp_path, _x_names(bs))
    d = surface_payload(bs, max_quads=200)                          # stride 2
    s = d["summary"]
    assert s["stride"] == 2 and s["quads"] == 160 and s["quads_full"] == 640
    assert s["roles"] == {"inlet": 16, "wall": 144}                 # every sampled quad still named
    pts = np.array(d["points"]).reshape(-1, 3)
    inlet = next(p for p in d["patches"] if p["role"] == "inlet")
    assert np.allclose(pts[np.asarray(inlet["quads"]), 0], 0.0)


def test_stale_sidecar_falls_back_to_roles(tmp_path):
    bs = _two_blocks(4)
    _with_sidecar(bs, tmp_path, _x_names(bs), pts=np.asarray(bs.fine_points) + 1.0)   # hash mismatch
    d = surface_payload(bs)
    assert d["summary"]["roles"] == {"boundary": 160}


def test_sidecar_without_the_quad_falls_back(tmp_path):
    bs = _two_blocks(4)
    ws = tmp_path / "ws"
    (ws / "cgrid").mkdir(parents=True)
    quads = _fine_boundary_quads(bs)
    lab = _labels_for(bs, _x_names(bs))
    short = Labels(lab.names, lab.types, lab.roles, lab.idx[:20], lab.dist[:20], lab.report, keys=lab.keys[:20])
    write_sidecar(ws, np.asarray(bs.fine_points, float), quads[:20], short)          # keys miss most quads
    bs.meta["patches"] = str(ws / "cgrid" / "patches.json")
    assert surface_payload(bs)["summary"]["roles"] == {"boundary": 160}
