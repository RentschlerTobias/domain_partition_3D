"""patch_foam exporter: OpenFOAM polyMesh of a phi_sweep mesh with the named patches (synthetic swept grid,
no OCC).  Mesh identity (points/cells), patch table, cyclic pair, sidecar reuse, registration."""
import json
import pathlib

import numpy as np
import pytest

from hexdp.export.patch_foam import write_patch_foam
from hexdp.quality import check_mesh_openfoam as cmo
from hexdp.quality import foam_offline as fo
from hexdp.strategies.phi_sweep import patches as pa

PHIS = [0.0, 22.5, 45.0, 67.5, 90.0]
DR, DZ = 0.1, 0.05
NR, NZ = 15, 20                                    # r in [0.5, 2.0], z in [0, 1]
NPH_C = len(PHIS) - 1
N_CELLS = NR * NPH_C * NZ
N_INTERN = 3 * N_CELLS - (NR * NPH_C + NR * NZ + NPH_C * NZ)   # shared face pairs of the box grid
COUNTS = {"hub": NPH_C * NZ, "farfield_outer": NPH_C * NZ, "farfield_inlet": NPH_C * NR,
          "outlet": NPH_C * NR, "periodic_a": NR * NZ, "periodic_b": NR * NZ}


def seg(role, face, a, b):
    return dict(role=role, face=face, pts=[list(a), list(b)])


def write_domain(ws):
    (ws / "domain").mkdir(parents=True, exist_ok=True)
    V = [(0.5, 0.0), (2.0, 0.0), (2.0, 1.0), (0.5, 1.0)]
    lps = [[seg("inlet", -1, V[0], V[1]), seg("far_field", 1, V[1], V[2]),
            seg("outlet", -1, V[2], V[3]), seg("wall", 0, V[3], V[0])]]
    for ph in PHIS:
        json.dump(dict(phi=ph, phi_cut=ph, loops=lps), open(ws / "domain" / f"dom_{ph:05.1f}.json", "w"))


def write_roles(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(faces=[dict(index=0, role="wall", label="hub"), dict(index=1, role="far_field")],
                   axis_dir=[0, 0, 1], sector_deg=[0.0, 90.0]), open(path, "w"))
    return path


@pytest.fixture(scope="module")
def bs(tmp_path_factory):
    """phi_sweep-like single block: points (r cos, r sin, z), read back from the stage vtk (meta source set)."""
    import meshio
    from hexdp.core.blockstructure import grid_cells
    from hexdp.io.blocks_vtk import read_blocks_vtk

    r = 0.5 + DR * np.arange(NR + 1)
    z = DZ * np.arange(NZ + 1)
    gid = np.arange((NR + 1) * len(PHIS) * (NZ + 1)).reshape(NR + 1, len(PHIS), NZ + 1)
    P = np.zeros((gid.size, 3))
    for i in range(NR + 1):
        for k, ph in enumerate(PHIS):
            for j in range(NZ + 1):
                P[gid[i, k, j]] = (r[i] * np.cos(np.radians(ph)), r[i] * np.sin(np.radians(ph)), z[j])
    vtk = tmp_path_factory.mktemp("mesh") / "sweep_tfi_blocks.vtk"
    meshio.write(vtk, meshio.Mesh(P, [("hexahedron", grid_cells(gid))],
                                  cell_data={"block": [np.zeros(N_CELLS, int)]}))
    return read_blocks_vtk(vtk)


def _ws_roles(tmp_path):
    ws = tmp_path / "ws"
    write_domain(ws)
    return ws, write_roles(tmp_path / "geo" / "walls" / "roles.json")


def test_symmetry_case(bs, tmp_path):
    """non-conformal sector planes: symmetry patches, mesh from the stacked grids, points untouched."""
    from hexdp.io.blocks_vtk import from_grids

    ws, rp = _ws_roles(tmp_path)
    b2 = from_grids(bs.fine_points, bs.grids)
    b2.meta.update(bs.meta)
    b2.fine_points = bs.fine_points.copy()
    moved = np.abs(b2.fine_points[:, 0]) < 1e-9
    b2.fine_points[moved, 2] += 0.003                 # x = 0 no longer the rotated image of y = 0
    case = tmp_path / "out" / "case"
    case_dir, js = write_patch_foam(b2, case, ws=ws, roles=rp, check="never")
    rep = json.loads(js.read_text())
    assert rep["sector_planes"]["decision"] == "symmetry" and "not a rotational image" in rep["sector_planes"]["reason"]
    assert rep["n_points"] == len(b2.fine_points) and rep["n_cells"] == N_CELLS
    m = fo.read_polymesh(case_dir / "constant" / "polyMesh")
    assert np.array_equal(m["points"], b2.fine_points)
    types = {n: p["type"] for n, p in m["patches"].items()}
    assert types == {"symmetry_a": "symmetry", "symmetry_b": "symmetry", "hub": "wall", "outlet": "patch",
                     "farfield_inlet": "patch", "farfield_outer": "patch"}
    got = {n: p["nFaces"] for n, p in m["patches"].items()}
    want = {"symmetry_a" if k == "periodic_a" else ("symmetry_b" if k == "periodic_b" else k): v
            for k, v in COUNTS.items()}
    assert got == want
    order = sorted(m["patches"].values(), key=lambda p: p["startFace"])
    assert order[0]["startFace"] == N_INTERN
    for a, b in zip(order, order[1:]):                # startFace contiguous
        assert a["startFace"] + a["nFaces"] == b["startFace"]
    assert order[-1]["startFace"] + order[-1]["nFaces"] == len(m["faces"])


def test_cyclic_case(bs, tmp_path):
    """rotationally conformal sector planes: cyclic patches with neighbourPatch and rotationAngle +-90,
    faces aligned so the offline checkCoupledPoints passes; the stage vtk points are kept."""
    ws, rp = _ws_roles(tmp_path)
    case = tmp_path / "out" / "case"
    case_dir, js = write_patch_foam(bs, case, ws=ws, roles=rp, check="never")
    rep = json.loads(js.read_text())
    assert rep["sector_planes"]["decision"] == "cyclic"
    m = fo.read_polymesh(case_dir / "constant" / "polyMesh")
    pa_, pb_ = m["patches"]["periodic_a"], m["patches"]["periodic_b"]
    assert pa_["type"] == pb_["type"] == "cyclic" and pa_["neighbourPatch"] == "periodic_b" \
        and pb_["neighbourPatch"] == "periodic_a"
    assert pa_["transform"] == pb_["transform"] == "rotational"
    assert float(pa_["rotationAngle"]) == -90.0 and float(pb_["rotationAngle"]) == 90.0
    assert pa_["rotationAxis"].strip() == "(0 0 1)" and pa_["rotationCentre"].strip() == "(0 0 0)"
    assert pa_["nFaces"] == pb_["nFaces"] == COUNTS["periodic_a"]
    assert sum(p["nFaces"] for p in m["patches"].values()) == 880
    order = sorted(m["patches"].values(), key=lambda p: p["startFace"])
    assert order[0]["startFace"] == N_INTERN
    for a, b in zip(order, order[1:]):
        assert a["startFace"] + a["nFaces"] == b["startFace"]
    r = fo.coupled_points(m)
    assert r["n_bad"] == 0, r["n_bad"]
    assert r["avg_mismatch"] < 1e-9
    # the polyMesh points are the stage vtk points, byte-for-byte through the ascii writer
    from hexdp.quality.check_mesh_openfoam import read_hex_mesh

    assert np.array_equal(m["points"], read_hex_mesh(bs.meta["source"])[0])


def test_sidecar_reuse_and_meta_patches(bs, tmp_path, monkeypatch):
    import copy

    ws, rp = _ws_roles(tmp_path)
    write_patch_foam(bs, tmp_path / "out1", ws=ws, roles=rp, check="never")
    assert (ws / "cgrid" / "patches.json").is_file()
    b2 = copy.copy(bs)
    b2.meta = dict(bs.meta, patches=str(ws / "cgrid" / "patches.json"))
    monkeypatch.setattr(pa, "label_boundary", lambda *a, **k: (_ for _ in ()).throw(AssertionError("sidecar unused")))
    case_dir, _ = write_patch_foam(b2, tmp_path / "out2", check="never")     # ws resolved from meta["patches"]
    m = fo.read_polymesh(case_dir / "constant" / "polyMesh")
    assert m["patches"]["periodic_a"]["nFaces"] == COUNTS["periodic_a"]


def test_no_workspace_raises(bs, tmp_path):
    import copy

    b2 = copy.copy(bs)
    b2.meta = {k: v for k, v in bs.meta.items() if k != "patches"}
    with pytest.raises(pa.PatchError, match="workspace"):
        write_patch_foam(b2, tmp_path / "case", check="never")


def test_unmapped_face_raises(bs, tmp_path):
    """a sidecar that does not cover every boundary face is an error, not a silent default patch."""
    ws, rp = _ws_roles(tmp_path)
    write_patch_foam(bs, tmp_path / "out1", ws=ws, roles=rp, check="never")
    Z = np.load(ws / "cgrid" / "boundary_patches.npz")
    np.savez(ws / "cgrid" / "boundary_patches.npz", keys=Z["keys"][::2], idx=Z["idx"][::2], dist=Z["dist"][::2])
    with pytest.raises(pa.PatchError):
        write_patch_foam(bs, tmp_path / "out2", ws=ws, roles=rp, check="never")


def test_registration(tmp_path):
    import hexdp
    from hexdp import registry

    pyproject = (pathlib.Path(hexdp.__file__).parents[2] / "pyproject.toml").read_text()
    assert 'patch_foam = "hexdp.export.plugins:PatchFoamExporter"' in pyproject
    ex = registry.load("exporters", "patch_foam")
    assert ex.name == "patch_foam" and ex.formats == ("openfoam",)
    assert ex.params["keep"].default is True and ex.params["check"].default == "auto"


def test_plugin_keep_false(bs, tmp_path):
    import copy

    from hexdp import registry

    ws, rp = _ws_roles(tmp_path)
    b2 = copy.copy(bs)
    b2.meta = dict(bs.meta, patches=str(ws), roles=str(rp))
    ex = registry.load("exporters", "patch_foam")
    (tmp_path / "out").mkdir()
    outs = ex.write(b2, tmp_path / "out" / "patch_foam", {"keep": False, "check": "never"}, None)
    assert [o.name for o in outs] == ["patch_foam.json"]
    assert not (tmp_path / "out" / "patch_foam").exists()
    rep = json.loads((tmp_path / "out" / "patch_foam.json").read_text())
    assert rep["check"] == {"checked": False, "mesh_ok": None, "note": "check=never"}
    assert rep["n_cells"] == N_CELLS and rep["patches"]["hub"]["type"] == "wall"
    outs = ex.write(b2, tmp_path / "out" / "patch_foam", {"keep": True, "check": "never"}, None)
    assert [o.name for o in outs] == ["polyMesh", "patch_foam.json"]
    assert (tmp_path / "out" / "patch_foam" / "constant" / "polyMesh" / "boundary").is_file()


@pytest.mark.skipif(not cmo.foam_available(), reason=f"OpenFOAM not found ({cmo.FOAM_BASHRC})")
def test_checkmesh_ok_on_cyclic_case(bs, tmp_path):
    ws, rp = _ws_roles(tmp_path)
    case_dir, js = write_patch_foam(bs, tmp_path / "case", ws=ws, roles=rp, check="always")
    rep = json.loads(js.read_text())
    assert rep["check"]["checked"] is True and rep["check"]["mesh_ok"] is True
    assert "Mesh OK." in (case_dir / "checkMesh.log").read_text()


def _write_swept_vtk(path, perm=None, mirror=False):
    """the fixture's swept grid as a stage vtk; ``perm`` renumbers the node ids of the x = 0 plane,
    ``mirror`` writes every hex left-handed (i/j axes swapped)."""
    import meshio
    from hexdp.core.blockstructure import grid_cells

    r = 0.5 + DR * np.arange(NR + 1)
    z = DZ * np.arange(NZ + 1)
    nph = len(PHIS)
    gid = np.arange((NR + 1) * nph * (NZ + 1)).reshape(NR + 1, nph, NZ + 1)
    P = np.zeros((gid.size, 3))
    for i in range(NR + 1):
        for k, ph in enumerate(PHIS):
            for j in range(NZ + 1):
                P[gid[i, k, j]] = (r[i] * np.cos(np.radians(ph)), r[i] * np.sin(np.radians(ph)), z[j])
    H = grid_cells(gid)
    if mirror:
        H = H[:, [0, 3, 2, 1, 4, 7, 6, 5]]            # left-handed winding
    if perm is not None:                              # renumber the mesh: hex ids and point rows move
        H = np.asarray(perm)[H]
        P = P[np.argsort(np.asarray(perm))]
    meshio.write(path, meshio.Mesh(P, [("hexahedron", H)], cell_data={"block": [np.zeros(N_CELLS, int)]}))
    return P


def test_cyclic_pairing_with_shuffled_plane_ids(tmp_path):
    """renumbering the nodes of the x = 0 plane must not break the pairing: after the export, the k-th
    periodic_b face is the partner of the k-th periodic_a face (its centre under the sector rotation),
    point-wise after the vertex alignment, and the offline checkCoupledPoints passes."""
    from hexdp.io.blocks_vtk import read_blocks_vtk
    from hexdp.quality.foam_offline import rotation_matrix

    nph = len(PHIS)
    plane = np.arange((NR + 1) * nph * (NZ + 1)).reshape(NR + 1, nph, NZ + 1)[:, nph - 1, :].ravel()
    perm = np.arange(plane.max() + 1)
    perm[plane] = plane[::-1]                          # reverse the plane's node ids (not the identity)
    P = _write_swept_vtk(tmp_path / "renum.vtk", perm=perm)
    bs2 = read_blocks_vtk(tmp_path / "renum.vtk")
    assert np.array_equal(bs2.fine_points, P)
    ws, rp = _ws_roles(tmp_path)
    case_dir, js = write_patch_foam(bs2, tmp_path / "out" / "case", ws=ws, roles=rp, check="never")
    rep = json.loads(js.read_text())
    assert rep["sector_planes"]["decision"] == "cyclic"
    m = fo.read_polymesh(case_dir / "constant" / "polyMesh")
    pa_, pb_ = m["patches"]["periodic_a"], m["patches"]["periodic_b"]
    sa, sb, n = pa_["startFace"], pb_["startFace"], pa_["nFaces"]
    assert n == COUNTS["periodic_a"]
    ca = np.array([m["points"][f].mean(0) for f in m["faces"][sa:sa + n]])
    cb = np.array([m["points"][f].mean(0) for f in m["faces"][sb:sb + n]])
    R = rotation_matrix([0, 0, 1], float(pa_["rotationAngle"]))     # the pairing rotation
    assert np.abs(ca @ R.T - cb).max() < 1e-9, "periodic_b faces are not the rotated partners"
    r = fo.coupled_points(m)
    assert r["n_bad"] == 0, r["n_bad"]
    assert r["avg_mismatch"] < 1e-9


def test_left_handed_vtk_hexes_are_flipped(tmp_path):
    """_mesh applies the read_blocks_vtk right-handedness check/flip also to the raw vtk hexes (points and
    node sets untouched): every exported cell is right-handed."""
    from hexdp.export import patch_foam as pf
    from hexdp.export.patch_foam import _OFF_AXES
    from hexdp.io.blocks_vtk import _hex_signed, read_blocks_vtk
    from hexdp.core.blockstructure import grid_cells

    P = _write_swept_vtk(tmp_path / "left.vtk", mirror=True)
    bs2 = read_blocks_vtk(tmp_path / "left.vtk")
    assert np.array_equal(bs2.fine_points, P)
    pts, hexes = pf._mesh(bs2)
    assert np.array_equal(pts, P)
    assert np.array_equal(np.sort(hexes, axis=1), np.sort(grid_cells(  # same cells, mirrored winding
        np.arange((NR + 1) * len(PHIS) * (NZ + 1)).reshape(NR + 1, len(PHIS), NZ + 1)), axis=1))
    sgn = lambda hx: np.array([_hex_signed(p[_OFF_AXES]) for p in pts[hx]])
    assert (sgn(_vtk_hexes(tmp_path / "left.vtk")) < 0).all()   # the vtk hexes are left-handed
    assert (sgn(hexes) > 0).all(), "left-handed hexes survived the export"


def _vtk_hexes(path):
    from hexdp.quality.check_mesh_openfoam import read_hex_mesh

    return read_hex_mesh(path)[1]
