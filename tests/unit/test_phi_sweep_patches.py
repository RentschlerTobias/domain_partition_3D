"""Patch naming of the boundary quads of a phi_sweep mesh on a synthetic swept (r, z) grid (no OCC)."""
import json

import numpy as np
import pytest

from hexdp.strategies.phi_sweep import patches as pa

PHIS = [0.0, 22.5, 45.0, 67.5, 90.0]
DR, DZ = 0.1, 0.05
NR, NZ = 15, 20                                    # r in [0.5, 2.0], z in [0, 1]
RINGS = [(1.0, 1.8, 0.55, 0.60), (1.0, 1.8, 0.25, 0.30)]   # (r0, r1, z0, z1): faces 4,5 and 6,7


def seg(role, face, a, b):
    return dict(role=role, face=face, pts=[list(a), list(b)])


def loops():
    V = [(0.5, 0.0), (2.0, 0.0), (2.0, 1.0), (1.0, 1.0), (1.0, 0.8), (0.5, 0.8)]
    outer = [seg("inlet", -1, V[0], V[1]), seg("far_field", 1, V[1], V[2]), seg("outlet", -1, V[2], V[3]),
             seg("wall", 3, V[3], V[4]), seg("interface", 2, V[4], V[5]), seg("wall", 0, V[5], V[0])]
    out = [outer]
    for k, (r0, r1, z0, z1) in enumerate(RINGS):
        fa, fb = 4 + 2 * k, 5 + 2 * k
        c = [(r0, z0), (r1, z0), (r1, z1), (r0, z1)]
        out.append([seg("wall", fa, c[0], c[1]), seg("wall", fb, c[1], c[2]), seg("wall", fa, c[2], c[3]),
                    seg("wall", fb, c[3], c[0])])
    return out


def write_domain(ws, lps=None, phis=PHIS):
    (ws / "domain").mkdir(parents=True, exist_ok=True)
    for ph in phis:
        json.dump(dict(phi=ph, phi_cut=ph, loops=lps or loops()), open(ws / "domain" / f"dom_{ph:05.1f}.json", "w"))


def roles_doc(**over):
    labels = ["hub", "farfield", "interface", "duct", "ring", "ring", "ring", "ring"]
    faces = [dict(index=i, role="wall", label=lab) for i, lab in enumerate(labels)]
    faces[1]["role"] = "far_field"; faces[2]["role"] = "interface"
    d = dict(faces=faces, axis_dir=[0, 0, 1], sector_deg=[0.0, 90.0])
    d.update(over)
    return d


def write_roles(path, doc):
    path.parent.mkdir(parents=True, exist_ok=True)
    json.dump(doc, open(path, "w"))
    return path


def swept_mesh():
    """points (r cos, r sin, z), hexes of the cells of the region (notch and 2 ring holes removed)"""
    nph = len(PHIS)
    r = 0.5 + DR * np.arange(NR + 1); z = DZ * np.arange(NZ + 1)
    gid = np.arange((NR + 1) * nph * (NZ + 1)).reshape(NR + 1, nph, NZ + 1)
    P = np.zeros((gid.size, 3))
    for i in range(NR + 1):
        for k, ph in enumerate(PHIS):
            for j in range(NZ + 1):
                P[gid[i, k, j]] = (r[i] * np.cos(np.radians(ph)), r[i] * np.sin(np.radians(ph)), z[j])
    hexes = []
    for i in range(NR):
        for j in range(NZ):
            rc, zc = r[i] + DR / 2, z[j] + DZ / 2
            if rc < 1.0 and zc > 0.8:
                continue
            if any(a < rc < b and c < zc < d for a, b, c, d in RINGS):
                continue
            for k in range(nph - 1):
                n = lambda di, dk, dj: gid[i + di, k + dk, j + dj]
                hexes.append([n(0, 0, 0), n(1, 0, 0), n(1, 1, 0), n(0, 1, 0), n(0, 0, 1), n(1, 0, 1), n(1, 1, 1), n(0, 1, 1)])
    return P, np.array(hexes)


@pytest.fixture
def mesh(tmp_path):
    ws = tmp_path / "ws"
    write_domain(ws)
    P, hexes = swept_mesh()
    return ws, P, pa.boundary_quads(P, hexes), hexes


def label(mesh, tmp_path, roles=None, **kw):
    ws, P, quads, _ = mesh
    rp = write_roles(tmp_path / "geo" / "walls" / "roles.json", roles or roles_doc())
    return pa.label_boundary(P, quads, ws, rp, **kw)


def count(L):
    return {n: int(c) for n, c in zip(L.names, np.bincount(L.idx, minlength=len(L.names)))}


def iface(flow, nb="runner"):
    return dict(station="x", neighbour=nb, flow=flow)


def with_iface(**kw):
    d = roles_doc()
    d["faces"][2].update(kw)
    return d


# ------------------------------------------------------------------ tests
def test_boundary_quads_outward():
    P = np.array([[x, y, z] for z in (0, 1) for y in (0, 1) for x in (0, 1)], float)[[0, 1, 3, 2, 4, 5, 7, 6]]
    q = pa.boundary_quads(P, np.arange(8)[None])
    assert q.shape == (6, 4)
    for f in q:
        nrm = np.cross(P[f[2]] - P[f[0]], P[f[3]] - P[f[1]])
        assert nrm @ (P[f].mean(0) - P.mean(0)) > 0


def test_every_quad_labelled_once(mesh, tmp_path):
    L = label(mesh, tmp_path, with_iface(**iface("in")))
    _, P, quads, _ = mesh
    assert L.idx.shape == (len(quads),) and L.idx.min() >= 0 and L.idx.max() < len(L.names)
    c = count(L)
    assert sum(c.values()) == len(quads) and min(c.values()) > 0
    n2d = sum(1 for i in range(NR) for j in range(NZ)
              if not (0.5 + DR * (i + .5) < 1.0 and DZ * (j + .5) > 0.8)
              and not any(a < 0.5 + DR * (i + .5) < b and cc < DZ * (j + .5) < d for a, b, cc, d in RINGS))
    assert c["farfield_outer"] == NZ * 4 and c["farfield_inlet"] == NR * 4 and c["outlet"] == 10 * 4
    assert c["hub"] == 16 * 4 and c["inlet"] == 5 * 4 and c["duct"] == 4 * 4
    assert c["periodic_a"] == n2d == c["periodic_b"]
    assert L.types[L.names.index("hub")] == "wall" and L.roles[L.names.index("hub")] == "hub"
    assert L.types[L.names.index("outlet")] == "patch"
    assert L.report["max_dist"] < 1e-9
    assert L.report["flowframe_patches"]["inlet"] == ["inlet"]


def test_ring_numbering_fallback_by_z(mesh, tmp_path):
    L = label(mesh, tmp_path, with_iface(**iface("in")))
    assert L.report["cad_faces"]["ring_1"] == [6, 7]          # upstream (lower z)
    assert L.report["cad_faces"]["ring_2"] == [4, 5]
    assert count(L)["ring_1"] == count(L)["ring_2"] == 2 * (8 * 4 + 1 * 4)


def test_ring_numbering_from_keys(mesh, tmp_path):
    d = with_iface(**iface("in"))
    for i in (4, 5):
        d["faces"][i]["ring"] = 2
    for i in (6, 7):
        d["faces"][i]["ring"] = 5
    L = label(mesh, tmp_path, d)
    assert L.report["cad_faces"]["ring_5"] == [6, 7] and L.report["cad_faces"]["ring_2"] == [4, 5]
    assert "ring_1" not in L.names


def test_sanitize_and_collisions(mesh, tmp_path):
    assert pa._sanitize("out let!") == "out_let_" and pa._sanitize("1st") == "p_1st" and pa._sanitize("") == ""
    d = with_iface(**iface("in"))
    d["faces"][0]["label"] = "out let!"
    d["faces"][3]["label"] = "outlet"                  # collides with the constructed outlet
    L = label(mesh, tmp_path, d)
    assert "out_let_" in L.names and "outlet_wall" in L.names and "outlet" in L.names
    assert count(L)["outlet"] == 40 and count(L)["outlet_wall"] == 16
    assert L.report["renames"] == {"out let!": "out_let_", "outlet": "outlet_wall"}
    assert L.types[L.names.index("outlet_wall")] == "wall"


def test_equal_labels_merge_and_empty_label(mesh, tmp_path):
    d = with_iface(**iface("in"))
    d["faces"][3]["label"] = "hub"
    d["faces"][0].pop("label")
    L = label(mesh, tmp_path, d)
    assert count(L)["hub"] == 4 * 4 and count(L)["wall_0"] == 16 * 4
    assert L.report["cad_faces"]["hub"] == [3] and L.report["cad_faces"]["wall_0"] == [0]


def test_round_section_is_cyclic(mesh, tmp_path):
    L = label(mesh, tmp_path, with_iface(**iface("in")))
    s = L.report["sector_planes"]
    assert s["decision"] == "cyclic" and s["max_dist"] < 1e-9
    assert "periodic_a" in L.names and "periodic_b" in L.names and "symmetry_a" not in L.names
    assert L.types[L.names.index("periodic_a")] == "cyclic"
    assert L.report["flowframe_patches"]["periodic_b"] == ["periodic_b"]


def test_non_conformal_planes_are_symmetry(mesh, tmp_path):
    ws, P, quads, hexes = mesh
    P2 = P.copy()
    P2[np.abs(P[:, 0]) < 1e-9, 2] += 0.003             # the x = 0 plane no longer the rotated image of y = 0
    L = label((ws, P2, quads, hexes), tmp_path, with_iface(**iface("in")))
    s = L.report["sector_planes"]
    assert s["decision"] == "symmetry" and "not a rotational image" in s["reason"] and s["max_dist"] > 1e-4
    assert "symmetry_a" in L.names and L.types[L.names.index("symmetry_b")] == "symmetry"


def test_quad_far_from_all_segments(mesh, tmp_path):
    ws, P, quads, hexes = mesh
    P2 = P.copy()
    sel = np.flatnonzero((np.abs(np.hypot(P[:, 0], P[:, 1]) - 2.0) < 1e-9) & (P[:, 2] == 0.5) & (np.abs(P[:, 1]) > 1e-9)
                         & (np.abs(P[:, 0]) > 1e-9))[:1]
    P2[sel, :2] *= 1.3                                  # pull one far-field node 0.6 m out radially
    with pytest.raises(pa.PatchError, match="farther than"):
        label((ws, P2, quads, hexes), tmp_path, with_iface(**iface("in")))
    L = label((ws, P2, quads, hexes), tmp_path, with_iface(**iface("in")), h=3.0)   # h2d large: tolerated
    assert L.report["max_dist"] > 0.1


def test_axis_quad_is_an_error(tmp_path):
    ws = tmp_path / "ws"
    lp = loops()
    lp[0][-1] = seg("axis", -1, (0.5, 0.8), (0.5, 0.0))      # the hub line is an axis line
    write_domain(ws, lp)
    c = lambda ph: [0.5 * np.cos(np.radians(ph)), 0.5 * np.sin(np.radians(ph))]
    P = np.array([c(45) + [0.2], c(67.5) + [0.2], c(67.5) + [0.3], c(45) + [0.3]])
    rp = write_roles(tmp_path / "geo" / "walls" / "roles.json", roles_doc())
    with pytest.raises(pa.PatchError, match="axis"):
        pa.label_boundary(P, np.arange(4)[None], ws, rp, h=3.0)


def test_corner_thin_quad_on_interface_next_to_sloped_wall(tmp_path):
    ws = tmp_path / "ws"
    lp = [[seg("interface", 2, (0.5, 0.8), (1.0, 0.8)), seg("wall", 3, (1.0, 0.8), (1.4, 1.2)),
           seg("wall", 0, (1.4, 1.2), (0.5, 1.2))]]
    write_domain(ws, lp, phis=[0.0, 45.0, 90.0])
    c = lambda r, ph: [r * np.cos(np.radians(ph)), r * np.sin(np.radians(ph)), 0.8]
    P = np.array([c(0.995, 45), c(1.0, 45), c(1.0, 90), c(0.995, 90)])
    tag, dist = pa._classify(P, np.arange(4)[None], pa._load_levels(ws), 1e-9, 3.0)
    assert tag[0] == 2 and dist[0] < 1e-9               # interface, not the sloped wall that starts 0.005 m away


@pytest.mark.parametrize("src", ["face keys", "roles interfaces", "sibling roles.json"])
def test_interface_naming_sources(mesh, tmp_path, src):
    d = roles_doc()
    if src == "face keys":
        d["faces"][2].update(iface("out", "guide vane"))
    elif src == "roles interfaces":
        d["interfaces"] = [dict(face=2, station="s", neighbour="guide_vane", flow="out")]
    else:                                              # passage roles.json with one extra constructed face in front
        fr = ["symmetry_a"] + [f["label"] for f in d["faces"]] + ["inlet"]
        write_roles(tmp_path / "geo" / "roles.json", dict(
            face_roles=fr, interfaces=[dict(face=3, station="s", neighbour="guide_vane", flow="out")]))
    L = label(mesh, tmp_path, d)
    assert "to_guide_vane" in L.names or "to_guide_vane" in [n for n in L.names]
    assert L.roles[L.names.index("to_guide_vane")] == "interface" and count(L)["to_guide_vane"] == 20
    assert L.report["interface_source"]["2"] == src
    assert "inlet" not in L.names


def test_interface_flow_in_is_inlet_and_sibling_mismatch_warns(mesh, tmp_path):
    d = roles_doc()
    write_roles(tmp_path / "geo" / "roles.json", dict(
        face_roles=["hub", "farfield", "interface", "DUCT", "ring", "ring", "ring", "ring"],
        interfaces=[dict(face=2, station="s", neighbour="runner", flow="in")]))
    with pytest.warns(UserWarning, match="sequence differs"):
        L = label(mesh, tmp_path, d)
    assert "interface_1" in L.names and L.report["warnings"]
    d["faces"][2].update(iface("in"))
    L = label(mesh, tmp_path, d)
    assert "inlet" in L.names and L.roles[L.names.index("inlet")] == "inlet"


def test_interface_fallback_numbering_by_z(mesh, tmp_path):
    L = label(mesh, tmp_path)
    assert "interface_1" in L.names and L.report["interface_source"]["2"] == "fallback z order"
    assert L.roles[L.names.index("interface_1")] == "interface"


def test_thin_walls_map(mesh, tmp_path):
    L = label(mesh, tmp_path, with_iface(**iface("in")))
    tw = L.report["thin_walls"]
    assert [(w["k"], w["kind"], w["faces"], w["labels"], w["slit"], w["mid"]) for w in tw] == [
        (0, "free", [4, 5], ["ring_2"], 100, None), (1, "free", [6, 7], ["ring_1"], 101, None)]


def test_thin_walls_attached():
    out = [seg("interface", 10, (0, 0), (0, 1)), seg("wall", 11, (0, 1), (1, 1)), seg("wall", 12, (1, 1), (1, 1.02)),
           seg("wall", 13, (1, 1.02), (0, 1.02)), seg("interface", 14, (0, 1.02), (0, 2)), seg("wall", 15, (0, 2), (5, 2)),
           seg("wall", 16, (5, 2), (5, 0)), seg("wall", 17, (5, 0), (0, 0))]
    out[1]["pts"] = [[0, 1.0], [1, 1.0]]
    tw = pa.thin_wall_map([out])
    assert tw and tw[0]["kind"] == "attached" and tw[0]["faces"] == [11, 12, 13] and tw[0]["mid"] == 200


def test_sidecar_roundtrip(mesh, tmp_path):
    ws, P, quads, _ = mesh
    L = label(mesh, tmp_path, with_iface(**iface("in")))
    pa.write_sidecar(ws, P, quads, L)
    doc = json.load(open(ws / "cgrid" / "patches.json"))
    assert doc["names"] == L.names and doc["counts"] == count(L) and len(doc["sha256"]) == 64
    assert doc["sector"]["decision"] == "cyclic" and "thin_walls" in doc and "flowframe_patches" in doc
    L2 = pa.load_sidecar(ws, P)
    assert L2.names == L.names and (L2.for_quads(quads[::-1, ::-1]) == L.idx[::-1]).all()
    assert pa.load_sidecar(ws, P + 1e-3) is None
    assert pa.load_sidecar(tmp_path / "nowhere", P) is None


def test_sidecar_keys_on_roles_and_domain(mesh, tmp_path):
    """the labels depend on the roles file and the domain/dom_*.json files too: changing either makes the
    sidecar stale (load_sidecar -> None), also for callers that do not pass the roles file."""
    ws, P, quads, _ = mesh
    rp = write_roles(tmp_path / "geo" / "walls" / "roles.json", roles_doc())
    L = pa.label_boundary(P, quads, ws, rp)
    pa.write_sidecar(ws, P, quads, L)
    doc = json.load(open(ws / "cgrid" / "patches.json"))
    assert len(doc["domain_sha256"]) == 64 and len(doc["roles_sha256"]) == 64
    assert pa.load_sidecar(ws, P, rp) is not None and pa.load_sidecar(ws, P) is not None
    # the same roles content at another path is still valid
    rp2 = write_roles(tmp_path / "geo2" / "walls" / "roles.json", roles_doc())
    assert pa.load_sidecar(ws, P, rp2) is not None
    # a changed roles file (a renamed label) -> stale; the untouched copy still matches
    d = json.load(open(rp)); d["faces"][0]["label"] = "other"
    json.dump(d, open(rp, "w"))
    assert pa.load_sidecar(ws, P, rp) is None
    assert pa.load_sidecar(ws, P, rp2) is not None
    assert pa.load_sidecar(ws, P) is None                     # recorded roles file changed
    # a changed domain file -> stale, with and without the roles file
    dom = sorted((ws / "domain").glob("dom_*.json"))[0]
    dd = json.load(open(dom)); dd["phi"] = 5.0
    json.dump(dd, open(dom, "w"))
    assert pa.load_sidecar(ws, P, rp2) is None
    assert pa.load_sidecar(ws, P) is None
    # a sidecar written without any roles information stays usable for callers without roles, but a
    # caller that does pass a roles file gets None (the labels cannot be verified against it)
    L0 = pa.Labels(L.names, L.types, L.roles, L.idx, L.dist, L.report)
    pa.write_sidecar(ws, P, quads, L0)
    doc = json.load(open(ws / "cgrid" / "patches.json"))
    assert doc["roles_sha256"] is None
    assert pa.load_sidecar(ws, P) is not None
    assert pa.load_sidecar(ws, P, rp2) is None


def test_sidecar_without_roles_file_still_stores_the_domain_hash(mesh, tmp_path):
    ws, P, quads, _ = mesh
    rp = write_roles(tmp_path / "geo" / "walls" / "roles.json", roles_doc())
    L = pa.label_boundary(P, quads, ws, rp)
    pa.write_sidecar(ws, P, quads, L)
    assert pa.load_sidecar(ws, P, rp) is not None
