"""Block structure WITH blade as sample.npz-like file.

usage: npz_export.py <run_dir> <out.npz>
 - vertices/blocks/quad_faces/edges/dir_class: export_sample.build on blade/blocks_b3.vtk (12 core + ring blocks)
 - edge_polyline / edge_ctrl: the B4 curves (blade/edges_b4.npz, on the exact dtOO geometry, BEFORE the
   B5 Winslow smoothing); cubic Bezier fitted to the B4 polyline (be.fit_cubic_bezier), endpoints fixed
 - surface_*: boundary of the NEW domain (incl. blade wall) = boundary quads of blade/mesh_b6.vtk (nodes lie on
   the exact dtOO surfaces), each quad -> 2 triangles, outward oriented; label per triangle = old tistos label
   scheme, blade = 7:  1 inlet, 2 outlet, 3 periodic_A (RU_PERIOSS), 4 periodic_B (RU_PERIOPS), 7 blade wall,
   8 hub, 9 shroud.  (5/6 = the removed BL cuts do not occur.)  surface_label_names documents it.
"""
import json, sys
from pathlib import Path
import numpy as np
from hexdp.core import block_edges as be
from hexdp.fill import tfi
from hexdp.io import sample_export as es

PATCH_TO_LABEL = {0: 8, 1: 9, 2: 7, 3: 1, 4: 2, 5: 4, 6: 3}
LABEL_NAMES = {1: "inlet", 2: "outlet", 3: "periodic_A", 4: "periodic_B", 7: "blade", 8: "hub", 9: "shroud"}


def opt_edges(optfile, d):
    """block_opt result (opt_edges.npz written by opt_phase.py): map the npz vertices to the block structure of
    block_opt through the blocks (same block ids, same VTK corner order) and return (out vertices, curve getter)."""
    o = np.load(optfile)
    v2 = -np.ones(len(d["vertices"]), np.int64)
    for b, row in enumerate(d["blocks"]):
        for k, v in enumerate(row):
            w = int(o["blocks"][b][k])
            assert v2[v] in (-1, w), "vertex map inconsistent"
            v2[v] = w
    assert (v2 >= 0).all()
    dmax = float(np.linalg.norm(o["in_points"][v2] - d["vertices"], axis=1).max())
    assert dmax < 1e-6, f"block corners of the structure differ from the npz by {dmax}"
    curves = {(int(a), int(b)): o["poly"][o["off"][i]:o["off"][i + 1]] for i, (a, b) in enumerate(zip(o["ea"], o["eb"]))}

    def get(u, v):
        a, b = int(v2[u]), int(v2[v])
        c = curves.get((min(a, b), max(a, b)))
        if c is None:
            return None
        return c if a < b else c[::-1]
    return o["out_points"][v2], get


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    run, outp = Path(argv[0]), Path(argv[1])
    mesh_path = Path(argv[2]) if len(argv) > 2 else run / "blade" / "mesh_b6.vtk"
    optfile = argv[3] if len(argv) > 3 else None
    bd = run / "blade"
    d, q = es.build(bd / "blocks_b3.vtk", tet_vtk=None, params_json=run / "params.json", verbose=False)
    # --- edges from B4
    P, H, B, f2h = tfi.load_blocks(str(bd / "blocks_b3.vtk"))
    lat, _ = tfi.lattices(P, H, B, f2h, verbose=False)
    chains = sorted(be.edge_chains(lat))
    e4 = np.load(bd / "edges_b4.npz", allow_pickle=True)
    off, poly, ids = e4["offset"], e4["polyline"], e4["edge_ids"]
    b4 = {}
    for i in range(len(off) - 1):
        n = ids[i][ids[i] >= 0]
        b4[(int(min(n[0], n[-1])), int(max(n[0], n[-1])), len(n))] = (n, poly[off[i]:off[i + 1]])
    pl, ctrl, po, miss, fit_err = [], [], [0], 0, 0.0
    if optfile:
        d_vert0 = d["vertices"].copy()
        overt, oget = opt_edges(optfile, d)
        d["vertices"] = overt
    for ci, ch in enumerate(chains):
        key = (min(ch[0], ch[-1]), max(ch[0], ch[-1]), len(ch))
        got = b4.get(key)
        pts = P[list(ch)]
        if optfile:
            u, v = (int(x) for x in d["edges"][2 * ci])
            assert np.linalg.norm(d_vert0[u] - P[ch[0]]) < 1e-6 and np.linalg.norm(d_vert0[v] - P[ch[-1]]) < 1e-6
            c = oget(u, v)
            if c is None:
                miss += 1
                poly_c = overt[[u, v]]
            else:
                poly_c = c
                assert np.linalg.norm(poly_c[0] - overt[u]) < 1e-6 and np.linalg.norm(poly_c[-1] - overt[v]) < 1e-6
        elif got is None:
            miss += 1
            poly_c = pts
        else:
            n, pc = got
            poly_c = pc if (n[0] == ch[0]) else pc[::-1]
            assert np.linalg.norm(poly_c[0] - P[ch[0]]) < 1e-6 and np.linalg.norm(poly_c[-1] - P[ch[-1]]) < 1e-6
        B1, B2, _m = be.fit_cubic_bezier(poly_c[0], poly_c[-1], poly_c)
        cur = be.bezier_points(poly_c[0], B1, B2, poly_c[-1], 200)
        fit_err = max(fit_err, be.max_dist_to_curve(poly_c, cur))
        for fwd in (True, False):
            q_ = poly_c if fwd else poly_c[::-1]
            ctrl.append([B1, B2] if fwd else [B2, B1])
            pl.append(q_)
            po.append(po[-1] + len(q_))
    assert len(ctrl) == len(d["edges"])
    d["edge_ctrl"] = np.asarray(ctrl, float)
    d["edge_polyline"] = np.concatenate(pl)
    d["edge_polyline_offset"] = np.asarray(po, np.int64)
    # --- surface of the new domain
    import meshio
    m = meshio.read(str(mesh_path))
    hi = [i for i, c in enumerate(m.cells) if c.type == "hexahedron"][0]
    qi = [i for i, c in enumerate(m.cells) if c.type == "quad"][0]
    X, Hx, Q = m.points, m.cells[hi].data, m.cells[qi].data
    pat = np.asarray(m.cell_data["patch"][qi]).ravel().astype(int)
    FACES = np.array([(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)])
    fk = {}
    for ci, f in enumerate(Hx[:, FACES].reshape(-1, 4).tolist()):
        fk.setdefault(tuple(sorted(f)), ci // 6)
    cen = X[Hx].mean(1)
    cid = np.array([fk[tuple(sorted(r))] for r in Q.tolist()])
    n = np.cross(X[Q[:, 2]] - X[Q[:, 0]], X[Q[:, 3]] - X[Q[:, 1]])
    flip = (n * (X[Q].mean(1) - cen[cid])).sum(1) < 0
    Q = np.where(flip[:, None], Q[:, ::-1], Q)
    T = np.concatenate([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]])
    lab = np.array([PATCH_TO_LABEL[int(p)] for p in pat])
    L = np.concatenate([lab, lab])
    used, inv = np.unique(T, return_inverse=True)
    d["surface_points"], d["surface_tris"], d["surface_tri_label"] = X[used], inv.reshape(-1, 3).astype(np.int64), L
    d["surface_label_ids"] = np.array(sorted(LABEL_NAMES), np.int64)
    d["surface_label_names"] = np.array([LABEL_NAMES[k] for k in sorted(LABEL_NAMES)])
    d["n_core_blocks"] = np.int64(json.loads((bd / "b3_ring.json").read_text())["core_blocks"])
    prov = json.loads(str(d["provenance"]))
    prov.update({"exporter": "hexdp blade_ring.npz_export", "edges": ("block_opt result: fine-node polylines of the optimised edges" if optfile else "blade/edges_b4.npz (pre-Winslow, exact geometry)"),
                 "surface": "boundary quads of mesh_b6.vtk, outward triangles", "edge_fit_err_max": fit_err,
                 "edges_without_b4": miss})
    d["provenance"] = json.dumps(prov)
    n_ring = len(d["blocks"]) - int(d["n_core_blocks"])
    d["strategy"] = np.array("tistos_keepbl_blade")
    d["topology"] = np.array(f"keepbl_core{int(d['n_core_blocks'])}_ogrid_ring{n_ring}")
    es.write(str(outp), d)
    # orientation check: signed volume of the closed surface
    S = d["surface_points"][d["surface_tris"]]
    vol = np.einsum("ij,ij->i", S[:, 0], np.cross(S[:, 1], S[:, 2])).sum() / 6
    print(json.dumps({"surface_tris": len(T), "signed_volume": vol, "edge_fit_err_max": fit_err, "edges_without_b4": miss}))


if __name__ == "__main__":
    main()
