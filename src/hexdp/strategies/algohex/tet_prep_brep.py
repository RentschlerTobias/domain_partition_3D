"""AlgoHex input from a closed BREP solid with patch roles (generic tet_prep, TASKS B5).

Counterpart of tet_prep_v5 (tistos dtOO entity ids) and tet_prep_named (physical groups of a .msh) for the
geometry-only passages: the solid (STEP / BREP) is imported with gmsh's OpenCASCADE kernel, every face gets its
role (``brep_roles``: roles file or inferred from the geometry), the volume is meshed with tets, and the feature
curves come from the BREP edges:

* edges between faces of different roles (the exact curves, not a dihedral search),
* edges between two faces of one role whose normals jump by more than --sharp degrees (blade trailing / leading
  edge, sharp corners), kept only when closed or anchored at both ends on a role boundary.

Output: AlgoHex VTK (vertex / line / triangle / tetra cells, int ``color`` per cell = role label), labels.txt.

usage: tet_prep_brep.py <brep|step> <out_dir> [--roles roles.json] [--h-rel 0.04] [--sharp 40]
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np

from hexdp.strategies.algohex import brep_roles as br
from hexdp.strategies.algohex import tet_prep_v1 as tp
from hexdp.strategies.algohex import tet_prep_v2 as v2
from hexdp.strategies.algohex.tet_prep_named import anchored_chains, curve_corners
from hexdp.strategies.algohex.tet_prep import feature_vertices


def _tri_normals(P, T):
    n = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
    return n / np.maximum(np.linalg.norm(n, axis=1), 1e-300)[:, None]


def collect_surfaces(gmsh):
    """{tag: (P, T)} per BREP face (own node numbering)"""
    out = {}
    for _, s in gmsh.model.getEntities(2):
        et, _, en = gmsh.model.mesh.getElements(2, s)
        tri = [np.asarray(n, np.int64).reshape(-1, 3) for t, n in zip(et, en) if t == 2]
        if not tri:
            continue
        ids = np.vstack(tri)
        nt, nc, _ = gmsh.model.mesh.getNodes(2, s, includeBoundary=True)
        coord = np.asarray(nc, float).reshape(-1, 3)
        loc = {int(t): i for i, t in enumerate(nt)}
        out[s] = (coord, np.vectorize(loc.get)(ids))
    return out


def curve_info(gmsh, surf, sharp_deg):
    """per BREP curve: (tag, [node pairs], adjacent faces, max normal jump in deg)"""
    res = []
    for _, c in gmsh.model.getEntities(1):
        adj, _ = gmsh.model.getAdjacencies(1, c)
        et, _, en = gmsh.model.mesh.getElements(1, c)
        seg = [tuple(int(x) for x in r) for t, n in zip(et, en) if t == 1 for r in np.asarray(n, np.int64).reshape(-1, 2)]
        res.append((c, seg, [int(a) for a in adj]))
    return res


def edge_angles(gmsh, P_all, tri_surf, curves):
    """max angle between the normals of the two faces (as lines) along each BREP curve, from the surface mesh:
    {curve tag: angle}; faces are given by their triangles in the global numbering"""
    e2t = collections.defaultdict(list)
    for s, T in tri_surf.items():
        N = _tri_normals(P_all, T)
        for t, nrm in zip(T, N):
            for a in range(3):
                e2t[(s, tuple(sorted((int(t[a]), int(t[(a + 1) % 3])))))].append(nrm)
    out = {}
    for c, seg, adj in curves:
        if len(adj) != 2 or adj[0] == adj[1]:
            out[c] = 0.0 if len(adj) < 2 or adj[0] == adj[1] else 180.0
            continue
        ang = 0.0
        for e in seg:
            k = tuple(sorted(e))
            n0, n1 = e2t.get((adj[0], k)), e2t.get((adj[1], k))
            if n0 and n1:
                d = abs(float(np.clip(n0[0] @ n1[0], -1, 1)))
                ang = max(ang, float(np.degrees(np.arccos(d))))
        out[c] = ang
    return out


def build(brep, out_dir, roles_file=None, h_rel=0.04, sharp=40.0, corner=45.0, h=None, axis=None,
          curv=16, h_min_rel=0.1, algo3d=1, verbose=True):
    import gmsh
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    gmsh.initialize(interruptible=False)
    gmsh.option.setNumber("General.Terminal", 1 if verbose else 0)
    try:
        gmsh.model.add("passage")
        gmsh.model.occ.importShapes(str(brep))
        gmsh.model.occ.synchronize()
        vols = gmsh.model.getEntities(3)
        if len(vols) != 1:
            raise SystemExit(f"[brep] expected one solid, found {len(vols)}")
        lo = np.array(gmsh.model.getBoundingBox(-1, -1)[:3]); hi = np.array(gmsh.model.getBoundingBox(-1, -1)[3:])
        diag = float(np.linalg.norm(hi - lo))
        h = h or h_rel * diag
        gmsh.option.setNumber("Mesh.MeshSizeMax", h)
        gmsh.option.setNumber("Mesh.MeshSizeMin", h * h_min_rel)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", curv)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 1)
        gmsh.option.setNumber("Mesh.Algorithm3D", algo3d)
        gmsh.option.setNumber("Mesh.Optimize", 1)
        gmsh.model.mesh.generate(2)
        surf = collect_surfaces(gmsh)
        curves = curve_info(gmsh, surf, sharp)
        # global numbering (boundary mesh) for the role inference
        roles, info = None, {}
        rd = br.load_roles_file(roles_file) if roles_file else {}
        if rd.get("faces"):
            roles, _ = br.from_file(roles_file, surf, h)
        if roles is None:
            ang0 = {}
            # face adjacencies through curves, smooth = normals continuous (< 20 deg)
            ntag, ncoord, _ = gmsh.model.mesh.getNodes()
            Pg = np.asarray(ncoord, float).reshape(-1, 3)
            loc = {int(t): i for i, t in enumerate(ntag)}
            tri_g = {}
            for s in surf:
                et, _, en = gmsh.model.mesh.getElements(2, s)
                tri_g[s] = np.vectorize(loc.get)(np.vstack([np.asarray(n, np.int64).reshape(-1, 3)
                                                           for t, n in zip(et, en) if t == 2]))
            curves_g = [(c, [(loc[a], loc[b]) for a, b in seg], adj) for c, seg, adj in curves]
            ang0 = edge_angles(gmsh, Pg, tri_g, curves_g)
            edges = [(adj[0], adj[1], ang0[c] < 20.0) for c, seg, adj in curves if len(adj) == 2 and adj[0] != adj[1]]
            roles, info = br.infer(surf, edges, h, axis or rd.get("axis"), rd.get("nBlades"))
            need = {"hub", "shroud", "inlet", "outlet", "periodic_a", "periodic_b", "blade"} - set(roles.values())
            if need:
                raise SystemExit(f"[brep] role inference found no face for {sorted(need)}: give per-face roles "
                                 "(roles file 'faces') for this geometry")
            missing = [t for t in surf if t not in roles]
            if missing:
                raise SystemExit(f"[brep] faces without a role: {missing}")
        else:
            info = {"roles": "from file"}
        tally = collections.Counter(roles.values())
        print(f"[brep] roles {dict(tally)} {info}", flush=True)
        extra = {}
        lab = {t: br.label_of(r, extra) for t, r in roles.items()}
        gmsh.model.mesh.generate(3)
        ntag, ncoord, _ = gmsh.model.mesh.getNodes()
        P = np.asarray(ncoord, float).reshape(-1, 3)
        idx = {int(t): i for i, t in enumerate(ntag)}
        tets = []
        et, _, en = gmsh.model.mesh.getElements(3)
        for t, nd in zip(et, en):
            if t == 4:
                tets += [[idx[int(x)] for x in r] for r in np.asarray(nd, np.int64).reshape(-1, 4)]
        tets = np.asarray(tets)
        v = np.einsum("ij,ij->i", np.cross(P[tets[:, 1]] - P[tets[:, 0]], P[tets[:, 2]] - P[tets[:, 0]]),
                      P[tets[:, 3]] - P[tets[:, 0]])
        tets[v < 0] = tets[v < 0][:, [0, 2, 1, 3]]
        v = np.abs(v)
        btris, ids, tri_g = [], [], {}
        for s in surf:
            et2, _, en2 = gmsh.model.mesh.getElements(2, s)
            for t, nd in zip(et2, en2):
                if t == 2:
                    T = np.vectorize(idx.get)(np.asarray(nd, np.int64).reshape(-1, 3))
                    tri_g[s] = T
        # orient the boundary outward from the single tet that owns each face
        owner = {}
        for ti, tt in enumerate(tets):
            for f in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
                owner[frozenset(int(tt[i]) for i in f)] = ti
        flipped = 0
        for s, T in tri_g.items():
            for t in T:
                ti = owner[frozenset(int(x) for x in t)]
                nrm = np.cross(P[t[1]] - P[t[0]], P[t[2]] - P[t[0]])
                if nrm @ (P[t].mean(0) - P[tets[ti]].mean(0)) < 0:
                    t = t[::-1]; flipped += 1
                btris.append([int(x) for x in t]); ids.append(lab[s])
        ids = np.asarray(ids)
        hist = tp.check_manifold([tuple(t) for t in btris])
        if set(hist) - {2}:
            raise SystemExit(f"[brep] boundary not a closed 2-manifold: {dict(hist)}")
        # feature curves: BREP edges between roles, and sharp edges inside one role
        ang = edge_angles(gmsh, P, tri_g, [(c, [(idx[a], idx[b]) for a, b in seg], adj) for c, seg, adj in curves])
        feat, sh = set(), set()
        for c, seg, adj in curves:
            e = [tuple(sorted((idx[a], idx[b]))) for a, b in seg]
            rr = {roles[a] for a in adj if a in roles}
            if len(rr) > 1:
                feat.update(e)
            elif ang[c] > sharp:
                sh.update(e)
        sh = anchored_chains(sorted(sh), sorted(feat))
        feat = sorted(feat | set(sh))
        fverts = sorted(set(feature_vertices(feat)) | set(curve_corners(P, feat, corner)))
        with open(out / "labels.txt", "w") as f:
            for r, l in sorted({**{r: br.label_of(r, extra) for r in tally}}.items(), key=lambda x: x[1]):
                f.write(f"{l} {r} ({int((ids == l).sum())} tris)\n")
        tp.write_algohex_vtk_analytic(P, tets, btris, ids, feat, fverts, out / "tet.vtk")
        stats = {"tets": int(len(tets)), "points": int(len(P)), "h": h, "min_tet_volume": float(v.min()),
                 "feature_edges": len(feat), "sharp_edges": len(sh), "feature_vertices": len(fverts),
                 "roles": dict(tally), "info": info, "diag": diag, "tfi_h": round(0.03 * diag, 6), "boundary_tris": len(btris), "flipped": flipped}
        json.dump(stats, open(out / "tet_prep_brep.json", "w"), indent=1)
        return stats
    finally:
        gmsh.finalize()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("brep")
    ap.add_argument("out_dir")
    ap.add_argument("--out", default="tet.vtk")      # name kept for the plugin's command line; always tet.vtk
    ap.add_argument("--roles", default=None)
    ap.add_argument("--h-rel", type=float, default=0.04, help="element size as a fraction of the bbox diagonal")
    ap.add_argument("--h", type=float, default=None)
    ap.add_argument("--sharp", type=float, default=40.0)
    ap.add_argument("--corner", type=float, default=45.0)
    ap.add_argument("--axis", default=None, help="machine axis x|y|z (default: detected)")
    a = ap.parse_args(argv)
    axis = br.AXES[a.axis] if a.axis else None
    build(a.brep, a.out_dir, a.roles, a.h_rel, a.sharp, a.corner, a.h, axis)
    if a.out != "tet.vtk":
        (Path(a.out_dir) / "tet.vtk").rename(Path(a.out_dir) / a.out)


if __name__ == "__main__":
    main()
