"""Two-sided distance between a hex mesh boundary and the CAD faces (plus the constructed planes of the sector).

Step 1 (pythonOCC): ``cad`` triangulates every CAD face (BRepMesh, linear deflection ``defl``) and writes the
triangles with the face index and role to an npz.
Step 2 (numpy/scipy): ``measure`` compares the boundary quads of a hex mesh (split into triangles) with them:
  mesh -> CAD: boundary nodes and quad centres to the nearest CAD triangle or constructed plane
               (symmetry planes of the sector, inlet / outlet planes at the far-field ends);
  CAD -> mesh: CAD triangle samples (subdivided to ``h_sample``) inside the sector to the nearest boundary triangle.
               Faces with role ``interface`` extend beyond the domain (full discs): their samples are kept only where
               they lie on the domain boundary (within ``tol_on`` of the meridional domain loop of the nearest phi).
Point-triangle distances are exact; candidates come from a KD tree of triangle centres of the subdivided triangles.
"""
from __future__ import annotations

import glob
import json
import math

import numpy as np


# ---------------------------------------------------------------- OCC part
def cad(step, roles_json, out_npz, defl=2e-4):
    from OCC.Core.BRep import BRep_Tool
    from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh
    from OCC.Core.TopLoc import TopLoc_Location
    from .meridional import read_faces
    faces = read_faces(step)
    role = {d["index"]: d["role"] for d in json.load(open(roles_json))["faces"]}
    V, T, F = [], [], []
    off = 0
    for i, f in enumerate(faces):
        BRepMesh_IncrementalMesh(f, defl, False, 0.2, False)
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation(f, loc)
        if tri is None:
            continue
        tr = loc.Transformation()
        P = np.array([tri.Node(k).Transformed(tr).Coord() for k in range(1, tri.NbNodes() + 1)])
        Tr = np.array([tri.Triangle(k).Get() for k in range(1, tri.NbTriangles() + 1)]) - 1
        V.append(P); T.append(Tr + off); F.append(np.full(len(Tr), i)); off += len(P)
    np.savez(out_npz, V=np.vstack(V), T=np.vstack(T), F=np.concatenate(F),
             roles=np.array([role.get(i, "") for i in range(len(faces))]))


# ---------------------------------------------------------------- geometry helpers
def subdivide(V, T, h):
    """split triangles (midpoints) until every edge is shorter than h; returns triangle corner arrays (n, 3, 3)"""
    A = V[T]
    out = []
    while len(A):
        e = np.max(np.linalg.norm(A - np.roll(A, 1, axis=1), axis=2), axis=1)
        ok = e <= h
        out.append(A[ok]); A = A[~ok]
        if not len(A):
            break
        a, b, c = A[:, 0], A[:, 1], A[:, 2]
        ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
        A = np.concatenate([np.stack(x, 1) for x in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))])
    return np.concatenate(out) if out else np.zeros((0, 3, 3))


def point_tri(p, A, B, C):
    """exact distance from points p (n,3) to triangles A, B, C (n,3 each); Ericson's region test, vectorised"""
    ab, ac, ap = B - A, C - A, p - A
    d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1)
    bp = p - B; d3, d4 = (ab * bp).sum(1), (ac * bp).sum(1)
    cp = p - C; d5, d6 = (ab * cp).sum(1), (ac * cp).sum(1)
    vc = d1 * d4 - d3 * d2; vb = d5 * d2 - d1 * d6; va = d3 * d6 - d5 * d4
    sd = lambda x: np.where(np.abs(x) < 1e-300, 1e-300, x)
    den = sd(va + vb + vc)
    X = A + ab * (vb / den)[:, None] + ac * (vc / den)[:, None]     # interior (default)
    done = np.zeros(len(p), bool)
    def put(mask, Y):
        m = mask & ~done
        X[m] = Y[m]; done[m] = True
    put((d1 <= 0) & (d2 <= 0), A)
    put((d3 >= 0) & (d4 <= d3), B)
    put((d6 >= 0) & (d5 <= d6), C)
    put((vc <= 0) & (d1 >= 0) & (d3 <= 0), A + ab * (d1 / sd(d1 - d3))[:, None])
    put((vb <= 0) & (d2 >= 0) & (d6 <= 0), A + ac * (d2 / sd(d2 - d6))[:, None])
    put((va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0), B + (C - B) * ((d4 - d3) / sd((d4 - d3) + (d5 - d6)))[:, None])
    return np.linalg.norm(p - X, axis=1)


def dist_to_tris(P, tris, k=16, chunk=20000):
    from scipy.spatial import cKDTree
    cen = tris.mean(1); tree = cKDTree(cen)
    out = np.empty(len(P))
    for s in range(0, len(P), chunk):
        p = P[s:s + chunk]
        _, idx = tree.query(p, k=min(k, len(cen)))
        best = np.full(len(p), np.inf)
        for j in range(idx.shape[1]):
            t = tris[idx[:, j]]
            best = np.minimum(best, point_tri(p, t[:, 0], t[:, 1], t[:, 2]))
        out[s:s + chunk] = best
    return out


def boundary_quads(hexes):
    """boundary quads (faces used by exactly one hex) of a hex cell array (n, 8) in VTK order"""
    fl = np.array([[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]])
    Fc = hexes[:, fl].reshape(-1, 4)
    key = np.sort(Fc, axis=1)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    return Fc[cnt[inv.ravel()] == 1]


# ---------------------------------------------------------------- measurement
def measure(points, hexes, cad_npz, domain_dir, sector=(0.0, 90.0), h_sample=0.02, tol_on=0.02):
    D = np.load(cad_npz)
    V, T, F, roles = D["V"], D["T"], D["F"], D["roles"]
    Q = boundary_quads(hexes)
    bt = np.concatenate([points[Q[:, [0, 1, 2]]], points[Q[:, [0, 2, 3]]]])
    bnodes = points[np.unique(Q)]; bcent = points[Q].mean(1)
    # ---- mesh -> CAD (+ planes)
    ctris = subdivide(V, T, 0.1)
    zf = V[np.unique(T[roles[F] == "far_field"])][:, 2]
    zmin, zmax = float(zf.min()), float(zf.max())
    def to_cad(P):
        d = dist_to_tris(P, ctris)
        p0, p1 = math.radians(sector[0]), math.radians(sector[1])
        n0 = np.array([-math.sin(p0), math.cos(p0), 0]); n1 = np.array([-math.sin(p1), math.cos(p1), 0])
        planes = [np.abs(P @ n0), np.abs(P @ n1), np.abs(P[:, 2] - zmin), np.abs(P[:, 2] - zmax)]
        return np.minimum(d, np.min(planes, axis=0))
    dn, dc = to_cad(bnodes), to_cad(bcent)
    # ---- CAD -> mesh
    # face of every sample triangle: subdivide per face to keep the role
    samples, srole = [], []
    for i in np.unique(F):
        St = subdivide(V, T[F == i], h_sample)
        P = np.unique(St.reshape(-1, 3).round(9), axis=0)
        samples.append(P); srole.append(np.full(len(P), roles[i]))
    P = np.vstack(samples); R = np.concatenate(srole)
    phi = np.degrees(np.arctan2(P[:, 1], P[:, 0]))
    keep = (phi >= sector[0] - 1e-6) & (phi <= sector[1] + 1e-6) & (np.hypot(P[:, 0], P[:, 1]) > 1e-9) | \
           (np.hypot(P[:, 0], P[:, 1]) <= 1e-9)
    # interface faces: only where they lie on the domain boundary
    doms = sorted(glob.glob(f"{domain_dir}/dom_*.json"))
    dphi = np.array([json.load(open(f))["phi"] for f in doms])
    loops = [np.vstack([np.asarray(s["pts"]) for L in json.load(open(f))["loops"] for s in L]) for f in doms]
    from scipy.spatial import cKDTree
    trees = [cKDTree(L) for L in loops]
    iface = keep & (R == "interface")
    for k in np.nonzero(iface)[0]:
        rz = np.array([math.hypot(P[k, 0], P[k, 1]), P[k, 2]])
        j = int(np.argmin(np.abs(dphi - phi[k])))
        if trees[j].query(rz)[0] > tol_on:
            keep[k] = False
    Pk = P[keep]
    dr = dist_to_tris(Pk, bt)
    per_role = {r: dict(max=float(dr[R[keep] == r].max()), p99=float(np.percentile(dr[R[keep] == r], 99)))
                for r in np.unique(R[keep])}
    i = int(np.argmax(dr))
    return dict(mesh_to_cad_nodes=float(dn.max()), mesh_to_cad_centres=float(dc.max()),
                mesh_to_cad_centres_p99=float(np.percentile(dc, 99)),
                cad_to_mesh=float(dr.max()), cad_to_mesh_p99=float(np.percentile(dr, 99)),
                cad_to_mesh_argmax=Pk[i].round(4).tolist(), cad_to_mesh_per_role=per_role,
                hausdorff=float(max(dn.max(), dc.max(), dr.max())), n_cad_samples=int(len(Pk)),
                n_boundary_quads=int(len(Q)))


def read_hex_mesh(path):
    """points, hexes (coincident points merged) of a hex mesh file readable by meshio (e.g. the sweep VTK)"""
    import meshio
    from hexdp.io.blocks_vtk import merge_coincident
    m = meshio.read(path)
    H = np.vstack([c.data for c in m.cells if c.type == "hexahedron"]).astype(np.int64)
    P, H, _ = merge_coincident(np.asarray(m.points, float), H)
    return P, H


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("cad"); a1.add_argument("--step", required=True); a1.add_argument("--roles", required=True)
    a1.add_argument("--out", required=True); a1.add_argument("--defl", type=float, default=2e-4)
    a2 = sub.add_parser("measure"); a2.add_argument("--mesh", required=True, help="hex mesh (VTK)")
    a2.add_argument("--cad", required=True); a2.add_argument("--domain", required=True)
    a2.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "cad":
        cad(a.step, a.roles, a.out, a.defl)
    else:
        r = measure(*read_hex_mesh(a.mesh), a.cad, a.domain)
        json.dump(r, open(a.out, "w"), indent=1)
        print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
