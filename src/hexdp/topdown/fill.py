"""CAD association and fill of a top-down Blocking (needs pythonOCC via hexdp.topdown.cad.OccCAD).

associate(bl, cad)   boundary faces -> nearest CAD face (majority of samples); boundary edges and vertices from
                     the faces around them: 1 face -> on that surface, 2 -> on the CAD edge between them,
                     >= 3 -> on the CAD vertex they share. Associations set by hand (bl.*assoc) are kept.
relax(bl, cad)       moves the vertices to their CAD entity and smooths the free ones (coarse Laplace with the
                     associated vertices sliding on their entity), so splits and O-grids follow the geometry.
fill(bl, cad, h)     fine grids: edges on CAD curves / surfaces / straight, faces by Coons + projection onto their
                     surface, blocks by 3D TFI -> BlockStructure with grids.
"""

from __future__ import annotations

import collections

import numpy as np

from hexdp.core.blockstructure import FACE_CORNERS, OFF, PARALLEL
from hexdp.ops.bstruct import coons2, tfi3_full


# ---------------------------------------------------------------------------------------------- association
def _face_samples(bl, k, n=4):
    """n x n points on the bilinear patch of boundary face k"""
    b, a, s = bl.faces()[k][0]
    c8 = bl.blocks[b]
    q = [c8[i] for i in FACE_CORNERS[(a, s)]]
    P = np.array([bl.pos(v) for v in q])
    u = np.linspace(0.15, 0.85, n)
    U, V = np.meshgrid(u, u, indexing="ij")
    U, V = U.ravel()[:, None], V.ravel()[:, None]
    return (1 - U) * (1 - V) * P[0] + U * (1 - V) * P[1] + U * V * P[2] + (1 - U) * V * P[3]


def best_face(bl, cad, k, faces=None) -> int:
    """CAD face for boundary face k: small distance of its samples AND a normal parallel to the block face's
    (a block face near the rim of a hole is closer to the hole wall than to its own plane in places)"""
    faces = faces or bl.faces()
    b, a, s = faces[k][0]
    c8 = bl.blocks[b]
    P = np.array([bl.pos(c8[i]) for i in FACE_CORNERS[(a, s)]])
    n_blk = np.cross(P[2] - P[0], P[3] - P[1])
    size = float(np.linalg.norm(P[2] - P[0]) + np.linalg.norm(P[3] - P[1])) / 2 or 1.0
    n_blk = n_blk / (np.linalg.norm(n_blk) + 1e-300)
    Q = _face_samples(bl, k)
    centre = P.mean(0)
    best, best_f = np.inf, None
    for f in cad.candidate_faces(Q):
        d = float(np.mean(np.linalg.norm(cad.project_face(f, Q) - Q, axis=1)))
        cos = abs(float(np.dot(cad.face_normal(f, centre), n_blk)))
        score = d / size + (1.0 - cos)
        if score < best:
            best, best_f = score, f
    return int(best_f)


def associate(bl, cad, keep: bool = True) -> dict:
    """Automatic association of the boundary (see module doc). Returns counts per kind."""
    faces = bl.faces()
    bnd = [k for k, v in faces.items() if len(v) == 1]
    for k in bnd:
        if keep and k in bl.fassoc:
            continue
        bl.fassoc[k] = best_face(bl, cad, k, faces)
    # boundary edges: the surfaces of the boundary faces at the edge
    e_surf = collections.defaultdict(set)
    v_surf = collections.defaultdict(set)
    for k in bnd:
        q = list(k)
        b, a, s = faces[k][0]
        c8 = bl.blocks[b]
        cyc = [c8[i] for i in FACE_CORNERS[(a, s)]]
        for i in range(4):
            e_surf[frozenset((cyc[i], cyc[(i + 1) % 4]))].add(bl.fassoc[k])
        for v in q:
            v_surf[v].add(bl.fassoc[k])
    n_curve = n_esurf = 0
    for e, fs in e_surf.items():
        if keep and e in bl.eassoc:
            continue
        if len(fs) == 1:
            bl.eassoc[e] = ("surface", next(iter(fs)))
            n_esurf += 1
            continue
        a, b = sorted(e)
        mid = 0.5 * (bl.pos(a) + bl.pos(b))
        cands = [c for f1 in fs for f2 in fs if f1 < f2 for c in cad.edges_between(f1, f2)]
        if cands:
            d = [np.linalg.norm(cad.project_edge(c, [mid])[0] - mid) for c in cands]
            bl.eassoc[e] = ("curve", int(cands[int(np.argmin(d))]))
            n_curve += 1
        else:                                    # faces that meet nowhere: the edge crosses a smooth region
            bl.eassoc[e] = ("surface", min(fs))
            n_esurf += 1
    n_pt = n_vc = n_vs = 0
    for v, fs in v_surf.items():
        if keep and v in bl.vassoc:
            continue
        p = bl.pos(v)
        if len(fs) >= 3:
            vs = cad.verts_of_faces(fs)
            if vs:
                d = np.linalg.norm(cad.vert_xyz[vs] - p, axis=1)
                bl.vassoc[v] = ("point", int(vs[int(np.argmin(d))]))
                n_pt += 1
                continue
        curves = sorted({a[1] for e, a in bl.eassoc.items() if v in e and a[0] == "curve"})
        if len(fs) >= 2 and curves:
            d = [np.linalg.norm(cad.project_edge(c, [p])[0] - p) for c in curves]
            bl.vassoc[v] = ("curve", int(curves[int(np.argmin(d))]))
            n_vc += 1
        else:
            bl.vassoc[v] = ("surface", min(fs))
            n_vs += 1
    bl._record("associate", keep=keep)
    return {"faces": len(bnd), "edges_on_curves": n_curve, "edges_on_surfaces": n_esurf,
            "vertices_on_points": n_pt, "vertices_on_curves": n_vc, "vertices_on_surfaces": n_vs}


def snap(cad, assoc, P) -> np.ndarray:
    kind, i = assoc
    P = np.atleast_2d(P)
    if kind == "point":
        return np.repeat(cad.vert_xyz[i][None], len(P), 0)
    if kind == "curve":
        return cad.project_edge(i, P)
    return cad.project_face(i, P)


def relax(bl, cad, iterations: int = 0, weight: float = 0.5) -> None:
    """Associated vertices onto their CAD entity; all vertices then Laplace-smoothed over the block edges
    (associated ones re-projected after every step, CAD points fixed)."""
    X = np.asarray(bl.X, float)
    for v, a in bl.vassoc.items():
        X[v] = snap(cad, a, X[v])[0]
    nb = collections.defaultdict(set)
    for e in bl.edges():
        a, b = tuple(e)
        nb[a].add(b); nb[b].add(a)
    move = [v for v in range(len(X)) if bl.vassoc.get(v, ("", 0))[0] != "point" and nb[v]]
    for _ in range(iterations):
        Y = X.copy()
        for v in move:
            Y[v] = (1 - weight) * X[v] + weight * X[list(nb[v])].mean(0)
        for v in move:
            if v in bl.vassoc:
                Y[v] = snap(cad, bl.vassoc[v], Y[v])[0]
        X = Y
    bl.X = X.tolist()
    bl._record("relax", iterations=iterations, weight=weight)


# ---------------------------------------------------------------------------------------------- fill
def sheet_counts(bl, h: float) -> dict:
    """cell count per edge: given counts win (per sheet), else ceil(max edge length / h) over the sheet"""
    out, done = {}, set()
    for e in bl.edges():
        if e in done:
            continue
        sh = bl.sheet(e)["edges"]
        given = [bl.cells[k] for k in sh if k in bl.cells]
        if given:
            n = max(given)
        else:
            n = max(1, int(np.ceil(max(np.linalg.norm(bl.pos(a) - bl.pos(b)) for a, b in sh.values()) / h)))
        for k in sh:
            out[k] = n
        done |= set(sh)
    return out


def edge_points(bl, cad, a: int, b: int, n: int) -> np.ndarray:
    """n+1 points from vertex a to b along the edge's CAD curve / surface, or straight"""
    A, B = bl.pos(a), bl.pos(b)
    assoc = bl.eassoc.get(frozenset((a, b)))
    t = np.linspace(0, 1, n + 1)[:, None]
    if assoc and assoc[0] == "curve":
        s0, s1 = cad.curve_param(assoc[1], [A, B])
        L, closed = cad.curve_length(assoc[1])
        if closed and abs(s1 - s0) > L / 2:              # a closed curve: the short way, across the seam
            s1 = s1 - L if s1 > s0 else s1 + L
        P = cad.curve_points(assoc[1], np.mod(s0 + t[:, 0] * (s1 - s0), L) if closed else s0 + t[:, 0] * (s1 - s0))
        P[0], P[-1] = A, B
        return P
    P = A + t * (B - A)
    if assoc and assoc[0] == "surface":
        for _ in range(3):
            P = cad.project_face(assoc[1], P)
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
            if s[-1] > 0:
                P = np.c_[[np.interp(t[:, 0] * s[-1], s, P[:, k]) for k in range(3)]].T
        P[0], P[-1] = A, B
    return P


def _to_canonical(Fg, ids):
    """Fg (m+1, n+1, 3) with corner vertex ids ids[(i, j)] for i, j in {0, -1}: the flips / transpose that put
    the smallest id at [0, 0] and its smaller-id neighbour along axis 0. Returns (grid, undo function)."""
    corners = {(0, 0): ids[0, 0], (1, 0): ids[-1, 0], (0, 1): ids[0, -1], (1, 1): ids[-1, -1]}
    o = min(corners, key=corners.get)
    G = Fg[::-1] if o[0] else Fg
    G = G[:, ::-1] if o[1] else G
    c = {(i ^ o[0], j ^ o[1]): v for (i, j), v in corners.items()}
    tr = c[(0, 1)] < c[(1, 0)]
    G = G.transpose(1, 0, 2) if tr else G

    def undo(C):
        C = C.transpose(1, 0, 2) if tr else C
        C = C[:, ::-1] if o[1] else C
        return C[::-1] if o[0] else C
    return G, undo


def fill(bl, cad, h: float, raw: bool = False):
    """Fine grids of all blocks -> hexdp BlockStructure (grids, fine_points); raw=True: the point grids."""
    counts = sheet_counts(bl, h)
    cache, face_cache = {}, {}

    def edge(a, b, n):
        key = (min(a, b), max(a, b))
        if key not in cache:
            cache[key] = edge_points(bl, cad, key[0], key[1], n)
        P = cache[key]
        return P if a == key[0] else P[::-1]

    grids = []
    for c8 in bl.blocks:
        nn = [counts[frozenset((c8[i], c8[j]))] for i, j in (PARALLEL[0][0], PARALLEL[1][0], PARALLEL[2][0])]
        G = np.zeros((nn[0] + 1, nn[1] + 1, nn[2] + 1, 3))
        I = np.zeros((2, 2, 2), int)
        for n, o in enumerate(OFF):
            I[tuple(o)] = c8[n]
        for ax in range(3):                                   # 12 edges
            for i, j in PARALLEL[ax]:
                o = OFF[i]
                idx = [slice(None) if d == ax else (0 if o[d] == 0 else -1) for d in range(3)]
                G[tuple(idx)] = edge(c8[i], c8[j], nn[ax])
        for ax in range(3):                                   # 6 faces, each computed once (canonical order)
            for side in (0, 1):
                idx = [slice(None)] * 3
                idx[ax] = 0 if side == 0 else -1
                Fg = G[tuple(idx)]
                ids = I[tuple([slice(None)] * ax + [0 if side == 0 else 1])]
                k = frozenset(int(v) for v in ids.ravel())
                Gc, undo = _to_canonical(Fg, ids)
                if k not in face_cache:
                    S = coons2(Gc[0, :], Gc[-1, :], Gc[:, 0], Gc[:, -1])
                    if k in bl.fassoc and S.shape[0] > 2 and S.shape[1] > 2:
                        sh = S[1:-1, 1:-1].shape
                        S[1:-1, 1:-1] = cad.project_face(bl.fassoc[k], S[1:-1, 1:-1].reshape(-1, 3)).reshape(sh)
                    S[0, :], S[-1, :], S[:, 0], S[:, -1] = Gc[0, :], Gc[-1, :], Gc[:, 0], Gc[:, -1]
                    face_cache[k] = S
                G[tuple(idx)] = undo(face_cache[k])
        grids.append(tfi3_full(G))
    return grids if raw else structure_from_grids(grids)


def structure_from_grids(grids):
    """BlockStructure (with grids, fine_points) from per-block point grids; shared nodes merged by position."""
    from hexdp.core.blockstructure import grid_cells
    from hexdp.io.blocks_vtk import from_grids, merge_coincident, structured_grids

    P, H, bid, off = [], [], [], 0
    for b, X in enumerate(grids):
        ids = np.arange(X[..., 0].size).reshape(X.shape[:3]) + off
        P.append(X.reshape(-1, 3)); H.append(grid_cells(ids)); bid.append(np.full(len(H[-1]), b))
        off += X[..., 0].size
    P, H, _ = merge_coincident(np.vstack(P), np.vstack(H))
    G, _ = structured_grids(P, H, np.concatenate(bid))
    return from_grids(P, G)
