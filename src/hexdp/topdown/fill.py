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
    dc = np.array([cad.distance_to_face(f, centre) for f in range(len(cad.faces))])
    cands = [int(f) for f in np.flatnonzero(dc <= dc.min() + 0.5 * size)]
    for f in cands:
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
    # CAD points: each goes to its nearest block vertex only (two vertices on one point = a degenerate block)
    claim = {}
    for v, fs in v_surf.items():
        if (keep and v in bl.vassoc) or len(fs) < 3:
            continue
        vs = cad.verts_of_faces(fs)
        if vs:
            d = np.linalg.norm(cad.vert_xyz[vs] - bl.pos(v), axis=1)
            k = int(np.argmin(d))
            cp = int(vs[k])
            if cp not in claim or d[k] < claim[cp][1]:
                claim[cp] = (v, float(d[k]))
    owner = {v: cp for cp, (v, _) in claim.items()}
    taken = {a[1] for a in bl.vassoc.values() if a[0] == "point"}
    for v, fs in v_surf.items():
        if keep and v in bl.vassoc:
            continue
        p = bl.pos(v)
        if v in owner and owner[v] not in taken:
            bl.vassoc[v] = ("point", owner[v])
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


def project_faces(cad, fs, P) -> np.ndarray:
    """closest points on a face or on a set of faces (a composite surface)"""
    P = np.atleast_2d(np.asarray(P, float))
    if isinstance(fs, (int, np.integer)):
        return cad.project_face(int(fs), P)
    fs = list(fs)
    if len(fs) == 1:
        return cad.project_face(int(fs[0]), P)
    Q = np.stack([cad.project_face(int(f), P) for f in fs])
    k = np.argmin(np.linalg.norm(Q - P[None], axis=2), axis=0)
    return Q[k, np.arange(len(P))]


def snap(cad, assoc, P) -> np.ndarray:
    kind, i = assoc
    P = np.atleast_2d(P)
    if kind == "point":
        return np.repeat(cad.vert_xyz[i][None], len(P), 0)
    if kind == "curve":
        return cad.project_edge(i, P)
    return project_faces(cad, i, P)


def associate_classified(bl, cad) -> dict:
    """Association from the vertex classification bl.vfaces (the CAD faces each vertex was placed on):
    vertex on >= 3 faces -> their common CAD point, 2 -> the CAD curve between them, 1 -> that surface;
    edge -> the faces both ends share (2 -> curve, 1 -> surface); boundary face -> the face all 4 corners
    share, else the corner faces that fit it (a composite surface, by distance + normal)."""
    VF = {v: set(f) for v, f in bl.vfaces.items() if f}
    n = collections.Counter()
    for v, fs in VF.items():
        p = bl.pos(v)
        if len(fs) >= 3:
            vs = cad.verts_of_faces(fs)
            if vs:
                d = np.linalg.norm(cad.vert_xyz[vs] - p, axis=1)
                bl.vassoc[v] = ("point", int(vs[int(np.argmin(d))])); n["v_point"] += 1
                continue
        if len(fs) >= 2:
            cs = [c for a in fs for b in fs if a < b for c in cad.edges_between(a, b)]
            if cs:
                d = [np.linalg.norm(cad.project_edge(c, [p])[0] - p) for c in cs]
                bl.vassoc[v] = ("curve", int(cs[int(np.argmin(d))])); n["v_curve"] += 1
                continue
        bl.vassoc[v] = ("surface", tuple(sorted(fs))); n["v_surface"] += 1
    faces = bl.faces()
    bnd = [k for k, o in faces.items() if len(o) == 1]
    for k in bnd:
        sets = [VF.get(v, set()) for v in k]
        common = set.intersection(*sets) if all(sets) else set()
        if len(common) == 1:
            bl.fassoc[k] = int(next(iter(common))); n["f_single"] += 1
            continue
        cand = sorted(common or set().union(*sets))
        if not cand:
            cand = None
        bl.fassoc[k] = _fit_faces(bl, cad, k, faces, cand); n["f_fit"] += 1
    for e in bl.edges():
        a, b = tuple(e)
        common = VF.get(a, set()) & VF.get(b, set())
        if len(common) >= 2:
            mid = 0.5 * (bl.pos(a) + bl.pos(b))
            cs = [c for x in common for y in common if x < y for c in cad.edges_between(x, y)]
            if cs:
                d = [np.linalg.norm(cad.project_edge(c, [mid])[0] - mid) for c in cs]
                bl.eassoc[e] = ("curve", int(cs[int(np.argmin(d))])); n["e_curve"] += 1
                continue
        if len(common) >= 1:
            bl.eassoc[e] = ("surface", tuple(sorted(common))); n["e_surface"] += 1
            continue
        # on the boundary without common faces: the surface of a boundary face it lies on
        on = [bl.fassoc[k] for k in bnd if a in k and b in k]     # a and b are an edge, so never a diagonal
        if on:
            fs = on[0] if isinstance(on[0], tuple) else (on[0],)
            bl.eassoc[e] = ("surface", tuple(fs)); n["e_boundary"] += 1
    bl._record("associate_classified")
    return dict(n)


def _fit_faces(bl, cad, k, faces, cand):
    """faces among cand (all faces if None) that lie under block face k: per sample the nearest face with a
    normal that fits; one id, or a tuple for a composite surface"""
    b, a, s = faces[k][0]
    c8 = bl.blocks[b]
    P = np.array([bl.pos(c8[i]) for i in FACE_CORNERS[(a, s)]])
    n_blk = np.cross(P[2] - P[0], P[3] - P[1]); n_blk /= np.linalg.norm(n_blk) + 1e-300
    if cand is None:
        return best_face(bl, cad, k, faces)
    Q = _face_samples(bl, k)
    D = np.stack([np.linalg.norm(cad.project_face(f, Q) - Q, axis=1) for f in cand])
    cos = np.array([abs(float(np.dot(cad.face_normal(f, P.mean(0)), n_blk))) for f in cand])
    size = float(np.linalg.norm(P[2] - P[0]))
    score = D / size + (1 - cos)[:, None]
    win = sorted({cand[i] for i in np.argmin(score, axis=0)})
    return int(win[0]) if len(win) == 1 else tuple(int(f) for f in win)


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
def _cyl_ok(bl, vs) -> bool:
    """use cylindrical interpolation (about z) for an entity with these vertices: the blocking asks for it
    (meta frame 'cylindrical') and no vertex lies on the axis"""
    if bl.meta.get("frame") != "cylindrical":
        return False
    R = bl.meta.get("_rscale")
    if R is None:
        X = np.asarray(bl.X, float)
        R = bl.meta["_rscale"] = float(np.hypot(X[:, 0], X[:, 1]).max()) or 1.0
    return all(np.hypot(*bl.X[v][:2]) > 1e-6 * R for v in vs)


def to_cyl(P):
    """(..., 3) Cartesian -> (r, phi, z) with phi unwrapped along the flattened point order"""
    P = np.asarray(P, float)
    sh = P.shape
    Q = P.reshape(-1, 3)
    r = np.hypot(Q[:, 0], Q[:, 1])
    ph = np.unwrap(np.arctan2(Q[:, 1], Q[:, 0]))
    return np.stack([r, ph, Q[:, 2]], -1).reshape(sh)


def from_cyl(C):
    C = np.asarray(C, float)
    return np.stack([C[..., 0] * np.cos(C[..., 1]), C[..., 0] * np.sin(C[..., 1]), C[..., 2]], -1)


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
    f1 = _single(assoc[1]) if assoc and assoc[0] == "surface" else None
    if f1 is not None and _on_face(cad, f1, [A, B]):
        P = _uv_line(cad, f1, A, B, n)
        if P is not None:
            return P
    if _cyl_ok(bl, (a, b)):
        cA, cB = to_cyl(np.array([A, B]))
        P = from_cyl(cA + t * (cB - cA))
    else:
        P = A + t * (B - A)
    if assoc and assoc[0] == "surface":
        for _ in range(3):
            P = project_faces(cad, assoc[1], P)
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
            if s[-1] > 0:
                P = np.c_[[np.interp(t[:, 0] * s[-1], s, P[:, k]) for k in range(3)]].T
        P[0], P[-1] = A, B
    return P


def _on_face(cad, f, Q) -> bool:
    Q = np.asarray(Q, float)
    scale = float(np.ptp(Q, axis=0).max()) if len(Q) > 1 else 1.0
    return cad.face_uv_ok(f, Q, 1e-6 * (1.0 + scale) + 1e-3 * scale)


def _uv_line(cad, f, A, B, n, m: int = 8):
    """n+1 points from A to B on face f along the straight line in its (u, v) parameters, equally spaced in
    arc length (a geodesic-like curve that follows the surface instead of the projected 3D chord)"""
    uv = cad.face_uv(f, np.array([A, B]))
    t = np.linspace(0, 1, m * n + 1)[:, None]
    P = cad.face_eval(f, uv[0] + t * (uv[1] - uv[0]))
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    if not s[-1] > 0 or s[-1] > 3.0 * np.linalg.norm(B - A) + 1e-12:   # degenerate or a detour: not this way
        return None
    tt = np.interp(np.linspace(0, s[-1], n + 1), s, t[:, 0])[:, None]
    P = cad.face_eval(f, uv[0] + tt * (uv[1] - uv[0]))
    P[0], P[-1] = A, B
    return P


def _single(fs):
    """the face id of a single-face association (int or 1-tuple), else None"""
    if fs is None:
        return None
    if isinstance(fs, (int, np.integer)):
        return int(fs)
    fs = tuple(fs)
    return int(fs[0]) if len(fs) == 1 else None


def _uv_coons(cad, f, Gc):
    """interior of a face grid on CAD face f: Coons patch of its boundary in the face's (u, v) parameters,
    evaluated on the surface; None when the boundary is not on f"""
    loop = np.vstack([Gc[:, 0], Gc[-1, 1:], Gc[-2::-1, -1], Gc[0, -2:0:-1]])
    if not _on_face(cad, f, loop):
        return None
    U = cad.face_uv(f, loop)                               # unwrapped consistently along the loop
    nu, nv = Gc.shape[0] - 1, Gc.shape[1] - 1
    if np.abs(U[-1] - U[0]).max() > 0.25 * np.abs(U.max(0) - U.min(0)).max() + 1e-12:
        return None                                         # the loop winds around a periodic direction
    UV = np.empty(Gc.shape[:2] + (2,))
    k = 0
    UV[:, 0] = U[k:k + nu + 1]; k += nu + 1
    UV[-1, 1:] = U[k:k + nv]; k += nv
    UV[-2::-1, -1] = U[k:k + nu]; k += nu
    UV[0, -2:0:-1] = U[k:k + nv - 1]
    C = coons2(UV[0, :], UV[-1, :], UV[:, 0], UV[:, -1])
    return cad.face_eval(f, C.reshape(-1, 2)).reshape(Gc.shape)


def _cyl_grid(G):
    """cylindrical coordinates of a grid with phi made continuous (all phi within pi of the first corner)"""
    C = to_cyl(G.reshape(-1, 3)).reshape(G.shape)
    ref = C.reshape(-1, 3)[0, 1]
    C[..., 1] = ref + (C[..., 1] - ref + np.pi) % (2 * np.pi) - np.pi
    return C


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
                    fa = _single(bl.fassoc.get(k))
                    S = _uv_coons(cad, fa, Gc) if fa is not None and min(Gc.shape[:2]) > 2 else None
                    if S is None:                   # not on one CAD face: Coons in space (+ projection)
                        if _cyl_ok(bl, k):
                            Cc = _cyl_grid(Gc)
                            S = from_cyl(coons2(Cc[0, :], Cc[-1, :], Cc[:, 0], Cc[:, -1]))
                        else:
                            S = coons2(Gc[0, :], Gc[-1, :], Gc[:, 0], Gc[:, -1])
                        if k in bl.fassoc and S.shape[0] > 2 and S.shape[1] > 2:
                            sh = S[1:-1, 1:-1].shape
                            S[1:-1, 1:-1] = project_faces(cad, bl.fassoc[k], S[1:-1, 1:-1].reshape(-1, 3)).reshape(sh)
                    S[0, :], S[-1, :], S[:, 0], S[:, -1] = Gc[0, :], Gc[-1, :], Gc[:, 0], Gc[:, -1]
                    face_cache[k] = S
                G[tuple(idx)] = undo(face_cache[k])
        if _cyl_ok(bl, c8):
            grids.append(from_cyl(tfi3_full(_cyl_grid(G))))
            grids[-1][[0, -1]] = G[[0, -1]]; grids[-1][:, [0, -1]] = G[:, [0, -1]]; grids[-1][:, :, [0, -1]] = G[:, :, [0, -1]]
        else:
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
