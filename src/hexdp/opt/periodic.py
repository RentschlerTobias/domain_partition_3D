"""Periodic face pairs of a block structure: the transform and the block-level correspondence.

A rotationally periodic passage has two boundary surfaces (roles periodic, two surface tags: periodic_a,
periodic_b) with periodic_a = R(periodic_b), R a rotation about the machine axis by the pitch. block_opt
couples the two sides (``hexdp.opt.dof``): every node, edge curve and grading on periodic_a is the rotated
image of its partner on periodic_b. That needs

  transform   ``detect_rotation``: axis (from the interface's transform, else the coordinate axis through
              the origin that fits best) and angle (1D search of the distance of R(b-side nodes) to the
              a-side surface, refined, snapped to 360/N degrees when within 1e-3 deg);
  topology    ``match_faces``: a quad-graph isomorphism between the block faces of the two sides (seeded at
              every face / dihedral alignment, propagated across shared block edges, consistent vertex map),
              the one with the smallest corner distance after rotation;
  divisions   every matched face pair must have the same fine dimensions in matched orientation, else
              node-exact coupling is impossible (the sides are non-conformal; a solver then needs AMI).

Nothing here depends on label numbers: the sides come from the 'periodic' interface of the structure or
from the face roles.
"""

from __future__ import annotations

import collections

import numpy as np

from hexdp.core.blockstructure import FACE_CORNERS


def rotation_matrix(axis, angle):
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)


def periodic_sides(bs):
    """(faces_a, faces_b) block face keys of the periodic pair, or None."""
    for itf in bs.interfaces:
        if itf.kind == "periodic" and itf.faces_a and itf.faces_b:
            return list(itf.faces_a), list(itf.faces_b)
    names = bs.meta.get("surface_names") or {}
    by_tag = collections.defaultdict(list)
    for key, fi in bs.face_info.items():
        if str(getattr(fi.role, "value", fi.role)) == "periodic":
            by_tag[fi.surface].append(key)
    if len(by_tag) != 2:
        return None
    ta, tb = sorted(by_tag, key=lambda t: str(names.get(t, t)))
    return by_tag[ta], by_tag[tb]


def _face_nodes(bs, key):
    b, ax, sd = bs.faces()[key][0]
    G = bs.grids[b]
    sl = [slice(None)] * 3
    sl[ax] = -1 if sd else 0
    return G[tuple(sl)]


def _side_tris(bs, keys):
    from hexdp.opt.dof import grid_tris
    P = bs.fine_points
    tris = [grid_tris(P[_face_nodes(bs, k)]) for k in keys]
    return tuple(np.concatenate([t[i] for t in tris]) for i in range(3))


def detect_rotation(bs, sides=None, axis=None, surface_a=None):
    """{'axis', 'angle' (rad, maps side b onto side a), 'residual' (max distance of R(b nodes) to the
    a surface), 'residual_rel'}. surface_a: optional (A, B, C) reference triangles of side a."""
    from scipy.optimize import minimize_scalar

    from hexdp.core.geometry import TriSurface
    fa, fb = sides or periodic_sides(bs)
    P = bs.fine_points
    Xb = P[np.unique(np.concatenate([_face_nodes(bs, k).ravel() for k in fb]))]
    Xb = Xb[:: max(1, len(Xb) // 1500)]
    ts = TriSurface(*(surface_a or _side_tris(bs, fa)), k=8)
    scale = float(np.ptp(P, axis=0).max())
    for itf in bs.interfaces:
        if itf.kind == "periodic" and itf.transform and axis is None:
            axis = itf.transform.get("rotation_axis")
    axes = [np.asarray(axis, float)] if axis is not None else [np.eye(3)[k] for k in (2, 0, 1)]

    def f(ang, ax):
        return float(np.mean(ts.project(Xb @ rotation_matrix(ax, ang).T)[1]))

    Xa = P[np.unique(np.concatenate([_face_nodes(bs, k).ravel() for k in fa]))]
    best = None
    for ax in axes:
        # start: the angle between the two sides' centroids about the axis (a scan if that fits badly)
        e1 = np.eye(3)[int(np.argmin(np.abs(ax)))]
        e1 = e1 - ax * (e1 @ ax)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(ax, e1)
        ang_of = lambda X: np.arctan2(X @ e2, X @ e1)                          # noqa: E731
        g0 = float(np.angle(np.exp(1j * (ang_of(Xa.mean(0)) - ang_of(Xb.mean(0))))))
        cand = [g0]
        if f(g0, ax) > 0.05 * scale:
            grid = np.radians(np.arange(-180.0, 180.0, 2.0))
            cand.append(float(grid[int(np.argmin([f(g, ax) for g in grid]))]))
        for c in cand:
            r = minimize_scalar(lambda x: f(x, ax), bounds=(c - np.radians(5.0), c + np.radians(5.0)),
                                method="bounded", options={"xatol": 1e-10})
            if best is None or r.fun < best[0]:
                best = (float(r.fun), ax, float(r.x))
        if best[0] < 1e-3 * scale:
            break                                   # this axis fits: no need to try the others
    _, ax, ang = best
    deg = np.degrees(ang)
    if abs(deg) > 1e-9:
        nb = round(360.0 / abs(deg))
        if nb >= 1 and abs(abs(deg) - 360.0 / nb) < 1e-3:              # within 1e-3 deg of 360/N
            ang = np.sign(ang) * 2 * np.pi / nb
    res = float(ts.project(Xb @ rotation_matrix(ax, ang).T)[1].max())
    return {"axis": [float(x) for x in ax], "angle": float(ang), "angle_deg": float(np.degrees(ang)),
            "residual": res, "residual_rel": res / scale}


def _cycle(bs, key):
    b, ax, sd = bs.faces()[key][0]
    return [int(bs.blocks[b][i]) for i in FACE_CORNERS[(ax, sd)]]


def match_faces(bs, R, sides=None):
    """Block-level correspondence side b -> side a under the rotation matrix R.
    Returns {'ok', 'vmap' {vertex b: vertex a}, 'fmap' {face b: face a}, 'corner_dist_max',
    'dims_ok', 'dims' [(face b dims, face a dims aligned)], 'reason'}."""
    fa, fb = sides or periodic_sides(bs)
    if len(fa) != len(fb):
        return {"ok": False, "reason": f"{len(fa)} block faces on side a, {len(fb)} on side b"}
    P = bs.points
    cyc_a = {k: _cycle(bs, k) for k in fa}
    cyc_b = {k: _cycle(bs, k) for k in fb}

    def edge_faces(cyc):
        out = collections.defaultdict(list)
        for k, c in cyc.items():
            for i in range(4):
                out[frozenset((c[i], c[(i + 1) % 4]))].append(k)
        return out
    ea, eb = edge_faces(cyc_a), edge_faces(cyc_b)

    def aligned(c, shift, flip):
        c = c[::-1] if flip else c
        return [c[(i + shift) % 4] for i in range(4)]

    def propagate(kb0, ka0, cyc0):
        vmap, fmap = {}, {kb0: ka0}
        stack = [(kb0, cyc0)]
        for v, w in zip(cyc_b[kb0], cyc0):
            vmap[v] = w
        while stack:
            kb, ca = stack.pop()
            cb = cyc_b[kb]
            for i in range(4):
                e_b = frozenset((cb[i], cb[(i + 1) % 4]))
                e_a = frozenset((ca[i], ca[(i + 1) % 4]))
                nb_b = [k for k in eb[e_b] if k != kb]
                nb_a = [k for k in ea.get(e_a, []) if k != fmap[kb]]
                if len(nb_b) != len(nb_a):
                    return None
                if not nb_b:
                    continue
                kb2, ka2 = nb_b[0], nb_a[0]
                # orientation of ka2 so that the shared edge corresponds
                c2b = cyc_b[kb2]
                found = None
                for shift in range(4):
                    for flip in (False, True):
                        c2a = aligned(cyc_a[ka2], shift, flip)
                        if all(vmap.get(v, w) == w for v, w in zip(c2b, c2a)) and \
                                {vmap.get(v) for v in c2b if v in vmap} <= set(c2a):
                            m = {v: w for v, w in zip(c2b, c2a)}
                            if m.get(cb[i]) == ca[i] and m.get(cb[(i + 1) % 4]) == ca[(i + 1) % 4]:
                                found = c2a
                                break
                    if found:
                        break
                if found is None:
                    return None
                if kb2 in fmap:
                    if fmap[kb2] != ka2:
                        return None
                    continue
                fmap[kb2] = ka2
                for v, w in zip(c2b, found):
                    if vmap.get(v, w) != w:
                        return None
                    vmap[v] = w
                stack.append((kb2, found))
        if len(fmap) != len(fb) or len(set(vmap.values())) != len(vmap):
            return None
        return vmap, fmap

    best = None
    kb0 = fb[0]
    for ka0 in fa:
        for shift in range(4):
            for flip in (False, True):
                r = propagate(kb0, ka0, aligned(cyc_a[ka0], shift, flip))
                if r is None:
                    continue
                vmap, fmap = r
                d = max(float(np.linalg.norm(P[v] @ R.T - P[w])) for v, w in vmap.items())
                if best is None or d < best[0]:
                    best = (d, vmap, fmap)
    if best is None:
        return {"ok": False, "reason": "no quad-graph isomorphism between the two sides"}
    d, vmap, fmap = best
    # fine dimensions along every matched block edge
    dims, ok = [], True
    for kb, ka in fmap.items():
        Gb, Ga = _face_nodes(bs, kb), _face_nodes(bs, ka)
        Fa = align_grid(bs, kb, ka, vmap, Gb.shape, Ga)
        dims.append((tuple(Gb.shape), None if Fa is None else tuple(Fa.shape), tuple(Ga.shape)))
        ok &= Fa is not None
    return {"ok": bool(ok), "vmap": vmap, "fmap": fmap, "corner_dist_max": d, "dims_ok": bool(ok),
            "dims": dims, "reason": "" if ok else "matched faces have different fine divisions"}


def align_grid(bs, kb, ka, vmap, shape_b, Ga):
    """The a-side fine id grid of face ka re-indexed like face kb (Ga[T] with T the dihedral transform
    taking kb's corner layout onto ka's under vmap), or None if the dimensions do not fit."""
    Gb = _face_nodes(bs, kb)
    vf = {int(f): v for v, f in enumerate(_vfine(bs))}
    corners_b = [vf[int(Gb[0, 0])], vf[int(Gb[-1, 0])], vf[int(Gb[-1, -1])], vf[int(Gb[0, -1])]]
    want = [vmap[c] for c in corners_b]
    for tr in (False, True):
        A = Ga.T if tr else Ga
        for fi in (False, True):
            B = A[::-1] if fi else A
            for fj in (False, True):
                C = B[:, ::-1] if fj else B
                cs = [vf.get(int(C[0, 0])), vf.get(int(C[-1, 0])), vf.get(int(C[-1, -1])), vf.get(int(C[0, -1]))]
                if cs == want:
                    return C if C.shape == tuple(shape_b) else None
    return None


def _vfine(bs):
    """fine node id of every coarse vertex."""
    out = np.empty(len(bs.points), np.int64)
    from hexdp.core.blockstructure import OFF
    for b, G in enumerate(bs.grids):
        n = np.array(G.shape) - 1
        for c, o in enumerate(OFF):
            out[bs.blocks[b][c]] = G[o[0] * n[0], o[1] * n[1], o[2] * n[2]]
    return out


def node_pairs(bs, match):
    """Fine node pairs (b ids, a ids) of all matched faces (unique by the b id), for a compatible match."""
    vb, va = [], []
    for kb, ka in match["fmap"].items():
        Gb = _face_nodes(bs, kb)
        Fa = align_grid(bs, kb, ka, match["vmap"], Gb.shape, _face_nodes(bs, ka))
        vb.append(Gb.ravel())
        va.append(Fa.ravel())
    vb, va = np.concatenate(vb), np.concatenate(va)
    _, i = np.unique(vb, return_index=True)
    return vb[i], va[i]


def mismatch(bs, match, R, points=None):
    """max |R x_b - x_a| over the matched fine nodes."""
    P = bs.fine_points if points is None else np.asarray(points)
    b, a = node_pairs(bs, match)
    return float(np.linalg.norm(P[b] @ R.T - P[a], axis=1).max())


def unify_divisions(bs, match, tol: float = 1e-8):
    """A copy of bs in which every pair of sheets crossed by a matched periodic edge pair has one cell
    count (the larger), so the two sides can be coupled node by node. Every block of a changed sheet is
    resampled along that axis in the index parameter (PCHIP, or a cubic spline when a block has two
    changed axes; both give two blocks the same nodes on a shared face, so the sheet stays conforming),
    the grading shape is kept.
    Returns (new bs, {sheet edge key: (old, new)} report)."""
    import copy

    from scipy.interpolate import CubicSpline
    from scipy.spatial import cKDTree

    from hexdp.core.blockstructure import PARALLEL
    from hexdp.io.blocks_vtk import from_grids
    sheets = bs.sheets()
    sheet_of = {e: i for i, s in enumerate(sheets) for e in s["edges"]}
    parent = list(range(len(sheets)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    vmap = match["vmap"]
    for kb in match["fmap"]:
        c = _cycle(bs, kb)
        for i in range(4):
            eb = frozenset((c[i], c[(i + 1) % 4]))
            ea = frozenset((vmap[c[i]], vmap[c[(i + 1) % 4]]))
            ra, rb = find(sheet_of[ea]), find(sheet_of[eb])
            if ra != rb:
                parent[rb] = ra

    def count(si):
        return bs.edge_cells[next(iter(sheets[si]["edges"]))]
    target = {}
    for si in range(len(sheets)):
        r = find(si)
        target[r] = max(target.get(r, 0), count(si))
    new_n = {si: target[find(si)] for si in range(len(sheets))}
    changed = {si: (count(si), new_n[si]) for si in range(len(sheets)) if new_n[si] != count(si)}
    if not changed:
        return bs, {}
    from scipy.interpolate import PchipInterpolator
    P = bs.fine_points
    axes_of = []
    for b in range(bs.n_blocks):
        c8 = bs.blocks[b]
        axes_of.append([ax for ax in range(3)
                        if sheet_of[frozenset((int(c8[PARALLEL[ax][0][0]]), int(c8[PARALLEL[ax][0][1]])))] in changed])
    # shape-preserving cubic (PCHIP: no overshoot, so a strongly curved or graded line cannot fold) when no
    # block has two changed axes (PCHIP is not linear: two resamplings in different orders would differ
    # on a shared face); else the cubic spline (linear in the data, so the order does not matter)
    interp = PchipInterpolator if max(len(a) for a in axes_of) <= 1 else CubicSpline
    blocks_X = []
    for b, G in enumerate(bs.grids):
        X = P[G]
        c8 = bs.blocks[b]
        for ax in axes_of[b]:
            n0, n1 = changed[sheet_of[frozenset((int(c8[PARALLEL[ax][0][0]]), int(c8[PARALLEL[ax][0][1]])))]]
            X = interp(np.linspace(0, 1, n0 + 1), X, axis=ax)(np.linspace(0, 1, n1 + 1))
        blocks_X.append(X)
    # weld: shared faces carry the same nodes up to rounding
    allp = np.concatenate([X.reshape(-1, 3) for X in blocks_X])
    scale = float(np.ptp(allp, axis=0).max())
    pairs = cKDTree(allp).query_pairs(tol * scale, output_type="ndarray")
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    g = sp.coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(allp), len(allp)))
    _, lab = connected_components(g, directed=False)
    _, first, inv = np.unique(lab, return_index=True, return_inverse=True)
    uniq = first
    Pn = allp[uniq]
    grids, o = [], 0
    for X in blocks_X:
        n = int(np.prod(X.shape[:3]))
        grids.append(inv[o:o + n].reshape(X.shape[:3]))
        o += n
    nbs = from_grids(Pn, grids)
    # coarse ids: by block and corner
    idm = {}
    for b in range(bs.n_blocks):
        for c in range(8):
            o_, n_ = int(bs.blocks[b][c]), int(nbs.blocks[b][c])
            if idm.setdefault(o_, n_) != n_:
                raise ValueError("unify_divisions: the coarse topology changed")
    mk = lambda key: frozenset(idm[int(v)] for v in key)  # noqa: E731
    nbs.face_info = {mk(k): v for k, v in bs.face_info.items()}
    nbs.interfaces = [copy.copy(i) for i in bs.interfaces]
    for i in nbs.interfaces:
        i.faces_a, i.faces_b = [mk(k) for k in i.faces_a], [mk(k) for k in i.faces_b]
    nbs.meta = {k: v for k, v in bs.meta.items() if k != "mesh_template"}
    nbs.meta["unified_divisions"] = {int(si): list(v) for si, v in changed.items()}
    # conformity check: the welded node count of a conforming structure
    n_expect = len(Pn)
    from hexdp.core.blockstructure import grid_cells
    H = np.vstack([grid_cells(G) for G in grids])
    faces = collections.Counter()
    for h in H[:, [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]].reshape(-1, 4):
        faces[frozenset(h.tolist())] += 1
    if max(faces.values()) > 2:
        raise ValueError("unify_divisions: non-manifold faces after the weld")
    return nbs, {"sheets": {int(si): list(v) for si, v in changed.items()}, "nodes": n_expect,
                 "boundary_quads": int(sum(1 for v in faces.values() if v == 1))}
