"""Planar arrangement of tagged polylines and the face that contains a probe point (pure numpy).

Used to close a meridional fluid region from unconnected CAD sections: polylines are split at their mutual
intersections; an end point closer than ``tol`` to another polyline is snapped onto it (small CAD gaps / overshoots);
dangling pieces are pruned; faces are traced with a half-edge walk (face on the left). The region = the bounded face
whose outer cycle contains the probe, plus every component boundary lying directly inside it (holes).
"""
from __future__ import annotations

import numpy as np


def _seg_intersections(P, Q, tol):
    """intersections of polylines P and Q: list of (i, s, j, t) with segment indices and parameters in [0, 1]"""
    a, b = P[:-1], P[1:]; c, d = Q[:-1], Q[1:]
    lo1, hi1 = np.minimum(a, b) - tol, np.maximum(a, b) + tol
    lo2, hi2 = np.minimum(c, d) - tol, np.maximum(c, d) + tol
    ov = ((lo1[:, None, 0] <= hi2[None, :, 0]) & (lo2[None, :, 0] <= hi1[:, None, 0]) &
          (lo1[:, None, 1] <= hi2[None, :, 1]) & (lo2[None, :, 1] <= hi1[:, None, 1]))
    I, J = np.nonzero(ov)
    if not len(I):
        return []
    r, s = (b - a)[I], (d - c)[J]; w = c[J] - a[I]
    den = r[:, 0] * s[:, 1] - r[:, 1] * s[:, 0]
    ok = np.abs(den) > 1e-14
    t = np.where(ok, (w[:, 0] * s[:, 1] - w[:, 1] * s[:, 0]) / np.where(ok, den, 1), -1)
    u = np.where(ok, (w[:, 0] * r[:, 1] - w[:, 1] * r[:, 0]) / np.where(ok, den, 1), -1)
    hit = ok & (t >= -1e-12) & (t <= 1 + 1e-12) & (u >= -1e-12) & (u <= 1 + 1e-12)
    return [(int(i), float(np.clip(tt, 0, 1)), int(j), float(np.clip(uu, 0, 1)))
            for i, j, tt, uu in zip(I[hit], J[hit], t[hit], u[hit])]


def _closest(P, q):
    a, b = P[:-1], P[1:]; d = b - a; L2 = (d ** 2).sum(1) + 1e-300
    t = np.clip(((q - a) * d).sum(1) / L2, 0, 1); X = a + t[:, None] * d
    k = int(np.argmin(np.linalg.norm(X - q, axis=1)))
    return k, float(t[k]), X[k], float(np.linalg.norm(X[k] - q))


def arrange(polys, tol=5e-4):
    """polys: list of (tag, P (n x 2)). Returns nodes (m x 2) and edges: list of (u, v, pts, tag)."""
    polys = [(tag, np.asarray(P, float).copy()) for tag, P in polys]
    cuts = [[(0, 0.0), (len(P) - 2, 1.0)] for _, P in polys]          # (segment, parameter)
    bb = [(P.min(0) - tol, P.max(0) + tol) for _, P in polys]
    for i in range(len(polys)):
        for j in range(i + 1, len(polys)):
            if np.any(bb[i][0] > bb[j][1]) or np.any(bb[j][0] > bb[i][1]):
                continue
            for si, s, sj, t in _seg_intersections(polys[i][1], polys[j][1], 0.0):
                cuts[i].append((si, s)); cuts[j].append((sj, t))
    # snap free ends onto nearby polylines (gaps and overshoots below tol)
    for i, (_, P) in enumerate(polys):
        for end, seg_t in ((0, (0, 0.0)), (-1, (len(P) - 2, 1.0))):
            best = None
            for j, (_, Q) in enumerate(polys):
                if j == i or np.any(P[end] < bb[j][0]) or np.any(P[end] > bb[j][1]):
                    continue
                k, t, X, d = _closest(Q, P[end])
                if d < tol and (best is None or d < best[0]):
                    best = (d, j, k, t, X)
            if best is not None and best[0] > 0:
                d, j, k, t, X = best
                cuts[j].append((k, t))
                P[end] = X
    # points of all cuts -> nodes (merged within tol)
    pts, owner = [], []
    for i, (_, P) in enumerate(polys):
        for k, t in cuts[i]:
            pts.append(P[k] + t * (P[k + 1] - P[k])); owner.append((i, k, t))
    pts = np.array(pts)
    from scipy.spatial import cKDTree
    tree = cKDTree(pts); parent = list(range(len(pts)))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for a, b in tree.query_pairs(tol):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
    roots = sorted({find(x) for x in range(len(pts))})
    rid = {r: n for n, r in enumerate(roots)}
    nodes = np.array([pts[[x for x in range(len(pts)) if find(x) == r]].mean(0) for r in roots])
    node_of = [rid[find(x)] for x in range(len(pts))]
    edges = []
    base = 0
    for i, (tag, P) in enumerate(polys):
        n = len(cuts[i])
        order = sorted(range(n), key=lambda m: cuts[i][m][0] + cuts[i][m][1])
        prev = None
        for m in order:
            k, t = cuts[i][m]; u = node_of[base + m]; pos = k + t
            if prev is not None:
                pu, ppos = prev
                if pu != u:
                    idx = [q for q in range(int(np.floor(ppos)) + 1, int(np.ceil(pos))) if ppos + 1e-12 < q < pos - 1e-12]
                    X = np.vstack([nodes[pu], P[idx].reshape(-1, 2), nodes[u]])
                    edges.append((pu, u, X, tag))
            if prev is None or prev[0] != u:
                prev = (u, pos)
        base += n
    return nodes, edges


def prune(edges, nn):
    """remove dangling edges repeatedly"""
    edges = list(edges)
    while True:
        deg = np.zeros(nn, int)
        for u, v, _, _ in edges:
            deg[u] += 1; deg[v] += 1
        keep = [e for e in edges if deg[e[0]] > 1 and deg[e[1]] > 1 and e[0] != e[1] or (e[0] == e[1] and len(e[2]) > 3)]
        if len(keep) == len(edges):
            return keep
        edges = keep


def faces(nodes, edges):
    """half-edge walk; returns list of cycles: list of (edge index, forward?)"""
    out = {}
    for ei, (u, v, X, _) in enumerate(edges):
        d0 = X[1] - X[0]; d1 = X[-2] - X[-1]
        out.setdefault(u, []).append((np.arctan2(d0[1], d0[0]), ei, True))
        out.setdefault(v, []).append((np.arctan2(d1[1], d1[0]), ei, False))
    for k in out:
        out[k].sort()
    used = set(); cycles = []
    for ei in range(len(edges)):
        for fw in (True, False):
            if (ei, fw) in used:
                continue
            cyc = []; cur = (ei, fw)
            while cur not in used:
                used.add(cur); cyc.append(cur)
                e, f = cur; u, v = (edges[e][0], edges[e][1]) if f else (edges[e][1], edges[e][0])
                # at v: the twin (v -> u) direction; next = the outgoing edge just clockwise of it
                lst = out[v]
                idx = next(n for n, (_, e2, f2) in enumerate(lst) if e2 == e and f2 == (not f))
                _, e3, f3 = lst[(idx - 1) % len(lst)]
                cur = (e3, f3)
            cycles.append(cyc)
    return cycles


def cycle_pts(edges, cyc):
    P = [edges[e][2] if f else edges[e][2][::-1] for e, f in cyc]
    return np.vstack([p[:-1] for p in P])


def signed_area(P):
    return 0.5 * np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1])


def inside(P, q):
    x, y = P[:, 0], P[:, 1]; x2, y2 = np.roll(x, -1), np.roll(y, -1)
    c = ((y > q[1]) != (y2 > q[1])) & (q[0] < (x2 - x) * (q[1] - y) / np.where(y2 - y == 0, 1e-300, y2 - y) + x)
    return bool(np.sum(c) % 2)


def region(polys, probe, tol=5e-4):
    """loops of the face containing probe: [outer CCW, holes CW]; each loop = list of (tag, pts) pieces"""
    nodes, edges = arrange(polys, tol)
    edges = prune(edges, len(nodes))
    cyc = faces(nodes, edges)
    # connected components of the edge graph
    parent = list(range(len(nodes)))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for u, v, _, _ in edges:
        parent[find(u)] = find(v)
    comp = [find(edges[c[0][0]][0]) for c in cyc]
    P = [cycle_pts(edges, c) for c in cyc]
    A = [signed_area(p) for p in P]
    cand = [k for k in range(len(cyc)) if A[k] > 0 and inside(P[k], probe)]
    if not cand:
        raise RuntimeError("no bounded face contains the probe point")
    fo = min(cand, key=lambda k: A[k])
    used = [e for e, _ in cyc[fo]]
    if len(used) != len(set(used)):
        raise RuntimeError("the region boundary runs along both sides of an edge: the domain is not closed "
                           "(a gap larger than tol between two sections)")
    holes = []
    for k in range(len(cyc)):
        if A[k] >= 0 or comp[k] == comp[fo]:
            continue
        q = P[k][0]
        if not inside(P[fo], q):
            continue
        # not inside a smaller bounded face of another component
        if any(A[m] > 0 and A[m] < A[fo] and comp[m] not in (comp[k], comp[fo]) and inside(P[m], q)
               for m in range(len(cyc))):
            continue
        holes.append(k)
    loops = []
    for k in [fo] + holes:
        loops.append([(edges[e][3], edges[e][2] if f else edges[e][2][::-1]) for e, f in cyc[k]])
    return loops
