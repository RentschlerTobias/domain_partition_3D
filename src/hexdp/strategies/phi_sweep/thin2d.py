"""Thin walls in a meridional fluid region -> zero-thickness slits (the input model of the sweep layout), in 2D.

Input per phi: the closed region of ``meridional`` (loops of segments with roles). Generic rules, no labels:

* a hole loop (free body) is a thin wall when its mean thickness 2*A/P is below ``thin_ratio`` times its half
  perimeter -> its mid-curve becomes a free slit (diffuser rings);
* a maximal run of ``wall`` segments of the outer loop between two ``interface`` segments bounds, together with the
  straight chord between the two interface ends, the wall that separates this domain from the neighbouring
  component behind the interfaces (e.g. the shroud/mantle wall + the diffuser lip between the runner outlet and the
  guide-vane inlet). When that closed polygon is thin, the run is replaced by its mid-curve: the interfaces are
  extended to the mid-curve, the part of the mid-curve between them becomes boundary, and the part beyond an
  interface end (a free-standing lip) becomes an attached slit.

Mid-curve of a thin closed polygon: every point gets a partner = the nearest polygon point that is more than ``3 t``
away along the polygon (t = mean thickness). On the two sides the partner lies across the wall, far away along the
polygon; near a tip (flat cap or knife edge) it is close along the polygon (offset < 4 t). The two longest runs with
offset > 4 t are the two sides, the rest are the caps (ends). Mid-curve = midpoints of side A with their
closest points on side B, closed at both ends by the arc-length middle of the cap.

Output (legacy format of hexdp.strategies.sweep / cgrid):
  sections/sec_<phi>.json {"phi", "loops": [[{"face", "pts"}]], "slits": [{"face", "pts"}]}  (slit model)
  cgrid/walls/wall_<phi>.json {"phi", "walls": [{"pair", "closed", "pts"}]}                    (real walls)
  cgrid/walls.json {"components": [{"pair", "gap", "max_gap"}]}
Face tags of the sections: CAD face index; -1 axis, -2 inlet, -3 outlet, 100 + k slit k, 200 + k mid-curve
boundary of thin wall k. They are only used to check that every phi has the same section topology.
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np

CONSTRUCTED = {"axis": -1, "inlet": -2, "outlet": -3}


# ------------------------------------------------------------------ polyline helpers
def polylen(P):
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]


def resample(P, ds=None, n=None):
    P = np.asarray(P, float)
    s = polylen(P)
    if n is None:
        n = max(2, int(np.ceil(s[-1] / ds)) + 1)
    t = np.linspace(0, s[-1], n)
    return np.c_[np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1])]


def area(P):
    return 0.5 * np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1])


def closest_on(P, q):
    """closest point of polyline P to q: (arc length, point)"""
    a, b = P[:-1], P[1:]; d = b - a; L2 = (d ** 2).sum(1) + 1e-300
    t = np.clip(((q - a) * d).sum(1) / L2, 0, 1); X = a + t[:, None] * d
    k = int(np.argmin(np.linalg.norm(X - q, axis=1)))
    return polylen(P)[k] + t[k] * np.sqrt(L2[k]), X[k]


def dedup(P, tol=1e-9):
    keep = np.r_[True, np.linalg.norm(np.diff(P, axis=0), axis=1) > tol]
    return P[keep]


# ------------------------------------------------------------------ thin closed polygons
def mean_thickness(P):
    """2 A / perimeter of a closed polygon (P without repeated end point)"""
    per = polylen(np.vstack([P, P[:1]]))[-1]
    return 2 * abs(area(P)) / per, per


def is_thin(P, thin_ratio=0.08):
    t, per = mean_thickness(P)
    return t < thin_ratio * 0.5 * per


def _cyclic_runs(mask):
    """runs of True in a cyclic boolean array: list of index arrays (in cyclic order)"""
    n = len(mask)
    if mask.all():
        return [np.arange(n)]
    start = int(np.argmin(mask))                     # a False position
    runs, cur = [], []
    for k in range(1, n + 1):
        i = (start + k) % n
        if mask[i]:
            cur.append(i)
        elif cur:
            runs.append(np.array(cur)); cur = []
    if cur:
        runs.append(np.array(cur))
    return runs


def midcurve(P, ds=None):
    """mid-curve of a thin closed polygon P (n x 2, no repeated end point).
    Returns (M, info): M from cap 0 to cap 1, info = dict(t, sides=(iA, iB), caps=(c0, c1)) with point indices of the
    resampled polygon Q (info["Q"])."""
    t, per = mean_thickness(P)
    ds = ds or t / 6
    Q = resample(np.vstack([P, P[:1]]), ds=ds)[:-1]
    n = len(Q)
    s = np.arange(n) * per / n
    D = np.linalg.norm(Q[:, None] - Q[None], axis=2)
    G = np.abs(s[:, None] - s[None]); G = np.minimum(G, per - G)
    D[G < 3 * t] = np.inf
    j = D.argmin(1); dmin = D[np.arange(n), j]
    g = G[np.arange(n), j]                        # geodesic offset to the partner: small only near the two tips
    side = g > 4 * t
    runs = sorted(_cyclic_runs(side), key=len, reverse=True)
    if len(runs) < 2:
        raise ValueError("thin polygon without two sides")
    A, B = runs[0], runs[1]
    # order: A runs from cap c0 to cap c1, B from c1 to c0 (both follow the polygon orientation)
    # caps = the index ranges strictly between the end of one side and the start of the other
    def between(i, j):                               # cyclic indices i+1 .. j-1
        k = (j - i) % n
        return np.array([(i + m) % n for m in range(1, k)], int)
    c1 = between(A[-1], B[0]); c0 = between(B[-1], A[0])
    def cap_mid(c, a, b):
        if len(c) == 0:
            return 0.5 * (Q[a] + Q[b])
        C = np.vstack([Q[a], Q[c], Q[b]])
        return resample(C, n=3)[1]
    QB = Q[B]
    mids = []
    for i in A:
        _, x = closest_on(QB, Q[i])
        mids.append(0.5 * (Q[i] + x))
    M = np.vstack([cap_mid(c0, B[-1], A[0]), np.array(mids), cap_mid(c1, A[-1], B[0])])
    M = dedup(M)
    # light smoothing of the interior points (the midpoints are noisy at the scale of ds)
    for _ in range(3):
        M[1:-1] = 0.25 * M[:-2] + 0.5 * M[1:-1] + 0.25 * M[2:]
    return M, dict(t=t, Q=Q, sides=(A, B), caps=(c0, c1), halfwidth=0.5 * dmin[A])


# ------------------------------------------------------------------ slit model of one section
def _seg_tag(s):
    return CONSTRUCTED.get(s["role"], s["face"])


def slit_model(loops, thin_ratio=0.08, ds_mid=0.01):
    """loops (meridional output, pts as arrays) -> (sec dict in the sweep format, walls list, thickness list)"""
    loops = [[dict(s, pts=np.asarray(s["pts"], float)) for s in L] for L in loops]
    outer, holes = loops[0], loops[1:]
    slits, walls, thick = [], [], []
    keep_holes = []
    for L in holes:                                   # free thin bodies -> free slits
        P = dedup(np.vstack([s["pts"][:-1] for s in L]))
        if not is_thin(P, thin_ratio):
            keep_holes.append(L)
            continue
        M, info = midcurve(P)
        k = len(walls)
        slits.append(dict(face=100 + k, pts=resample(M, ds=ds_mid)))
        W = np.vstack([P, P[:1]])
        walls.append(dict(pair=[k], closed=True, pts=W))
        thick.append(2 * info["halfwidth"][np.isfinite(info["halfwidth"])])
    if keep_holes:
        raise ValueError(f"{len(keep_holes)} hole(s) that are not thin walls (not supported by the sweep layout)")
    # attached thin walls: runs of wall segments between two interface segments on the outer loop
    n = len(outer); new_outer = list(outer); attached = []
    roles = [s["role"] for s in outer]
    for i in range(n):
        if roles[i] != "interface":
            continue
        j = i + 1; run = []
        while roles[j % n] == "wall":
            run.append(j % n); j += 1
        if not run or roles[j % n] != "interface":
            continue
        attached.append((i, run, j % n))
    repl = {}
    for (i_in, run, i_out) in attached:
        R = dedup(np.vstack([outer[k]["pts"][:-1] for k in run] + [outer[run[-1]]["pts"][-1:]]))
        E1, E2 = R[0], R[-1]                          # end on interface i_in, start of interface i_out
        P = R                                         # closed by the chord E2 -> E1
        if not is_thin(P, thin_ratio):
            continue
        M, info = midcurve(P)
        k = len(walls)
        # M runs from cap c0 to cap c1; locate the interface ends on it
        def anchor(E):
            # end point inside a cap -> that end of M; on a side -> midpoint with its partner
            Q = info["Q"]; iE = int(np.argmin(np.linalg.norm(Q - E, axis=1)))
            for c, endM in ((info["caps"][0], 0), (info["caps"][1], -1)):
                if iE in set(c.tolist()):
                    return None, endM
            sM, _ = closest_on(M, E)
            return sM, None
        a1, e1 = anchor(E1); a2, e2 = anchor(E2)
        cM = polylen(M)
        s1 = cM[0] if e1 == 0 else cM[-1] if e1 == -1 else a1
        s2 = cM[0] if e2 == 0 else cM[-1] if e2 == -1 else a2
        # an interface end within a few wall thicknesses of a mid-curve end closes that end (no stub slit)
        snap = 3 * info["t"]
        s1, s2 = [cM[0] if x < snap else cM[-1] if x > cM[-1] - snap else x for x in (s1, s2)]
        def cut(sa, sb):
            sa, sb = sorted((sa, sb))
            inner = (cM > sa) & (cM < sb)
            X = np.vstack([_at(M, cM, sa), M[inner], _at(M, cM, sb)])
            return X
        mid_bnd = cut(s1, s2)
        if s1 > s2:                                   # boundary runs from the E1 anchor to the E2 anchor
            mid_bnd = mid_bnd[::-1]
        p1, p2 = mid_bnd[0], mid_bnd[-1]
        # parts of M beyond the anchors -> attached slits (start at the anchor, end at the cap)
        lo, hi = min(s1, s2), max(s1, s2)
        att = []
        if lo > 1e-9:
            att.append(np.vstack([_at(M, cM, lo), M[cM < lo][::-1]]))
        if hi < cM[-1] - 1e-9:
            att.append(np.vstack([_at(M, cM, hi), M[cM > hi]]))
        repl[(i_in, i_out)] = (run, p1, p2, mid_bnd, k)
        for X in att:
            slits.append(dict(face=100 + len(slits), pts=resample(X, ds=ds_mid), attached=True))
        # CAD faces lying entirely in the cap of an end where an interface meets the wall (end caps, e.g. a shroud
        # tip) are not part of the layer wall: the layer ends there with a strip / on the interface
        Qc = info["Q"]
        from scipy.spatial import cKDTree
        tq = cKDTree(Qc)
        pieces = [outer[k_]["pts"] for k_ in run]
        def in_cap(Pc, e):
            if e is None:
                return False
            cap = set(info["caps"][0 if e == 0 else 1].tolist())
            return bool(cap) and all(j in cap for j in tq.query(Pc)[1])
        lo_k, hi_k = 0, len(pieces)
        while hi_k - lo_k > 1 and in_cap(pieces[hi_k - 1], e2):
            hi_k -= 1
        while hi_k - lo_k > 1 and in_cap(pieces[lo_k], e1):
            lo_k += 1
        Rw = dedup(np.vstack([p[:-1] for p in pieces[lo_k:hi_k]] + [pieces[hi_k - 1][-1:]]))
        walls.append(dict(pair=[k], closed=False, pts=Rw, trimmed=[lo_k, len(pieces) - hi_k]))
        thick.append(2 * info["halfwidth"][np.isfinite(info["halfwidth"])])
    # rebuild the outer loop
    drop = set(); add_after = {}
    for (i_in, i_out), (run, p1, p2, mid_bnd, k) in repl.items():
        drop |= set(run)
        new_outer[i_in] = dict(new_outer[i_in], pts=np.vstack([outer[i_in]["pts"], p1]))
        new_outer[i_out] = dict(new_outer[i_out], pts=np.vstack([p2, outer[i_out]["pts"]]))
        add_after[i_in] = dict(role="wall_mid", face=200 + k, pts=resample(mid_bnd, ds=ds_mid))
    segs = []
    for i in range(n):
        if i in drop:
            continue
        segs.append(new_outer[i])
        if i in add_after:
            segs.append(add_after[i])
    sec_loop = [dict(face=int(_seg_tag(s)) if s["role"] != "wall_mid" else s["face"], pts=dedup(s["pts"])) for s in segs]
    sec = dict(loops=[sec_loop], slits=[dict(face=s["face"], pts=s["pts"]) for s in slits])
    return sec, walls, thick


def _at(M, cM, s):
    return np.array([np.interp(s, cM, M[:, 0]), np.interp(s, cM, M[:, 1])])


def to_json(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, dict):
        return {k: to_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_json(v) for v in o]
    return o


def build(dom_dir, out, thin_ratio=0.08):
    """domain/dom_*.json -> out/sections, out/cgrid/walls, out/cgrid/walls.json; returns a summary dict"""
    os.makedirs(f"{out}/sections", exist_ok=True); os.makedirs(f"{out}/cgrid/walls", exist_ok=True)
    allthick = None; sig0 = None; summary = []
    for fn in sorted(glob.glob(f"{dom_dir}/dom_*.json")):
        D = json.load(open(fn)); phi = D["phi"]
        sec, walls, thick = slit_model(D["loops"], thin_ratio)
        sig = ([s["face"] for s in sec["loops"][0]], [s["face"] for s in sec["slits"]], [w["closed"] for w in walls])
        if sig0 is None:
            sig0 = sig
        elif sig != sig0:
            raise RuntimeError(f"slit model topology differs at phi {phi}: {sig} vs {sig0}")
        sec["phi"] = phi
        json.dump(to_json(sec), open(f"{out}/sections/sec_{phi:05.1f}.json", "w"))
        json.dump(to_json(dict(phi=phi, walls=walls)), open(f"{out}/cgrid/walls/wall_{phi:05.1f}.json", "w"))
        allthick = [np.r_[a, b] for a, b in zip(allthick, thick)] if allthick else thick
        summary.append((phi, len(sec["loops"][0]), len(sec["slits"])))
    comps = [dict(pair=[k], gap=float(np.median(t)), max_gap=float(np.percentile(t, 95))) for k, t in enumerate(allthick)]
    json.dump(dict(components=comps), open(f"{out}/cgrid/walls.json", "w"), indent=1)
    return dict(sections=len(summary), loop_segments=sig0[0], slits=sig0[1], walls=comps)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="slit model + wall sections from the meridional domain")
    ap.add_argument("--dir", required=True, help="contains domain/; writes sections/ and cgrid/ there")
    ap.add_argument("--thin-ratio", type=float, default=0.08)
    a = ap.parse_args(argv)
    print(json.dumps(build(f"{a.dir}/domain", a.dir, a.thin_ratio)), flush=True)


if __name__ == "__main__":
    main()
