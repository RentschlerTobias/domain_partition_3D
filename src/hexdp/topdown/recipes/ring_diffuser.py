"""Top-down recipe for a ring diffuser sector (axmach diffuser_rings): a quarter domain about the z axis with a hub
(front and rear nose), a cut-out machine region between two interface planes, a thin duct wall and 0..n rings.

Ops used (all general): init_box -> ogrid (butterfly about the axis: open at the symmetry and end planes)
-> split (z levels, radial rows) -> move (vertices onto the key points of the meridional sections at 0, 45 and
90 deg) -> delete (the solid parts) -> associate -> fill.

Meridional layout (z levels x radial rows), from the CAD and the roles file:
  levels  inlet, nose tip, interface 1, interface 2, then sorted: ring leading / trailing edges, the duct trailing
          edge (with the rear hub nose), outlet
  rows    core (butterfly), hub, duct inner, duct outer, inner + outer side of every ring, farfield
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from hexdp.core.blockstructure import FACE_CORNERS
from hexdp.topdown.blocking import delete, edge_along, faces_on_plane, init_box, move_many, ogrid, split

CORE = 0.25          # butterfly core half width, relative to the hub radius ... set from the hub below


# ---------------------------------------------------------------------------------------------- geometry
def _poly_at_z(P, z):
    """points of a (r, z) polyline where it reaches z (linear), [] if never"""
    out = []
    for a, b in zip(P[:-1], P[1:]):
        if np.isnan(a).any() or np.isnan(b).any():
            continue
        if (a[1] - z) * (b[1] - z) <= 0 and abs(b[1] - a[1]) > 1e-12:
            t = (z - a[1]) / (b[1] - a[1])
            out.append(a + t * (b - a))
    return out


def _poly_at_r(P, r):
    out = []
    for a, b in zip(P[:-1], P[1:]):
        if np.isnan(a).any() or np.isnan(b).any():
            continue
        if (a[0] - r) * (b[0] - r) <= 0 and abs(b[0] - a[0]) > 1e-12:
            t = (r - a[0]) / (b[0] - a[0])
            out.append(a + t * (b - a))
    return out


def _cat(polys):
    return np.vstack(polys) if polys else np.zeros((0, 2))


def _chain(polys, tol=1e-6):
    """join the polylines of one face into one where their ends meet; separate pieces stay apart by a NaN row"""
    polys = [np.asarray(p, float) for p in polys]
    out = [polys.pop(0)]
    while polys:
        for k, p in enumerate(polys):
            a, b = out[-1][0], out[-1][-1]
            if np.linalg.norm(b - p[0]) < tol: out[-1] = np.vstack([out[-1], p[1:]]); break
            if np.linalg.norm(b - p[-1]) < tol: out[-1] = np.vstack([out[-1], p[::-1][1:]]); break
            if np.linalg.norm(a - p[-1]) < tol: out[-1] = np.vstack([p, out[-1][1:]]); break
            if np.linalg.norm(a - p[0]) < tol: out[-1] = np.vstack([p[::-1], out[-1][1:]]); break
        else:
            out.append(polys.pop(0)); continue
        polys.pop(k)
    if len(out) == 1:
        return out[0]
    return np.vstack([np.vstack([o, [[np.nan, np.nan]]]) for o in out])[:-1]


def _common_point(A, B, tol=1e-4):
    """end point shared by polylines A and B (the corner of two faces)"""
    best = None
    for p in (A[0], A[-1]):
        for q in (B[0], B[-1]):
            d = np.linalg.norm(p - q)
            if best is None or d < best[0]:
                best = (d, 0.5 * (p + q))
    return best[1]


class Section:
    """the meridional curves of one half-plane section, grouped by role"""

    def __init__(self, cad, roles, deg):
        self.deg = deg
        S = cad.half_plane_section(deg)
        sym = set(roles.get("symmetry_a", [])) | set(roles.get("symmetry_b", []))
        self.parts = {f: L for f, L in S.items() if f not in sym}          # separate polylines per face
        self.S = {f: _chain(L) for f, L in self.parts.items()}
        self.roles = roles

    def faces(self, role):
        return [f for f in self.roles.get(role, []) if f in self.S]

    def curve(self, f):
        return self.S[f]


def _ring_groups(cad, roles):
    """rings as {le, te, inner, outer} face ids (faces of one ring are connected by CAD edges)"""
    ring = list(roles.get("ring", []))
    adj = {f: set() for f in ring}
    for fs in cad.edge_faces:
        fs = [f for f in fs if f in adj]
        for a in fs:
            adj[a] |= set(fs) - {a}
    groups, seen = [], set()
    for f in ring:
        if f in seen:
            continue
        g, todo = set(), [f]
        while todo:
            x = todo.pop()
            if x in g:
                continue
            g.add(x); todo += list(adj[x])
        seen |= g
        groups.append(sorted(g))
    P, I = cad.face_samples()
    out = []
    for g in groups:
        c = {f: P[I == f].mean(0) for f in g}
        zc = {f: c[f][2] for f in g}
        rc = {f: float(np.hypot(*c[f][:2])) for f in g}
        dz = {f: float(np.ptp(P[I == f][:, 2])) for f in g}
        inner, outer = sorted(sorted(g, key=dz.get)[-2:], key=rc.get)   # the sides span the chord
        z_mid = 0.5 * (zc[inner] + zc[outer])
        caps = [f for f in g if f not in (inner, outer)]               # rounded / blunt edges, 1+ faces each
        le = sorted(f for f in caps if zc[f] < z_mid)
        te = sorted(f for f in caps if zc[f] >= z_mid)
        if not le or not te:
            raise ValueError(f"ring faces {g}: no leading or trailing edge face beside the two sides")
        out.append({"le": le, "te": te, "inner": inner, "outer": outer, "r": float(np.mean(list(rc.values())))})
    return sorted(out, key=lambda d: d["r"])


# ---------------------------------------------------------------------------------------------- layout
KINK = 15.0              # deg: a cap meeting its side at more than this is a sharp corner (the vertex goes there)
BLUNT_TURN = 45.0        # deg: corner on a rounded cap where its tangent has turned this far from the side


def layout(cad, roles, deg, rings, core, margin=0.0, nose_level=None, wedge=None):
    """Anchors of the section at deg: ({(level, row): (r, z)}, {(level, row): CAD faces of the anchor}, levels,
    rows, reference z per level)"""
    sec = Section(cad, roles, deg)
    C = sec.curve
    wedge = {} if wedge is None else wedge           # corner choice on sharp wedge caps, shared by all sections
    hub = sorted(sec.faces("hub"), key=lambda f: np.nanmean(C(f)[:, 1]))            # front nose, hub, rear nose
    nose_f, hub_mid, nose_r = hub[0], hub[1], hub[-1]
    if1, if2 = sorted(sec.faces("interface"), key=lambda f: np.nanmean(C(f)[:, 1]))
    duct = sec.faces("duct")
    shroud = sec.faces("shroud")[0]
    ff = sec.faces("farfield")[0]
    inlet, outlet = sec.faces("inlet")[0], sec.faces("outlet")[0]
    z_in, z_out = float(np.nanmean(C(inlet)[:, 1])), float(np.nanmean(C(outlet)[:, 1]))

    def pt_r(f, r):
        q = _poly_at_r(C(f), r)
        return (q[0], {f}) if q else None

    def pt_z(fs, z):
        for f in fs:
            q = _poly_at_z(C(f), z)
            if q:
                return (q[0], {f})
        for f in fs:                                # z at an end of the curve (round-off): that end point
            P = C(f)[~np.isnan(C(f)[:, 0])]
            k = int(np.argmin(np.abs(P[:, 1] - z)))
            if abs(P[k, 1] - z) < 1e-6 * (1.0 + abs(z)):
                return (P[k], {f})
        return None

    def corner(fa, fbs):
        """the corner of face fa with the nearest of the faces fbs"""
        best = None
        for fb in fbs:
            for p in (C(fa)[0], C(fa)[-1]):
                for q in (C(fb)[0], C(fb)[-1]):
                    d = np.linalg.norm(p - q)
                    if best is None or d < best[0]:
                        best = (d, 0.5 * (p + q), {fa, fb})
        return (best[1], best[2])

    def cap_corner(caps, sides, turn=BLUNT_TURN):
        """corner of a thin edge's cap (a rounded leading / trailing edge, one or more faces) with its side face:
        where the cap meets the side at an angle, that corner; where it continues the side smoothly (tangent), the
        point on the cap at which its tangent has turned by ``turn`` degrees from the side (at most half way
        along the cap). A vertex at the tangent point would give the block in front of the edge a corner angle
        of ~0 deg (cap and block edge leave it in the same direction)."""
        caps = [caps] if isinstance(caps, (int, np.integer)) else list(caps)
        p, fs = min((corner(f, sides) for f in caps), key=lambda q: min(
            np.linalg.norm(q[0] - e) for f in q[1] for e in (C(f)[0], C(f)[-1])))
        cap = next(f for f in fs if f in caps)
        side = next(f for f in fs if f != cap)
        P = _chain([C(f)[~np.isnan(C(f)[:, 0])] for f in caps])
        P = P[~np.isnan(P[:, 0])] if np.isnan(P[:, 0]).any() else P
        if np.linalg.norm(P[-1] - p) < np.linalg.norm(P[0] - p):
            P = P[::-1]                                   # P starts at the corner
        S = C(side)[~np.isnan(C(side)[:, 0])]
        if np.linalg.norm(S[-1] - p) < np.linalg.norm(S[0] - p):
            S = S[::-1]                                   # S starts at the corner
        L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        ds = max(1e-3 * L[-1], 1e-12)
        q = S[np.searchsorted(np.r_[0, np.cumsum(np.linalg.norm(np.diff(S, axis=0), axis=1))], ds).clip(1, len(S) - 1)]
        t = (p - q) / np.linalg.norm(p - q)               # the side's direction into the corner
        for i in range(1, len(P)):
            if L[i] > 0.5 * L[-1]:
                break
            u = P[i] - P[i - 1]
            u = u / max(np.linalg.norm(u), 1e-300)
            a = math.degrees(math.acos(np.clip(u @ t, -1, 1)))
            if i == 1 and a >= KINK:                  # cap and side meet at an angle: the corner itself
                return (p, fs)
            if a >= turn:
                return (P[i - 1], _faces_at(caps, P[i - 1])) if i > 1 else (p, fs)
        return (P[i - 1], _faces_at(caps, P[i - 1]))

    def cap_pair(caps, side_in, side_out, key):
        """the two corners of a cap. On a sharp wedge whose sides both run into it tangentially, both walks end at
        the tip (a strip of zero width behind it); then one corner goes back to where the cap meets its side: the
        one that gives the strip's end face the larger angle to the direction in which the strip leaves the edge.
        The choice is made on the first section and kept for all others (wedge[key]), so the blocks do not twist."""
        a, b = cap_corner(caps, side_in), cap_corner(caps, side_out)
        P = _cat([C(f)[~np.isnan(C(f)[:, 0])] for f in ([caps] if isinstance(caps, (int, np.integer)) else caps)])
        length = float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())
        if np.linalg.norm(a[0] - b[0]) >= 0.1 * length:
            return a, b
        a0, b0 = cap_corner(caps, side_in, turn=0.0), cap_corner(caps, side_out, turn=0.0)
        if key not in wedge:
            near = lambda fs, p: C(min(fs, key=lambda f: min(np.linalg.norm(e - p) for e in (C(f)[0], C(f)[-1]))))
            t = _side_dir(near(side_in, a0[0]), a0[0], 4 * length) + _side_dir(near(side_out, b0[0]), b0[0], 4 * length)
            t = t / max(np.linalg.norm(t), 1e-300)
            def score(p, q):                               # |sin| of the angle between end face p-q and t
                u = (q[0] - p[0]) / max(np.linalg.norm(q[0] - p[0]), 1e-300)
                return abs(u[0] * t[1] - u[1] * t[0])
            wedge[key] = "in" if score(a0, b) >= score(a, b0) else "out"
        return (a0, b) if wedge[key] == "in" else (a, b0)

    def _faces_at(caps, q, tol=1e-6):
        """the cap faces through the section point q (two where q is on the CAD edge between them)"""
        near = {f: float(np.nanmin(np.linalg.norm(C(f) - q, axis=1))) for f in caps}
        d0 = min(near.values())
        return {f for f, d in near.items() if d <= d0 + tol * (1.0 + float(np.abs(q).max()))}

    # duct trailing edge: the outer side is the long duct face that reaches furthest back; the cap (one or more
    # faces: a rounded nose or a wedge) is every duct face behind the ends of the two sides
    zmax = lambda f: float(np.nanmax(C(f)[:, 1]))
    zmin = lambda f: float(np.nanmin(C(f)[:, 1]))
    long_ = [f for f in duct if zmax(f) - zmin(f) >= 0.5 * (zmax(shroud) - zmin(shroud))]
    side_out = max(long_, key=zmax)
    tol = 1e-6 * (1.0 + abs(zmax(side_out)))
    te_caps = [f for f in duct if f != side_out and zmin(f) >= min(zmax(side_out), zmax(shroud)) - tol]
    outer_duct = [f for f in duct if f not in te_caps]
    te_in, te_out = cap_pair(te_caps, [shroud], [side_out], "te")
    if1_lo = corner(if1, [nose_f])
    if1_hi = corner(if1, duct)
    if2_lo = corner(if2, [hub_mid])
    if2_hi = corner(if2, [shroud])
    # outer duct corner at the interface planes: where an outer duct face starts / ends on that plane
    def duct_corner(z):
        best = None
        for f in duct:
            for p in (C(f)[0], C(f)[-1]):
                if abs(p[1] - z) < 1e-6 and (best is None or p[0] > best[0][0]):
                    best = (p, {f})
        others = [g for g in duct if g not in best[1] and any(np.linalg.norm(best[0] - q) < 1e-6 for q in (C(g)[0], C(g)[-1]))]
        return (best[0], best[1] | set(others))
    duct_out_if1 = duct_corner(if1_hi[0][1])
    duct_out_if2 = duct_corner(if2_hi[0][1])
    r_hub = float(if1_lo[0][0])
    c = core * r_hub / max(math.cos(math.radians(deg)), math.sin(math.radians(deg)))   # core square boundary

    corners = [cap_pair(g["le"], [g["inner"]], [g["outer"]], f"le{k}") + cap_pair(g["te"], [g["inner"]], [g["outer"]], f"tr{k}")
               for k, g in enumerate(rings)]                 # (le_in, le_out, te_in, te_out) per ring
    events = [("te", float(te_out[0][1]))]
    for k, g in enumerate(rings):
        if margin > 0:                   # the levels of the box around the ring (O-grid)
            events += [(f"le{k}", min(float(np.nanmin(C(f)[:, 1])) for f in g["le"]) - margin),
                       (f"tr{k}", max(float(np.nanmax(C(f)[:, 1])) for f in g["te"]) + margin)]
        else:                            # the levels at the ring's leading / trailing edge
            events += [(f"le{k}", min(float(np.nanmin(C(f)[:, 1])) for f in g["le"])),
                       (f"tr{k}", max(float(np.nanmax(C(f)[:, 1])) for f in g["te"]))]
    # the rear hub nose ends on the duct TE level, or on a level of its own when another event (a ring edge)
    # lies between the end of the nose and the duct TE
    nose_anchor = pt_r(nose_r, 0.6 * r_hub)
    z_hend = float(nose_anchor[0][1]) if nose_anchor is not None else float(np.nanmax(C(nose_r)[:, 1]))
    if nose_level is None:
        # the level nearest to the end of the nose carries it; a level of its own ('hend') when an event lies
        # behind the whole nose (axis end) and before the duct TE (the TE level would cross that event)
        z_te0, z_end = float(te_out[0][1]), float(np.nanmax(C(nose_r)[:, 1]))
        if any(n != "te" and z_end < z < z_te0 for n, z in events):
            nose_level = "hend"
        else:
            nose_level = min(events, key=lambda e: abs(e[1] - z_end))[0]
    if nose_level == "hend":
        events.append(("hend", z_hend))
    if WAKE_LEVEL and margin <= 0:              # a short wake level behind every trailing edge (C-grid wake)
        zs_ = sorted(z for _, z in events) + [z_out]
        for n, z in list(events):
            if n == "te" or n.startswith("tr"):
                nxt = min(x for x in zs_ if x > z + 1e-9)
                events.append(("w" + n, z + min(0.5 * (nxt - z), WAKE_LEVEL)))
    NL = nose_level                                          # the level that carries the rear nose
    events.sort(key=lambda e: e[1])
    levels = ["inlet", "tip", "if1", "if2"] + [e[0] for e in events] + ["outlet"]
    rows = ["core", "hub", "din", "dout"] + [f"{s}{k}" for k in range(len(rings)) for s in ("rin", "rout")] + ["ff"]
    L = {n: i for i, n in enumerate(levels)}
    R = {n: j for j, n in enumerate(rows)}
    A = {}
    A[L["tip"], R["core"]] = pt_r(nose_f, c)
    A[L["tip"], R["hub"]] = pt_r(nose_f, 0.6 * r_hub)
    A[L["if1"], R["hub"]] = if1_lo
    A[L["if1"], R["din"]] = if1_hi
    A[L["if1"], R["dout"]] = duct_out_if1
    A[L["if2"], R["hub"]] = if2_lo
    A[L["if2"], R["din"]] = if2_hi
    A[L["if2"], R["dout"]] = duct_out_if2
    A[L[NL], R["core"]] = pt_r(nose_r, c)
    A[L[NL], R["hub"]] = nose_anchor
    z_te = float(te_out[0][1])
    z_nl = dict(events)[NL]
    z_nose_end = float(np.nanmax(C(nose_r)[:, 1]))
    before = [z for n, z in events if n not in ("te", NL) and z < z_nl and z > float(np.nanmin(C(nose_r)[:, 1]))]
    if before:                                  # a level ends on the rear nose: the nose level goes behind it
        q = pt_z([nose_r], 0.5 * (max(before) + z_nose_end))
        if q is not None:
            A[L[NL], R["hub"]] = q
    A[L["te"], R["din"]] = te_in
    A[L["te"], R["dout"]] = te_out
    for n, z in events:                     # duct before the duct TE, hub before the nose level: on their walls
        if n != "te" and z < z_te:
            A[L[n], R["din"]] = pt_z([shroud], z)
            A[L[n], R["dout"]] = pt_z(outer_duct, z)
        if n != NL and z < z_nl:
            h = pt_z([hub_mid, nose_r], z)
            if h is not None:
                A[L[n], R["hub"]] = h
    ring_pts = {}
    for k, g in enumerate(rings):
        le_in, le_out, te_i, te_o = corners[k]
        if margin <= 0:                     # the ring rows on the ring itself (the ring block is deleted)
            A[L[f"le{k}"], R[f"rin{k}"]], A[L[f"le{k}"], R[f"rout{k}"]] = le_in, le_out
            A[L[f"tr{k}"], R[f"rin{k}"]], A[L[f"tr{k}"], R[f"rout{k}"]] = te_i, te_o
            z0, z1 = le_in[0][1], te_i[0][1]
            for n, z in events:
                if z0 < z < z1 and n not in (f"le{k}", f"tr{k}"):     # other levels across the ring
                    A[L[n], R[f"rin{k}"]] = pt_z([g["inner"]], z)
                    A[L[n], R[f"rout{k}"]] = pt_z([g["outer"]], z)
            continue
        # a box with the margin around the ring (free vertices), the ring points for the O-grid inside it
        off = lambda q, dr, dz: (np.asarray(q[0]) + [dr, dz], set())
        A[L[f"le{k}"], R[f"rin{k}"]] = off(le_in, -margin, -margin)
        A[L[f"le{k}"], R[f"rout{k}"]] = off(le_out, margin, -margin)
        A[L[f"tr{k}"], R[f"rin{k}"]] = off(te_i, -margin, margin)
        A[L[f"tr{k}"], R[f"rout{k}"]] = off(te_o, margin, margin)
        ring_pts[k, L[f"le{k}"], "in"], ring_pts[k, L[f"le{k}"], "out"] = le_in, le_out
        ring_pts[k, L[f"tr{k}"], "in"], ring_pts[k, L[f"tr{k}"], "out"] = te_i, te_o
        z0, z1 = le_in[0][1], te_i[0][1]
        for n, z in events:
            if L[f"le{k}"] < L[n] < L[f"tr{k}"]:
                zc = min(max(z, z0 + 1e-6), z1 - 1e-6)
                qi, qo = pt_z([g["inner"]], zc), pt_z([g["outer"]], zc)
                ring_pts[k, L[n], "in"], ring_pts[k, L[n], "out"] = qi, qo
                A[L[n], R[f"rin{k}"]] = off(qi, -margin, 0.0)
                A[L[n], R[f"rout{k}"]] = off(qo, margin, 0.0)
    AF = {k: set(v[1]) for k, v in A.items() if v is not None}
    A = {k: np.asarray(v[0], float) for k, v in A.items() if v is not None}
    zref = {}
    for i, n in enumerate(levels):
        zs = [p[1] for (li, _), p in A.items() if li == i]
        zref[i] = z_in if n == "inlet" else z_out if n == "outlet" else float(np.mean(zs)) if zs else dict(events)[n]
    for i in range(len(levels)):
        q = pt_z([ff], zref[i])
        A[i, R["ff"]] = np.array(q[0]) if q is not None else np.array([np.nanmax(C(ff)[:, 0]), zref[i]])
        AF[i, R["ff"]] = {ff}
        if levels[i] in ("inlet", "outlet"):
            A[i, R["ff"]][1] = zref[i]
    A[L["inlet"], R["core"]] = np.array([c, z_in])
    A[L["outlet"], R["core"]] = np.array([c, z_out])
    for i in (L["inlet"], L["outlet"]):                      # every vertex of the end levels is on that face
        for j in range(len(rows)):
            AF.setdefault((i, j), set()).add(inlet if i == L["inlet"] else outlet)
    if WAKE_OPEN is not None and margin <= 0:
        edges = [(L["te"], R["din"], R["dout"], [shroud], outer_duct, +1)]
        for k, g in enumerate(rings):
            edges += [(L[f"tr{k}"], R[f"rin{k}"], R[f"rout{k}"], [g["inner"]], [g["outer"]], +1),
                      (L[f"le{k}"], R[f"rin{k}"], R[f"rout{k}"], [g["inner"]], [g["outer"]], -1)]
        _wake_anchors(A, AF, edges, C, len(levels), len(rows), zref, L)
    return A, AF, levels, rows, zref, ring_pts, NL


WAKE_LEVEL = 0.0         # distance of the wake level behind a trailing edge (at most half way to the next level)
WAKE_OPEN = 0.25         # wake strip: widening per unit length behind / before a thin edge (None: rows as before)


def _side_dir(P, p, length):
    """unit (r, z) direction of the polyline P arriving at its end nearest p, averaged over the last ``length``"""
    P = P[~np.isnan(P[:, 0])]
    if np.linalg.norm(P[0] - p) < np.linalg.norm(P[-1] - p):
        P = P[::-1]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    q = P[np.searchsorted(s, s[-1] - length).clip(0, len(P) - 2)]
    t = P[-1] - q
    return t / max(np.linalg.norm(t), 1e-300)


def _wake_anchors(A, AF, edges, C, nL, nR, zref, L):
    """The two rows that wrap a thin edge (a ring, the duct) continue past it as a strip. Without anchors they
    keep the radius of the edge and the strip meets the inclined edge at a slant (thin, sheared blocks). Here the
    strip leaves the edge along the edge's direction (mean of its two sides) and opens by WAKE_OPEN per unit
    length, on the first level behind (sign +1) or before (sign -1) the edge, kept clear of the neighbour rows."""
    G0 = complete(A, nL, nR, zref)
    for i, ja, jb, sa, sb, sign in edges:
        n = i + sign
        if not (0 <= n < nL) or (n, ja) in A or (n, jb) in A or (i, ja) not in A or (i, jb) not in A:
            continue
        pa, pb = A[i, ja], A[i, jb]
        chord = 0.5 * float(np.linalg.norm(pa - pb)) + 1e-12
        near = lambda fs, p: C(min(fs, key=lambda f: min(np.linalg.norm(e - p) for e in (C(f)[0], C(f)[-1]))))
        ta = _side_dir(near(sa, pa), pa, 4 * chord)
        tb = _side_dir(near(sb, pb), pb, 4 * chord)
        t = ta + tb
        t = t / max(np.linalg.norm(t), 1e-300)
        if t[1] * sign <= 0.2:                                 # edge does not point along the levels' normal
            continue
        m = 0.5 * (pa + pb)
        z = 0.5 * (G0[n, ja][1] + G0[n, jb][1])
        s = (z - m[1]) / t[1]                                  # distance along t to the level
        c = m[0] + s * t[0]
        w = float(np.linalg.norm(pa - pb)) + WAKE_OPEN * abs(s)
        lo = G0[n, ja - 1][0] if ja - 1 >= 0 else 0.0
        hi = G0[n, jb + 1][0] if jb + 1 < nR else c + w
        gap = hi - lo
        if gap <= 0:
            continue
        w = min(w, 0.6 * gap)
        c = float(np.clip(c, lo + 0.2 * gap + 0.5 * w, hi - 0.2 * gap - 0.5 * w)) if 0.4 * gap + w <= gap else 0.5 * (lo + hi)
        A[n, ja] = np.array([c - 0.5 * w, G0[n, ja][1]])
        A[n, jb] = np.array([c + 0.5 * w, G0[n, jb][1]])
        AF.setdefault((n, ja), set()); AF.setdefault((n, jb), set())


def complete(A, n_levels, n_rows, zref):
    """positions of the vertices without an anchor: (1) along their row, r linear in z between the anchored
    levels (constant beyond them); (2) along every level, r made strictly increasing (a value out of order is
    re-interpolated between its anchored neighbours); z = the level's reference, or between anchored rows"""
    zr = np.array([zref[i] for i in range(n_levels)])
    G = {}
    for j in range(n_rows):
        ks = [i for i in range(n_levels) if (i, j) in A]
        for i in range(n_levels):
            if (i, j) in A:
                G[i, j] = np.array(A[i, j], float)
            elif ks:
                r = float(np.interp(zr[i], zr[ks], [A[k, j][0] for k in ks]))
                G[i, j] = np.array([r, zr[i]])
    for i in range(n_levels):
        anch = {j for j in range(n_rows) if (i, j) in A}
        r = np.array([G[i, j][0] if (i, j) in G else np.nan for j in range(n_rows)])
        good = np.zeros(n_rows, bool)
        prev = -np.inf
        for j in range(n_rows):
            nxt = min([r[k] for k in anch if k > j], default=np.inf)
            if j in anch or (not np.isnan(r[j]) and prev < r[j] < nxt and (j not in anch)):
                good[j] = j in anch or True
                prev = r[j]
        good[list(anch)] = True
        idx = np.flatnonzero(good)
        for j in range(n_rows):
            if good[j]:
                continue
            a = idx[idx < j].max() if (idx < j).any() else None
            b = idx[idx > j].min() if (idx > j).any() else None
            ra = r[a] if a is not None else 0.0
            rb = r[b] if b is not None else ra + 1.0
            a_ = a if a is not None else -1
            b_ = b if b is not None else n_rows
            r[j] = ra + (j - a_) / (b_ - a_) * (rb - ra)
        # unanchored rows squeezed together (e.g. a ring's two rows carried past its edges): spread them evenly
        # between the anchored rows around them when a gap is below a quarter of the even spacing
        ka = sorted(anch)
        for a, b in zip(ka[:-1], ka[1:]):
            if b - a < 2:
                continue
            even = (r[b] - r[a]) / (b - a)
            gaps = np.diff(r[a:b + 1])
            if gaps.min() < 0.25 * even:
                r[a + 1:b] = r[a] + even * np.arange(1, b - a)
        known = sorted(anch)
        for j in range(n_rows):
            if j in anch:
                continue
            lo = max([k for k in known if k < j], default=None)
            hi = min([k for k in known if k > j], default=None)
            if lo is not None and hi is not None:
                z = A[i, lo][1] + (j - lo) / (hi - lo) * (A[i, hi][1] - A[i, lo][1])
            else:
                z = zr[i]
            G[i, j] = np.array([r[j], z])
    return G


# ---------------------------------------------------------------------------------------------- blocking
def solid_cells(levels, rows, n_rings, ring_ogrid=False, nose_level="te"):
    """{(level interval i, cell)}: cell 'core' = the butterfly core block, j = between rows j and j + 1"""
    L = {n: i for i, n in enumerate(levels)}
    R = {n: j for j, n in enumerate(rows)}
    out = set()
    out |= {(L["tip"], "core"), (L["tip"], R["core"])}                         # front nose
    out |= {(L["if1"], "core")} | {(L["if1"], j) for j in (R["core"], R["hub"], R["din"])}   # machine region
    nl = L[nose_level]                                                          # rear nose level
    for i in range(L["if2"], nl):                                               # hub
        out |= {(i, "core"), (i, R["core"])}
    for i in range(L["if2"], L["te"]):                                          # duct wall
        out.add((i, R["din"]))
    for k in range(n_rings if not ring_ogrid else 0):
        for i in range(L[f"le{k}"], L[f"tr{k}"]):
            out.add((i, R[f"rin{k}"]))
    return out


def build(cad, roles: dict, core: float = CORE, n_half: int = 2, ring_margin: float = 0.0):
    """Blocking of the ring diffuser sector: topology by ops, vertices moved onto the section layouts.
    n_half: blocks per 45 deg in the circumferential direction (1 = plain butterfly, 2 = stations every 22.5 deg)"""
    rings = _ring_groups(cad, roles)
    dirs = [90.0 * k / (2 * n_half) for k in range(2 * n_half + 1)]
    lays, meta = {}, None
    nose, wedge = None, {}                  # one level list and one wedge-corner choice for all sections (first)
    for d in dirs:
        A, AF, levels, rows, zref, rp, nose = layout(cad, roles, d, rings, core, ring_margin, nose_level=nose,
                                                     wedge=wedge)
        lays[d] = (complete(A, len(levels), len(rows), zref), zref, AF, rp)
        meta = (levels, rows)
    levels, rows = meta
    nL, nR = len(levels), len(rows)

    lo, hi = cad.bbox()
    X, Y = float(hi[0]), float(hi[1])
    bl = init_box([0.0, 0.0, lo[2]], [X, Y, hi[2]])
    ends = faces_on_plane(bl, [0, 0, lo[2]], [0, 0, 1]) + faces_on_plane(bl, [0, 0, hi[2]], [0, 0, 1])
    sym = faces_on_plane(bl, [0, 0, 0], [1, 0, 0]) + faces_on_plane(bl, [0, 0, 0], [0, 1, 0])
    ogrid(bl, [0], open_faces=ends + sym, offset=0.3)            # butterfly: core + 2 outer blocks
    P = np.asarray(bl.X)
    cx = float(np.min(P[(np.abs(P[:, 1]) < 1e-9) & (P[:, 0] > 1e-9), 0]))   # core corner on y = 0
    cy = float(np.min(P[(np.abs(P[:, 0]) < 1e-9) & (P[:, 1] > 1e-9), 1]))   # core corner on x = 0
    # circumferential stations: split the two outer blocks (and with them the core) n_half - 1 times
    for k in range(1, n_half):
        t = k / n_half
        split(bl, edge_along(bl, [X, Y * (t + 0.5 / n_half) * 0.999, lo[2]], [0, 1, 0]), at=[X, Y * t, lo[2]], coord=1,
              same_fraction=True)
        split(bl, edge_along(bl, [X * (t + 0.5 / n_half) * 0.999, Y, lo[2]], [1, 0, 0]), at=[X * t, Y, lo[2]], coord=0,
              same_fraction=True)
    zs = np.linspace(lo[2], hi[2], nL)
    for z in zs[1:-1]:                                          # levels (provisional z)
        split(bl, edge_along(bl, [0, 0, (z + zs[-1]) / 2], [0, 0, 1]), at=[0, 0, z])
    fr = np.linspace(0, 1, nR)                                  # rows (provisional fractions core -> box)
    for jj in range(1, nR - 1):
        xt = cx + fr[jj] * (X - cx)
        split(bl, edge_along(bl, [X - 1e-3 * X, 0, zs[0]], [1, 0, 0]), at=[xt, 0, 0], coord=0, same_fraction=True)

    # radial lines (inner end on the core boundary, outer end on the box) per direction
    lines = {}
    for d in dirs:
        q = d / 45.0 if d <= 45 else (90.0 - d) / 45.0             # 0..1 along the box side
        if d <= 45:
            lines[d] = (np.array([cx, cy * q]), np.array([X, Y * q]))
        else:
            lines[d] = (np.array([cx * q, cy]), np.array([X * q, Y]))
    P = np.asarray(bl.X)
    scale = max(X, Y)
    ident = {}
    for v, p in enumerate(P):
        i = int(np.argmin(np.abs(zs - p[2])))
        xy = p[:2]
        if np.all(np.abs(xy) < 1e-9 * scale):
            ident[v] = (i, "axis", None)
            continue
        if xy[0] < cx * (1 - 1e-9) and xy[1] < cy * (1 - 1e-9):   # inside the core square: a core-interior vertex
            ident[v] = (i, "cmid", (round(xy[0] / cx, 6), round(xy[1] / cy, 6)))
            continue
        best = None
        for d, (a, b) in lines.items():
            u = b - a
            t = float(np.dot(xy - a, u) / np.dot(u, u))
            dist = float(np.linalg.norm(a + np.clip(t, 0, 1) * u - xy))
            if best is None or dist < best[0]:
                best = (dist, d, t)
        ident[v] = (i, _row(fr, best[2]), best[1])

    targets, vf = {}, {}
    symf = _symmetry_faces(cad, roles)                    # {0.0: face on y = 0, 90.0: face on x = 0}
    L = {n: i for i, n in enumerate(levels)}
    front, rear = _front_nose(cad, roles), _rear_nose(cad, roles)
    end_face = {L["inlet"]: lays[0.0][2][L["inlet"], 0], L["outlet"]: lays[0.0][2][L["outlet"], 0]}
    NL = L[nose]
    nose_at = {L["tip"]: front, NL: rear}
    z_axis = {}
    for v, (i, j, d) in ident.items():
        if j != "axis":
            continue
        _, zref, _, _ = lays[0.0]
        z = zref[i]
        f = {symf[0.0], symf[90.0]}
        if i == L["tip"]:
            z = float(np.nanmin(Section(cad, roles, 0.0).curve(front)[:, 1])); f.add(front)
        elif i == NL:
            z = float(np.nanmax(Section(cad, roles, 0.0).curve(rear)[:, 1])); f.add(rear)
        elif i in end_face:
            f |= end_face[i]
        z_axis[i] = z
        targets[v], vf[v] = (0.0, 0.0, z), f
    for v, (i, j, d) in ident.items():
        if j == "axis":
            continue
        if j == "cmid":                                        # core interior: between the axis and the core row
            fx, fy = d
            dd = 0.0 if fy == 0 else 90.0 if fx == 0 else 45.0
            lay, _, AF, _ = lays[dd]
            r_c, z_c = lay[i, 0]
            x, y = fx * r_c * (1 if dd != 45.0 else 1 / math.sqrt(2)), fy * r_c * (1 if dd != 45.0 else 1 / math.sqrt(2))
            if dd == 90.0:
                x, y = 0.0, fy * r_c
            if dd == 0.0:
                x, y = fx * r_c, 0.0
            w = math.hypot(x, y) / max(r_c, 1e-12)
            z = z_axis.get(i, z_c) + w * (z_c - z_axis.get(i, z_c))
            targets[v] = (x, y, z)
            f = set()
            if fy == 0: f.add(symf[0.0])
            if fx == 0: f.add(symf[90.0])
            if i in nose_at: f.add(nose_at[i])
            if i in end_face: f |= end_face[i]
            vf[v] = f
            continue
        lay, _, AF, _ = lays[d]
        r, z = lay[i, j]
        ph = math.radians(d)
        targets[v] = (r * math.cos(ph), r * math.sin(ph), z)
        vf[v] = set(AF.get((i, j), set())) | ({symf[d]} if d in symf else set())
    move_many(bl, targets, vf)

    # O-grid around every ring: the box blocks of ring k, open on the symmetry planes; the shrunk core goes onto
    # the ring and is deleted
    ring_core = []
    R_ = {n: j for j, n in enumerate(rows)}
    L_ = {n: i for i, n in enumerate(levels)}
    for k in range(len(rings) if ring_margin > 0 else 0):
        rin, rout = R_[f"rin{k}"], R_[f"rout{k}"]
        i0, i1 = L_[f"le{k}"], L_[f"tr{k}"]
        sel = [b for b, c8 in enumerate(bl.blocks)
               if all(isinstance(ident[v][1], int) and ident[v][1] in (rin, rout) and i0 <= ident[v][0] <= i1 for v in c8)]
        F = bl.faces()
        open_ = []
        for b in sel:
            for q in FACE_CORNERS.values():
                fk = frozenset(bl.blocks[b][x] for x in q)
                ds = {ident[v][2] for v in fk}
                if ds in ({0.0}, {90.0}):
                    open_.append(fk)
        ogrid(bl, sel, open_faces=open_, offset=0.3)
        inner = bl.meta.pop("last_ogrid_inner")
        tg, ff_ = {}, {}
        for v, w in inner.items():
            i, j, d = ident[v]
            side = "in" if j == rin else "out"
            q = lays[d][3].get((k, i, side))
            if q is None:
                continue
            (r, z), fs = q
            ph = math.radians(d)
            tg[w] = (r * math.cos(ph), r * math.sin(ph), z)
            ff_[w] = set(fs) | ({symf[d]} if d in symf else set())
            ident[w] = (i, f"ring{k}{side}", d)
        move_many(bl, tg, ff_)
        ring_core += sel

    solid = solid_cells(levels, rows, len(rings), ring_ogrid=ring_margin > 0, nose_level=nose)
    drop = list(ring_core)
    for b, c8 in enumerate(bl.blocks):
        ids = [ident[v] for v in c8]
        i = min(t[0] for t in ids)
        rs = {t[1] for t in ids}
        ints = [r for r in rs if isinstance(r, int)]
        cell = "core" if rs & {"axis", "cmid"} else (min(ints) if ints else None)
        if (i, cell) in solid and b not in drop:
            drop.append(b)
    m = delete(bl, drop)
    bl.meta.update(levels=levels, rows=rows, rings=rings,
                   ident={m[v]: [i, j, (list(d) if isinstance(d, tuple) else d)] for v, (i, j, d) in ident.items() if v in m})
    return bl


def _symmetry_faces(cad, roles):
    """the symmetry face on y = 0 (key 0.0) and on x = 0 (key 90.0)"""
    P, I = cad.face_samples()
    out = {}
    for f in roles.get("symmetry_a", []) + roles.get("symmetry_b", []):
        Q = P[I == f]
        out[0.0 if np.abs(Q[:, 1]).max() < np.abs(Q[:, 0]).max() else 90.0] = f
    return out


def _row(fr, f):
    return int(np.argmin(np.abs(fr - f)))


def _front_nose(cad, roles):
    P, I = cad.face_samples()
    return min(roles["hub"], key=lambda f: P[I == f][:, 2].mean())


def _rear_nose(cad, roles):
    P, I = cad.face_samples()
    return max(roles["hub"], key=lambda f: P[I == f][:, 2].mean())
