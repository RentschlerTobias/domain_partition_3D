"""Building block ``section_sweep``: sweep the band-grid region inside every embedded loop (the root section, shared
nodes with the band) outward along the surface patches that start on the loop - e.g. a blade with its fillet from
the hub to the tip.

Inputs: a band (band_layout) and a surface source with ``stages`` = [[patch (nu, nw, 3), ...], ...]: per stage the
patches in cyclic order around the section (the patch joints are the loop's pins), u along a patch, w outward; stage
k + 1 starts where stage k ends. The patches belong to loop 0; loop i is loop 0 turned by 2 pi i / symmetry about z.

Every stage is cut into levels on exact cylinders r = const (the last level of the last stage is the patches' end
w = 1, e.g. a blade tip); every boundary node of the root section keeps its patch and arc fraction on all levels;
the interior of a level is TFI + Winslow on the unrolled cylinder. Block corners of the section on a narrow strip
slide to its end; with ``corner_slide`` every other section block corner slides per level to where its corner cells
are best (slide_corners), else corners next to a patch joint keep the root's turning. Blocks: the root section's grid
blocks x stages.
Boundary names: <prefix> (side faces), <prefix>_tip (the end level).
"""

from __future__ import annotations

import numpy as np

from hexdp.blocks import Part
from hexdp.blocks.geom import arcfrac, at_fraction, rot_z, tfi, winslow_on_cylinder
from hexdp.contracts import ParamSpec


class SweepError(RuntimeError):
    pass


class SectionSweep:
    """Sweep the band grid inside every embedded loop outward along given surface patches (radial levels)."""

    name = "section_sweep"
    params = {
        "h": ParamSpec(0.04, "fine cell size along the sweep", unit="m", lower=1e-6),
        "grading": ParamSpec("0.5,1", "per stage: exponent of the level spacing (< 1: thick first layers, for a "
                             "fillet running out tangentially)"),
        "prefix": ParamSpec("blade", "boundary name prefix"),
        "normal_cross": ParamSpec(True, "turn the cross lines from the root grid's direction to the mid-line normal "
                                  "over the first stage"),
        "narrow_ratio": ParamSpec(0.02, "a first-stage patch whose outer edge is shorter than this share of the "
                                  "section's outer length (and than half its root edge) is a narrow strip (e.g. a blunt "
                                  "trailing edge): block corners on it move to its end", lower=0),
        "corner_slide": ParamSpec(False, "on every level, slide the section block corners along the level's loop to "
                                  "where the corner cells are best (where the loop turns most: round leading/trailing "
                                  "edges, smooth patch joints), one smooth path along the span per corner (side nodes "
                                  "respaced by arc length); replaces the patch-joint turning match (narrow-strip "
                                  "corners keep their move)"),
        "slide_window": ParamSpec(1.0, "corner slide: search window around the root position, in patches", lower=0),
        "slide_reach": ParamSpec(0.45, "corner slide: at most this share of the way to the next corner along a side "
                                 "(twice that, at most 0.9, to a side's next grid-line anchor)", lower=0, upper=0.9),
        "slide_shear": ParamSpec(1.0, "corner slide: exponent of the span edge's cosine in the corner cells' scaled "
                                 "Jacobian (1 = exact; larger = straighter along the span)", lower=0),
    }

    def run(self, inputs, params, ctx=None):
        band = next(v for v in inputs.values() if isinstance(v, dict) and v.get("kind") == "band")
        src = next(v for v in inputs.values() if isinstance(v, dict) and "stages" in v)
        grading = [float(x) for x in str(params["grading"]).split(",")]
        return section_sweep(band, src["stages"], h=params["h"], grading=grading, prefix=params["prefix"],
                             normal_cross=params["normal_cross"], narrow_ratio=params["narrow_ratio"],
                             corner_slide=str(params["corner_slide"]).strip().lower() in ("1", "true", "yes", "on"),
                             slide_window=float(params["slide_window"]),
                             slide_reach=float(params["slide_reach"]), slide_shear=float(params["slide_shear"]))


def _region(band, k):
    """Columns / rows of the band grid inside loop k (a rectangle of the tensor grid)."""
    from matplotlib.path import Path as MP

    m, C, P = band["mesh"], band["columns"], band["period"]
    oi, oj, G2 = m.oi, m.oj, band["G2"]
    NI = G2.shape[0]
    poly = MP(band["dom0"].loops[2 + k].closed())
    inside = []
    for c in range(C):
        for r in range(band["rows"]):
            I = (int(oi[c]) + int(oi[c + 1] if c + 1 < C else NI)) // 2 % NI
            J = (int(oj[r]) + int(oj[r + 1])) // 2
            x, z = m.X[G2[I, J]]
            if any(poly.contains_point((x + s * P, z)) for s in (-1, 0, 1)):
                inside.append((c, r))
    cs = sorted({c for c, _ in inside})
    rs = sorted({r for _, r in inside})
    if not inside or len(inside) != len(cs) * len(rs):
        raise SweepError(f"loop {k} is not a rectangle of the band grid: {inside}")
    if max(cs) - min(cs) + 1 != len(cs):                  # across the seam: start after the gap
        first = next(c for c in cs if (c - 1) % C not in cs)
        cs = [(first + j) % C for j in range(len(cs))]
    return cs, rs


def _length(c):
    return float(np.linalg.norm(np.diff(c, axis=0), axis=1).sum())


def narrow_patches(patches, ratio=0.02):
    """Patches of the first stage that are narrow strips at the end of the stage: (index, root length) of those whose
    outer edge (w = 1) is below ``ratio`` of the loop's outer length and below half the root edge - e.g. a blunt trailing
    edge that is a wide rounded closure at the hub and a thin strip on the blade. A block corner of the root grid that
    lies on such a strip would make the block side on it collapse; the sweep moves it to the strip's end."""
    L_end = np.array([_length(np.asarray(f)[:, -1]) for f in patches])
    L_root = np.array([_length(np.asarray(f)[:, 0]) for f in patches])
    return [(k, float(L_root[k])) for k in range(len(patches)) if L_end[k] < ratio * L_end.sum()
            and L_end[k] < 0.5 * L_root[k]]


def _respace(PHI, sides, move, npat, Lq=None):
    """Patch coordinates (patch index + arc fraction) of the boundary nodes after moving the anchor nodes in ``move``
    ({node: shift}); the other nodes of a side keep their relative spacing between the anchors. ``sides`` =
    [(nodes in order, anchor positions in it)]. With the patch lengths ``Lq`` the spacing is kept in arc length (else in
    patch coordinates). Returns None when the order along a side would be lost."""
    out = dict(PHI)
    if Lq is not None:
        Lq = np.asarray(Lq, float)
        cum = np.r_[0.0, np.cumsum(Lq)]
        Lt = cum[-1]

        def arc(x):
            n = np.floor(x).astype(int)
            k = n % npat
            return (n // npat) * Lt + cum[k] + (x - n) * Lq[k]

        def coord(s):
            cyc = np.floor(s / Lt)
            r = s - cyc * Lt
            k = np.clip(np.searchsorted(cum, r, side="right") - 1, 0, npat - 1)
            return cyc * npat + k + (r - cum[k]) / Lq[k]
    else:
        arc = coord = (lambda x: x)
    for nodes, anch in sides:
        ph = np.unwrap(np.array([PHI[n] for n in nodes]), period=npat)
        s = arc(ph)
        d = np.array([arc(ph[a] + move.get(nodes[a], 0.0)) - s[a] for a in anch])
        sg = 1.0 if s[-1] >= s[0] else -1.0
        new = s + np.interp(sg * s, sg * s[anch], d)               # np.interp wants increasing abscissae
        if np.any(np.diff(new) * sg <= 0):
            return None
        for n, v in zip(nodes, coord(new)):
            out[n] = float(v) % npat
    return out


class _Loop:
    """A level's section loop (patch curves in cyclic order) by arc length: patch coordinate (patch index + arc
    fraction) <-> arc position, points at arc positions (3D, and unrolled about the axis: (r phi, z))."""

    def __init__(self, curves):
        self.Lq = np.array([_length(c) for c in curves])
        self.cum = np.r_[0.0, np.cumsum(self.Lq)]
        self.L = float(self.cum[-1])
        self.npat = len(curves)
        self.P = np.vstack([c[:-1] for c in curves] + [curves[0][:1]])
        self.s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(self.P, axis=0), axis=1))]
        self.s *= self.L / self.s[-1]
        r0 = float(np.hypot(self.P[:, 0], self.P[:, 1]).mean())
        U = np.c_[r0 * np.unwrap(np.arctan2(self.P[:, 1], self.P[:, 0])), self.P[:, 2]]
        self.orient = np.sign(np.sum(U[:-1, 0] * U[1:, 1] - U[1:, 0] * U[:-1, 1])) or 1.0

    def arc(self, x):                                              # monotone in x (also beyond one turn)
        n = int(np.floor(x))
        k = n % self.npat
        return (n // self.npat) * self.L + self.cum[k] + (x - n) * self.Lq[k]

    def coord(self, s):
        s = s % self.L
        k = min(int(np.searchsorted(self.cum, s, side="right")) - 1, self.npat - 1)
        return k + (s - self.cum[k]) / self.Lq[k]

    def rel(self, s):                                              # signed arc offset, wrapped to (-L/2, L/2]
        return (s + self.L / 2) % self.L - self.L / 2

    def at(self, s):
        s = np.asarray(s, float) % self.L
        return np.stack([np.interp(s, self.s, self.P[:, k]) for k in range(3)], -1)


def corner_frame(loop, s_c, nbr, delta):
    """A section block corner at arc position s_c + delta on a level's loop: (corner point, signed in-plane sine,
    unit normal of the in-plane edges). The in-plane edges are the chords to the corner's neighbour nodes on its two
    block sides; sine > 0 for a convex turn of the loop. ``nbr`` = [(neighbour offset, next anchor offset)] (signed arc
    offsets from s_c) for the two sides; the side nodes between the corner and the next anchor keep their relative
    arc spacing (as _respace with arc lengths). ``delta``: array of corner shifts (arc length)."""
    delta = np.asarray(delta, float)
    C = loop.at(s_c + delta)
    ends = [loop.at(s_c + d1 + delta * (dA - d1) / dA) for d1, dA in nbr]
    a, b = ends if nbr[0][0] < 0 else ends[::-1]                  # a: behind the corner, b: ahead (loop order)
    u, v = a - C, b - C
    n = np.cross(v, u)
    nn = np.linalg.norm(n, axis=-1)
    # convexity: turn from (C - a) to (b - C) about the axis-outward normal, oriented by the loop's sense
    er = np.stack([C[..., 0], C[..., 1], np.zeros_like(C[..., 0])], -1)
    er /= np.linalg.norm(er, axis=-1, keepdims=True) + 1e-300
    sg = np.sign(np.einsum("...i,...i", n, er)) * loop.orient
    sine = sg * nn / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1) + 1e-300)
    return C, sine, n / (nn[..., None] + 1e-300)


def slide_corners(level_curves, PHI, corners, sides, root_curves, window=1.0, reach=0.45, shear=1.0, n_cand=81,
                  skip=()):
    """Generalised corner slide: on every level the section block corners move along the level's loop to where the
    corner cells are best, within ``window`` patches of their root position and ``reach`` of the way to the next
    corner along a side (2 reach, < 0.9, to the next grid-line anchor of a side), so the order is kept. One path per
    corner over the levels (dynamic programming, the root (band) node fixed) maximises the smallest scaled Jacobian of
    the corner cells' two corner nodes (in-plane sine x |cos| (span edge vs in-plane normal) ** ``shear``), then, among
    the paths keeping that minimum, the sum of their logs: the corner goes to where the loop turns most (round
    leading / trailing edges, smooth patch joints) and glides along the span without jumps (a jump tilts the span
    edges). ``level_curves``: per level after the root the patch curves;
    ``PHI``: root patch coordinates of the boundary nodes; ``sides``: [(nodes in order, anchor positions)].
    Returns per level {corner: shift in patch coordinates} (corners in ``skip`` untouched)."""
    loops = [_Loop(c) for c in [root_curves, *level_curves]]
    out = [dict() for _ in level_curves]
    for c in corners:
        if c in skip:
            continue
        sd = []
        for nodes, anch in sides:
            if c not in nodes:
                continue
            i = nodes.index(c)
            order, apos = (nodes, sorted(anch)) if i == 0 else (nodes[::-1], sorted(len(nodes) - 1 - a for a in anch))
            if len(order) < 2:
                continue
            nxt = next((a for a in apos if a > 0), len(order) - 1)
            sd.append((order[1], order[nxt]))
        if len(sd) != 2:
            continue
        x0 = PHI[c]
        cand, frames = [], []
        for lp in loops:
            s_c = lp.arc(x0)
            nbr = [(lp.rel(lp.arc(PHI[n1]) - s_c), lp.rel(lp.arc(PHI[nA]) - s_c)) for n1, nA in sd]
            dl = np.zeros(1)
            ok = all(d1 != 0 and dA != 0 and np.sign(d1) == np.sign(dA) and abs(d1) <= abs(dA) for d1, dA in nbr) \
                and np.sign(nbr[0][0]) != np.sign(nbr[1][0])
            if not ok:                                                # not a corner between two sides: leave it
                break
            if frames:
                lim = [(min(0.9, reach * (1 if nA in corners else 2)) * abs(dA), dA)
                       for (n1, nA), (d1, dA) in zip(sd, nbr)]
                lo = max(-min(a for a, dA in lim if dA < 0), lp.arc(x0 - window) - s_c)
                hi = min(min(a for a, dA in lim if dA > 0), lp.arc(x0 + window) - s_c)
                dl = np.unique(np.r_[np.linspace(min(lo, 0.0), max(hi, 0.0), n_cand), 0.0])
            cand.append(dl)
            frames.append(corner_frame(lp, s_c, nbr, dl))
        if len(frames) < len(loops):
            continue
        # Viterbi over the levels: transition l-1 -> l scores the two corner nodes of the cell between them.
        # Pass 1: the best reachable minimum (bottleneck); pass 2: the largest sum of log among the paths keeping it.
        cell = []
        for l in range(1, len(loops)):
            C0, s0, n0 = frames[l - 1]
            C1, s1, n1 = frames[l]
            w = C0[None, :, :] - C1[:, None, :]                      # (cand l, cand l-1, 3)
            w /= np.linalg.norm(w, axis=-1, keepdims=True) + 1e-300
            top = s1[:, None] * np.abs(np.einsum("jik,jk->ji", w, n1)) ** shear
            bot = s0[None, :] * np.abs(np.einsum("jik,ik->ji", w, n0)) ** shear
            cell.append((np.minimum(top, bot), np.log(np.maximum(top, 1e-4)) + np.log(np.maximum(bot, 1e-4))))
        Mp = np.full(1, np.inf)
        for cm, _ in cell:
            Mp = np.max(np.minimum(Mp[None, :], cm), axis=1)
        m_star = float(Mp.max()) - 1e-9
        Vp, back = np.zeros(1), []
        for cm, sc in cell:
            tr = Vp[None, :] + np.where(cm >= m_star, sc, -np.inf)
            bk = np.argmax(tr, axis=1)
            Vp = tr[np.arange(len(tr)), bk]
            back.append(bk)
        j = int(np.argmax(Vp))
        for l in range(len(loops) - 1, 0, -1):
            d = float(cand[l][j])
            if d != 0.0:
                lp = loops[l]
                x = lp.coord(lp.arc(x0) + d)
                out[l - 1][c] = (x - x0 + lp.npat / 2) % lp.npat - lp.npat / 2
            j = int(back[l - 1][j])
    return out


BLEND_SHARE = 0.0


def section_sweep(band, stages, h=0.04, grading=(0.5, 1.0), prefix="blade", normal_cross=True, narrow_ratio=0.02,
                  corner_slide=False, slide_window=1.0, slide_reach=0.45, slide_shear=1.0):
    m, C, P, R = band["mesh"], band["columns"], band["period"], band["r"]
    NB = int(band.get("symmetry", 1))
    oi, oj, G2 = m.oi, m.oj, band["G2"]
    NI = G2.shape[0]
    n_loops = len(band["dom0"].loops) - 2
    stages = [[np.asarray(f, float) for f in st] for st in stages]
    # radii of the stage ends (mean over the patch ends), levels per stage
    r_end = [float(np.mean([np.hypot(f[:, -1, 0], f[:, -1, 1]).mean() for f in st])) for st in stages]
    r_tip_min = min(float(np.hypot(f[:, -1, 0], f[:, -1, 1]).min()) for f in stages[-1])
    # the first stage starts where its patches start: R, or above it when the flat part of a fillet belongs to the
    # hub surface (band_layout lifted the root section onto that radius)
    r0 = float(np.mean([np.hypot(f[:, 0, 0], f[:, 0, 1]).mean() for f in stages[0]]))
    r_start = [r0] + r_end[:-1]
    levels = []                                      # per stage: radii of the levels after the stage start
    for k, st in enumerate(stages):
        n = max(2, int(round((r_end[k] - r_start[k]) / h)))
        g = grading[k] if k < len(grading) else 1.0
        rr = r_start[k] + (r_end[k] - r_start[k]) * np.linspace(0, 1, n + 1) ** g
        if k == len(stages) - 1:                     # the end level is the real tip (w = 1), not a cylinder
            rr[-2] = min(rr[-2], r_tip_min - 1e-3 * (r_end[k] - R))
            rr = np.r_[rr[:-1], np.nan]
        levels.append(rr[1:])
    pts = list(band["points"])
    grids = []
    for k in range(n_loops):
        ang = 2 * np.pi * (k % max(NB, 1)) / max(NB, 1) if NB > 1 else 0.0
        if NB > 1 and n_loops != NB:
            raise SweepError(f"{n_loops} loops for symmetry {NB}: one loop per symmetric copy expected")
        st_k = [[rot_z(f, ang) for f in st] for st in stages]
        cs, rs = _region(band, k)
        Is = []
        for c in cs:
            a, b = int(oi[c]), int(oi[c + 1]) if c + 1 < C else NI
            Is += [i % NI for i in range(a, b)]
        Is.append(int(oi[cs[-1] + 1]) % NI if cs[-1] + 1 < C else 0)
        Js = list(range(int(oj[rs[0]]), int(oj[rs[-1] + 1]) + 1))
        S0 = G2[np.ix_(Is, Js)]
        ni, nj = S0.shape
        # root boundary node -> (patch, arc fraction) on the first stage's patch curves at w = 0
        pieces0 = []
        for f in st_k[0]:
            c3 = f[:, 0]
            pieces0.append(np.c_[R * np.unwrap(np.arctan2(c3[:, 1], c3[:, 0])), c3[:, 2]])
        bidx = ([(i, 0) for i in range(ni)] + [(ni - 1, j) for j in range(1, nj)]
                + [(i, nj - 1) for i in range(ni - 2, -1, -1)] + [(0, j) for j in range(nj - 2, 0, -1)])
        loc = {}
        for (i, j) in bidx:
            x = m.X[S0[i, j]]
            best = None
            for pi, Q in enumerate(pieces0):
                for s_ in (-1, 0, 1):
                    d = np.linalg.norm(Q + [s_ * P, 0] - x, axis=1)
                    qn = int(np.argmin(d))
                    if best is None or d[qn] < best[0]:
                        best = (d[qn], pi, arcfrac(Q)[qn])
            loc[(i, j)] = best[1:]

        def at_r(F, r):
            if np.isnan(r):
                return F[:, -1]
            Rw = np.hypot(F[..., 0], F[..., 1])
            return np.array([[np.interp(r, Rw[u], F[u, :, c]) for c in range(3)] for u in range(F.shape[0])])

        ic = [0]
        for c in cs:
            ic.append(ic[-1] + int((oi[c + 1] if c + 1 < C else NI) - oi[c]))
        jc = [int(oj[r] - oj[rs[0]]) for r in rs] + [int(oj[rs[-1] + 1] - oj[rs[0]])]

        def side_index(curves, off, ij, locl):
            pi, t = locl[ij]
            return off[pi] + t * (len(curves[pi]) - 1)

        def reorient(L, curves, w, locl):
            """Turn the interior cross lines (rows jc between the caps) towards the normal of the mid line by the
            weight w: their end points move along the long sides (i = 0, ni-1) to the intersections of the mid-line
            normal at the cross line's middle, blended with the patch-fraction position; the other side nodes keep
            their spacing between the new anchors. Returns the new boundary (interior left to TFI/Winslow)."""
            if w <= 0 or len(jc) < 3:
                return L
            off = np.cumsum([0] + [len(c) - 1 for c in curves])
            loop = np.vstack([c[:-1] for c in curves])
            n_lp = len(loop)
            rr = float(np.hypot(loop[:, 0], loop[:, 1]).mean())
            ref = np.arctan2(L[0, 0, 1], L[0, 0, 0])

            def u2(Y):                                   # unrolled 2D about the section
                ph = np.arctan2(Y[..., 1], Y[..., 0]) - ref
                ph = (ph + np.pi) % (2 * np.pi) - np.pi
                return np.stack([rr * ph, Y[..., 2]], -1)
            L0 = winslow_on_cylinder(tfi(L.copy()))
            mid = ni // 2
            new = L.copy()
            for i_side in (0, ni - 1):
                # the side as a loop path from the j=0 corner to the j=nj-1 corner (through the side's middle)
                k0 = side_index(curves, off, (i_side, 0), locl) % n_lp
                k1 = side_index(curves, off, (i_side, nj - 1), locl) % n_lp
                km = side_index(curves, off, (i_side, nj // 2), locl) % n_lp
                span_f = (k1 - k0) % n_lp
                fwd = (km - k0) % n_lp <= span_f
                steps = span_f if fwd else (k0 - k1) % n_lp
                q = np.linspace(0, steps, int(np.ceil(steps)) * 4 + 2)
                kk = (k0 + q) % n_lp if fwd else (k0 - q) % n_lp
                lo = np.floor(kk).astype(int)
                fr = (kk - lo)[:, None]
                path3 = (1 - fr) * loop[lo % n_lp] + fr * loop[(lo + 1) % n_lp]
                path2 = u2(path3)
                arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path2, axis=0), axis=1))]
                # current anchors (arc positions of the side nodes) and the new ones of the cross lines
                node2 = u2(L[i_side])
                s_nodes = np.array([arc[np.argmin(np.linalg.norm(path2 - p_, axis=1))] for p_ in node2])
                s_new = s_nodes.copy()
                for jj in jc[1:-1]:
                    C2 = u2(L0[mid, jj])
                    tvec = u2(L0[mid, min(jj + 1, nj - 1)]) - u2(L0[mid, max(jj - 1, 0)])
                    nvec = np.array([-tvec[1], tvec[0]])
                    d = (path2 - C2) @ (tvec / (np.linalg.norm(tvec) + 1e-300))   # along the mid line
                    sgn = np.sign(d)
                    hits = np.flatnonzero(sgn[:-1] * sgn[1:] <= 0)
                    if not len(hits):
                        continue
                    h = hits[np.argmin(np.abs(arc[hits] - s_nodes[jj]))]
                    t_ = d[h] / (d[h] - d[h + 1]) if d[h] != d[h + 1] else 0.0
                    s_hit = arc[h] + t_ * (arc[h + 1] - arc[h])
                    s_new[jj] = (1 - w) * s_nodes[jj] + w * s_hit
                # the other nodes keep their relative spacing between consecutive anchors
                anchors = [0, *jc[1:-1], nj - 1]
                for a_, b_ in zip(anchors[:-1], anchors[1:]):
                    if s_nodes[b_] == s_nodes[a_]:
                        continue
                    for j in range(a_ + 1, b_):
                        f = (s_nodes[j] - s_nodes[a_]) / (s_nodes[b_] - s_nodes[a_])
                        s_new[j] = s_new[a_] + f * (s_new[b_] - s_new[a_])
                if np.any(np.diff(s_new) <= 0):            # order lost: keep the patch fractions on this side
                    continue
                for j in range(1, nj - 1):
                    new[i_side, j] = np.array([np.interp(s_new[j], arc, path3[:, c]) for c in range(3)])
            return new

        # narrow strips: root block corners on them move to the strip's end as the strip narrows
        npat = len(st_k[0])
        PHI = {ij: pi + t for ij, (pi, t) in loc.items()}
        sides = [([(0, j) for j in range(nj)], jc), ([(ni - 1, j) for j in range(nj)], jc),
                 ([(i, 0) for i in range(ni)], ic), ([(i, nj - 1) for i in range(ni)], ic)]
        sides = [(nodes, list(anch)) for nodes, anch in sides]
        corners = [(0, 0), (ni - 1, 0), (0, nj - 1), (ni - 1, nj - 1)]
        anchors = {n for nodes, anch in sides for n in (nodes[a] for a in anch)}
        strips = narrow_patches(st_k[0], narrow_ratio)
        root_curves = [f[:, 0] for f in st_k[0]]

        def wrap(d):
            return (d + npat / 2) % npat - npat / 2

        def tangent_turn(curves):
            """Cumulative turning angle (rad, signed) along the loop of a level, from patch joint 0, at the sample
            points: returns (patch coordinate of the samples, turning)."""
            pts, crd = [], []
            for k, c in enumerate(curves):
                pts.append(np.c_[np.unwrap(np.arctan2(c[:, 1], c[:, 0])) * np.hypot(c[0, 0], c[0, 1]), c[:, 2]])
                crd.append(k + arcfrac(c))
            seg = np.vstack([np.diff(p, axis=0) for p in pts])
            crd = np.concatenate([x[:-1] + 0.5 * np.diff(x) for x in crd])    # at the segments' midpoints
            ang = np.unwrap(np.arctan2(seg[:, 1], seg[:, 0]))
            return crd, ang

        def turn_at(curves, v, jn):
            """Patch coordinate on a level where the tangent has turned from the joint jn as much as at the root
            coordinate v (the same direction), None if it does not reach so far within the patch next to the joint."""
            def turn(cv, x):
                crd, ang = tangent_turn(cv)
                return crd, ang
            c0, a0 = tangent_turn(root_curves)
            c1, a1 = tangent_turn(curves)
            sgn = np.sign(wrap(v - jn))
            lo, hi = sorted((jn, v if abs(wrap(v - jn)) == abs(v - jn) else jn + wrap(v - jn)))

            def at(crd, ang, x):
                return np.interp(x % npat, crd, ang)
            ref = at(c0, a0, jn % npat)
            want = at(c0, a0, v % npat) - ref
            if abs(want) < np.radians(10):
                return None
            ref1 = at(c1, a1, jn % npat)
            xs = (jn + sgn * np.linspace(0, 0.5, 400)) % npat
            if sgn < 0 and jn == 0:
                xs = (npat + sgn * np.linspace(0, 0.5, 400)) % npat
            tr = np.array([at(c1, a1, x) for x in xs]) - ref1
            hit = np.flatnonzero(tr * np.sign(want) >= abs(want))
            if not len(hit):
                return None
            x = jn + sgn * np.linspace(0, 0.5, 400)[hit[0]]
            return x

        def locations(curves, mu=1.0, slide=None):
            """(patch, fraction) of the boundary nodes on a level: the root's, except block corners on a narrow strip
            move (by the narrowing of the strip) to its nearer end, and the anchor nodes there (where a grid line ends
            at the patch joint) beyond the joint, on the next patch, as far as the opposite side's nodes of the same
            rows are from the corner (the rows keep crossing the section instead of fanning into the strip)."""
            Lq = np.array([_length(c) for c in curves])
            cum = np.r_[0.0, np.cumsum(Lq)]

            def arc(v):                                         # arc length position of a patch coordinate
                k = int(np.floor(v)) % npat
                return cum[k] + (v - np.floor(v)) * Lq[k]

            def coord(sx):                                      # inverse of arc
                sx = sx % cum[-1]
                k = int(np.searchsorted(cum, sx, side="right")) - 1
                return k + (sx - cum[k]) / Lq[k]
            move = {}
            for q, L0 in strips:
                lam = mu * float(np.clip((1 - Lq[q] / L0) / 0.9, 0, 1))
                if lam <= 0:
                    continue
                for c in corners:
                    dq = wrap(PHI[c] - q - 0.5)                     # signed position inside the strip q .. q + 1
                    if abs(dq) >= 0.48:
                        continue
                    end = q + 1 if dq > 0 else q                     # nearer end of the strip
                    sgn = 1.0 if dq > 0 else -1.0
                    move[c] = lam * wrap(end - PHI[c])
                    opp = (ni - 1 - c[0], c[1])                      # the same cap's other corner
                    for n in anchors - {c}:
                        if abs(wrap(PHI[n] - end)) < 0.02:
                            n_o = (ni - 1 - n[0], n[1]) if n[0] in (0, ni - 1) else n
                            ell = abs(arc(PHI[opp]) - arc(PHI[n_o])) if n_o in PHI and opp in PHI else 0.0
                            ell = min(ell, 0.45 * Lq[(q + 1) % npat if dq > 0 else (q - 1) % npat])
                            tgt = coord(arc(end) + sgn * ell)
                            move[n] = lam * wrap(tgt - PHI[n])
            if slide is not None:                                    # generalised corner slide (per level, smooth)
                strip_moves = dict(move)
                move.update({c: v for c, v in slide.items() if c not in strip_moves})
                # sides with narrow-strip moves keep the patch-coordinate spacing (as without the slide)
                s_strip = [sd for sd in sides if any(n in strip_moves for n in sd[0])]
                s_arc = [sd for sd in sides if not any(n in strip_moves for n in sd[0])]
                ph = _respace(PHI, s_arc, move, npat, Lq) if move else None
                ph2 = _respace(PHI, s_strip, move, npat) if ph is not None and s_strip else {}
                if ph is not None and ph2 is not None:
                    ph.update({n: ph2[n] for sd in s_strip for n in sd[0]})
                else:
                    ph = None
                if ph is None and strip_moves:
                    ph = _respace(PHI, sides, strip_moves, npat)
                ph = PHI if ph is None else ph
                return {ij: (int(np.floor(v)) % npat, v - np.floor(v)) for ij, v in ph.items()}
            for c in corners:                                        # corners next to a patch joint: keep their turning
                if c in move:
                    continue
                jn = int(round(PHI[c])) % npat
                if abs(wrap(PHI[c] - jn)) > 0.25 or abs(wrap(PHI[c] - jn)) < 0.003:
                    continue
                ph_t = turn_at(curves, PHI[c], jn)
                if ph_t is not None:
                    dphi = wrap(ph_t - PHI[c])
                    for nodes, anch in sides:                        # not past the middle to the next anchor ahead
                        if c in nodes:
                            ahead = [wrap(PHI[nodes[a]] - PHI[c]) * np.sign(dphi) for a in anch if nodes[a] != c]
                            ahead = [x for x in ahead if x > 0]
                            if ahead:
                                dphi = np.sign(dphi) * min(abs(dphi), 0.9 * min(ahead))
                    move[c] = mu * dphi
            ph = _respace(PHI, sides, move, npat) if move else None
            ph = PHI if ph is None else ph
            return {ij: (int(np.floor(v)) % npat, v - np.floor(v)) for ij, v in ph.items()}

        def level(curves, w=0.0, mu=1.0, slide=None):
            L = np.zeros((ni, nj, 3))
            locl = locations(curves, mu, slide)
            for (i, j), (pi, t) in locl.items():
                L[i, j] = at_fraction(curves[pi], np.array([t]))[:, 0]
            return winslow_on_cylinder(tfi(reorient(L, curves, w, locl)))
        n_lv = sum(len(lv) for lv in levels)
        ids = np.zeros((ni, nj, n_lv + 1), int)
        ids[:, :, 0] = S0
        bounds = [0]
        r_first_end = r_end[0]
        # the cross lines turn over the first stage, but at least over BLEND_SHARE of the root-tip distance (a short
        # first stage, e.g. the steep rest of a fillet lifted into the hub surface, turned them too fast)
        r_blend = max(r_first_end, r0 + BLEND_SHARE * (r_tip_min - r0))
        plan = []                                    # per level: stage, curves, cross-line weight, radius
        for sk, (faces, rr) in enumerate(zip(st_k, levels)):
            for r in rr:
                # cross lines turn from the hub grid's direction (root) to the mid-line normal over the first stage
                w = 1.0 if np.isnan(r) else float(np.clip((r - r0) / (r_blend - r0), 0, 1))
                curves = [at_r(F, r) for F in faces]
                r_lv = float(np.mean([np.hypot(c[:, 0], c[:, 1]).mean() for c in curves]))
                plan.append((sk, curves, w, r_lv))
            bounds.append(len(plan))
        slides = [None] * len(plan)
        if corner_slide:
            strip_c = set()
            for q, _ in strips:                      # corners on a narrow strip keep the strip move
                strip_c |= {c for c in corners if abs(wrap(PHI[c] - q - 0.5)) < 0.48}
            slides = slide_corners([p[1] for p in plan], PHI, corners, sides, root_curves, window=slide_window,
                                   reach=slide_reach, shear=slide_shear, skip=strip_c)
        for li, (sk, curves, w, _) in enumerate(plan):
            L = level(curves, w if normal_cross else 0.0, min(1.0, 2.0 * w), slides[li])
            for i in range(ni):
                for j in range(nj):
                    pts.append(L[i, j])
                    ids[i, j, li + 1] = len(pts) - 1
        for a in range(len(cs)):
            for b in range(len(rs)):
                for k0, k1 in zip(bounds[:-1], bounds[1:]):
                    grids.append(ids[ic[a]:ic[a + 1] + 1, jc[b]:jc[b + 1] + 1, k0:k1 + 1])
    tip_r = 0.98 * r_tip_min

    def label(F):
        r = np.hypot(F[:, 0], F[:, 1])
        if np.abs(r - r0).max() < 1e-6 * max(r0, 1.0):
            return None                              # the root: interior once composed with the band's solid
        return f"{prefix}_tip" if r.min() >= tip_r else prefix
    return Part(prefix, np.array(pts), grids, label, {"blocks": len(grids), "stages": len(stages),
                                                      "levels": [len(lv) for lv in levels]})
