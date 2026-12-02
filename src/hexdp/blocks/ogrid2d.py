"""Two-dimensional grids of the O-grid runner blocking (pure numpy): the cross-section of a blade and the hub
surface around it, both in unrolled coordinates (x = rho phi, z) of a surface of revolution.

Blade cross-section (``section_grid``) - an O-grid around a core::

        side_b (wall) ------------------------------------
       /   O-layer   |   core: n_side x n_cap cells   |   \\      the core lies along the camber line; its
      LE  ----------- ---------------------------------  TE      four corners sit a little behind the patch
       \\   O-layer   |                                 |   /      joints, so the radial edges of the O-layer
        side_a (wall) ------------------------------------         leave them diagonally (no 180 deg corner)

The wall loop is given as four patches in cyclic order [side_a, le, side_b, te], each running from one patch joint
to the next. Side nodes sit at equal arc fractions of their side (side_a and the reversed side_b are paired by
fraction: the core's cross lines join a pair), cap nodes at equal arc fractions of the cap.

Hub surface (``hub_grid``) - an O-grid between a wall ring (e.g. the blade footprint) and the sector boundary
(the two ring ends z = z0, z1 and the two periodic lines, which are copies by one pitch): one block per wall patch,
each wall patch faces one side of the sector (the caps the ring ends, the blade sides the periodic lines).
Elliptic (Winslow) smoothing with the rings fixed; near the wall the grid lines leave the wall at right angles.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hexdp.blocks.geom import arcfrac, at_fraction
from hexdp.strategies.turbo.layout2d import winslow


# ------------------------------------------------------------------------------------------------ quality
def quad_sj(X):
    """Smallest corner scaled Jacobian of every cell of a structured grid X (ni, nj, 2) (open in both directions);
    the sign is relative to the grid's majority orientation (the sign of the median corner)."""
    A, B, C, D = X[:-1, :-1, :2], X[1:, :-1, :2], X[1:, 1:, :2], X[:-1, 1:, :2]
    corners = []
    for p, q, r in ((A, B, D), (B, C, A), (C, D, B), (D, A, C)):
        u, w = q - p, r - p
        cr = u[..., 0] * w[..., 1] - u[..., 1] * w[..., 0]
        corners.append(cr / np.maximum(np.linalg.norm(u, axis=-1) * np.linalg.norm(w, axis=-1), 1e-300))
    corners = np.stack(corners, -1)
    return (corners * (np.sign(np.median(corners)) or 1.0)).min(axis=-1)


def closed(X):
    """A grid periodic in i (ni, nj, 2) with its first column repeated at the end (for quad_sj)."""
    return np.concatenate([X, X[:1]], axis=0)


# ------------------------------------------------------------------------------------------------ section
@dataclass
class SectionGrid:
    """O-grid of a blade cross-section.

    ring: (N, n_o + 1, 2), i around the wall (N = 2 (n_side + n_cap), starting at the joint te -> side_a),
          j = 0 on the wall, j = n_o on the core boundary.
    core: (n_side + 1, n_cap + 1, 2), i along the camber from the TE end to the LE end, k from side_a to side_b.
    """
    ring: np.ndarray
    core: np.ndarray
    n_side: int
    n_cap: int

    @property
    def joints(self):
        """Ring indices of the four patch joints (block corners on the wall)."""
        ns, nc = self.n_side, self.n_cap
        return [0, ns, ns + nc, 2 * ns + nc]

    def min_sj(self):
        return float(min(quad_sj(closed(self.ring)).min(), quad_sj(self.core).min()))


def core_ring_order(core):
    """The boundary nodes of a core grid (n_side + 1, n_cap + 1) in the ring's cyclic order: side_a (TE -> LE),
    LE cap (a -> b), side_b (LE -> TE), TE cap (b -> a); returns (N, ...) without repeating the start."""
    ns, nc = core.shape[0] - 1, core.shape[1] - 1
    return np.concatenate([core[:, 0], core[ns, 1:], core[ns - 1::-1, nc], core[0, nc - 1:0:-1]], axis=0)


def section_grid(patches, n_side, n_cap, n_o=1, beta=None, corner_shift=1.0):
    """O-grid of the region inside a closed wall loop of four patches [side_a, le, side_b, te] (2D polylines,
    each from its start joint to its end joint).

    ``beta``: share of the local thickness taken by the O-layer on each side (default: O-layer cells as thick
    as the core cells, n_o / (n_cap + 2 n_o)). ``corner_shift``: the core corners move this many O-layer
    thicknesses away from the caps along the camber (1: the radial edge from the joint runs at about 45 deg)."""
    A, le, B, te = [np.asarray(p, float) for p in patches]
    Br = B[::-1]                                                  # side_b from the TE joint to the LE joint
    if beta is None:
        beta = n_o / (n_cap + 2.0 * n_o)
    t = np.linspace(0.0, 1.0, n_side + 1)
    Wa, Wb = at_fraction(A, t).T, at_fraction(Br, t).T
    L_side = 0.5 * (_length(A) + _length(B))
    d_le = min(0.25, corner_shift * beta * np.linalg.norm(A[-1] - Br[-1]) / L_side)
    d_te = min(0.25, corner_shift * beta * np.linalg.norm(A[0] - Br[0]) / L_side)
    tc = d_te + (1.0 - d_te - d_le) * t
    a, b = at_fraction(A, tc).T, at_fraction(Br, tc).T
    f = beta + (1.0 - 2.0 * beta) * np.linspace(0.0, 1.0, n_cap + 1)
    core = a[:, None, :] + f[None, :, None] * (b - a)[:, None, :]
    s = np.linspace(0.0, 1.0, n_cap + 1)
    W_le, W_te = at_fraction(le, s).T, at_fraction(te, s).T
    wall = np.concatenate([Wa, W_le[1:], Wb[-2::-1], W_te[1:-1]], axis=0)
    inner = core_ring_order(core)
    m = np.linspace(0.0, 1.0, n_o + 1)
    ring = wall[:, None, :] + m[None, :, None] * (inner - wall)[:, None, :]
    return SectionGrid(ring, core, n_side, n_cap)


class WallLoop:
    """A closed wall loop given as four patches in cyclic order [side_a, le, side_b, te] (polylines, each from its
    start joint to its end joint), by arc length s in [0, L): points, the nose / tail apex (middle of the le / te
    patch) and the four arcs between any four joints (arc positions, the joint te|a first)."""

    def __init__(self, patches):
        P = [np.asarray(p, float) for p in patches]
        self.P = np.vstack([p[:-1] for p in P] + [P[0][:1]])
        self.s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(self.P, axis=0), axis=1))]
        self.L = float(self.s[-1])
        start = np.cumsum([0.0] + [_length(p) for p in P])
        self.c_le, self.c_te = 0.5 * (start[1] + start[2]), 0.5 * (start[3] + start[4])

    def at(self, t):
        t = np.asarray(t, float) % self.L
        return np.stack([np.interp(t, self.s, self.P[:, k]) for k in range(self.P.shape[1])], -1)

    def normal(self, t, eps=None):
        """Unit outward normal (first two coordinates) at arc positions t."""
        eps = eps or 1e-3 * self.L
        d = self.at(np.asarray(t) + eps)[..., :2] - self.at(np.asarray(t) - eps)[..., :2]
        x, y = self.P[:, 0], self.P[:, 1]
        ccw = np.sum(x[:-1] * y[1:] - x[1:] * y[:-1]) > 0
        n = np.stack([d[..., 1], -d[..., 0]], -1) * (1.0 if ccw else -1.0)
        return n / np.linalg.norm(n, axis=-1, keepdims=True)

    def cap_joints(self, kappa=1.5):
        """Joints of short caps: each cap centred on its apex, ending where its arc length is ``kappa`` times the
        distance between its ends (a round nose of radius rho: about 0.4 rho behind the tangent points), at most
        40 % of the way to the other apex. Returns arc positions [te|a, a|le, le|b, b|te] (increasing)."""
        def half(c, h_max):
            f = lambda m: 2 * m - kappa * np.linalg.norm(self.at(c + m) - self.at(c - m))   # noqa: E731
            if f(h_max) < 0:
                return h_max
            lo, hi = 1e-9 * self.L, h_max
            for _ in range(60):
                m = 0.5 * (lo + hi)
                lo, hi = (m, hi) if f(m) < 0 else (lo, m)
            return 0.5 * (lo + hi)
        gap = 0.5 * (self.c_te - self.c_le)
        h_le, h_te = half(self.c_le, 0.4 * gap), half(self.c_te, 0.4 * gap)
        return np.array([self.c_te + h_te - self.L, self.c_le - h_le, self.c_le + h_le, self.c_te - h_te])

    def arcs(self, joints, n=400):
        """The four arcs [side_a, le, side_b, te] between the joints (polylines of n points)."""
        j = np.r_[joints, joints[0] + self.L]
        return [self.at(np.linspace(j[k], j[k + 1], n)) for k in range(4)]


def cap_patches(patches, kappa=1.5):
    """The wall loop re-split into [side_a, le, side_b, te] with short caps (WallLoop.cap_joints). Long cap patches
    (a thin tail wrapped by a cap patch) would make the cap block a long fan onto a short core side."""
    loop = WallLoop(patches)
    return loop.arcs(loop.cap_joints(kappa))


def _length(P):
    return float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())


def camber_points(sec: SectionGrid):
    """Mid points of the core's cross lines plus the LE and TE wall apexes: a camber polyline from TE to LE."""
    ns, nc = sec.n_side, sec.n_cap
    mid = 0.5 * (sec.core[:, 0] + sec.core[:, -1])
    W = sec.ring[:, 0]
    le_apex = W[ns + nc // 2] if nc % 2 == 0 else 0.5 * (W[ns + nc // 2] + W[ns + nc // 2 + 1])
    j_te = 2 * ns + nc
    te = np.r_[W[j_te:], W[:1]]
    te_apex = te[len(te) // 2] if len(te) % 2 else 0.5 * (te[len(te) // 2 - 1] + te[len(te) // 2])
    return np.vstack([te_apex, mid, le_apex])


# ------------------------------------------------------------------------------------------------ hub surface
def periodic_line(camber, pitch, z0, z1, fade=1.0):
    """The lower periodic line x = x_p(z) of the sector, z0 <= z <= z1: the camber line moved by half a pitch
    (the middle between neighbouring blades); beyond the blade it continues with the camber's end slope fading
    to axial over ``fade`` x the ring overhang (quadratically). Returns a callable x_p(z); the upper line is
    x_p(z) + pitch."""
    C = np.asarray(camber, float)
    C = C[np.argsort(C[:, 1])]
    zc, xc = C[:, 1], C[:, 0] - 0.5 * pitch
    za, zb = zc[0], zc[-1]
    k = max(1, len(zc) // 8)                                         # end slopes over the last eighth of the camber
    sa = (xc[k] - xc[0]) / max(zc[k] - zc[0], 1e-300)
    sb = (xc[-1] - xc[-1 - k]) / max(zc[-1] - zc[-1 - k], 1e-300)

    def ext(d, s, D):
        """Run-out of slope s over distance D: x offset after d (slope s at d = 0, 0 from d = D on)."""
        d = np.minimum(d, D)
        return s * d * (1.0 - d / (2.0 * D))

    def x_p(z):
        z = np.asarray(z, float)
        out = np.interp(z, zc, xc)
        lo, hi = z < za, z > zb
        out[lo] = xc[0] - ext(za - z[lo], sa, max(fade * (za - z0), 1e-300))
        out[hi] = xc[-1] + ext(z[hi] - zb, sb, max(fade * (z1 - zb), 1e-300))
        return out
    return x_p


def ray_fractions(P, N, line):
    """Arc fractions along a polyline ``line`` where the rays P + t N (t > 0) first hit it; a ray that misses gets
    the fraction of the line point nearest to P."""
    A, B = line[:-1], line[1:]
    s = arcfrac(line)
    out = np.empty(len(P))
    for k, (p, n) in enumerate(zip(P, N)):
        d = B - A
        den = n[0] * d[:, 1] - n[1] * d[:, 0]
        w = A - p
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (w[:, 0] * d[:, 1] - w[:, 1] * d[:, 0]) / den
            u = (w[:, 0] * n[1] - w[:, 1] * n[0]) / den
        ok = np.isfinite(t) & (t > 0) & (u >= 0) & (u <= 1)
        if ok.any():
            i = np.flatnonzero(ok)[np.argmin(t[ok])]
            out[k] = s[i] + u[i] * (s[i + 1] - s[i])
        else:
            out[k] = s[np.argmin(np.linalg.norm(line - p, axis=1))]
    return out


def _monotone(f, share):
    """Fractions f (first 0, last 1) made increasing and blended with equal spacing: (1 - share) uniform + share f."""
    f = np.clip(np.maximum.accumulate(np.asarray(f, float)), 0.0, 1.0)
    f[0], f[-1] = 0.0, 1.0
    return (1 - share) * np.linspace(0.0, 1.0, len(f)) + share * f


def sector_outline(sec_wall, joints, camber, pitch, z0, z1, n_side, n_cap, fade=1.0, project=0.7):
    """Nodes of the sector boundary in the order of the wall ring (one outer node per wall node): each wall patch
    faces one sector side - the caps the ring ends (the LE cap the nearer one), the blade sides the periodic
    lines (the side lying to lower x the lower line). The nodes of a side are where the wall normals of its wall
    nodes hit it (blended by ``project`` with equal spacing): the grid lines between wall and boundary then run
    straight out, no strong fan at a cap. Both periodic lines get the same arc fractions (the mean of their two
    sides), so the upper line's nodes are the lower line's moved by one pitch."""
    W = np.asarray(sec_wall, float)
    j0, j1, j2, j3 = joints
    x_p = periodic_line(camber, pitch, z0, z1, fade)
    le_apex, te_apex = camber[-1], camber[0]
    z_le, z_te = (z0, z1) if le_apex[1] < te_apex[1] else (z1, z0)
    side_a = W[j0:j1 + 1]
    a_low = np.mean(side_a[:, 0] - np.interp(side_a[:, 1], np.sort(camber[:, 1]),
                                             camber[np.argsort(camber[:, 1]), 0])) < 0
    zz = np.linspace(z0, z1, 2001)
    line = np.c_[x_p(zz), zz]
    if z_te == z1:
        line = line[::-1]                                          # TE end -> LE end
    la, lb = (line, line + [pitch, 0.0]) if a_low else (line + [pitch, 0.0], line)
    Nw = wall_normals(W)
    if np.mean(np.sum(Nw[j0:j1 + 1] * (la[len(la) // 2] - W[j0:j1 + 1]), axis=1)) < 0:
        Nw = -Nw
    wb = np.r_[j2:j3 + 1][::-1]                                    # side_b from the TE joint to the LE joint
    f = 0.5 * (ray_fractions(W[j0:j1 + 1], Nw[j0:j1 + 1], la) + ray_fractions(W[wb], Nw[wb], lb))
    t = _monotone(f, project)
    pa, pb = at_fraction(la, t).T, at_fraction(lb, t).T
    e_le = np.linspace(pa[-1], pb[-1], 200)
    e_te = np.linspace(pb[0], pa[0], 200)
    i_le = np.r_[j1:j2 + 1]
    i_te = np.r_[j3:len(W) + 1] % len(W)
    end_le = at_fraction(e_le, _monotone(ray_fractions(W[i_le], Nw[i_le], e_le), project)).T
    end_te = at_fraction(e_te, _monotone(ray_fractions(W[i_te], Nw[i_te], e_te), project)).T
    return np.concatenate([pa, end_le[1:], pb[-2::-1], end_te[1:-1]], axis=0)


def hub_grid(wall, outer, n_out, iters=4000, wall_normal=0.3, X_init=None, slide=(), rounds=8, relax=0.5):
    """O-grid between a wall ring and the sector outline (both (N, 2), node i of one facing node i of the other):
    straight lines with n_out cells (or ``X_init``), then Winslow smoothing (rings fixed), then the lines near the
    wall turned to the wall normal. ``slide``: indices of outline nodes on straight ends z = const that may slide
    along the end: in ``rounds`` rounds each moves (by ``relax``) to below its inner neighbour (the grid line meets
    the end at right angles), keeping the order. Returns (N, n_out + 1, 2), j = 0 on the wall."""
    W, O = np.asarray(wall, float), np.asarray(outer, float)
    m = np.linspace(0.0, 1.0, n_out + 1)
    X = W[:, None, :] + m[None, :, None] * (O - W)[:, None, :] if X_init is None else np.array(X_init, float)
    if n_out < 2:
        return X
    slide = np.asarray(sorted(slide), int)
    for r in range(rounds if len(slide) else 1):
        X, _ = winslow(X, np.zeros(X.shape[:2], bool), iters=iters if r == 0 else iters // 4)
        if len(slide):
            X[slide, -1, 0] = slide_end(X[:, -1, 0], X[:, -2, 0], slide, relax)
    if wall_normal > 0:
        X = normal_blend(X, wall_normal)
    return X


def slide_end(x_out, x_in, idx, relax):
    """New x of the outline nodes ``idx`` (runs of consecutive indices on straight ends, their neighbours outside
    the run fixed): towards the x of their inner neighbours, order kept (at least 20 % of the old spacing)."""
    x = np.array(x_out, float)
    N = len(x)
    runs, cur = [], [int(idx[0])]
    for a in idx[1:]:
        if int(a) == cur[-1] + 1:
            cur.append(int(a))
        else:
            runs.append(cur)
            cur = [int(a)]
    runs.append(cur)
    for run in runs:
        lo, hi = (run[0] - 1) % N, (run[-1] + 1) % N
        xs = np.r_[x[lo], x[run] + relax * (x_in[run] - x[run]), x[hi]]
        sg = np.sign(x[hi] - x[lo]) or 1.0
        old = np.r_[x[lo], x[run], x[hi]]
        gap = 0.2 * np.abs(np.diff(old))
        for k in range(1, len(xs) - 1):                       # keep the order with a minimum spacing
            xs[k] = sg * max(sg * xs[k], sg * xs[k - 1] + gap[k - 1])
        for k in range(len(xs) - 2, 0, -1):
            xs[k] = sg * min(sg * xs[k], sg * xs[k + 1] - gap[k])
        x[run] = xs[1:-1]
    return x[idx]


def wall_normals(W, smooth=3):
    """Unit normals of a closed ring W (N, 2) pointing to its left (outward for a clockwise ring), smoothed by
    ``smooth`` rounds of neighbour averaging (a corner gets the bisector)."""
    tang = np.roll(W, -1, 0) - np.roll(W, 1, 0)
    n = np.c_[tang[:, 1], -tang[:, 0]]
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    for _ in range(smooth):
        n = np.roll(n, 1, 0) + 2 * n + np.roll(n, -1, 0)
        n /= np.linalg.norm(n, axis=1, keepdims=True)
    return n


def wall_layer(wall, outer, thickness, n_cells, smooth=3):
    """A layer of constant thickness along a wall ring, its lines along the (smoothed) wall normals, pointing to the
    side of ``outer``: (N, n_cells + 1, 2), j = 0 on the wall. The cells at the wall are orthogonal whatever the
    region beyond needs."""
    W = np.asarray(wall, float)
    n = wall_normals(W, smooth)
    if np.mean(np.sum(n * (np.asarray(outer, float) - W), axis=1)) < 0:
        n = -n
    m = np.linspace(0.0, 1.0, n_cells + 1)
    return W[:, None, :] + thickness * m[None, :, None] * n[:, None, :]


def normal_blend(X, frac):
    """Near the wall (j = 0) the grid lines follow the wall normal: node j of line i moves towards wall point +
    normal x (arc length of the line up to j), fully up to frac of the lines, fading out by twice that; a move
    that folds a cell is not taken."""
    nj = X.shape[1] - 1
    W = X[:, 0]
    tang = np.roll(W, -1, 0) - np.roll(W, 1, 0)
    n = np.c_[tang[:, 1], -tang[:, 0]]
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    if np.mean(np.sum(n * (X[:, 1] - W), axis=1)) < 0:
        n = -n
    s = np.concatenate([np.zeros((len(X), 1)), np.cumsum(np.linalg.norm(np.diff(X, axis=1), axis=2), axis=1)], 1)
    Y = W[:, None, :] + n[:, None, :] * s[..., None]
    j = np.arange(nj + 1) / nj
    w = np.clip((2 * frac - j) / frac, 0, 1)
    w = w * w * (3 - 2 * w)
    out = w[None, :, None] * Y + (1 - w[None, :, None]) * X
    out[:, -1] = X[:, -1]
    return out if quad_sj(closed(out)).min() >= quad_sj(closed(X)).min() else X


__all__ = ["SectionGrid", "section_grid", "core_ring_order", "camber_points", "periodic_line", "sector_outline",
           "hub_grid", "normal_blend", "quad_sj", "closed", "arcfrac"]
