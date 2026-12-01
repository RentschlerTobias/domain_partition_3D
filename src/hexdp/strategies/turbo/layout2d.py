"""Blade-to-blade block layout of one layer in conformal coordinates (mu, theta), the same topology on every layer.

Topologies (``topology``):

``o4``  The passage is an annulus between the blade loop and the outer loop inlet -> periodic -> outlet ->
        periodic. Four blocks: each blade vertex (two near the leading edge, two near the trailing edge) is joined
        to one domain corner, so every block has one blade segment and one outer side
        (LE cap - inlet, lower side - lower periodic, TE cap - outlet, upper side - upper periodic). This is the
        least number of blocks a block structure of this domain can have: the outer loop has four corners
        (inlet x periodic), each must be a block vertex, and a block touching the blade reaches the outer loop
        with one side at most.
``h6``  o4 plus an H block in front of the leading edge and one behind the trailing edge: the periodic sides
        are split where the cap blocks end, so long inlet/outlet extensions get their own blocks and the
        blade-side blocks face only the bladed part of the periodic sides.

Every block touching the blade has j = 0 on the blade, so the wall-normal (j) direction is one sheet: the boundary
layer is a grading of that sheet. Node positions: TFI per block with straight radial edges, then an
isoparametric (bilinear-consistent) Laplace smoothing over the whole layer **across the periodic boundary**:
nodes on the upper periodic side are interior nodes of the periodic mesh, slide along the periodic curve, and the
lower side follows as their exact image (theta - |pitch|), so periodic_a/_b nodes match by construction. Inlet and
outlet nodes slide along the channel ends; blade nodes and block vertices stay fixed. The wall-normal grading is
applied last, along each j-line of the blade blocks.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree

from hexdp.strategies.turbo.layer import Layer


# ------------------------------------------------------------------------------------------- distributions
def one_sided(n: int, first: float) -> np.ndarray:
    """n+1 points in [0, 1] clustered at 0, first cell ``first`` (fraction), tanh stretching (uniform if first >= 1/n)."""
    xi = np.linspace(0.0, 1.0, n + 1)
    if first <= 0 or first >= 1.0 / n:
        return xi
    lo, hi = 1e-6, 50.0
    for _ in range(200):
        d = 0.5 * (lo + hi)
        x1 = 1 + np.tanh(d * (1.0 / n - 1)) / np.tanh(d)
        lo, hi = (d, hi) if x1 > first else (lo, d)
    return 1 + np.tanh(d * (xi - 1)) / np.tanh(d)


def two_sided(n: int, first: float) -> np.ndarray:
    """n+1 points in [0, 1] clustered symmetrically at both ends, first cell ``first``."""
    xi = np.linspace(0.0, 1.0, n + 1)
    if first <= 0 or first >= 1.0 / n:
        return xi
    lo, hi = 1e-6, 50.0
    for _ in range(200):
        d = 0.5 * (lo + hi)
        x1 = 0.5 * (1 + np.tanh(d * (1.0 / n - 0.5)) / np.tanh(d / 2))
        lo, hi = (d, hi) if x1 > first else (lo, d)
    return 0.5 * (1 + np.tanh(d * (xi - 0.5)) / np.tanh(d / 2))


def _cum(P, closed=False):
    Q = np.vstack([P, P[:1]]) if closed else P
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]


# ------------------------------------------------------------------------------------------- blade loop
@dataclass
class Loop:
    """The blade loop by arc length a in [0, L), a = 0 at the leading edge, counter-clockwise in (mu, theta)."""
    P: np.ndarray        # (n, 2), starting at the LE
    uv: np.ndarray       # (n, 2)
    a: np.ndarray        # (n+1,) cumulative arc length, closed
    kappa: np.ndarray    # (n,) curvature (smoothed)
    a_te: float
    u_period: float = 0.0  # period of uv[:, 0] (periodic blade face); uv[:, 0] continuous along the loop

    @property
    def L(self):
        return float(self.a[-1])

    def at(self, a):
        a = np.mod(np.asarray(a, float), self.L)
        Pc = np.vstack([self.P, self.P[:1]])
        # closing segment last -> first point: on a periodic blade face the along parameter of the first point,
        # seen from the last one, is one period further (else nodes there interpolate across the whole face)
        first = self.uv[:1].copy()
        first[:, 0] += self.u_period
        Uc = np.vstack([self.uv, first])
        return (np.c_[np.interp(a, self.a, Pc[:, 0]), np.interp(a, self.a, Pc[:, 1])],
                np.stack([np.interp(a, self.a, Uc[:, c]) for c in range(Uc.shape[1])], -1))

    def normal(self, a):
        """Outward unit normal (into the fluid) at arc length a."""
        h = 1e-4 * self.L
        P0, _ = self.at(np.asarray(a) - h)
        P1, _ = self.at(np.asarray(a) + h)
        T = P1 - P0
        T /= np.linalg.norm(T, axis=1, keepdims=True)
        return np.c_[T[:, 1], -T[:, 0]]       # CCW loop: right-hand side is outside


# trailing edge = sharpest turn near max mu (experimental, regressed canada; off) or the point of max mu
TE_BY_TURN = False
# "max_mu": the point of largest mu; "chord": the point farthest from the leading edge (the end of the chord: on a
# staggered blade with a round TE the point of largest mu lies on the side of the TE circle, up to beta_out away
# from its tip, and the C-grid vertex there leaves a nearly flat cell at the TE)
TE_POINT = "max_mu"


def _side_theta(B, i0, i1, mu):
    """theta of the loop piece B[i0..i1] (a graph in mu near the trailing edge) at the given mu values."""
    S = B[i0:i1 + 1] if i1 >= i0 else np.vstack([B[i0:], B[:i1 + 1]])
    o = np.argsort(S[:, 0])
    return np.interp(mu, S[o, 0], S[o, 1])


def camber_te_index(B, c0=0.80, c1=0.95, plateau=1e-3, rounds=2):
    """Trailing edge point = the loop point farthest in the direction of the camber line at the trailing edge.

    The camber direction d is the line through the mid points between the two blade sides at the chordwise mu
    fractions c0 and c1 (LE = smallest mu, start of B). On a round TE the farthest point in d is the point whose
    normal is d (the tip of the TE circle seen along the camber line, the same physical place on every layer); on a
    sharp TE it is the tip; on a blunt TE (a cut nearly normal to d) all points of the cut lie within ``plateau`` x
    chord of the maximum and the arc-length middle of that plateau is taken. Starts from the point of largest mu
    and repeats (the sides are split at the current TE estimate)."""
    n = len(B)
    i_te = int(np.argmax(B[:, 0]))
    mu_le = B[0, 0]
    chord = np.linalg.norm(B - B[0], axis=1).max()
    for _ in range(rounds):
        mu_te = B[i_te, 0]
        m = mu_le + np.array([c0, c1]) * (mu_te - mu_le)
        lo = _side_theta(B, 0, i_te, m)
        up = _side_theta(B, i_te, n - 1, m)
        mid = np.c_[m, 0.5 * (lo + up)]
        d = mid[1] - mid[0]
        if not np.isfinite(d).all() or np.linalg.norm(d) == 0:
            return i_te
        d /= np.linalg.norm(d)
        proj = B @ d
        near = B[:, 0] >= m[0]                    # only the TE region (the LE may be farther on a curved blade)
        pmax = proj[near].max()
        cand = np.where(near & (proj >= pmax - plateau * chord))[0]
        # the plateau is one connected run around the maximum: take its middle along the loop
        k = cand[np.argmax(proj[cand])]
        run, cs = [k], set(cand.tolist())
        for step in (1, -1):
            j = k
            while (j + step) % n in cs and len(run) < n:
                j = (j + step) % n
                run.append(j)
        run = sorted(run, key=lambda j: (j - k + n // 2) % n)
        i_te = int(run[len(run) // 2])
    return i_te


def camber_le_index(B):
    """Leading edge point = the loop point farthest against the camber direction at the LE (the TE rule of
    ``camber_te_index`` applied to the loop turned by 180 degrees, which swaps LE and TE)."""
    i0 = int(np.argmax(B[:, 0]))
    Bm = np.roll(-B, -i0, axis=0)          # point reflection keeps the orientation; starts at the old TE
    return int((camber_te_index(Bm) + i0) % len(B))


def make_loop(layer: Layer, te_point: str | None = None, le_point: str | None = None) -> Loop:
    B, uv = layer.blade, layer.blade_uv
    i_le = int(np.argmin(B[:, 0]))
    if le_point == "camber":
        # start the loop at the LE tip seen along the camber line (on a strongly staggered round LE the point of
        # smallest mu lies on the side of the LE circle)
        i_le = (camber_le_index(np.roll(B, -i_le, axis=0)) + i_le) % len(B)
    B, uv = np.roll(B, -i_le, axis=0), np.roll(uv, -i_le, axis=0)
    per = float(getattr(layer, "u_period", 0.0))
    if per > 0:
        # the roll moved the seam of the periodic along parameter into the loop: make it continuous again
        uv = uv.copy()
        uv[:, 0] = np.unwrap(uv[:, 0], period=per)
    a = _cum(B, closed=True)
    # trailing edge: the sharpest turn among the loop points in the last 10 % of the mu range (for a strongly
    # staggered sharp TE the point of largest mu can lie on a blade side, not at the tip)
    span = np.ptp(B[:, 0])
    cand = np.where(B[:, 0] >= B[:, 0].max() - 0.1 * span)[0]
    k = max(1, len(B) // 200)
    v1 = B - np.roll(B, k, 0)
    v2 = np.roll(B, -k, 0) - B
    turn = np.abs(np.arctan2(v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0], (v1 * v2).sum(1)))
    if TE_BY_TURN:
        i_te = int(cand[np.argmax(turn[cand])])
    elif (te_point or TE_POINT) == "chord":
        i_te = int(np.argmax(np.linalg.norm(B - B[0], axis=1)))
    elif (te_point or TE_POINT) == "camber":
        i_te = camber_te_index(B)
    elif (te_point or TE_POINT) == "mid":
        # half way (along the loop) between the point of largest mu and the camber tip
        i1, i2 = int(np.argmax(B[:, 0])), camber_te_index(B)
        i_te = (i1 + i2) // 2 if abs(i1 - i2) < len(B) // 2 else int(np.mod((i1 + i2 + len(B)) // 2, len(B)))
    else:
        i_te = int(np.argmax(B[:, 0]))
    # curvature from a periodic spline over arc length
    Bc = np.vstack([B, B[:1]])
    sp = CubicSpline(a, Bc, bc_type="periodic", axis=0)
    d1, d2 = sp(a[:-1], 1), sp(a[:-1], 2)
    kap = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / np.maximum(np.linalg.norm(d1, axis=1) ** 3, 1e-300)
    if per > 0 and uv[-1, 0] < uv[0, 0]:
        per = -per                              # loop runs against the along parameter
    return Loop(B, uv, a, kap, float(a[i_te]), per)


def blade_distribution(loop: Loop, a0: float, a1: float, n: int, w_curv: float, clamp: float = 8.0):
    """n+1 arc length positions from a0 to a1 (a1 > a0, may exceed L), node density 1 + w (kappa h)^0.5."""
    s = np.linspace(a0, a1, 4 * n * 10 + 1)
    k = np.interp(np.mod(s, loop.L), loop.a[:-1], loop.kappa)
    h = (a1 - a0) / n
    w = 1 + w_curv * np.minimum(np.sqrt(k * h), clamp)
    c = np.r_[0.0, np.cumsum(0.5 * (w[1:] + w[:-1]) * np.diff(s))]
    return np.interp(np.linspace(0, c[-1], n + 1), c, s)


# ------------------------------------------------------------------------------------------- topology
@dataclass
class Counts:
    n_le: int = 20        # LE cap = inlet (o4) / cut line (h6)
    n_side: int = 40      # blade side = periodic (bladed part)
    n_te: int = 16        # TE cap = outlet / cut line; c5: wake cut
    n_r: int = 24         # wall normal (blade -> outer)
    n_in: int = 8         # h6: inlet H block length
    n_out: int = 16       # h6: outlet H block length


@dataclass
class Mesh2D:
    X: np.ndarray                       # (N, 2) node (mu, theta)
    blocks: list                        # [(name, I (ni+1, nj+1))]
    kind: np.ndarray                    # node kind: 0 free, 1 blade, 2 up, 3 low, 4 inlet, 5 outlet, 9 vertex
    blade_a: np.ndarray                 # arc length on the loop for blade nodes (nan elsewhere)
    partner: np.ndarray                 # low node -> its up node (-1 elsewhere)
    vertices: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)


def _line(P, Q, d):
    return P[None] + np.outer(d, Q - P)


def _tfi(S, N, W, E):
    """2D TFI from south/north (ni+1) and west/east (nj+1) node arrays with matching corners."""
    ni, nj = len(S) - 1, len(W) - 1
    # parameters from the boundary arc lengths (blend of opposite sides)
    us, un = _cum(S) / _cum(S)[-1], _cum(N) / _cum(N)[-1]
    vw, ve = _cum(W) / _cum(W)[-1], _cum(E) / _cum(E)[-1]
    U = np.empty((ni + 1, nj + 1))
    V = np.empty((ni + 1, nj + 1))
    for it in range(3):          # u depends on v and v on u (Soni's parameter blending)
        Vb = V if it else np.outer(np.ones(ni + 1), 0.5 * (vw + ve))
        U = (1 - Vb) * us[:, None] + Vb * un[:, None]
        V = (1 - U) * vw[None, :] + U * ve[None, :]
    X = np.empty((ni + 1, nj + 1, 2))
    for c in range(2):
        X[..., c] = ((1 - V) * S[:, None, c] + V * N[:, None, c] + (1 - U) * W[None, :, c] + U * E[None, :, c]
                     - (1 - U) * (1 - V) * S[0, c] - U * (1 - V) * S[-1, c] - (1 - U) * V * N[0, c] - U * V * N[-1, c])
    X[:, 0], X[:, -1], X[0, :], X[-1, :] = S, N, W, E
    return X


def _corner_vertex(loop: Loop, a_lo: float, a_hi: float, target: np.ndarray, frac_min: float):
    """Blade vertex for a radial edge to ``target``: the arc length in [a_lo, a_hi] where the outward normal points
    most nearly at the target (the radial edge leaves the blade at right angles)."""
    span = a_hi - a_lo
    a = np.linspace(a_lo + frac_min * span, a_hi - frac_min * span, 400)
    P, _ = loop.at(a)
    n = loop.normal(a)
    d = target[None] - P
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    cos = (n * d).sum(1)
    return float(a[int(np.argmax(cos))])


def build_layer_mesh(layer: Layer, topology: str, cnt: Counts, *, w_curv=1.0, cap_frac=0.12, cut_frac=0.5,
                     bl_first=0.0, smooth_iters=400, omega=0.3, vertex_frac=(0.02, 0.35), c5=None, X_init=None) -> Mesh2D:
    """The layer mesh. ``cap_frac``: the LE/TE vertices are searched within this fraction of the side length from
    LE/TE ... (vertex_frac gives the search window as fractions of the side arc length); ``cut_frac``: h6 cut line
    position between the channel end (0) and the LE/TE (1); ``bl_first``: first wall-normal cell as a fraction of
    the j-line length (0: no grading)."""
    if topology == "c5":
        return build_c5(layer, cnt, w_curv=w_curv, bl_first=bl_first, iters=max(smooth_iters, 1), X_init=X_init,
                        **(c5 or {}))
    if topology == "o4w":
        return build_o4_winslow(layer, cnt, w_curv=w_curv, bl_first=bl_first, iters=max(smooth_iters, 1))
    loop = make_loop(layer)
    P = abs(layer.pitch)
    a_is_up = layer.pitch < 0                      # periodic_b = a rotated by pitch: a is the upper side if pitch < 0
    mu_out = layer.mu_out

    def th_up(mu):
        return layer.theta_a(mu) + (0.0 if a_is_up else layer.pitch)

    L, a_te = loop.L, loop.a_te
    P_le, _ = loop.at(0.0)
    P_te, _ = loop.at(a_te)
    h6 = topology == "h6"
    if h6:
        m_cl = cut_frac * P_le[0, 0]
        m_ct = P_te[0, 0] + (1 - cut_frac) * (mu_out - P_te[0, 0])
        Cu_l, Cl_l = np.array([m_cl, th_up(m_cl)]), np.array([m_cl, th_up(m_cl) - P])
        Cu_t, Cl_t = np.array([m_ct, th_up(m_ct)]), np.array([m_ct, th_up(m_ct) - P])
    else:
        Cu_l, Cl_l = np.array([0.0, th_up(0.0)]), np.array([0.0, th_up(0.0) - P])
        Cu_t, Cl_t = np.array([mu_out, th_up(mu_out)]), np.array([mu_out, th_up(mu_out) - P])
    # loop CCW from the LE: lower side (0 .. a_te), upper side (a_te .. L)
    f0, f1 = vertex_frac
    lo_len, up_len = a_te, L - a_te
    a_ll = _corner_vertex(loop, 0.0, f1 * lo_len, Cl_l, f0 / max(f1, 1e-9))          # LE, lower side
    a_lt = _corner_vertex(loop, a_te - f1 * lo_len, a_te, Cl_t, f0 / max(f1, 1e-9))  # TE, lower side
    a_ut = _corner_vertex(loop, a_te, a_te + f1 * up_len, Cu_t, f0 / max(f1, 1e-9))  # TE, upper side
    a_ul = _corner_vertex(loop, L - f1 * up_len, L, Cu_l, f0 / max(f1, 1e-9))         # LE, upper side
    segs = {"le": (a_ul, a_ll + L, cnt.n_le), "lower": (a_ll, a_lt, cnt.n_side),
            "te": (a_lt, a_ut, cnt.n_te), "upper": (a_ut, a_ul, cnt.n_side)}
    bnodes, ba = {}, {}
    for k, (a0, a1, n) in segs.items():
        ba[k] = blade_distribution(loop, a0, a1, n, w_curv)
        bnodes[k] = loop.at(ba[k])[0]
    Bul, Bll, Blt, But = bnodes["le"][0], bnodes["le"][-1], bnodes["te"][0], bnodes["te"][-1]

    def periodic(mu0, mu1, d, up=True):
        m = mu0 + d * (mu1 - mu0)
        th = th_up(m) - (0.0 if up else P)
        return np.c_[m, th]

    def blend(dist_from, n):
        u = np.linspace(0, 1, n + 1)
        c = _cum(dist_from)
        return 0.5 * u + 0.5 * c / c[-1]

    ur = np.linspace(0, 1, cnt.n_r + 1)
    R = {"ul": _line(Bul, Cu_l, ur), "ll": _line(Bll, Cl_l, ur), "lt": _line(Blt, Cl_t, ur), "ut": _line(But, Cu_t, ur)}
    blocks = []
    # side periodic parts: mu distribution from the mean of the two blade sides (normalised), so lines run across
    dl = _cum(bnodes["lower"]); du = _cum(bnodes["upper"][::-1])
    dside = 0.5 * (dl / dl[-1] + du / du[-1])
    dside = 0.5 * dside + 0.5 * np.linspace(0, 1, cnt.n_side + 1)
    if not h6:
        inlet = _line(Cu_l, Cl_l, blend(bnodes["le"], cnt.n_le))
        outlet = _line(Cl_t, Cu_t, blend(bnodes["te"], cnt.n_te))
        low = periodic(0.0, mu_out, dside, up=False)
        up = periodic(0.0, mu_out, dside, up=True)
        blocks.append(("le", _tfi(bnodes["le"], inlet, R["ul"], R["ll"])))
        blocks.append(("lower", _tfi(bnodes["lower"], low, R["ll"], R["lt"])))
        blocks.append(("te", _tfi(bnodes["te"], outlet, R["lt"], R["ut"])))
        blocks.append(("upper", _tfi(bnodes["upper"], up[::-1], R["ut"], R["ul"])))
    else:
        cutl = _line(Cu_l, Cl_l, blend(bnodes["le"], cnt.n_le))
        cutt = _line(Cl_t, Cu_t, blend(bnodes["te"], cnt.n_te))
        low = periodic(m_cl, m_ct, dside, up=False)
        up = periodic(m_cl, m_ct, dside, up=True)
        blocks.append(("le", _tfi(bnodes["le"], cutl, R["ul"], R["ll"])))
        blocks.append(("lower", _tfi(bnodes["lower"], low, R["ll"], R["lt"])))
        blocks.append(("te", _tfi(bnodes["te"], cutt, R["lt"], R["ut"])))
        blocks.append(("upper", _tfi(bnodes["upper"], up[::-1], R["ut"], R["ul"])))
        ci = np.linspace(0, 1, cnt.n_in + 1)
        co = np.linspace(0, 1, cnt.n_out + 1)
        inlet = _line(np.array([0.0, th_up(0.0)]), np.array([0.0, th_up(0.0) - P]), blend(bnodes["le"], cnt.n_le))
        outlet = _line(np.array([mu_out, th_up(mu_out) - P]), np.array([mu_out, th_up(mu_out)]),
                       blend(bnodes["te"], cnt.n_te))
        blocks.append(("inlet", _tfi(inlet, cutl, periodic(0.0, m_cl, ci, True), periodic(0.0, m_cl, ci, False))))
        blocks.append(("outlet", _tfi(cutt, outlet, periodic(m_ct, mu_out, co, False), periodic(m_ct, mu_out, co, True))))
    mesh = _assemble(blocks, layer, th_up, P, loop, ba, segs)
    mesh.info.update(a_le=0.0, a_te=a_te, L=L, a_vertices=dict(ul=a_ul, ll=a_ll, lt=a_lt, ut=a_ut))
    if smooth_iters:
        smooth(mesh, th_up, P, mu_out, smooth_iters, omega)
    if bl_first > 0:
        grade_wall(mesh, bl_first)
    mesh.info["loop"] = loop
    return mesh


def _assemble(blocks, layer, th_up, P, loop, ba, segs) -> Mesh2D:
    allX = np.vstack([X.reshape(-1, 2) for _, X in blocks])
    scale = max(np.ptp(allX, axis=0).max(), 1e-300)
    tree = cKDTree(allX)
    pairs = tree.query_pairs(1e-10 * scale, output_type="ndarray")
    root = np.arange(len(allX))
    for a, b in pairs:
        ra, rb = root[a], root[b]
        while root[ra] != ra:
            ra = root[ra]
        while root[rb] != rb:
            rb = root[rb]
        if ra != rb:
            root[max(ra, rb)] = min(ra, rb)
    for i in range(len(root)):
        r = i
        while root[r] != r:
            r = root[r]
        root[i] = r
    uniq, inv = np.unique(root, return_inverse=True)
    X = allX[uniq]
    out, off = [], 0
    for name, G in blocks:
        n = G.shape[0] * G.shape[1]
        out.append((name, inv[off:off + n].reshape(G.shape[:2])))
        off += n
    N = len(X)
    kind = np.zeros(N, np.int64)
    blade_a = np.full(N, np.nan)
    for name, I in out:
        if name in segs:
            a0, a1, _ = segs[name]
            kind[I[:, 0]] = 1
            blade_a[I[:, 0]] = np.mod(ba[name], loop.L)
    tol = 1e-9 * scale
    on_up = np.abs(X[:, 1] - th_up(X[:, 0])) < tol
    on_low = np.abs(X[:, 1] - (th_up(X[:, 0]) - P)) < tol
    on_in = np.abs(X[:, 0]) < tol
    on_out = np.abs(X[:, 0] - layer.mu_out) < tol
    kind[on_in & (kind == 0)] = 4
    kind[on_out & (kind == 0)] = 5
    kind[on_up & (kind == 0)] = 2
    kind[on_low & (kind == 0)] = 3
    # block vertices are fixed
    for _, I in out:
        for c in (I[0, 0], I[-1, 0], I[0, -1], I[-1, -1]):
            if kind[c] != 1:
                kind[c] = 9
    vert = {int(c) for _, I in out for c in (I[0, 0], I[-1, 0], I[0, -1], I[-1, -1])}
    # periodic partners: low node at (mu, th) <-> up node at (mu, th + P)
    partner = np.full(N, -1)
    up_ids = np.where(on_up)[0]
    low_ids = np.where(on_low)[0]
    t2 = cKDTree(X[up_ids])
    d, j = t2.query(np.c_[X[low_ids, 0], X[low_ids, 1] + P])
    if len(low_ids) and d.max() > 1e-8 * scale:
        raise RuntimeError(f"layer s={layer.s}: periodic nodes do not match (max {d.max():.2e})")
    partner[low_ids] = up_ids[j]
    m = Mesh2D(X, out, kind, blade_a, partner)
    m.vertices = {"ids": sorted(vert)}
    return m


def _quads(mesh: Mesh2D):
    Q = []
    for _, I in mesh.blocks:
        Q.append(np.stack([I[:-1, :-1], I[1:, :-1], I[1:, 1:], I[:-1, 1:]], -1).reshape(-1, 4))
    return np.vstack(Q)


def smooth(mesh: Mesh2D, th_up, P, mu_out, iters=400, omega=0.3, lam=0.3, tau=0.5):
    """Isoparametric Laplace smoothing on the periodic layer (see module doc)."""
    X = mesh.X
    Q = _quads(mesh)
    canon = np.where(mesh.partner >= 0, mesh.partner, np.arange(len(X)))
    shift = np.where(mesh.partner >= 0, -P, 0.0)          # theta offset: real = X[canon] + (0, shift)
    move = (mesh.kind == 0) | (mesh.kind == 2) | (mesh.kind == 4) | (mesh.kind == 5)
    rows_v, rows_a, rows_b, rows_c = [], [], [], []
    for k in range(4):
        rows_v.append(Q[:, k]); rows_a.append(Q[:, (k + 1) % 4]); rows_b.append(Q[:, (k + 2) % 4])
        rows_c.append(Q[:, (k + 3) % 4])
    v, a, b, c = (np.concatenate(r) for r in (rows_v, rows_a, rows_b, rows_c))
    keep = move[canon[v]]
    v, a, b, c = v[keep], a[keep], b[keep], c[keep]
    cv = canon[v]
    cnt = np.bincount(cv, minlength=len(X)).astype(float)
    # sliding limits: up nodes keep their order between neighbouring vertices -> clamp to the initial range of
    # their edge (min/max mu over the edge's nodes is not known here: use +-half the distance to neighbours)
    up = np.where((mesh.kind == 2) & move)[0]
    inl = np.where((mesh.kind == 4) & move)[0]
    outl = np.where((mesh.kind == 5) & move)[0]
    free = np.where(mesh.kind == 0)[0]
    # up nodes slide between the block vertices on the upper periodic curve around them
    vmu = np.sort(np.r_[0.0, mu_out, X[(mesh.kind == 9) & np.isclose(X[:, 1], th_up(X[:, 0]), atol=1e-12, rtol=0), 0]])
    k = np.searchsorted(vmu, X[up, 0])
    lo_mu, hi_mu = vmu[np.clip(k - 1, 0, len(vmu) - 1)], vmu[np.clip(k, 0, len(vmu) - 1)]
    gap = hi_mu - lo_mu
    lo_mu, hi_mu = lo_mu + 1e-3 * gap, hi_mu - 1e-3 * gap
    low = np.where(mesh.kind == 3)[0]
    sgn = _quad_sign(mesh)
    Jq = quad_sj(X, Q, sgn)
    for _ in range(iters):
        X_old = X.copy()
        pos = X[canon] + np.c_[np.zeros(len(X)), shift]
        sv = np.c_[np.zeros(len(v)), shift[v]]
        accE = np.zeros_like(X)
        accD = np.zeros_like(X)
        np.add.at(accE, cv, pos[a] + pos[c] - 2 * sv)
        np.add.at(accD, cv, pos[b] - sv)
        cc = np.maximum(cnt, 1)[:, None]
        # isoparametric (exact for bilinear maps, keeps skewed TFI shapes) blended with Laplace (damps the
        # odd-even modes the isoparametric stencil leaves undamped)
        new = lam * accE / (2 * cc) + (1 - lam) * (accE - accD) / cc
        X[free] += omega * (new[free] - X[free])
        if len(up):
            mu = X[up, 0] + omega * (new[up, 0] - X[up, 0])
            X[up, 0] = np.clip(mu, lo_mu, hi_mu)
            X[up, 1] = th_up(X[up, 0])
        for ids in (inl, outl):
            if len(ids):
                th = X[ids, 1] + omega * (new[ids, 1] - X[ids, 1])
                X[ids, 1] = np.clip(th, th_up(X[ids, 0]) - P, th_up(X[ids, 0]))
        X[low] = X[mesh.partner[low]] - np.array([0.0, P])
        # guard: a cell may not get worse than min(its quality before, tau); its nodes are reset otherwise
        for _g in range(20):
            Jn = quad_sj(X, Q, sgn)
            bad = Jn < np.minimum(Jq, tau)
            if not bad.any():
                break
            ids = np.unique(canon[Q[bad].ravel()])
            X[ids] = X_old[ids]
            X[low] = X[mesh.partner[low]] - np.array([0.0, P])
        Jq = quad_sj(X, Q, sgn)
    low = np.where(mesh.kind == 3)[0]
    X[low] = X[mesh.partner[low]] - np.array([0.0, P])


def quad_sj(X, Q, sgn):
    """Min corner scaled Jacobian per quad (sign-corrected by the block orientation sgn per quad)."""
    A, B, C, D = X[Q[:, 0]], X[Q[:, 1]], X[Q[:, 2]], X[Q[:, 3]]
    out = np.full(len(Q), np.inf)
    for p, q, r in ((A, B, D), (B, C, A), (C, D, B), (D, A, C)):
        u, w = q - p, r - p
        cr = u[:, 0] * w[:, 1] - u[:, 1] * w[:, 0]
        out = np.minimum(out, sgn * cr / np.maximum(np.linalg.norm(u, axis=1) * np.linalg.norm(w, axis=1), 1e-300))
    return out


def _quad_sign(mesh):
    s = []
    for _, I in mesh.blocks:
        A, B, D = mesh.X[I[:-1, :-1]], mesh.X[I[1:, :-1]], mesh.X[I[:-1, 1:]]
        u, w = B - A, D - A
        cr = u[..., 0] * w[..., 1] - u[..., 1] * w[..., 0]
        s.append(np.full(cr.size, np.sign(np.median(cr))))
    return np.concatenate(s)


def grade_wall(mesh: Mesh2D, first: float):
    """Wall-normal grading of the blade blocks: nodes redistributed along each j-line (j = 0 on the blade)."""
    X = mesh.X
    done = set()
    for name, I in mesh.blocks:
        if not (mesh.kind[I[:, 0]] == 1).all():
            continue
        nj = I.shape[1] - 1
        d = one_sided(nj, first)          # clustered at 0 = the wall (j = 0)
        for i in range(I.shape[0]):
            ids = I[i]
            key = (int(ids[0]), int(ids[-1]))
            if key in done:
                continue
            done.add(key)
            L = X[ids]
            c = _cum(L)
            sp = CubicSpline(c / c[-1], L, axis=0)
            X[ids[1:-1]] = sp(d[1:-1])


def quality(mesh: Mesh2D):
    """Min scaled Jacobian of the 2D cells (orientation-independent per block: sign from the block majority)."""
    out = {}
    X = mesh.X
    for name, I in mesh.blocks:
        A, B, C, D = X[I[:-1, :-1]], X[I[1:, :-1]], X[I[1:, 1:]], X[I[:-1, 1:]]
        js = []
        for p, q, r in ((A, B, D), (B, C, A), (C, D, B), (D, A, C)):
            u, w = q - p, r - p
            cr = u[..., 0] * w[..., 1] - u[..., 1] * w[..., 0]
            js.append(cr / np.maximum(np.linalg.norm(u, axis=-1) * np.linalg.norm(w, axis=-1), 1e-300))
        J = np.min(js, axis=0)
        sgn = np.sign(np.median(J))
        out[name] = float((J * sgn).min())
    return out


# ------------------------------------------------------------------------------------------- o4 as one O-grid
def chord_vertex(loop: Loop, side: str, c: float) -> float:
    """Arc length of the point on the lower (0 .. a_te) or upper (a_te .. L) side at chordwise mu fraction c."""
    P_le, _ = loop.at(0.0)
    P_te, _ = loop.at(loop.a_te)
    m = P_le[0, 0] + c * (P_te[0, 0] - P_le[0, 0])
    a = np.linspace(0, loop.a_te, 2000) if side == "lower" else np.linspace(loop.a_te, loop.L, 2000)
    mu = loop.at(a)[0][:, 0]
    if side == "upper":
        a, mu = a[::-1], mu[::-1]                 # make mu increasing from LE to TE
    mu = np.maximum.accumulate(mu)
    return float(np.interp(m, mu, a))


def _grid_min_sj(X):
    A, B, C, D = X[:, :-1], np.roll(X, -1, 0)[:, :-1], np.roll(X, -1, 0)[:, 1:], X[:, 1:]
    out = np.inf
    for p, q, r in ((A, B, D), (B, C, A), (C, D, B), (D, A, C)):
        u, w = q - p, r - p
        cr = u[..., 0] * w[..., 1] - u[..., 1] * w[..., 0]
        out = np.minimum(out, cr / np.maximum(np.linalg.norm(u, axis=-1) * np.linalg.norm(w, axis=-1), 1e-300))
    return out


def grid_quality(X):
    """Min corner scaled Jacobian of a periodic structured grid, sign-corrected by the majority orientation."""
    J = _grid_min_sj(X)
    return float((J * np.sign(np.median(J))).min())


def grid_quality_open(X):
    J = _grid_min_sj(X)[:-1]
    return float((J * np.sign(np.median(J))).min())


def winslow(X, fixed, iters=3000, omega=0.3, laplace_iters=500, lam=0.02, check=50, patience=20, periodic=True,
            keep_best=True):
    """Winslow (inverse Laplace) smoothing of a structured grid X (ni, nj, 2), periodic in i, rows j = 0 and
    j = nj - 1 fixed (plus ``fixed`` mask). Jacobi iteration with relaxation; a few hundred Laplace iterations
    first (stable, untangles straight-line guesses), a small Laplace share ``lam`` against odd-even modes. The
    grid with the best min scaled Jacobian seen (checked every ``check`` iterations) is returned; the
    iteration stops when it has not improved ``patience`` checks in a row."""
    X = X.copy()
    free = ~fixed
    free[:, 0] = free[:, -1] = False
    if not periodic:
        free[0] = free[-1] = False
    best, best_q, stall = X.copy(), -np.inf, 0
    for it in range(iters):
        E, W = np.roll(X, -1, 0), np.roll(X, 1, 0)
        xi = 0.5 * (E - W)
        eta = np.zeros_like(X)
        eta[:, 1:-1] = 0.5 * (X[:, 2:] - X[:, :-2])
        N = np.zeros_like(X); S = np.zeros_like(X)
        N[:, :-1] = X[:, 1:]; S[:, 1:] = X[:, :-1]
        lap = 0.25 * (E + W + N + S)
        if it < laplace_iters:
            new = lap
        else:
            a = (eta ** 2).sum(-1)
            g = (xi ** 2).sum(-1)
            b = (xi * eta).sum(-1)
            NE, NW = np.roll(N, -1, 0), np.roll(N, 1, 0)
            SE, SW = np.roll(S, -1, 0), np.roll(S, 1, 0)
            win = (a[..., None] * (E + W) + g[..., None] * (N + S) - 0.5 * b[..., None] * (NE - NW - SE + SW)) \
                / np.maximum(2 * (a + g), 1e-300)[..., None]
            new = (1 - lam) * win + lam * lap
        X[free] += omega * (new - X)[free]
        if not np.isfinite(X).all():
            break
        if it >= laplace_iters and (it - laplace_iters) % check == 0:
            q = grid_quality(X) if periodic else grid_quality_open(X)
            if q > best_q + 1e-6:
                best, best_q, stall = X.copy(), q, 0
            else:
                stall += 1
                if stall >= patience:
                    break
    return (best if keep_best else X), it


def _wall_normal_blend(X, loop, ba, frac):
    """Near the blade the j-lines follow the (smoothed) wall normals: node j of line i moves towards
    blade point + normal x (arc length of the line up to j), fully for j <= frac nr, fading out by 2 frac nr.
    At a sharp trailing edge the smoothed normal is the bisector, so the j-line leaves the edge straight."""
    nr = X.shape[1] - 1
    n = loop.normal(ba)
    for _ in range(3):
        n = np.roll(n, 1, 0) + 2 * n + np.roll(n, -1, 0)
        n /= np.linalg.norm(n, axis=1, keepdims=True)
    s = np.concatenate([np.zeros((len(X), 1)), np.cumsum(np.linalg.norm(np.diff(X, axis=1), axis=2), axis=1)], 1)
    Y = X[:, :1] + n[:, None, :] * s[..., None]
    j = np.arange(nr + 1) / nr
    w = np.clip((2 * frac - j) / frac, 0, 1)
    w = w * w * (3 - 2 * w)
    out = w[None, :, None] * Y + (1 - w[None, :, None]) * X
    out[:, -1] = X[:, -1]
    return out


def build_o4_winslow(layer: Layer, cnt: Counts, *, c_le=0.08, c_te=0.92, w_curv=1.0, bl_first=0.0,
                     iters=3000, wall_normal=0.25) -> Mesh2D:
    """o4 topology as one structured O-grid (i around the blade, j from the blade to the outer loop), outer
    loop = inlet, lower periodic, outlet, upper periodic with the four corners at the block vertices; interior by
    Winslow's elliptic generator (no folding for a convex computational domain), then the wall-normal grading."""
    loop = make_loop(layer)
    P = abs(layer.pitch)
    a_is_up = layer.pitch < 0
    mu_out = layer.mu_out

    def th_up(mu):
        return layer.theta_a(mu) + (0.0 if a_is_up else layer.pitch)

    L = loop.L
    a_ll, a_lt = chord_vertex(loop, "lower", c_le), chord_vertex(loop, "lower", c_te)
    a_ul, a_ut = chord_vertex(loop, "upper", c_le), chord_vertex(loop, "upper", c_te)
    segs = [("le", a_ul, a_ll + L, cnt.n_le), ("lower", a_ll, a_lt, cnt.n_side),
            ("te", a_lt, a_ut, cnt.n_te), ("upper", a_ut, a_ul, cnt.n_side)]
    ba = [blade_distribution(loop, a0, a1, n, w_curv)[:-1] for _, a0, a1, n, in segs]
    ba_all = np.mod(np.concatenate(ba), L)
    B = loop.at(ba_all)[0]
    # outer loop, same segment counts
    Cu_l, Cl_l = np.array([0.0, th_up(0.0)]), np.array([0.0, th_up(0.0) - P])
    Cu_t, Cl_t = np.array([mu_out, th_up(mu_out)]), np.array([mu_out, th_up(mu_out) - P])
    seg_pts = [loop.at(np.mod(b, L))[0] for b in ba]

    def blend(Pts, n):
        c = _cum(np.vstack([Pts, Pts[-1:]]))[: n + 1] if False else None
        u = np.linspace(0, 1, n + 1)
        return u
    # periodic distribution: mu from the mean of the normalised blade side positions, blended with uniform
    def norm_arc(pts_full):
        c = _cum(pts_full)
        return c / c[-1]
    low_full = loop.at(np.linspace(a_ll, a_lt, cnt.n_side + 1))[0]   # placeholder for shape
    dl = norm_arc(loop.at(blade_distribution(loop, a_ll, a_lt, cnt.n_side, w_curv))[0])
    du = norm_arc(loop.at(blade_distribution(loop, a_ut, a_ul if a_ul > a_ut else a_ul + L, cnt.n_side, w_curv))[0])[::-1]
    du = 1 - du
    dside = 0.5 * (0.5 * (dl + du)) + 0.5 * np.linspace(0, 1, cnt.n_side + 1)
    dle = np.linspace(0, 1, cnt.n_le + 1)
    dte = np.linspace(0, 1, cnt.n_te + 1)
    inlet = _line(Cu_l, Cl_l, dle)[:-1]
    m = dside * mu_out
    low = np.c_[m, th_up(m) - P][:-1]
    outlet = _line(Cl_t, Cu_t, dte)[:-1]
    up = np.c_[m, th_up(m)][::-1][:-1]
    O = np.vstack([inlet, low, outlet, up])
    nr = cnt.n_r
    eta = np.linspace(0, 1, nr + 1)
    X0 = B[:, None, :] * (1 - eta)[None, :, None] + O[:, None, :] * eta[None, :, None]
    X, its = winslow(X0, np.zeros(X0.shape[:2], bool), iters=iters)
    if bl_first > 0:
        d = one_sided(nr, bl_first)
        for i in range(len(X)):
            c = _cum(X[i])
            sp = CubicSpline(c / c[-1], X[i], axis=0)
            X[i, 1:-1] = sp(d[1:-1])
    if wall_normal:
        X = _wall_normal_blend(X, loop, ba_all, wall_normal)
    ni = len(X)
    ids = np.arange(ni * (nr + 1)).reshape(ni, nr + 1)
    blocks, start = [], 0
    for (name, _, _, n) in segs:
        I = ids[np.arange(start, start + n + 1) % ni]
        blocks.append((name, I))
        start += n
    Xf = X.reshape(-1, 2)
    kind = np.zeros(len(Xf), np.int64)
    kind[ids[:, 0]] = 1
    blade_a = np.full(len(Xf), np.nan)
    blade_a[ids[:, 0]] = ba_all
    partner = np.full(len(Xf), -1)
    mesh = Mesh2D(Xf, blocks, kind, blade_a, partner)
    mesh.info.update(loop=loop, winslow_iters=its, a_vertices=dict(ul=a_ul, ll=a_ll, lt=a_lt, ut=a_ut))
    return mesh


# ------------------------------------------------------------------------------------------- c5: C-grid + wake
def build_c5(layer: Layer, cnt: Counts, *, c_le=0.04, w_curv=3.0, bl_first=0.0, iters=5000, n_cut=None,
             tan0=1.0, outer_uniform=1.0, X_init=None, warm_iters=400, te_d=0.0, cut="hermite",
             wake_grading=False, te_point=None, cut_blend=0.3, outer_side="blend", le_point=None) -> Mesh2D:
    """C-grid around the blade with a wake cut from the trailing edge to the outlet: five blocks (two wake
    blocks, lower side, LE cap, upper side). The trailing edge is a block vertex with four cells around it, so a
    sharp (or blunt) trailing edge is meshed without the ~180 degree cells an O-grid needs there. One structured
    grid: i from the outlet (lower half) along the cut to the TE, around the blade (lower side, LE, upper side)
    back to the TE and along the cut to the outlet (upper half); j from blade/cut to the outer loop (lower
    periodic, inlet, upper periodic). Winslow interior, cut and outer nodes fixed.

    ``cut``: shape of the wake cut. ``hermite``: cubic from the TE (bisector direction) to the outlet middle
    (axial there). ``periodic``: the cut keeps its relative position between the two periodic sides,
    theta_cut(mu) = theta_up(mu) - pitch * f(mu), f blended smoothly from its TE value to 1/2 at the outlet;
    it follows the periodic sides however strongly they turn behind the blade (a Hermite cut with an axial end
    crosses periodic sides that keep turning, e.g. behind a guide vane), and it never leaves the passage.

    ``outer_uniform``: 1 - the outer nodes of the wake blocks are uniform in mu; 0 - they follow the cut nodes
    (for ``cut="periodic"``: the same mu as the cut nodes, so the wake j-lines start across the passage).
    ``wake_grading``: the wall-normal grading (``bl_first``) fades out along the wake cut (quadratically from
    the TE to uniform at the outlet): the cut is no wall, and thin cells along a curved cut fold.
    ``te_point``: the TE block vertex, ``max_mu`` (default) or ``chord`` (see ``TE_POINT``)."""
    loop = make_loop(layer, te_point, le_point)
    P = abs(layer.pitch)
    a_is_up = layer.pitch < 0
    mu_out = layer.mu_out
    n_cut = n_cut or cnt.n_te

    def th_up(mu):
        return layer.theta_a(mu) + (0.0 if a_is_up else layer.pitch)

    L, a_te = loop.L, loop.a_te
    T = loop.at(a_te)[0][0]
    a_ll, a_ul = chord_vertex(loop, "lower", c_le), chord_vertex(loop, "upper", c_le)
    # blade nodes: TE -> lower side (backwards in a) -> LE cap -> upper side -> TE  (clockwise in a)
    def te_cluster(a, at_end):
        # finer blade nodes towards the trailing edge (a sharp TE has curvature at one point only, so the
        # curvature weighting does not refine its neighbourhood)
        if te_d <= 0:                       # no clustering (and no 0/0 in the tanh below)
            return a
        x = (a - a[0]) / (a[-1] - a[0])
        y = np.tanh(te_d * x) / np.tanh(te_d) if at_end else 1 - np.tanh(te_d * (1 - x)) / np.tanh(te_d)
        return a[0] + y * (a[-1] - a[0])
    b_low = te_cluster(blade_distribution(loop, a_ll, a_te, cnt.n_side, w_curv), True)[::-1]   # TE .. ll
    b_le = blade_distribution(loop, a_ul - L, a_ll, cnt.n_le, w_curv)[::-1]         # ll .. ul (through LE)
    b_up = te_cluster(blade_distribution(loop, a_te, a_ul, cnt.n_side, w_curv), False)[::-1]  # ul .. TE
    ba = np.mod(np.concatenate([b_low[:-1], b_le[:-1], b_up]), L)
    B = loop.at(ba)[0]
    # wake cut: Hermite from the TE (bisector direction) to W on the outlet
    # TE direction: minus the bisector of the chords to the blade points a little before/after the TE (robust
    # for sharp, blunt and round trailing edges; a central difference degenerates at a sharp tip)
    hh = 0.01 * L
    pm, pp = loop.at(np.array([a_te - hh, a_te + hh]))[0]
    with np.errstate(invalid="ignore", divide="ignore"):
        d0 = -((pm - T) / np.linalg.norm(pm - T) + (pp - T) / np.linalg.norm(pp - T))
    if not np.isfinite(d0).all() or np.linalg.norm(d0) < 1e-9:
        d0 = loop.normal(np.array([a_te]))[0]
    d0 /= np.linalg.norm(d0)
    th_lo_out, th_up_out = th_up(mu_out) - P, th_up(mu_out)
    thW = 0.5 * (th_lo_out + th_up_out)        # the outlet middle: periodic sides are mean line +- half pitch
    W = np.array([mu_out, thW])
    D = np.linalg.norm(W - T)
    h_te = np.linalg.norm(B[1] - B[0])
    tt = one_sided(n_cut, min(h_te / D, 0.5 / n_cut))
    H = np.c_[2 * tt**3 - 3 * tt**2 + 1, tt**3 - 2 * tt**2 + tt, -2 * tt**3 + 3 * tt**2, tt**3 - tt**2]
    cut_mode = cut
    if cut in ("periodic", "blend"):
        f_te = (th_up(T[0]) - T[1]) / P
        mu_c = T[0] + tt * (mu_out - T[0])
        blend = 3 * tt**2 - 2 * tt**3
        th_c = th_up(mu_c) - P * (f_te + (0.5 - f_te) * blend)
        if cut == "blend" and d0[0] > 1e-3:
            # leave the TE in the TE direction d0 (no kink between blade and cut), then turn smoothly onto the
            # periodic-relative curve within the first cut_blend of the wake
            x = np.clip((mu_c - T[0]) / max(cut_blend * (mu_out - T[0]), 1e-300), 0, 1)
            w = 3 * x**2 - 2 * x**3
            th_lin = T[1] + d0[1] / d0[0] * (mu_c - T[0])
            th_c = (1 - w) * th_lin + w * th_c
        cut = np.c_[mu_c, th_c]                                                                # TE .. W
    else:
        cut = H[:, :1] * T + H[:, 1:2] * d0 * (tan0 * D) + H[:, 2:3] * W + H[:, 3:4] * np.array([1.0, 0.0]) * D
    S0 = np.vstack([cut[::-1][:-1], B, cut[1:]])                                     # j = 0 row
    # outer row: Cl_t -> (low) Pl_t -> Cl_l -> (inlet) Cu_l -> (up) Pu_t -> Cu_t
    mu_t = T[0]
    ccut = _cum(cut) / _cum(cut)[-1]
    ccut = (1 - outer_uniform) * ccut + outer_uniform * np.linspace(0, 1, len(ccut))
    m_wake = mu_t + ccut[::-1] * (mu_out - mu_t)                                    # mu_out .. mu_t
    if cut_mode in ("periodic", "blend") and outer_uniform == 0.0:
        m_wake = cut[::-1, 0]                       # outer wake nodes at the mu of the cut nodes
    mlow = loop.at(b_low)[0][:, 0]
    mup = loop.at(b_up)[0][::-1][:, 0]
    mu_ll = 0.5 * (mlow[-1] + mup[-1])
    side = 0.5 * ((mlow - mlow[-1]) / (mlow[0] - mlow[-1]) + (mup - mup[-1]) / (mup[0] - mup[-1]))  # 1 .. 0
    side = 0.5 * side + 0.5 * np.linspace(1, 0, cnt.n_side + 1)
    m_side = side * mu_t                                                              # mu_t .. 0
    if outer_side == "follow":
        # the outer side nodes keep the mu of the blade nodes they face (j-lines across the passage near the TE),
        # shifted smoothly (0 at the TE, all of it at the LE vertex) so that the side still ends at the inlet
        # corner: a long inlet extension in front of a short (staggered) blade is taken up near the LE, not
        # spread over the whole side (which leaves the j-lines nearly tangent to the periodic sides)
        bm = np.minimum.accumulate(0.5 * (mlow + mup))
        bm = bm - bm[0] + mu_t
        x = np.linspace(0.0, 1.0, cnt.n_side + 1)
        m_side = bm - bm[-1] * x ** 2
    low = np.r_[m_wake[:-1], m_side]
    inlet = _line(np.array([0.0, th_up(0.0) - P]), np.array([0.0, th_up(0.0)]), np.linspace(0, 1, cnt.n_le + 1))
    up = low[::-1]
    O = np.vstack([np.c_[low, th_up(low) - P][:-1], inlet[:-1], np.c_[up, th_up(up)]])
    nr = cnt.n_r
    eta = np.linspace(0, 1, nr + 1)
    X0 = S0[:, None, :] * (1 - eta)[None, :, None] + O[:, None, :] * eta[None, :, None]
    if X_init is not None and X_init.shape == X0.shape:
        # warm start from the previous layer (continuity in span): its interior moved with the boundary
        # displacement, then a fixed number of Winslow sweeps (no early stop, so neighbouring layers agree)
        D0, D1 = S0 - X_init[:, 0], O - X_init[:, -1]
        Xw = X_init + D0[:, None] * (1 - eta)[None, :, None] + D1[:, None] * eta[None, :, None]
        X, its = winslow(Xw, np.zeros(X0.shape[:2], bool), iters=warm_iters, laplace_iters=0, periodic=False,
                         keep_best=False)
        if not np.isfinite(X).all() or grid_quality_open(X) < min(0.5 * grid_quality_open(X_init), 0.05):
            X, its = winslow(X0, np.zeros(X0.shape[:2], bool), iters=iters, periodic=False)   # cold fallback
    else:
        X, its = winslow(X0, np.zeros(X0.shape[:2], bool), iters=iters, periodic=False)
    X_raw = X.copy()
    if bl_first > 0:
        d = one_sided(nr, bl_first)
        n_wake = len(cut) - 1
        for i in range(len(X)):
            c = _cum(X[i])
            sp = CubicSpline(c / c[-1], X[i], axis=0)
            dist = min(i, len(X) - 1 - i)            # 0 .. n_wake on the cut, > n_wake on the blade
            if wake_grading and dist < n_wake:
                # the cut is no wall: the wall-normal grading of the blade fades out along the wake
                w = (dist / n_wake) ** 2              # 0 at the outlet, 1 at the TE
                X[i, 1:-1] = sp(w * d[1:-1] + (1 - w) * eta[1:-1])
            else:
                X[i, 1:-1] = sp(d[1:-1])
    ni = len(X)
    raw = np.arange(ni * (nr + 1)).reshape(ni, nr + 1)
    # merge the two copies of the cut (and the TE): node (i, 0) == (ni - 1 - i, 0) for i < n_cut + 1
    canon = raw.copy()
    for i in range(n_cut + 1):
        canon[ni - 1 - i, 0] = raw[i, 0]
    uniq, inv = np.unique(canon.ravel(), return_inverse=True)
    ids = inv.reshape(ni, nr + 1)
    Xf = X.reshape(-1, 2)[uniq]
    cuts = np.cumsum([0, n_cut, cnt.n_side, cnt.n_le, cnt.n_side, n_cut])
    names = ["wake_lower", "lower", "le", "upper", "wake_upper"]
    blocks = [(nm, ids[cuts[k]:cuts[k + 1] + 1]) for k, nm in enumerate(names)]
    kind = np.zeros(len(Xf), np.int64)
    blade_a = np.full(len(Xf), np.nan)
    bi = ids[n_cut:n_cut + len(B), 0]
    kind[bi] = 1
    blade_a[bi] = ba
    mesh = Mesh2D(Xf, blocks, kind, blade_a, np.full(len(Xf), -1))
    mesh.info.update(loop=loop, winslow_iters=its, a_vertices=dict(ll=a_ll, ul=a_ul, te=a_te), X_raw=X_raw)
    return mesh
