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

    @property
    def L(self):
        return float(self.a[-1])

    def at(self, a):
        a = np.mod(np.asarray(a, float), self.L)
        Pc = np.vstack([self.P, self.P[:1]])
        Uc = np.vstack([self.uv, self.uv[:1]])
        return (np.c_[np.interp(a, self.a, Pc[:, 0]), np.interp(a, self.a, Pc[:, 1])],
                np.c_[np.interp(a, self.a, Uc[:, 0]), np.interp(a, self.a, Uc[:, 1])])

    def normal(self, a):
        """Outward unit normal (into the fluid) at arc length a."""
        h = 1e-4 * self.L
        P0, _ = self.at(np.asarray(a) - h)
        P1, _ = self.at(np.asarray(a) + h)
        T = P1 - P0
        T /= np.linalg.norm(T, axis=1, keepdims=True)
        return np.c_[T[:, 1], -T[:, 0]]       # CCW loop: right-hand side is outside


def make_loop(layer: Layer) -> Loop:
    B, uv = layer.blade, layer.blade_uv
    i_le = int(np.argmin(B[:, 0]))
    B, uv = np.roll(B, -i_le, axis=0), np.roll(uv, -i_le, axis=0)
    a = _cum(B, closed=True)
    i_te = int(np.argmax(B[:, 0]))
    # curvature from a periodic spline over arc length
    Bc = np.vstack([B, B[:1]])
    sp = CubicSpline(a, Bc, bc_type="periodic", axis=0)
    d1, d2 = sp(a[:-1], 1), sp(a[:-1], 2)
    kap = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / np.maximum(np.linalg.norm(d1, axis=1) ** 3, 1e-300)
    return Loop(B, uv, a, kap, float(a[i_te]))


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
    n_le: int = 16        # LE cap = inlet (o4) / cut line (h6)
    n_side: int = 40      # blade side = periodic (bladed part)
    n_te: int = 12        # TE cap = outlet / cut line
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
                     bl_first=0.0, smooth_iters=400, omega=0.3, vertex_frac=(0.02, 0.35)) -> Mesh2D:
    """The layer mesh. ``cap_frac``: the LE/TE vertices are searched within this fraction of the side length from
    LE/TE ... (vertex_frac gives the search window as fractions of the side arc length); ``cut_frac``: h6 cut line
    position between the channel end (0) and the LE/TE (1); ``bl_first``: first wall-normal cell as a fraction of
    the j-line length (0: no grading)."""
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
