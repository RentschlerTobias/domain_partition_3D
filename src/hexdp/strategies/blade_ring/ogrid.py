"""The removed dtOO O-grid as a map from the cutout to the blade.

The ring (blade O-layer) occupies exactly the region of the dtOO O-grid that was cut out of
the AlgoHex domain: its hexes in case/mesh.msh connect every cutout node (i, k) by one grid
line to a blade node (i, k). That line family is the geometry's own pairing of cutout and
wall, so the ring is built along it instead of by foot points of the coarse nodes:

  (s, t) on the cutout  ->  O-line through the O-grid layers  ->  (u, v) on the dtOO blade S.

The lines are marched from the structured cutout grid (Geometry.cutout_grid) across the
O-grid hexes (every node has exactly one neighbour that is neither in its own layer nor the
previous one) until the blade. The blade end of each line is replaced by the exact S(u, v)
(u, v interpolated in the cutout parameters, u unwrapped around the blade, so the sharp TE /
LE is not cut by a 3D chord); lines on hub / shroud keep v = 0 / 1 and are projected onto
the reference hub / shroud.

    ogrid.py <run_dir>     writes blade/ogrid.npz (cache) and prints a summary
"""
import sys
from pathlib import Path

import numpy as np


HEX_EDGES = ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7))


def march_layers(G, msh):
    """O[l, i, k] (l = 0 cutout ... L blade; i around, closed; k hub -> shroud) or None."""
    import meshio
    from scipy.spatial import cKDTree
    from hexdp.strategies.algohex import tet_prep as tp5
    Sc = G.cutout_grid()
    if Sc is None:
        return None
    m = meshio.read(str(msh))
    P = np.asarray(m.points, float)
    adj = {}
    for c, g in zip(m.cells, m.cell_data["gmsh:geometrical"]):
        if c.type != "hexahedron":
            continue
        sel = np.isin(np.asarray(g).ravel(), list(tp5.OGRID_GEOM))
        H = c.data[sel]
        for a, b in HEX_EDGES:
            for u, v in zip(H[:, a].tolist(), H[:, b].tolist()):
                adj.setdefault(u, set()).add(v)
                adj.setdefault(v, set()).add(u)
    d, cid = cKDTree(P).query(Sc.reshape(-1, 3))
    if d.max() > 1e-9:
        return None
    cur = cid.reshape(Sc.shape[:2])
    blade = set(np.unique(G.surfaces["blade"].T).tolist())
    layers, prev = [cur], set()
    for _ in range(1000):
        if all(int(v) in blade for v in cur.ravel()):
            return P[np.array(layers)]
        here = set(cur.ravel().tolist())
        nxt = np.empty_like(cur)
        for idx, v in np.ndenumerate(cur):
            c = [w for w in adj.get(int(v), ()) if w not in here and w not in prev]
            if len(c) != 1:
                return None
            nxt[idx] = c[0]
        prev, cur = here, nxt
        layers.append(cur)
    return None


def st_curve(st, tau, wall_ends=(False, False)):
    """Dense (s, t) through cutout nodes st (n, 2) over the lattice index, sampled at tau.
    Monotone cubic (PCHIP) per component; at an end on hub / shroud (wall_ends) the curve
    leaves along the cutout's own t-line (ds/dk = 0 there): a span edge then meets hub /
    shroud like the dtOO grid lines do, not at the grazing angle the coarse nodes' s offset
    would give (the BL first cell is measured along the edge)."""
    from scipy.interpolate import PchipInterpolator, CubicHermiteSpline
    st = np.asarray(st, float)
    k = np.arange(len(st), dtype=float)
    if len(st) < 2:
        return np.repeat(st, len(tau), axis=0)
    if len(st) == 2:
        ds = np.full(2, st[1, 0] - st[0, 0])
    else:
        ds = PchipInterpolator(k, st[:, 0]).derivative()(k)
    span = abs(st[-1, 1] - st[0, 1]) > 1e-9
    if span and wall_ends[0]:
        ds[0] = 0.0
    if span and wall_ends[1]:
        ds[-1] = 0.0
    s_ = CubicHermiteSpline(k, st[:, 0], ds)(tau)
    t_ = PchipInterpolator(k, st[:, 1])(tau) if len(st) > 2 else np.interp(tau, k, st[:, 1])
    return np.c_[s_, t_]


class OgridMap:
    """Cutout (s, t) -> O-line -> blade (u, v). s, t are the parameters of the cutout
    BladeSurface used in B5 (mean arc length around, normalised mean arc length up)."""

    def __init__(self, run, G=None, bs=None, cs=None):
        from hexdp.strategies.blade_ring.geometry import Geometry
        from hexdp.strategies.blade_ring.ring import BladeSurface
        run = Path(run)
        self.G = G if G is not None else Geometry(run)
        bd = run / "blade"
        self.bs = bs if bs is not None else BladeSurface(bd / "machine_scratch" / "machine_blade.npz")
        cache = bd / "ogrid.npz"
        O = np.load(cache)["O"] if cache.exists() else None
        if O is None:
            O = march_layers(self.G, run / "case" / "mesh.msh")
            if O is None:
                raise RuntimeError("[ogrid] the dtOO O-grid is not a structured layer stack")
            np.savez(cache, O=O)
        self.O = O                                                     # (nl, ni, nk, 3)
        # interpolation in cylinder coordinates (r, theta, z): hub / shroud are surfaces of
        # revolution, so a line on them stays on them between the msh nodes (a Cartesian
        # bilinear blend sags up to h^2 / 8r inside, a third of the first BL cell)
        self.th0 = float(np.angle(np.exp(1j * np.arctan2(O[..., 1], O[..., 0])).mean()))
        self.Oc = np.stack([np.hypot(O[..., 0], O[..., 1]),
                            np.angle(np.exp(1j * (np.arctan2(O[..., 1], O[..., 0]) - self.th0))), O[..., 2]], -1)
        Sc = O[0]
        if cs is None:
            Uc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Sc, axis=0), axis=-1).mean(1))]
            Vc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Sc, axis=1), axis=-1).mean(0))]
            cs = BladeSurface(S=Sc, U=Uc, V=Vc / Vc[-1])
        self.cs = cs
        # blade parameters of the O-grid wall nodes, u unwrapped around (closed row)
        bs = self.bs
        per = bs.period
        UV = np.array([[bs.foot(x)[1] for x in row] for row in O[-1]])  # (ni, nk, 2)
        for k in range(UV.shape[1]):
            u = UV[:, k, 0]
            UV[:, k, 0] = u[0] + np.unwrap((u - u[0]) * 2 * np.pi / per) * per / (2 * np.pi)
        # one branch for the whole grid (rows agree at i = 0)
        UV[..., 0] -= np.round((UV[0, :, 0] - UV[0, 0, 0]) / per)[None, :] * per
        self.UV = UV
        r = np.hypot(O[..., 0], O[..., 1])
        self.hub_row = bool(np.all(np.abs(r[:, :, 0] - self.G.r_hub) < 1e-6 * self.G.r_shroud))
        self.shroud_row = bool(np.all(np.abs(r[:, :, -1] - self.G.r_shroud) < 1e-6 * self.G.r_shroud))

    def _idx(self, s, t):
        cs = self.cs
        s = cs.U[0] + np.mod(np.asarray(s, float) - cs.U[0], cs.period)
        i = np.clip(np.searchsorted(cs.U, s) - 1, 0, len(cs.U) - 2)
        t = np.clip(np.asarray(t, float), cs.V[0], cs.V[-1])
        j = np.clip(np.searchsorted(cs.V, t) - 1, 0, len(cs.V) - 2)
        a = (s - cs.U[i]) / (cs.U[i + 1] - cs.U[i])
        b = (t - cs.V[j]) / (cs.V[j + 1] - cs.V[j])
        return i, j, a, b

    def st(self, X):
        """Cutout parameters of points on the cutout."""
        X = np.atleast_2d(X)
        return np.array([self.cs.foot(x)[1] for x in X])

    def wall_uv(self, s, t):
        i, j, a, b = self._idx(s, t)
        U = self.UV
        uv = ((1 - a) * (1 - b))[..., None] * U[i, j] + (a * (1 - b))[..., None] * U[i + 1, j] + \
            ((1 - a) * b)[..., None] * U[i, j + 1] + (a * b)[..., None] * U[i + 1, j + 1]
        return uv

    def lines(self, s, t):
        """O-lines (n, nl, 3) at the cutout parameters; end = exact blade point."""
        i, j, a, b = self._idx(s, t)
        O = self.Oc
        w = [((1 - a) * (1 - b)), (a * (1 - b)), ((1 - a) * b), (a * b)]
        Lc = (w[0][:, None, None] * O[:, i, j].transpose(1, 0, 2) + w[1][:, None, None] * O[:, i + 1, j].transpose(1, 0, 2)
              + w[2][:, None, None] * O[:, i, j + 1].transpose(1, 0, 2) + w[3][:, None, None] * O[:, i + 1, j + 1].transpose(1, 0, 2))
        L = np.stack([Lc[..., 0] * np.cos(Lc[..., 1] + self.th0), Lc[..., 0] * np.sin(Lc[..., 1] + self.th0), Lc[..., 2]], -1)
        uv = self.wall_uv(s, t)
        v = uv[:, 1].copy()
        tt = np.asarray(t, float)
        if self.hub_row:
            v[tt <= self.cs.V[0] + 1e-12] = self.bs.V[0]
        if self.shroud_row:
            v[tt >= self.cs.V[-1] - 1e-12] = self.bs.V[-1]
        Wb = self.bs.at(uv[:, 0], np.clip(v, self.bs.V[0], self.bs.V[-1]))
        # blend the wall correction (exact blade - bilinear msh blade) along the line
        nl = L.shape[1]
        lam = np.linspace(0, 1, nl)[None, :, None]
        L = L + lam * (Wb - L[:, -1])[:, None, :]
        return L

    def points(self, s, t, f):
        """Points at arc-length fractions f along the O-lines at (s, t) (n,): (n, m, 3);
        f (m,) or per line (n, m); 0 = cutout, 1 = blade. Hub / shroud lines are put back
        on their reference surface (inner points; the ends are on cutout / blade)."""
        L = self.lines(s, t)
        seg = np.linalg.norm(np.diff(L, axis=1), axis=-1)
        cum = np.c_[np.zeros(len(L)), np.cumsum(seg, axis=1)]
        cum /= cum[:, -1:]
        f = np.asarray(f, float)
        F = np.broadcast_to(f, (len(L), f.shape[-1]))
        out = np.empty((len(L), F.shape[1], 3))
        for n in range(len(L)):
            for q in range(3):
                out[n, :, q] = np.interp(F[n], cum[n], L[n, :, q])
        tt = np.atleast_1d(np.asarray(t, float))
        inner = (F > 1e-12) & (F < 1 - 1e-12)
        for flag, sel, name in ((self.hub_row, tt <= self.cs.V[0] + 1e-12, "hub"),
                                (self.shroud_row, tt >= self.cs.V[-1] - 1e-12, "shroud")):
            if flag and sel.any():
                msk = sel[:, None] & inner
                if msk.any():
                    out[msk] = self.G.project(name, out[msk])
        return out

    def cutout_distance(self, Y, k=16):
        """Signed distance of points to the exact cutout (> 0 outside, i.e. on the core side),
        the outward unit normal there (O-line direction reversed) and the local O-line length."""
        if not hasattr(self, "_cd"):
            from scipy.spatial import cKDTree
            S = self.O[0]
            nu, nv = S.shape[:2]
            I, J = np.meshgrid(np.arange(nu - 1), np.arange(nv - 1), indexing="ij")
            a0 = (I * nv + J).ravel()
            T = np.r_[np.c_[a0, a0 + nv, a0 + nv + 1], np.c_[a0, a0 + nv + 1, a0 + 1]]
            X = S.reshape(-1, 3)
            out = (self.O[0] - self.O[1]).reshape(-1, 3)
            out /= np.linalg.norm(out, axis=1, keepdims=True)
            ln = np.linalg.norm(np.diff(self.O, axis=0), axis=-1).sum(0).ravel()
            self._cd = (X, T, out, ln, cKDTree(X[T].mean(1)))
        from hexdp.strategies.blade_ring.geometry import closest_on_tris
        X, T, out, ln, kd = self._cd
        Y = np.atleast_2d(Y)
        _, nn = kd.query(Y, k=k)
        d = np.empty(len(Y))
        N = np.empty_like(Y)
        Lg = np.empty(len(Y))
        for q, y in enumerate(Y):
            t = T[nn[q]]
            Q = closest_on_tris(y[None], X[t[:, 0]], X[t[:, 1]], X[t[:, 2]])
            m = int(np.argmin(((Q - y) ** 2).sum(1)))
            n = out[t[m]].mean(0)
            n /= np.linalg.norm(n)
            dist = float(np.linalg.norm(Q[m] - y))
            d[q] = dist if np.dot(y - Q[m], n) >= 0 else -dist
            N[q] = n
            Lg[q] = ln[t[m]].mean()
        return d, N, Lg

    def length(self, s, t):
        L = self.lines(s, t)
        return np.linalg.norm(np.diff(L, axis=1), axis=-1).sum(1)


def main():
    import time
    t0 = time.time()
    M = OgridMap(sys.argv[1])
    O = M.O
    print(f"[ogrid] layers {O.shape[0]}, grid {O.shape[1]}x{O.shape[2]}, hub row {M.hub_row}, "
          f"shroud row {M.shroud_row}, line length {np.linalg.norm(np.diff(O, axis=0), axis=-1).sum(0).min():.4f}.."
          f"{np.linalg.norm(np.diff(O, axis=0), axis=-1).sum(0).max():.4f}, {time.time() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
