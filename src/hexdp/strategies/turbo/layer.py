"""One blade-to-blade layer of a passage: the surface of revolution s = const between hub (s = 0) and shroud
(s = 1), in conformal coordinates (mu, theta) with d mu = d m / r (angles in the (mu, theta) plane are the angles
on the layer surface).

A layer holds the blade section (closed loop), the periodic_a section (a graph theta_a(mu); periodic_b is the same
curve shifted by the pitch), the channel ends mu = 0 (inlet) and mu = mu_out (outlet), and maps (mu, theta) back
to 3D: interior points through the meridional channel, blade and periodic points exactly onto the CAD carrier
through the face parameters stored along the sections.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hexdp.strategies.turbo.passage import Cad, FaceGrid, Passage, section


@dataclass
class Layer:
    s: float
    t_of: np.ndarray            # t samples (inlet 0 -> outlet 1)
    mu_of: np.ndarray           # mu(t) at those samples
    blade: np.ndarray           # (n, 2) closed loop (mu, theta), first point not repeated
    blade_uv: np.ndarray        # (n, 2) blade face parameters (along, span) per loop point
    pa: np.ndarray              # (m, 2) periodic_a section (mu, theta), increasing mu
    pa_uv: np.ndarray           # (m, 2) periodic_a face parameters
    pitch: float

    @property
    def mu_out(self) -> float:
        return float(self.mu_of[-1])

    def theta_a(self, mu):
        return np.interp(mu, self.pa[:, 0], self.pa[:, 1])

    def t(self, mu):
        return np.interp(mu, self.mu_of, self.t_of)


def make_layer(cad: Cad, ps: Passage, blade_grid: FaceGrid, pa_grid: FaceGrid, s: float,
               n_blade: int = 1200, n_pa: int = 600) -> Layer:
    t = np.linspace(0.0, 1.0, 2001)
    M = ps.merid.zr(t, np.full_like(t, s))
    dm = np.linalg.norm(np.diff(M, axis=0), axis=1)
    rm = 0.5 * (M[1:, 1] + M[:-1, 1])
    mu = np.r_[0.0, np.cumsum(dm / rm)]

    def to_mu_theta(X):
        tt, _, th = ps.tst(X)
        return np.c_[np.interp(tt, t, mu, left=None, right=None) + _extrap(tt, t, mu), th]

    U, V, X = section(cad, ps, blade_grid, s, n_along=n_blade)
    # second pass: along-parameter values equidistributed in arc length (resolves round LE/TE)
    c = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]
    U2 = np.interp(np.linspace(0, c[-1], n_blade), c, U)
    U2[0], U2[-1] = U[0], U[-1]
    U, V, X = section(cad, ps, blade_grid, s, U=U2)
    if blade_grid.periodic:            # drop the repeated seam point
        U, V, X = U[:-1], V[:-1], X[:-1]
    B = to_mu_theta(X)
    # orientation: counter-clockwise in (mu, theta)
    area = 0.5 * np.sum(B[:, 0] * np.roll(B[:, 1], -1) - np.roll(B[:, 0], -1) * B[:, 1])
    buv = np.c_[U, V]
    if area < 0:
        B, buv = B[::-1], buv[::-1]
    U, V, X = section(cad, ps, pa_grid, s, n_along=n_pa)
    P = to_mu_theta(X)
    puv = np.c_[U, V]
    if P[0, 0] > P[-1, 0]:
        P, puv = P[::-1], puv[::-1]
    # the face may end a hair before/after the channel ends: extend the graph linearly to mu = 0 and mu_out
    P, puv = _extend_graph(P, puv, 0.0, mu[-1])
    return Layer(s, t, mu, B, buv, P, puv, ps.pitch)


def _extrap(tt, t, mu):
    """Linear extrapolation correction of np.interp outside [t0, t1] (sections may overshoot by ~1e-12)."""
    out = np.zeros_like(tt)
    lo, hi = tt < t[0], tt > t[-1]
    out[lo] = (tt[lo] - t[0]) * (mu[1] - mu[0]) / (t[1] - t[0])
    out[hi] = (tt[hi] - t[-1]) * (mu[-1] - mu[-2]) / (t[-1] - t[-2])
    return out


def _extend_graph(P, uv, m0, m1):
    if P[0, 0] > m0:
        k = (P[1] - P[0]) / max(P[1, 0] - P[0, 0], 1e-300)
        ku = (uv[1] - uv[0]) / max(P[1, 0] - P[0, 0], 1e-300)
        d = P[0, 0] - m0
        P = np.vstack([P[0] - k * d, P])
        uv = np.vstack([uv[0] - ku * d, uv])
    if P[-1, 0] < m1:
        k = (P[-1] - P[-2]) / max(P[-1, 0] - P[-2, 0], 1e-300)
        ku = (uv[-1] - uv[-2]) / max(P[-1, 0] - P[-2, 0], 1e-300)
        d = m1 - P[-1, 0]
        P = np.vstack([P, P[-1] + k * d])
        uv = np.vstack([uv, uv[-1] + ku * d])
    return P, uv
