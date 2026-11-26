"""Differentiable transfinite interpolation (torch) of a block structure.

The fill of a block structure is linear in its edge nodes: edges -> Coons patch per face (2D Gordon-Hall,
``hexdp.blocks.geom.tfi``) -> trilinear Gordon-Hall per block from its six faces (``hexdp.fill.tfi.tfi``).
Both maps are reproduced here with the same formulas and the same order of operations, batched over blocks
of equal dimensions, so the torch fill equals the numpy fill to rounding (tests: 1e-12) and gradients with
respect to the edge nodes are exact and cheap.

Also: cubic Bezier curves, sampling of polylines at arc-length fractions (differentiable in the points and
the fractions) and the monotone distribution warp used for the edge grading.
"""

from __future__ import annotations

import torch


# ------------------------------------------------------------------ Gordon-Hall maps
def _lin(n, ref):
    return torch.linspace(0, 1, n, dtype=ref.dtype, device=ref.device)


def tfi3(X: torch.Tensor) -> torch.Tensor:
    """Trilinear Gordon-Hall TFI, torch port of ``hexdp.fill.tfi.tfi``: X [..., ni, nj, nk, 3] with its six
    boundary faces filled -> the full map (same formula F - E + V, uniform index blending)."""
    ni, nj, nk = X.shape[-4:-1]
    u = _lin(ni, X)[:, None, None, None]
    v = _lin(nj, X)[None, :, None, None]
    w = _lin(nk, X)[None, None, :, None]
    x0, x1 = X[..., 0, :, :, :], X[..., -1, :, :, :]
    y0, y1 = X[..., :, 0, :, :], X[..., :, -1, :, :]
    z0, z1 = X[..., :, :, 0, :], X[..., :, :, -1, :]
    F = ((1 - u) * x0[..., None, :, :, :] + u * x1[..., None, :, :, :]
         + (1 - v) * y0[..., :, None, :, :] + v * y1[..., :, None, :, :]
         + (1 - w) * z0[..., :, :, None, :] + w * z1[..., :, :, None, :])
    bu, bv, bw, iu = [(1 - u), u], [(1 - v), v], [(1 - w), w], [0, -1]
    E = torch.zeros_like(F)
    for a in (0, 1):
        for b in (0, 1):
            E = E + bu[a] * bv[b] * X[..., iu[a], iu[b], :, :][..., None, None, :, :]
            E = E + bu[a] * bw[b] * X[..., iu[a], :, iu[b], :][..., None, :, None, :]
            E = E + bv[a] * bw[b] * X[..., :, iu[a], iu[b], :][..., :, None, None, :]
    V = torch.zeros_like(F)
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                V = V + bu[a] * bv[b] * bw[c] * X[..., iu[a], iu[b], iu[c], :][..., None, None, None, :]
    return F - E + V


def tfi3_interior(X: torch.Tensor) -> torch.Tensor:
    """Interior nodes [..., ni-2, nj-2, nk-2, 3] of ``tfi3`` (the boundary stays what it is)."""
    return tfi3(X)[..., 1:-1, 1:-1, 1:-1, :]


def coons2(L: torch.Tensor) -> torch.Tensor:
    """Interior [..., ni-2, nj-2, 3] of the Coons patch of a face grid L [..., ni, nj, 3] whose border is
    filled; same formula as ``hexdp.blocks.geom.tfi`` (u = i/(ni-1), v = j/(nj-1))."""
    ni, nj = L.shape[-3:-1]
    u = _lin(ni, L)[1:-1, None, None]
    v = _lin(nj, L)[None, 1:-1, None]
    Li0, Li1 = L[..., 1:-1, 0, :][..., :, None, :], L[..., 1:-1, -1, :][..., :, None, :]
    L0j, L1j = L[..., 0, 1:-1, :][..., None, :, :], L[..., -1, 1:-1, :][..., None, :, :]
    c00, c10 = L[..., 0, 0, :][..., None, None, :], L[..., -1, 0, :][..., None, None, :]
    c11, c01 = L[..., -1, -1, :][..., None, None, :], L[..., 0, -1, :][..., None, None, :]
    return ((1 - v) * Li0 + v * Li1 + (1 - u) * L0j + u * L1j
            - ((1 - u) * (1 - v) * c00 + u * (1 - v) * c10 + u * v * c11 + (1 - u) * v * c01))


# ------------------------------------------------------------------ curves
def bernstein3(t: torch.Tensor) -> torch.Tensor:
    """[..., 4] cubic Bernstein basis at t."""
    s = 1 - t
    return torch.stack([s ** 3, 3 * s * s * t, 3 * s * t * t, t ** 3], -1)


def bezier(P0, C1, C2, P1, t):
    """Cubic Bezier points: P0, C1, C2, P1 [E, 3], t [m] or [E, m] -> [E, m, 3]."""
    if t.dim() == 1:
        t = t[None].expand(P0.shape[0], -1)
    B = bernstein3(t)
    return (B[..., 0, None] * P0[:, None] + B[..., 1, None] * C1[:, None]
            + B[..., 2, None] * C2[:, None] + B[..., 3, None] * P1[:, None])


def arclength(P: torch.Tensor) -> torch.Tensor:
    """[E, m, 3] -> normalised cumulative arc length [E, m] (0 .. 1)."""
    d = (P[:, 1:] - P[:, :-1]).norm(dim=-1)
    s = torch.cat([torch.zeros_like(d[:, :1]), d.cumsum(1)], 1)
    return s / s[:, -1:].clamp(min=1e-300)


def sample_at(P: torch.Tensor, s: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Points of the polylines P [E, m, 3] (parameter s [E, m], increasing) at parameters q [E, n] ->
    [E, n, 3], piecewise linear; differentiable in P, s and q (the segment choice is not)."""
    i = torch.searchsorted(s.detach().contiguous(), q.detach().contiguous()).clamp(1, P.shape[1] - 1)
    s0, s1 = s.gather(1, i - 1), s.gather(1, i)
    w = ((q - s0) / (s1 - s0).clamp(min=1e-300)).clamp(0, 1)[..., None]
    g = lambda j: P.gather(1, j[..., None].expand(-1, -1, P.shape[-1]))  # noqa: E731
    return g(i - 1) * (1 - w) + g(i) * w


# ------------------------------------------------------------------ distribution
def warp(t: torch.Tensor, alpha: torch.Tensor, beta: torch.Tensor, nq: int = 129) -> torch.Tensor:
    """Monotone map g of [0, 1] onto itself applied to node fractions t [E, n]: g = cumulative density
    rho(x) = exp(alpha (x - 1/2) + beta (6 (x - 1/2)^2 - 1/2)), normalised; alpha, beta [E].
    alpha = beta = 0 is the identity. alpha sets the growth (ratio last / first cell size
    ~ exp(alpha)), beta the clustering at both ends (> 0: denser in the middle, < 0: denser at the ends)."""
    x = torch.linspace(0, 1, nq, dtype=t.dtype, device=t.device)[None]
    a, b = alpha[:, None], beta[:, None]
    rho = torch.exp(a * (x - 0.5) + b * (6 * (x - 0.5) ** 2 - 0.5))
    c = torch.cat([torch.zeros_like(rho[:, :1]), torch.cumsum(0.5 * (rho[:, 1:] + rho[:, :-1]), 1)], 1)
    c = c / c[:, -1:]
    # g(t): interpolate the cumulative density at t (x uniform -> direct index)
    xt = t.clamp(0, 1) * (nq - 1)
    i0 = xt.detach().floor().long().clamp(0, nq - 2)
    f = xt - i0
    g0, g1 = c.gather(1, i0), c.gather(1, i0 + 1)
    return g0 * (1 - f) + g1 * f
