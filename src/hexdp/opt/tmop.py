"""TMOP quality functions for hexahedra (torch, float64).

Target-matrix optimisation paradigm (Knupp 2024, "Seventeen criteria ... Jacobian-based optimization
metrics", Eng. Comput. 40:1375): at every corner of every hex the Jacobian A (columns = the three edge
vectors leaving the corner, right-handed in VTK order) is compared with a target W through
T = A W^-1 and a weighted Jacobian function mu(T) >= 0 that is zero exactly for the ideal shape (and size /
orientation, depending on the type). tau = det T.

The paper's tables are written for 2D. The functions here are their 3D forms, chosen so that every
function keeps the property that gave it its grade (zero set, barrier, homogeneity); |.| is the Frobenius
norm:

    name   type   barrier  3D form                                  2D original
    mu2    S      yes      |T|^2 / (3 tau^(2/3)) - 1                |T|^2 / (2 tau) - 1
    mu50   S      yes      |T^t T|^2 / (3 tau^(4/3)) - 1            |T^t T|^2 / (2 tau^2) - 1
    mu10   VS     yes      1/2 |T|^2 - ln tau - 3/2                 1/2 |T|^2 - ln tau - 1
    mu56   V      yes      1/2 (tau + 1/tau) - 1                    (same)
    mu77   V      yes      1/2 (tau - 1/tau)^2                      (same)
    mu80   VS     yes      (1-g) mu2 + g mu77                       (same)
    mu94   VS     yes      (1-g) mu2 + g mu56                       (same)
    mu98   VOS    yes      |T - I|^2 / (2 tau)                      (same)
    mu14   VOS    no       |T - I|^2                                (same)      untangling, needs an oriented W
    garanzha VS   (reg.)   (1-th) (|T|^2/(3 chi^(2/3)) - 1) + th ((tau^2+1)/(2 chi) - 1)   Garanzha et al. 2021
                           (their f and g, shifted and scaled to be zero at T = I)

The 2D non-barrier untangling functions mu4, mu57, mu91 are built on adj T, which in 3D is of degree 2 in T
and has no scale-consistent form; in 3D untangling uses mu14 (needs an oriented W) or, preferred, any
barrier function with the regularised determinant below.

Barrier functions are infinite for tau <= 0. For untangling every barrier function is evaluated with the
regularised determinant chi(tau, eps) = (tau + sqrt(eps^2 + tau^2)) / 2 > 0 (Garanzha et al. 2021,
"Foldover-free maps in 50 lines of code"): with eps > 0 the function is finite on tangled cells and its
minimisers untangle them; eps -> 0 recovers the barrier. ``eps=0`` evaluates the plain function (inf/nan
where tau <= 0, the caller must keep tau > 0).

The interface (signatures below) is shared with the mesh-node optimiser (Track B, post.optimize).
"""

from __future__ import annotations

import math

import torch

# the three edge neighbours of every corner of a VTK hexahedron, ordered so that the triad is right-handed
# for a positive hex (same convention as hexdp.core.blockstructure.hex_corner_jacobians)
CORNER_NB = ((1, 3, 4), (2, 0, 5), (3, 1, 6), (0, 2, 7), (7, 5, 0), (4, 6, 1), (5, 7, 2), (6, 4, 3))

METRICS = {
    "mu2": {"type": "shape", "barrier": True},
    "mu50": {"type": "shape", "barrier": True},
    "mu10": {"type": "volume+shape", "barrier": True},
    "mu56": {"type": "volume", "barrier": True},
    "mu77": {"type": "volume", "barrier": True},
    "mu80": {"type": "volume+shape", "barrier": True},
    "mu94": {"type": "volume+shape", "barrier": True},
    "mu98": {"type": "volume+orientation+shape", "barrier": True},
    "mu14": {"type": "volume+orientation+shape", "barrier": False},
    "garanzha": {"type": "volume+shape", "barrier": True},
}


# ------------------------------------------------------------------ Jacobians
def det3(A: torch.Tensor) -> torch.Tensor:
    """Determinant of [..., 3, 3] as the triple product of the rows (much faster than an LU per matrix,
    with a cheap exact gradient)."""
    r0, r1, r2 = A.unbind(-2)
    return (r0 * torch.linalg.cross(r1, r2, dim=-1)).sum(-1)


def corner_jacobians(cells: torch.Tensor) -> torch.Tensor:
    """cells [N, 8, 3] (VTK hex order) -> A [N, 8, 3, 3], A[..., :, c] = edge vector c at the corner."""
    nb = torch.as_tensor(CORNER_NB, device=cells.device)
    e = cells[:, nb, :] - cells[:, :, None, :]          # [N, 8, 3(edge), 3(xyz)]
    return e.transpose(-1, -2)


def grid_cells(X: torch.Tensor) -> torch.Tensor:
    """Structured node grid X [..., ni, nj, nk, 3] -> cells [M, 8, 3] (VTK order, i fastest in the block
    sense of hexdp.core.blockstructure.grid_cells: cell index = (i, j, k) row-major)."""
    sl = lambda a, b, c: X[..., a:X.shape[-4] - 1 + a, b:X.shape[-3] - 1 + b, c:X.shape[-2] - 1 + c, :]  # noqa: E731
    cs = [sl(0, 0, 0), sl(1, 0, 0), sl(1, 1, 0), sl(0, 1, 0), sl(0, 0, 1), sl(1, 0, 1), sl(1, 1, 1), sl(0, 1, 1)]
    return torch.stack(cs, -2).reshape(-1, 8, 3)


def scaled_jacobian(A: torch.Tensor) -> torch.Tensor:
    """A [..., 3, 3] -> det(A) / (|a1| |a2| |a3|), the corner scaled Jacobian."""
    n = A.norm(dim=-2).clamp(min=1e-300)
    return det3(A) / n.prod(-1)


# ------------------------------------------------------------------ targets
def _ref_frames() -> torch.Tensor:
    """The corner Jacobians of the unit cube [8, 3, 3]: at corner c the ideal edge directions are +-e_axis
    (a signed permutation, orthogonal, det +1)."""
    U = torch.as_tensor(_OFF, dtype=torch.float64)
    return corner_jacobians(U[None])[0]


def target_inverse(lengths: torch.Tensor, frames: torch.Tensor | None = None) -> torch.Tensor:
    """W^-1 for the target W = R diag(l1, l2, l3): right angles, edge lengths l along the three edges of
    the corner (CORNER_NB order), orientation R. lengths [N, 8, 3] (or [..., 8, 3]) -> [..., 8, 3, 3].
    Default R = the unit cube's corner frame (the ideal edges point along +-x, +-y, +-z in the order the
    corner's edges are taken). Shape and volume+shape functions depend only on |T| and det T, both
    invariant under rotations from either side, so R matters only for the orientation functions (mu14,
    mu98): pass frames [N, 8, 3, 3] (orthogonal) to aim them at a given orientation."""
    R = _ref_frames().to(lengths) if frames is None else frames
    return torch.diag_embed(1.0 / lengths.clamp(min=1e-300)) @ R.transpose(-1, -2)


def lengths_init(A0: torch.Tensor) -> torch.Tensor:
    """'init' target: the start mesh's edge lengths at every corner -> [N, 8, 3]. Keeps size and aspect
    ratio of the start cells, asks for right angles."""
    return A0.norm(dim=-2)


def lengths_cube(A0: torch.Tensor) -> torch.Tensor:
    """'cube' target: an ideal cube of the local start size, h = (mean |det A0| over the cell)^(1/3)
    -> [N, 8, 3]."""
    h = det3(A0).abs().mean(-1).clamp(min=1e-300) ** (1.0 / 3.0)        # [N]
    return h[:, None, None].expand(A0.shape[0], 8, 3).clone()


# corner -> local offset (i, j, k) and the reference axis of the three edges of CORNER_NB at that corner
_OFF = ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))
EDGE_AXIS = tuple(tuple(next(d for d in range(3) if _OFF[c][d] != _OFF[n][d]) for n in CORNER_NB[c]) for c in range(8))


def lengths_bl(A0: torch.Tensor, wall_axis: torch.Tensor, first_height: float | torch.Tensor,
               base: torch.Tensor | None = None) -> torch.Tensor:
    """'bl' target: cells with a wall face get the first cell height along the wall-normal local axis and
    the local size (``base``, default 'cube') along the other two. wall_axis [N] in {-1 (no wall), 0, 1, 2}
    is the local cell axis (i, j, k) normal to the wall. -> [N, 8, 3]."""
    L = lengths_cube(A0) if base is None else base.clone()
    ea = torch.as_tensor(EDGE_AXIS, device=A0.device)                               # [8, 3]
    hit = (wall_axis[:, None, None] >= 0) & (ea[None] == wall_axis[:, None, None])  # [N, 8, 3]
    fh = torch.as_tensor(first_height, dtype=A0.dtype, device=A0.device)
    fh = fh.expand(A0.shape[0])[:, None, None].expand_as(L) if fh.dim() <= 1 else fh
    return torch.where(hit, fh, L)


# ------------------------------------------------------------------ functions mu(T)
def chi(tau: torch.Tensor, eps: float) -> torch.Tensor:
    """Regularised determinant (Garanzha et al. 2021): > 0 for every tau when eps > 0, -> tau for eps -> 0."""
    if eps <= 0:
        return tau
    return 0.5 * (tau + torch.sqrt(tau * tau + eps * eps))


def metric(T: torch.Tensor, name: str = "mu2", eps: float = 0.0, gamma: float = 0.5,
           theta: float = 0.1) -> torch.Tensor:
    """mu(T) for T [..., 3, 3] -> [...]. eps > 0: barrier functions with tau -> chi(tau, eps) (untangling).
    gamma: weight of the volume part of the compound functions (mu80, mu94); theta: volume weight of
    'garanzha'."""
    if name not in METRICS:
        raise ValueError(f"unknown TMOP function '{name}', known: {', '.join(METRICS)}")
    tau = det3(T)
    c = chi(tau, eps)
    fro2 = (T * T).sum((-1, -2))
    if name == "mu2":
        return fro2 / (3.0 * c ** (2.0 / 3.0)) - 1.0
    if name == "mu50":
        TtT = T.transpose(-1, -2) @ T
        return (TtT * TtT).sum((-1, -2)) / (3.0 * c ** (4.0 / 3.0)) - 1.0
    if name == "mu10":
        return 0.5 * fro2 - torch.log(c) - 1.5
    if name == "mu56":
        return 0.5 * (c + 1.0 / c) - 1.0
    if name == "mu77":
        return 0.5 * (c - 1.0 / c) ** 2
    if name == "mu80":
        return (1 - gamma) * metric(T, "mu2", eps) + gamma * metric(T, "mu77", eps)
    if name == "mu94":
        return (1 - gamma) * metric(T, "mu2", eps) + gamma * metric(T, "mu56", eps)
    I = torch.eye(3, dtype=T.dtype, device=T.device)
    if name == "mu98":
        D = T - I
        return (D * D).sum((-1, -2)) / (2.0 * c)
    if name == "mu14":
        D = T - I
        return (D * D).sum((-1, -2))
    if name == "garanzha":
        return (1 - theta) * (fro2 / (3.0 * c ** (2.0 / 3.0)) - 1.0) + theta * ((tau * tau + 1.0) / (2.0 * c) - 1.0)
    raise AssertionError(name)


def energy(A: torch.Tensor, Winv: torch.Tensor, name: str = "mu2", eps: float = 0.0, weights=None,
           **kw) -> torch.Tensor:
    """Mean of mu(A W^-1) over all corners. A [N, 8, 3, 3], Winv broadcastable to it ([N, 8, 3, 3] or
    [N, 1, 3, 3]); weights [N] or [N, 8] (optional, e.g. cell volume weights)."""
    m = metric(A @ Winv, name, eps, **kw)
    if weights is None:
        return m.mean()
    w = weights if weights.dim() == m.dim() else weights[:, None].expand_as(m)
    return (m * w).sum() / w.sum().clamp(min=1e-300)


def sj_hinge(sj: torch.Tensor, target: float = 0.2, p: int = 2) -> torch.Tensor:
    """Worst-case term: mean of relu(target - sJ)^p over the corners (focus on the weakest cells,
    Knupp 2024 sec. 5 remark (i))."""
    return (torch.relu(target - sj) ** p).mean()


def untangle_eps(tau_min: float, sigma: float, eps: float, chi_min: float) -> float:
    """eps update of Garanzha et al. 2021 after an inner minimisation: mu = (1 - sigma) chi(D_min, eps),
    eps <- 2 sqrt(mu (mu - D_min)) while D_min < mu, else a tiny eps (the function is then a barrier)."""
    mu = (1 - sigma) * chi_min
    if tau_min < mu:
        return 2.0 * math.sqrt(max(mu * (mu - tau_min), 0.0))
    return 1e-12
