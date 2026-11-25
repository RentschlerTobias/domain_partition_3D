"""Minimal TMOP metrics on hexahedral corner Jacobians (torch, float64), after Knupp 2024.

Interface (same names as planned for the shared ``hexdp.opt.tmop``):
    corner_jacobians(x, hexes)            -> A   (nc, 8, 3, 3)  edge matrices per cell corner, det A = corner volume
    target_diag(x0, hexes, mode)          -> W   (nc, 3)        diagonal target (edge lengths per local axis)
    mu2(T), mu10(T), mu_untangle(T, eps)  -> per-corner metric values (barrier / non-barrier)
    scaled_jacobian(x, hexes)             -> (nc, 8) scaled Jacobian per corner
T = A W^-1 with W = diag(L).  Hex node order is the gmsh/VTK order.
"""
from __future__ import annotations
import numpy as np
import torch

# local axis edges of a hex: (a, b) node pairs per axis (gmsh order)
AXIS_EDGES = [[(0, 1), (3, 2), (4, 5), (7, 6)],
              [(0, 3), (1, 2), (4, 7), (5, 6)],
              [(0, 4), (1, 5), (2, 6), (3, 7)]]
_REF = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]])


def _corner_table():
    """corner c -> (neighbour node along axis 0, 1, 2, signs s_i)."""
    nb = np.zeros((8, 3), int)
    sg = np.zeros((8, 3))
    for c in range(8):
        for ax in range(3):
            q = _REF[c].copy()
            q[ax] = 1 - q[ax]
            nb[c, ax] = int(np.where((_REF == q).all(1))[0][0])
            sg[c, ax] = 1 - 2 * _REF[c, ax]
    return nb, sg


_NB, _SG = _corner_table()


def corner_jacobians(x: torch.Tensor, hexes: torch.Tensor) -> torch.Tensor:
    """x (n,3), hexes (nc,8) -> A (nc,8,3,3); column i = sign_i * (x[neighbour_i] - x[corner]) (axis vectors), det>0 for valid cells."""
    P = x[hexes]                                              # nc,8,3
    nb = torch.as_tensor(_NB, device=x.device)
    sg = torch.as_tensor(_SG, dtype=x.dtype, device=x.device)
    E = P[:, nb, :] - P[:, :, None, :]                        # nc,8,3(axis),3(xyz)
    E = E * sg[None, :, :, None]
    return E.transpose(-1, -2)                                # columns = axes


def axis_lengths(x: torch.Tensor, hexes: torch.Tensor) -> torch.Tensor:
    P = x[hexes]
    out = []
    for ax in range(3):
        L = 0
        for a, b in AXIS_EDGES[ax]:
            L = L + (P[:, a] - P[:, b]).norm(dim=-1)
        out.append(L / 4)
    return torch.stack(out, 1)


def target_diag(x0: torch.Tensor, hexes: torch.Tensor, mode: str = "start", aspect_keep: float = 3.0,
                wall_cells: torch.Tensor | None = None) -> torch.Tensor:
    """Target edge lengths per cell (nc,3).
    'start': the start cell lengths (keeps grading / boundary-layer aspect ratios).
    'blend': cube of the geometric-mean size where the start aspect < aspect_keep or the cell is not a wall cell,
             start lengths otherwise (BL cells at walls keep their first-height aspect)."""
    L = axis_lengths(x0, hexes)
    if mode == "start":
        return L
    g = L.prod(1) ** (1 / 3)
    asp = L.max(1).values / L.min(1).values
    keep = asp > aspect_keep
    if wall_cells is not None:
        keep = keep & wall_cells
    return torch.where(keep[:, None], L, g[:, None].expand(-1, 3))


def _tau_norm(A, W):
    T = A / W[:, None, None, :]            # A W^-1, W diagonal -> divide columns
    W3 = W.prod(1)
    return T, torch.linalg.det(T)


def mu2(T, tau=None):
    """shape, grade A, weak barrier: |T|^2 / (3 tau^(2/3)) - 1."""
    tau = torch.linalg.det(T) if tau is None else tau
    return (T * T).sum((-1, -2)) / (3 * tau.clamp_min(1e-300) ** (2 / 3)) - 1


def mu10(T, tau=None):
    """volume + shape, strong barrier: (|T|^2 - 3)/2 - ln tau (zero at T in SO(3))."""
    tau = torch.linalg.det(T) if tau is None else tau
    return 0.5 * ((T * T).sum((-1, -2)) - 3) - torch.log(tau.clamp_min(1e-300))


def mu_untangle(T, eps=0.05, tau=None):
    """non-barrier untangling: mu2 with tau replaced by the smooth positive part (tau+sqrt(tau^2+4 eps^2))/2,
    plus |T|^2 - 3 tau_d^(2/3) keeps pushing tau up for tangled corners."""
    tau = torch.linalg.det(T) if tau is None else tau
    td = 0.5 * (tau + torch.sqrt(tau * tau + 4 * eps * eps))
    return (T * T).sum((-1, -2)) / (3 * td ** (2 / 3)) - 1


def scaled_jacobian(x, hexes):
    A = corner_jacobians(x, hexes)
    n = A.norm(dim=-2)                                        # column norms (nc,8,3)
    return torch.linalg.det(A) / n.prod(-1).clamp_min(1e-300)


METRICS = {"mu2": mu2, "mu10": mu10}
