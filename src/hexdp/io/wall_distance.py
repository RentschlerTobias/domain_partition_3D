"""First-cell wall distance per wall role, from the structured fine grids of a block structure."""

from __future__ import annotations

import numpy as np

from hexdp.core.geometry import PatchRole
from hexdp.io.surface_web import _role_names

WALL_NAMES = ("hub", "shroud", "blade")


def _normal_height(Pf, Pi):
    """|(inner - wall) . n| per node; n = unit cross product of the face-grid tangents (np.gradient)."""
    e = Pi - Pf
    if Pf.shape[0] < 2 or Pf.shape[1] < 2:
        return np.linalg.norm(e, axis=-1)
    n = np.cross(np.gradient(Pf, axis=0), np.gradient(Pf, axis=1))
    ln = np.linalg.norm(n, axis=-1)
    h = np.abs(np.einsum("...k,...k->...", e, n)) / np.where(ln > 0, ln, 1.0)
    return np.where(ln > 0, h, np.linalg.norm(e, axis=-1))


def wall_first_cell(bs) -> dict:
    """{role: {"min", "mean", "max"}} of the first-cell height h = wall-normal distance wall node -> first interior
    node, in model units (metres if the geometry is in metres); the edge vector is projected onto the local wall
    normal (cross product of the face-grid tangents). OpenFOAM's yPlus refers to the cell centre, ~ h/2.
    Empty without fine grids."""
    if not bs.grids or bs.fine_points is None:
        return {}
    P = np.asarray(bs.fine_points, float)
    names = _role_names(bs)
    wall_keys = {k for k, i in bs.face_info.items() if i is not None and i.role == PatchRole.WALL}
    acc: dict[str, list] = {}
    for key, users in bs.faces().items():
        if len(users) != 1:
            continue
        role = names.get(key)
        if role is None and key in wall_keys:
            role = "wall"
        if role is None or not (key in wall_keys or role in WALL_NAMES):
            continue
        b, ax, sd = users[0]
        G = bs.grids[b]
        if G.shape[ax] < 2:
            continue
        i0, i1 = (-1, -2) if sd else (0, 1)
        sl = [slice(None)] * 3
        sl[ax] = i0
        a = G[tuple(sl)]
        sl[ax] = i1
        c = G[tuple(sl)]
        acc.setdefault(role, []).append(_normal_height(P[a], P[c]).ravel())
    out = {}
    for role, parts in acc.items():
        d = np.concatenate(parts)
        out[role] = {"min": float(d.min()), "mean": float(d.mean()), "max": float(d.max())}
    return out
