"""First-cell wall distance per wall role, from the structured fine grids of a block structure."""

from __future__ import annotations

import numpy as np

from hexdp.core.geometry import PatchRole
from hexdp.io.surface_web import _role_names

WALL_NAMES = ("hub", "shroud", "blade")


def wall_first_cell(bs) -> dict:
    """{role: {"min", "mean", "max"}} in model units (metres for a metre model): for every node of every
    boundary face of a wall role, the distance to the next node inward along the grid line normal to the face.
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
        acc.setdefault(role, []).append(np.linalg.norm(P[a] - P[c], axis=-1).ravel())
    out = {}
    for role, parts in acc.items():
        d = np.concatenate(parts)
        out[role] = {"min": float(d.min()), "mean": float(d.mean()), "max": float(d.max())}
    return out
