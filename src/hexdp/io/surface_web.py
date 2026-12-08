"""Browser payload of the fine boundary surface: `out/surface.web.json` (schema `hydroai.surface_web/v1`).

The stage payloads (`stage_web`) carry the coarse block structure only. This file carries the *fine* mesh
on the boundary, i.e. what a solver sees as patches: every boundary quad of the fine hex mesh, grouped
by role, so the hydroAI UI can show the surface mesh of a finished run.

Indexed, to stay small: one shared point array and per role a flat list of quad node indices.

    {"schema": "hydroai.surface_web/v1", "axis": "+Y", "cad_to_web": "[x, z, -y]",
     "points": [x0, y0, z0, x1, ...],                       # viewer space, like stage_web
     "patches": [{"role": "blade", "quads": [i0, i1, i2, i3, ...]}, ...],
     "summary": {"quads": n, "quads_full": N, "points": m, "stride": s, "fine": bool}}

Role of a boundary face: the strategy's surface name (``meta["surface_names"][face_info.surface]``, e.g. hub /
shroud / blade), the periodic interface side (periodic_a / periodic_b), else the patch role (wall / inlet /
outlet / periodic), else ``boundary``. A mesh with more than ``max_quads`` boundary quads is drawn with every
``stride``-th grid line per face (block edges always kept); ``summary.stride`` says so.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from hexdp.core.blockstructure import FACE_CORNERS, BlockStructure

SCHEMA = "hydroai.surface_web/v1"
MAX_QUADS = 300_000


def _role_names(bs: BlockStructure) -> dict:
    """face key -> role name."""
    names = {str(k): str(v) for k, v in (bs.meta.get("surface_names") or {}).items()}
    out: dict = {}
    for key, info in bs.face_info.items():
        role = None
        if info is not None and info.surface is not None:
            role = names.get(str(info.surface))
        if role is None and info is not None and info.role is not None:
            r = getattr(info.role, "value", info.role)
            role = None if r in ("unknown", "", None) else str(r)
        if role:
            out[key] = role
    for itf in bs.interfaces:
        if itf.kind == "periodic":
            for side, faces in (("periodic_a", itf.faces_a), ("periodic_b", itf.faces_b)):
                for f in faces:
                    if out.get(f) in (None, "periodic"):
                        out[f] = side
    return out


def _lines(n: int, stride: int) -> np.ndarray:
    """Grid line indices 0..n with step ``stride``, the last one always included."""
    idx = np.arange(0, n + 1, stride)
    return idx if idx[-1] == n else np.append(idx, n)


def surface_payload(bs: BlockStructure, max_quads: int = MAX_QUADS) -> dict:
    fine = bool(bs.grids) and bs.fine_points is not None
    P = np.asarray(bs.fine_points if fine else bs.points, float)
    roles = _role_names(bs)
    bnd = [(key, users[0]) for key, users in bs.faces().items() if len(users) == 1]

    def face_nodes(b, ax, sd):
        if fine:
            G = bs.grids[b]
            idx = [slice(None)] * 3
            idx[ax] = -1 if sd else 0
            return G[tuple(idx)]                           # (p, q) fine node ids
        c = np.asarray(bs.blocks[b], int)[list(FACE_CORNERS[(ax, sd)])]
        return np.array([[c[0], c[3]], [c[1], c[2]]])      # cyclic corners as a 2x2 grid

    shapes = [face_nodes(b, ax, sd).shape for _, (b, ax, sd) in bnd]
    full = int(sum((p - 1) * (q - 1) for p, q in shapes))
    stride = max(1, math.ceil(math.sqrt(full / max_quads))) if max_quads and full > max_quads else 1

    per: dict[str, list] = {}
    for key, (b, ax, sd) in bnd:
        F = face_nodes(b, ax, sd)
        if stride > 1:
            F = F[np.ix_(_lines(F.shape[0] - 1, stride), _lines(F.shape[1] - 1, stride))]
        q = np.stack([F[:-1, :-1], F[1:, :-1], F[1:, 1:], F[:-1, 1:]], axis=-1).reshape(-1, 4)
        per.setdefault(roles.get(key, "boundary"), []).append(q)

    quads = {r: np.vstack(v) for r, v in per.items()}
    used = np.unique(np.concatenate([q.ravel() for q in quads.values()])) if quads else np.zeros(0, int)
    remap = np.full(len(P), -1, np.int64)
    remap[used] = np.arange(len(used))
    W = P[used][:, [0, 2, 1]] * np.array([1.0, 1.0, -1.0])      # CAD (x, y, z) -> viewer (x, z, -y)
    return {
        "schema": SCHEMA, "axis": "+Y", "cad_to_web": "[x, z, -y]",
        "points": [round(float(v), 6) for v in W.ravel()],
        "patches": [{"role": r, "quads": remap[q].ravel().tolist()} for r, q in sorted(quads.items())],
        "summary": {"quads": int(sum(len(q) for q in quads.values())), "quads_full": full,
                    "points": int(len(used)), "stride": int(stride), "fine": fine,
                    "roles": {r: int(len(q)) for r, q in sorted(quads.items())}},
    }


def write_surface_web(bs: BlockStructure, path, max_quads: int = MAX_QUADS) -> Path:
    path = Path(path)
    path.write_text(json.dumps(surface_payload(bs, max_quads), separators=(",", ":")))
    return path
