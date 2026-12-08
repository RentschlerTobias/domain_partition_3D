"""Browser stage payloads: `stages/NN_<method>_<label>.web.json` (schema `hydroai.stage_web/v1`).

One payload per `hexdp.contracts.Context.step`, written next to the ParaView stages so the hydroAI UI
can render every meshing step live (SSE tail of `trace.jsonl`) and in deterministic replay from the
same files: live and replay share this data contract exactly.

Coordinates: CAD is `(x, y, z)` with +Z axial (the axis of `axmach`'s CAD frame). The viewer is a
Three.js scene with +Y axial, the same frame as `axmach`'s `preview.glb`, so every 3D point exported
here is transformed

    to_web_xyz(pt) = (x, z, -y)

and the file states this once as `axis` / `cad_to_web`. 2D layer-layout points (`quads_2d`) keep their
`(u, v)` coordinates; 3D layout points go through `to_web_xyz` like everything else.

Surface (optional top-level `surface`, so the 3D view can draw a 2D section at its true place):
  * `{"kind": "revolution", "span": s | null, "label": "hub" | "mid" | "shroud"}` - a turbo layer; its
    `quads_2d.points` are already 3D web points on the stream surface of span `s` (hub 0, shroud 1).
  * `{"kind": "meridional", "phi_deg": phi}` - a meridional (r, z) section of sweep / cgrid / phi_sweep.
    The caller passes the 2D points `(r, z)` and `phi` in the CAD frame; they are rotated about the
    machine axis, `(x, y, z) = (r cos phi, r sin phi, z)` (phi counter-clockwise about CAD +Z, the same
    convention as `sweep3d.xyz` and `rotate_vtk_about_z`; the sector frame is shifted by `phi0`), then
    `to_web_xyz`. `quads_2d.points` are therefore (N, 3) web points. Without `surface`, 2D points stay (u, v).

One section per step: sweep / cgrid / phi_sweep emit one step `layout2d_phi<deg>` (one `web.json`, one
trace event) per layout2d VTK instead of one step with several sections: a payload has exactly one
`surface`, the timeline keeps one entry per section and the cost is one small file per angle.

Payload parts: `summary` (block / vertex counts, min & mean scaled Jacobian, inverted cells),
`blocks` (per block: worst-corner `sj`, `inverted`, `center`, the 8 coarse `corners`, `edges_idx`),
`edges` (curved edge polylines, subsampled to <= 17 points, `boundary` flag), `patches` (boundary
faces grouped by role), `quads_2d` (2D / layer layouts) and `sheet_highlight` (marked dual-sheet
faces and its dual loop, e.g. of a `block_collapse` beam-search candidate)."""

from __future__ import annotations

import json

import numpy as np

from hexdp.core.blockstructure import FACE_CORNERS, HEX_EDGES, BlockStructure
from hexdp.io.stage_vtk import _edge_from_grid
from hexdp.quality import hexq

SCHEMA = "hydroai.stage_web/v1"
AXIS = "+Y"
CAD_TO_WEB = "[x, z, -y]"
MAX_EDGE_PTS = 17        # curved edge polylines are subsampled to at most this many points


def to_web_xyz(pt) -> list:
    """One CAD point `(x, y, z)` -> viewer space `(x, z, -y)`, rounded to 6 decimals."""
    p = np.asarray(pt, float).ravel()
    return [round(float(p[0]), 6), round(float(p[2]), 6), round(float(-p[1]), 6)]


def _web_pts(P) -> list:
    return [to_web_xyz(p) for p in np.asarray(P, float).reshape(-1, 3)]


def _subsample(P: np.ndarray, max_pts: int) -> np.ndarray:
    P = np.asarray(P, float).reshape(-1, 3)
    if len(P) > max_pts:
        idx = np.unique(np.linspace(0, len(P) - 1, max_pts).round().astype(int))
        P = P[idx]
    return P


def _sheet_web(h: dict | None) -> dict | None:
    """The sheet highlight with all 3D coordinates in viewer space."""
    if not h:
        return None
    return {"sheet_id": int(h.get("sheet_id", -1)), "status": str(h.get("status", "candidate")),
            "quads": [[to_web_xyz(p) for p in q] for q in (h.get("quads") or [])],
            "dual_loop": [to_web_xyz(p) for p in (h.get("dual_loop") or [])]}


# ----------------------------------------------------------------- from a BlockStructure
def _edge_polylines(bs: BlockStructure) -> list:
    """[(edge key, polyline)] of all block edges: curved sampling when the edge curve is known, the fine
    grid line when the blocks are filled, else the straight coarse edge."""
    out, seen = [], set()
    pts = np.asarray(bs.points, float)
    for b, c8 in enumerate(bs.blocks):
        for a, e in HEX_EDGES:
            key = frozenset((int(c8[a]), int(c8[e])))
            if key in seen:
                continue
            seen.add(key)
            P = np.asarray(bs.edge_curves[key], float) if key in bs.edge_curves else None
            if P is None and bs.grids and bs.fine_points is not None and b < len(bs.grids):
                P = np.asarray(bs.fine_points)[_edge_from_grid(bs.grids[b], a, e)]
            if P is None or len(P) < 2:
                P = pts[[int(c8[a]), int(c8[e])]]
            out.append((key, np.asarray(P, float).reshape(-1, 3)))
    return out


def _face_quads(bs: BlockStructure) -> list:
    """[(role, [node id x 4])] of every boundary face in cyclic corner order, grouped by role."""
    bnd = set(bs.boundary_faces())
    per: dict[str, list] = {}
    seen: set[frozenset] = set()
    for c8 in bs.blocks:
        for face in FACE_CORNERS.values():
            key = frozenset(int(c8[i]) for i in face)
            if key not in bnd or key in seen:
                continue
            seen.add(key)
            info = bs.face_info.get(key)
            role = getattr(info, "role", None) if info is not None else None
            role = role.value if hasattr(role, "value") else (str(role) if role else "")
            if not role:
                role = "boundary"                 # unlabelled (e.g. a bare cube) boundary face
            per.setdefault(role, []).append([int(c8[i]) for i in face])
    return sorted(per.items())


def _from_structure(bs: BlockStructure) -> dict:
    q = hexq.structure_quality(bs)
    pts = np.asarray(bs.points, float)
    corners = pts[np.asarray(bs.blocks, int)]                      # (nb, 8, 3)
    blocks = [{"id": int(b),
               "sj": round(float(q["per_block"][b]["sj"]), 6),
               "inverted": bool(q["per_block"][b]["inverted"]),
               "center": to_web_xyz(corners[b].mean(0)),
               "corners": _web_pts(corners[b]),
               "edges_idx": [list(map(int, e)) for e in HEX_EDGES]} for b in range(len(bs.blocks))]
    bnd = set(bs.boundary_faces())
    edges = [{"id": i, "pts": _web_pts(_subsample(P, MAX_EDGE_PTS)),
              "boundary": bool(any(key <= fk for fk in bnd))}
             for i, (key, P) in enumerate(_edge_polylines(bs))]
    patches = [{"role": role,
                "quads": [_web_pts(pts[np.asarray(q, int)]) for q in quads]} for role, quads in _face_quads(bs)]
    return {"blocks": blocks, "edges": edges, "patches": patches,
            "summary": {"n_blocks": int(len(bs.blocks)), "n_vertices": int(len(pts)),
                        "min_sj": round(float(q["min_sj"]), 6), "mean_sj": round(float(q["mean_sj"]), 6),
                        "inverted": int(q["inverted"])}}


# ----------------------------------------------------------------- from a coarse hex VTK (block_collapse)
def _from_hexes(points, hexes) -> dict:
    """One block per hex: sj / inversion from the 24-tet test, straight edges, outer faces as one
    `boundary` patch (a coarse VTK carries no roles)."""
    P = np.asarray(points, float)
    H = np.asarray(hexes, int).reshape(-1, 8)
    c = hexq.classify(P, H)
    blocks = [{"id": int(i),
               "sj": round(float(c["sj"][i]), 6),
               "inverted": bool(c["inverted"][i]),
               "center": to_web_xyz(P[H[i]].mean(0)),
               "corners": _web_pts(P[H[i]]),
               "edges_idx": [list(map(int, e)) for e in HEX_EDGES]} for i in range(len(H))]
    # outer faces: a face used by exactly one hex
    users: dict = {}
    for i, h in enumerate(H):
        for f in hexq.FACES:
            users.setdefault(frozenset(int(h[k]) for k in f), []).append(i)
    quads = []
    for i, h in enumerate(H):
        for f in hexq.FACES:
            key = frozenset(int(h[k]) for k in f)
            if len(users[key]) == 1:
                quads.append(_web_pts(P[[int(h[k]) for k in f]]))
    patches = [{"role": "boundary", "quads": quads}] if quads else []
    edges, seen = [], set()
    for h in H:
        for a, e in HEX_EDGES:
            key = frozenset((int(h[a]), int(h[e])))
            if key in seen:
                continue
            seen.add(key)
            u, v = sorted(key)
            edges.append({"id": len(edges), "pts": _web_pts(P[[u, v]]),
                          "boundary": bool(any(key <= fk for fk, n in users.items() if len(n) == 1))})
    return {"blocks": blocks, "edges": edges, "patches": patches,
            "summary": {"n_blocks": int(len(H)), "n_vertices": int(len(P)),
                        "min_sj": round(float(c["sj"].min()) if len(H) else 1.0, 6),
                        "mean_sj": round(float(c["sj"].mean()) if len(H) else 1.0, 6),
                        "inverted": int(c["inverted"].sum())}}


def _coarse_hex_from_files(files) -> tuple | None:
    """(points, hexes) of the first `*_coarse.vtk` of `files` that meshio can read with hexes."""
    import meshio

    for f in files:
        p = str(f)
        if not p.endswith("_coarse.vtk"):
            continue
        try:
            m = meshio.read(p)
            H = [c.data for c in m.cells if c.type == "hexahedron"]
            if H:
                return np.asarray(m.points, float), np.vstack(H)
        except Exception:                       # a missing / foreign file: nothing to show, never raise
            continue
    return None


# ----------------------------------------------------------------- from a 2D / layer layout
def _quad_sj(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Per-quad worst corner scaled Jacobian of 2D or 3D quads (cyclic corner order): the corner angle
    against the quad's Newell normal, so convex right-angle quads give 1 and folded ones <= 0."""
    P = np.asarray(P, float)
    Q = np.asarray(Q, int)
    # 2D points are lifted to z = 0: np.cross rejects 2D vectors in NumPy 2.x and the 3D formulas then
    # work unchanged (the in-plane normal is the +z / -z axis).
    P3 = (np.column_stack([P, np.zeros(len(P), float)]) if P.ndim == 2 and P.shape[1] == 2
          else P.reshape(-1, 3))
    out = np.zeros(len(Q))
    for n, q in enumerate(Q):
        X = P3[np.asarray(q, int)]
        normal = np.zeros(3)
        for i in range(4):
            normal += np.cross(X[i], X[(i + 1) % 4])
        ln = float(np.linalg.norm(normal))
        if ln <= 0:
            continue
        normal = normal / ln
        sj = []
        for i in range(4):
            e1 = X[(i + 1) % 4] - X[i]
            e2 = X[(i - 1) % 4] - X[i]
            d = float(np.linalg.norm(e1)) * float(np.linalg.norm(e2))
            sj.append(float(np.dot(np.cross(e1, e2), normal)) / d if d > 0 else 0.0)
        out[n] = min(sj)
    return out


def _meridional_xyz(P: np.ndarray, phi_deg: float) -> np.ndarray:
    """(r, z) points -> CAD (x, y, z) = (r cos phi, r sin phi, z)."""
    p = np.radians(float(phi_deg))
    return np.column_stack([P[:, 0] * np.cos(p), P[:, 0] * np.sin(p), P[:, 1]])


def _from_quads(quads: tuple, surface: dict | None = None) -> dict:
    P = np.asarray(quads[0], float)
    Q = np.asarray(quads[1], int).reshape(-1, 4)
    bids = quads[2] if len(quads) > 2 and quads[2] is not None else None
    if P.ndim != 2 or P.shape[1] not in (2, 3) or not len(Q):
        raise ValueError("quads must be (points (n, 2|3), quads (m, 4)[, block_ids])")
    sj = _quad_sj(P, Q)
    if surface and surface.get("kind") == "meridional" and P.shape[1] == 2:
        points = _web_pts(_meridional_xyz(P, surface.get("phi_deg", 0.0)))
    else:
        points = ([[round(float(u), 6), round(float(v), 6)] for u, v in P] if P.shape[1] == 2
                  else _web_pts(P))
    return {"blocks": [], "edges": [], "patches": [],
            "summary": {"n_blocks": int(len(set(map(int, bids)))) if bids is not None else 0,
                        "n_vertices": int(len(P)),
                        "min_sj": round(float(sj.min()) if len(sj) else 1.0, 6),
                        "mean_sj": round(float(sj.mean()) if len(sj) else 1.0, 6),
                        "inverted": int((sj <= 0).sum())},
            "quads_2d": {"points": points, "quads": [[int(i) for i in q] for q in Q],
                         "block_ids": [int(b) for b in bids] if bids is not None else None}}


# ----------------------------------------------------------------- the payload
def build_stage_web(step: int, method: str, label: str, blocks: BlockStructure | None = None, quads: tuple | None = None,
                    files=(), sheet_highlight: dict | None = None, surface: dict | None = None) -> dict | None:
    """Build the `hydroai.stage_web/v1` payload of one pipeline step (None when there is nothing to show).

    Sources, in order: a `BlockStructure` (coarse blocks / edges / patches + per-block sj), a quads
    layout `(points, quads[, block_ids])`, or a coarse hex VTK (`*_coarse.vtk`) among ``files`` (e.g.
    the stages `block_collapse` hands over from its subprocess).
    """
    if blocks is not None:
        parts = _from_structure(blocks)
    elif quads is not None:
        parts = _from_quads(quads, surface)
    else:
        found = _coarse_hex_from_files(files)
        if found is None:
            return None
        parts = _from_hexes(*found)
    out = {"schema": SCHEMA, "step": int(step), "method": method, "label": label,
           "axis": AXIS, "cad_to_web": CAD_TO_WEB, "summary": parts["summary"],
           "blocks": parts["blocks"], "edges": parts["edges"], "patches": parts["patches"],
           "quads_2d": parts.get("quads_2d"), "sheet_highlight": _sheet_web(sheet_highlight)}
    if surface:
        out["surface"] = dict(surface)
    return out


def write_stage_web(path, step: int, method: str, label: str, blocks: BlockStructure | None = None,
                    quads: tuple | None = None, files=(), sheet_highlight: dict | None = None,
                    surface: dict | None = None) -> dict | None:
    """Write `stages/NN_<method>_<label>.web.json`; returns the payload (None: nothing exported)."""
    payload = build_stage_web(step, method, label, blocks=blocks, quads=quads, files=files,
                              sheet_highlight=sheet_highlight, surface=surface)
    if payload is None:
        return None
    with open(path, "w") as fh:
        json.dump(payload, fh, indent=1, default=float)
        fh.write("\n")
    return payload
