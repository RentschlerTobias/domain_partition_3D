"""One dataset sample of a filled block structure in the sample.npz layout of the tistos keep-BL blade dataset
(/opt/stack/datasets/tistos_keepbl_blade_2026-11-26, provenance/README_2026-11-25_layout.md), written straight
from a hexdp BlockStructure with fine grids:

    vertices (n, 3)          block corners
    blocks (b, 8)            corner ids per block, VTK hex order
    quad_faces (f, 4)        block faces used by one block only (the block-level boundary shell)
    edges (2e, 2)            every block edge in BOTH directions (edge 2i and 2i+1 are the same curve reversed)
    edge_polyline, edge_polyline_offset   the fine-grid nodes along each directed edge (exact shape of the mesh)
    edge_ctrl (2e, 2, 3)     cubic Bezier inner control points fitted to the polyline (end points = the corners)
    dir_class (2e,)          sheet id of the edge (edges of one sheet carry the same cell count)
    dir_class_count (s,)     cells along each sheet
    surface_points / surface_tris / surface_tri_label   boundary of the fine mesh, outward triangles, label per tri
    surface_label_ids / surface_label_names             the label scheme (see ROLE_IDS)
    params, quality, provenance                          JSON strings
    topology, strategy                                   strings (the topology / strategy flag of the sample)
    n_core_blocks                                        blocks of the structure (no inserted ring here)

Labels are by patch ROLE, never by a machine's surface numbers: ROLE_IDS keeps the tistos numbers for the roles
the tistos dataset has (blade = 7) and adds fixed ids for the other roles.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from hexdp.core import block_edges as be

ROLE_IDS = {"inlet": 1, "outlet": 2, "periodic_a": 3, "periodic_b": 4, "blade": 7, "hub": 8, "shroud": 9,
            "wall": 10, "far_field": 11, "interface": 12, "symmetry_a": 13, "symmetry_b": 14, "symmetry": 15,
            "periodic": 16, "fillet": 17, "unknown": 99}

CORNERS = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
FACES = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]


def role_of_face(bs, info) -> str:
    """Role name of a boundary face: the strategy's surface name when it gives one, else the patch role."""
    names = bs.meta.get("surface_names") or {}
    if info is None:
        return "unknown"
    n = names.get(info.surface, names.get(str(info.surface)))
    return str(n) if n else str(getattr(info.role, "value", info.role))


def role_id(role: str) -> int:
    return ROLE_IDS.get(role, ROLE_IDS["unknown"])


def _face_quads(G, ax, sd):
    idx = [slice(None)] * 3
    idx[ax] = -1 if sd else 0
    F = G[tuple(idx)]
    jdx = [slice(None)] * 3
    jdx[ax] = -2 if sd else 1
    Fi = G[tuple(jdx)]
    q = np.stack([F[:-1, :-1], F[1:, :-1], F[1:, 1:], F[:-1, 1:]], -1).reshape(-1, 4)
    qi = np.stack([Fi[:-1, :-1], Fi[1:, :-1], Fi[1:, 1:], Fi[:-1, 1:]], -1).reshape(-1, 4)
    return q, qi


def boundary_quads(bs):
    """(quads (q, 4) outward, role per quad) of the fine boundary."""
    P = np.asarray(bs.fine_points, float)
    quads, roles = [], []
    for key, users in bs.faces().items():
        if len(users) != 1:
            continue
        b, ax, sd = users[0]
        q, qi = _face_quads(bs.grids[b], ax, sd)
        out_dir = P[q].mean(1) - P[qi].mean(1)
        n = np.cross(P[q[:, 2]] - P[q[:, 0]], P[q[:, 3]] - P[q[:, 1]])
        flip = np.einsum("ij,ij->i", n, out_dir) < 0
        q = np.where(flip[:, None], q[:, ::-1], q)
        quads.append(q)
        roles += [role_of_face(bs, bs.face_info.get(key))] * len(q)
    return np.vstack(quads), roles


def watertight(quads) -> dict:
    """Every edge of the boundary quads used exactly twice, and in opposite directions (closed, oriented)."""
    e = np.stack([quads, np.roll(quads, -1, 1)], -1).reshape(-1, 2)
    und = np.sort(e, 1)
    _, cnt = np.unique(und, axis=0, return_counts=True)
    fwd, cf = np.unique(e, axis=0, return_counts=True)
    return {"boundary_edges_not_twice": int((cnt != 2).sum()), "same_direction_edges": int((cf > 1).sum()),
            "ok": bool((cnt == 2).all() and (cf == 1).all())}


def _edge_polyline(bs, b, s0, s1):
    """Fine nodes of block b from corner slot s0 to corner slot s1 (slots differ in one axis)."""
    G = bs.grids[b]
    c0, c1 = CORNERS[s0], CORNERS[s1]
    ax = [i for i in range(3) if c0[i] != c1[i]]
    assert len(ax) == 1, (s0, s1)
    ax = ax[0]
    idx = [(-1 if c0[i] else 0) for i in range(3)]
    idx[ax] = slice(None)
    line = G[tuple(idx)]
    return line if c0[ax] == 0 else line[::-1]


def build(bs, *, params=None, quality=None, provenance=None, topology="", strategy="") -> dict:
    P = np.asarray(bs.fine_points, float)
    blocks = np.asarray(bs.blocks, np.int64)
    # block-level boundary shell
    seen: dict = {}
    for r, c in enumerate(blocks):
        for f in FACES:
            quad = tuple(int(c[i]) for i in f)
            seen.setdefault(frozenset(quad), []).append(quad)
    shell = [v[0] for v in seen.values() if len(v) == 1]
    # sheets -> direction classes
    sheet_of = {}
    sheets = bs.sheets()
    for si, s in enumerate(sheets):
        for e in s["edges"]:
            sheet_of[e] = si
    counts = [-1] * len(sheets)
    # one owner (block, slots) per undirected edge
    owner = {}
    for b, c in enumerate(blocks):
        for s0 in range(8):
            for s1 in range(8):
                if s0 < s1 and sum(a != b_ for a, b_ in zip(CORNERS[s0], CORNERS[s1])) == 1:
                    owner.setdefault(frozenset((int(c[s0]), int(c[s1]))), (b, s0, s1, int(c[s0]), int(c[s1])))
    edges, ctrl, poly, off, dcls = [], [], [], [0], []
    fit_err = 0.0
    for key in sorted(owner, key=lambda k: tuple(sorted(k))):
        b, s0, s1, u, v = owner[key]
        if u > v:
            s0, s1, u, v = s1, s0, v, u
        line = _edge_polyline(bs, b, s0, s1)
        if sheet_of.get(key, -1) >= 0:
            counts[sheet_of[key]] = len(line) - 1
        pts = P[line]
        B1, B2, _mode = be.fit_cubic_bezier(pts[0], pts[-1], pts)
        cur = be.bezier_points(pts[0], B1, B2, pts[-1], 200)
        fit_err = max(fit_err, float(be.max_dist_to_curve(pts, cur)))
        for fwd in (True, False):
            q = pts if fwd else pts[::-1]
            edges.append([u, v] if fwd else [v, u])
            ctrl.append([B1, B2] if fwd else [B2, B1])
            poly.append(q)
            off.append(off[-1] + len(q))
            dcls.append(sheet_of.get(key, -1))
    quads, roles = boundary_quads(bs)
    T = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    lab = np.array([role_id(r) for r in roles], np.int64)
    L = np.concatenate([lab, lab])
    used, inv = np.unique(T, return_inverse=True)
    present = sorted({(role_id(r), r) for r in roles})
    q = dict(quality or {})
    q.update(blocks=int(len(blocks)), quad_shell_faces=len(shell), interior_faces=len(seen) - len(shell),
             direction_classes=len(counts), edges_undirected=len(owner), edge_fit_err_max=fit_err)
    prov = dict(provenance or {})
    prov.update(exporter="hexdp.datagen.sample_npz", edges="fine-grid nodes along the block edges (final mesh)",
                surface="boundary quads of the fine mesh, outward triangles")
    return {
        "vertices": np.asarray(bs.points, float), "blocks": blocks,
        "quad_faces": np.asarray(shell, np.int64).reshape(-1, 4),
        "edges": np.asarray(edges, np.int64), "edge_ctrl": np.asarray(ctrl, float),
        "edge_polyline": np.concatenate(poly), "edge_polyline_offset": np.asarray(off, np.int64),
        "dir_class": np.asarray(dcls, np.int64), "dir_class_count": np.asarray(counts, np.int64),
        "params": json.dumps(params or {}), "quality": json.dumps(q, default=float),
        "provenance": json.dumps(prov, default=str),
        "surface_points": P[used], "surface_tris": inv.reshape(-1, 3).astype(np.int64), "surface_tri_label": L,
        "surface_label_ids": np.array([i for i, _ in present], np.int64),
        "surface_label_names": np.array([n for _, n in present]),
        "n_core_blocks": np.int64(len(blocks)), "topology": np.array(topology), "strategy": np.array(strategy),
    }


def write(path, data) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **data)
    return path


def signed_volume(d) -> float:
    S = d["surface_points"][d["surface_tris"]]
    return float(np.einsum("ij,ij->i", S[:, 0], np.cross(S[:, 1], S[:, 2])).sum() / 6)
