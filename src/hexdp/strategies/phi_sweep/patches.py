"""OpenFOAM patch names for the boundary quads of a phi_sweep mesh (metadata only, the mesh is not touched).

The fine mesh of ``cgrid/sweep3d_c`` carries no boundary labels.  Here every boundary quad gets exactly one patch by
geometry: the sector cut planes first (x = 0, y = 0), every other quad by the nearest segment of the meridional
domain loops ``domain/dom_<phi>.json`` (CAD face index, or the constructed lines -2 inlet / -3 outlet) at the quad's
own phi level.  The score of a candidate segment is the maximum exact point-to-polyline distance of the 2 nodes and
the midpoint of a constant-phi quad edge (centroid for the quads of the butterfly disks); the minimum wins.
The reported ``dist`` of a quad is the largest distance of these points to the nearest segment of any face (a quad
that straddles two CAD faces is on the boundary even though no single face contains all its points).

Patch table (see ``build_table``):
  wall faces       -> sanitized roles-file label (equal labels merge), ring faces -> ``ring_<index>``,
  far_field        -> ``farfield_outer``, constructed -2 / -3 -> ``farfield_inlet`` / ``outlet``,
  interface faces  -> flow "in": ``inlet``, flow "out": ``to_<neighbour>``,
  sector planes    -> ``symmetry_a|b`` (x = 0 / y = 0) or, if rotation conformal, ``periodic_a|b`` (cyclic).

Interface and ring information comes from (in this order) per-face keys of the roles file ("station", "neighbour",
"flow", "ring"), its top-level "interfaces" list, the sibling passage ``../roles.json``, and finally a numbering by z
(``interface_<i>`` / rings 1.. from the upstream end).  numpy / scipy only.
"""
from __future__ import annotations

import glob
import hashlib
import json
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .thin2d import CONSTRUCTED, dedup, is_thin

FACES = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]   # as sweep3d_c.py
PLANE_A, PLANE_B = -10, -11          # tags of the sector planes x = 0 (phi = 90) and y = 0 (phi = 0)
H2D_DEFAULT = 0.1
PHI_TOL = 0.05                        # deg: an edge counts as constant-phi / on a level within this


class PatchError(RuntimeError):
    pass


@dataclass
class Labels:
    names: list
    types: list                       # 'wall' | 'patch' | 'symmetry' | 'cyclic'
    roles: list                       # flowframe role per patch
    idx: np.ndarray                   # (n_quads,) patch index per quad
    dist: np.ndarray                  # (n_quads,) score of the winning segment (0 for plane quads)
    report: dict = field(default_factory=dict)
    keys: np.ndarray | None = None    # (n_quads, 4) sorted vertex ids, only for labels read from a sidecar
    roles_file: str | None = None     # roles file the labels were made from (sidecar staleness check)

    def for_quads(self, quads):
        """patch index for arbitrary quads (rows of vertex ids, any order/winding) through the sorted vertex keys"""
        q = np.sort(np.asarray(quads), axis=1)
        if self.keys is None:
            raise PatchError("these labels have no vertex keys (not read from a sidecar)")
        order = np.lexsort(self.keys.T[::-1])
        ks = self.keys[order]
        pos = np.searchsorted(_rowkey(ks), _rowkey(q))
        pos = np.clip(pos, 0, len(ks) - 1)
        if not (ks[pos] == q).all():
            raise PatchError("quads not found in the sidecar")
        return self.idx[order[pos]]


def _rowkey(a):
    a = np.ascontiguousarray(a, dtype=np.int64)
    return a.view([("", np.int64)] * a.shape[1]).ravel()


# ------------------------------------------------------------------ boundary quads
def boundary_quads(P, hexes):
    """(n, 4) boundary quads (faces of exactly one hex), outward winding, in hex order"""
    hexes = np.asarray(hexes)
    if len(hexes) and hexes.max() >= len(P):
        raise PatchError("hex index beyond the points")
    Fc = hexes[:, FACES].reshape(-1, 4)
    key = np.sort(Fc, axis=1)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    return Fc[cnt[inv.ravel()] == 1]


# ------------------------------------------------------------------ inputs
def _sanitize(s):
    s = re.sub(r"[^A-Za-z0-9_]", "_", str(s))
    if s and not s[0].isalpha():
        s = "p_" + s
    return s


def _load_levels(ws):
    fns = sorted(glob.glob(f"{ws}/domain/dom_*.json"))
    if not fns:
        raise PatchError(f"no domain/dom_*.json in {ws}")
    lev = []
    for fn in fns:
        D = json.load(open(fn))
        segs = []
        for li, L in enumerate(D["loops"]):
            for s in L:
                pts = np.asarray(s["pts"], float)
                if len(pts) >= 2:
                    segs.append(dict(tag=int(CONSTRUCTED.get(s["role"], s["face"])), pts=pts, role=s["role"],
                                     face=int(s["face"]), loop=li))
        lev.append(dict(phi=float(D["phi"]), segs=segs, loops=D["loops"]))
    lev.sort(key=lambda d: d["phi"])
    return lev


def _h2d(ws):
    try:
        d = json.load(open(f"{ws}/cgrid/sweep_metrics.json"))
    except (OSError, ValueError):
        return None
    stack = [d]
    while stack:
        x = stack.pop()
        if isinstance(x, dict):
            if isinstance(x.get("h2d"), (int, float)):
                return float(x["h2d"])
            stack += list(x.values())
    return None


# ------------------------------------------------------------------ classification
def _edge_dist(X, A, B, starts):
    """X (m,2) points, edges A->B (E,2) -> (m, nseg) min distance to each segment (edges contiguous from starts)"""
    AB = B - A
    L2 = np.maximum((AB ** 2).sum(1), 1e-300)
    out = np.empty((len(X), len(starts)))
    step = max(1, 4_000_000 // max(len(A), 1))
    for i in range(0, len(X), step):
        x = X[i:i + step]
        t = ((x[:, None, :] - A[None]) * AB[None]).sum(2) / L2
        t = np.clip(t, 0.0, 1.0)
        C = A[None] + t[..., None] * AB[None]
        d = np.sqrt(((x[:, None, :] - C) ** 2).sum(2))
        out[i:i + step] = np.minimum.reduceat(d, starts, axis=1)
    return out


def _score_level_brute(cpts, segs):
    """reference: cpts (n,3,2) -> (index of the winning polyline, its score, nearest-any-polyline distance);
    every point is measured against every edge"""
    A = np.vstack([s["pts"][:-1] for s in segs]); B = np.vstack([s["pts"][1:] for s in segs])
    starts = np.cumsum([0] + [len(s["pts"]) - 1 for s in segs])[:-1]
    D3 = _edge_dist(cpts.reshape(-1, 2), A, B, starts).reshape(len(cpts), 3, -1)
    D = D3.max(1)                                          # D2 score per segment
    j = D.argmin(1)
    return j, D[np.arange(len(cpts)), j], D3.min(2).max(1)


def _chunks(pts, n=24):
    """edges of a polyline in groups of n: [(A, B, lo, hi)] with the bounding box of every group"""
    out = []
    for i in range(0, len(pts) - 1, n):
        w = pts[i:i + n + 1]
        out.append((w[:-1], w[1:], w.min(0), w.max(0)))
    return out


def _poly_dist(X, chunks):
    """(m,) distance of every point to the polyline, bitwise the min of the per-edge distances ``_edge_dist`` gives;
    edge groups whose box is farther than a known distance are skipped"""
    if len(chunks) == 1:
        return _edge_dist(X, chunks[0][0], chunks[0][1], [0])[:, 0]
    lo = np.array([c[2] for c in chunks]); hi = np.array([c[3] for c in chunks])
    gap = np.maximum(np.maximum(lo[None] - X[:, None], X[:, None] - hi[None]), 0.0)
    LB = np.sqrt((gap ** 2).sum(2)) * (1 - 1e-9) - 1e-12                 # (m, nchunks)
    first = LB.argmin(1)
    out = np.empty(len(X))
    for k in np.unique(first):
        m = first == k
        out[m] = _edge_dist(X[m], chunks[k][0], chunks[k][1], [0])[:, 0]
    for k in range(len(chunks)):
        m = np.flatnonzero((LB[:, k] <= out) & (first != k))
        if len(m):
            out[m] = np.minimum(out[m], _edge_dist(X[m], chunks[k][0], chunks[k][1], [0])[:, 0])
    return out


def _score_level(cpts, segs, block=20000):
    """same result as ``_score_level_brute`` (bitwise, ties go to the lowest polyline index) but pruned with the
    bounding box of every polyline: the exact distances (same formula) are only taken to polylines whose box
    lower bound can still beat / tie the running best score or running nearest distance"""
    ns = len(segs)
    if ns < 3 or len(cpts) < 64:
        return _score_level_brute(cpts, segs)
    chunks = [_chunks(s["pts"]) for s in segs]
    lo = np.array([s["pts"].min(0) for s in segs]); hi = np.array([s["pts"].max(0) for s in segs])
    J = np.empty(len(cpts), int); SC = np.empty(len(cpts)); NR = np.empty(len(cpts))
    for b0 in range(0, len(cpts), block):
        pts = cpts[b0:b0 + block]
        nb = len(pts)
        x = pts[:, :, None, :]                                           # (nb,3,1,2)
        gap = np.maximum(np.maximum(lo[None, None] - x, x - hi[None, None]), 0.0)
        LB = np.sqrt((gap ** 2).sum(3)) * (1 - 1e-9) - 1e-12              # (nb,3,ns), conservative
        LBs = LB.max(1)
        best = np.full(nb, np.inf); bj = np.full(nb, ns); near = np.full((nb, 3), np.inf)

        def exact(c, s):
            if len(c) == 0:
                return
            D3 = _poly_dist(pts[c].reshape(-1, 2), chunks[s]).reshape(len(c), 3)
            sc = D3.max(1)
            upd = (sc < best[c]) | ((sc == best[c]) & (s < bj[c]))
            best[c[upd]] = sc[upd]; bj[c[upd]] = s
            near[c] = np.minimum(near[c], D3)

        for first in [LBs.argmin(1)] + [LB[:, k, :].argmin(1) for k in range(3)]:
            for s in np.unique(first):
                exact(np.flatnonzero(first == s), int(s))
        for s in range(ns):
            need = (LBs[:, s] <= best) | (LB[:, :, s] <= near).any(1)
            exact(np.flatnonzero(need), s)
        J[b0:b0 + nb] = bj; SC[b0:b0 + nb] = best; NR[b0:b0 + nb] = near.max(1)
    return J, SC, NR


def _classify(P, quads, levels, tol, diag):
    n = len(quads)
    Q = P[quads]                                           # (n,4,3)
    tag = np.zeros(n, int)
    dist = np.zeros(n)
    on_a = (np.abs(Q[:, :, 0]) < tol).all(1)
    on_b = (np.abs(Q[:, :, 1]) < tol).all(1) & ~on_a
    tag[on_a] = PLANE_A
    tag[on_b] = PLANE_B
    rest = np.flatnonzero(~(on_a | on_b))
    if len(rest) == 0:
        return tag, dist
    phis = np.array([d["phi"] for d in levels])
    X, Y, Z = Q[rest, :, 0], Q[rest, :, 1], Q[rest, :, 2]
    R = np.hypot(X, Y)
    ph = np.degrees(np.arctan2(Y, X))
    cand_q, cand_l, cand_pts = [], [], []                  # per candidate: quad, level, 3 (r,z) points
    for qi in range(len(rest)):
        found = False
        for a in range(4):
            b = (a + 1) % 4
            if min(R[qi, a], R[qi, b]) < 1e-6 * diag:
                continue
            if abs(ph[qi, a] - ph[qi, b]) > PHI_TOL:
                continue
            pm = 0.5 * (ph[qi, a] + ph[qi, b])
            li = int(np.argmin(np.abs(phis - pm)))
            if abs(phis[li] - pm) > PHI_TOL:
                continue
            cand_q.append(qi); cand_l.append(li)
            cand_pts.append([[R[qi, a], Z[qi, a]], [R[qi, b], Z[qi, b]],
                             [0.5 * (R[qi, a] + R[qi, b]), 0.5 * (Z[qi, a] + Z[qi, b])]])
            found = True
        if not found:                                      # butterfly disk quad: centroid at the nearest level
            cx, cy = X[qi].mean(), Y[qi].mean()
            li = int(np.argmin(np.abs(phis - np.degrees(np.arctan2(cy, cx)))))
            c = [np.hypot(cx, cy), Z[qi].mean()]
            cand_q.append(qi); cand_l.append(li); cand_pts.append([c, c, c])
    cand_q = np.array(cand_q); cand_l = np.array(cand_l); cand_pts = np.array(cand_pts)
    best = np.full(len(rest), np.inf)
    best_tag = np.zeros(len(rest), int)
    best_d = np.zeros(len(rest))
    for li in np.unique(cand_l):
        segs = levels[li]["segs"]
        tags = np.array([s["tag"] for s in segs])
        sel = np.flatnonzero(cand_l == li)
        j, sc, near = _score_level(cand_pts[sel], segs)
        for k, c in enumerate(sel):
            q = cand_q[c]
            if sc[k] < best[q]:
                best[q] = sc[k]; best_tag[q] = tags[j[k]]
            best_d[q] = max(best_d[q], near[k])
    tag[rest] = best_tag
    dist[rest] = best_d
    return tag, dist


# ------------------------------------------------------------------ roles file / interfaces
def _read_roles(roles_path):
    roles_path = Path(roles_path)
    R = json.load(open(roles_path))
    faces = {int(d["index"]): d for d in R["faces"]}
    return R, faces


def _sibling_interfaces(roles_path, R, faces, warns):
    """interface info {walls face index: {station, neighbour, flow}} from the sibling passage roles.json, or {}"""
    sib = Path(roles_path).resolve().parent.parent / "roles.json"
    if not sib.is_file():
        return {}
    S = json.load(open(sib))
    fr = S.get("face_roles")
    if not fr or not S.get("interfaces"):
        return {}
    constructed = {"symmetry_a", "symmetry_b", "inlet", "outlet"}
    pass_idx = [i for i, r in enumerate(fr) if r not in constructed]
    walls_idx = sorted(faces)
    lab_w = [faces[i].get("label", faces[i]["role"]) for i in walls_idx]
    lab_p = [fr[i] for i in pass_idx]
    if len(pass_idx) != len(walls_idx) or lab_w != lab_p:
        warns.append(f"sibling {sib}: face label sequence differs from the walls roles file, interfaces not taken from it")
        warnings.warn(warns[-1])
        return {}
    to_walls = {p: w for p, w in zip(pass_idx, walls_idx)}
    out = {}
    for d in S["interfaces"]:
        if int(d["face"]) in to_walls:
            out[to_walls[int(d["face"])]] = dict(station=d.get("station"), neighbour=d.get("neighbour"), flow=d.get("flow"))
    return out


def _face_z(levels0, tag):
    z = [s["pts"][:, 1].mean() for s in levels0["segs"] if s["tag"] == tag]
    return float(np.mean(z)) if z else 0.0


def build_table(tags_present, levels, R, faces, roles_path, plane_names, warns):
    """tag -> (patch name, type, flowframe role); plus renames, interface source"""
    lev0 = levels[0]
    face_info = {}                                        # faces of roles file present as tags
    renames = {}
    info = {}
    # --- interfaces
    iface_faces = sorted(i for i, d in faces.items() if d["role"] == "interface")
    top = {int(d["face"]): d for d in R.get("interfaces", [])}
    sibling = None
    src = {}
    for i in iface_faces:
        d = faces[i]
        if d.get("flow") in ("in", "out"):
            info[i] = d; src[i] = "face keys"
        elif i in top:
            info[i] = top[i]; src[i] = "roles interfaces"
        else:
            if sibling is None:
                sibling = _sibling_interfaces(roles_path, R, faces, warns)
            if i in sibling and sibling[i].get("flow") in ("in", "out"):
                info[i] = sibling[i]; src[i] = "sibling roles.json"
    fallback = sorted((i for i in iface_faces if i not in info), key=lambda i: _face_z(lev0, i))
    for k, i in enumerate(fallback, 1):
        info[i] = dict(name=f"interface_{k}"); src[i] = "fallback z order"
    # --- rings
    ring_of = {}
    hole_of = {}                                          # face -> hole loop index
    for s in lev0["segs"]:
        if s["loop"] > 0 and s["tag"] >= 0:
            hole_of[s["tag"]] = s["loop"]
    keyed = {i: int(d["ring"]) for i, d in faces.items() if d.get("ring") is not None}
    is_ring = {i for i, d in faces.items() if d["role"] == "wall" and (i in keyed or str(d.get("label", "")).lower() == "ring")}
    unkeyed_loops = sorted({hole_of[i] for i in is_ring if i not in keyed and i in hole_of},
                           key=lambda L: np.mean([s["pts"][:, 1].mean() for s in lev0["segs"] if s["loop"] == L]))
    for i in is_ring:
        ring_of[i] = keyed[i] if i in keyed else (unkeyed_loops.index(hole_of[i]) + 1 if i in hole_of else 1)
    # --- constructed names first (reserved)
    table = {}
    reserved = set()
    def put(tag, name, typ, role):
        table[tag] = (name, typ, role); reserved.add(name)
    for t in (PLANE_A, PLANE_B):
        if t in tags_present:
            put(t, *plane_names[t])
    if -2 in tags_present:
        put(-2, "farfield_inlet", "patch", "farfield_inlet")
    if -3 in tags_present:
        put(-3, "outlet", "patch", "outlet")
    for i in iface_faces:
        if i not in tags_present:
            continue
        d = info[i]
        if "name" in d:
            name, role = d["name"], "interface"
        elif d["flow"] == "in":
            name, role = "inlet", "inlet"
        else:
            name, role = "to_" + (_sanitize(d.get("neighbour") or "") or f"face{i}"), "interface"
        put(i, name, "patch", role)
    for i, d in faces.items():
        if i in tags_present and d["role"] == "far_field":
            put(i, "farfield_outer", "patch", "farfield_outer")
    for i in sorted(ring_of):
        if i in tags_present:
            put(i, f"ring_{ring_of[i]}", "wall", "wall")
    # --- walls (merge equal labels, collisions with the reserved names get _wall)
    for i in sorted(faces):
        d = faces[i]
        if i not in tags_present or i in table or d["role"] != "wall":
            continue
        raw = str(d.get("label", ""))
        name = _sanitize(raw) or f"wall_{i}"
        if name in reserved:
            name += "_wall"
        if name != raw:
            renames[raw] = name
        low = name.lower()
        table[i] = (name, "wall", low if low in ("hub", "shroud") else "wall")
    missing = [t for t in tags_present if t not in table]
    if missing:
        raise PatchError(f"tags without a patch (face role not in the roles file, or axis tag): {sorted(missing)}")
    return table, renames, src, ring_of


# ------------------------------------------------------------------ sector planes
def _sector_decision(P, quads, tag, R):
    a = np.unique(quads[tag == PLANE_A]); b = np.unique(quads[tag == PLANE_B])
    sec = R.get("sector_deg", [0.0, 90.0])
    ang = np.radians(sec[1] - sec[0])
    o = np.asarray(R.get("axis_origin", [0, 0, 0]), float)
    k = np.asarray(R.get("axis_dir", [0, 0, 1]), float); k = k / np.linalg.norm(k)
    size = float(np.linalg.norm(P[a] - P[a].mean(0), axis=1).max()) if len(a) else 1.0
    tol = 1e-6 * size
    rep = dict(decision="symmetry", max_dist=None, tol=tol, n_nodes_a=int(len(a)), n_nodes_b=int(len(b)), reason="")
    if len(a) == 0 or len(b) == 0:
        rep["reason"] = "a sector plane has no quads"
        return rep
    if len(a) != len(b):
        rep["reason"] = f"node counts differ ({len(a)} vs {len(b)})"
        return rep
    v = P[b] - o
    c, s = np.cos(ang), np.sin(ang)
    X = o + v * c + np.cross(k, v) * s + np.outer(v @ k, k) * (1 - c)      # Rodrigues
    d, j = cKDTree(P[a]).query(X)
    rep["max_dist"] = float(d.max())
    if len(np.unique(j)) != len(a):
        rep["reason"] = "rotated nodes of the y = 0 plane do not match the x = 0 plane one-to-one"
    elif d.max() > tol:
        rep["reason"] = f"max node mismatch {d.max():.3g} > tol {tol:.3g}: not a rotational image (symmetry, not cyclic)"
    else:
        rep["decision"] = "cyclic"
        rep["reason"] = "rotated y = 0 nodes coincide with the x = 0 nodes"
    return rep


# ------------------------------------------------------------------ thin walls
def thin_wall_map(loops, thin_ratio=0.08):
    """thin walls of a section as thin2d.slit_model finds them: [{k, kind, faces(CAD), slit, mid}]"""
    loops = [[dict(s, pts=np.asarray(s["pts"], float)) for s in L] for L in loops]
    outer, holes = loops[0], loops[1:]
    out = []
    for L in holes:
        Pp = dedup(np.vstack([s["pts"][:-1] for s in L]))
        if is_thin(Pp, thin_ratio):
            k = len(out)
            out.append(dict(k=k, kind="free", faces=sorted({int(s["face"]) for s in L if s["face"] >= 0}), slit=100 + k, mid=None))
    n = len(outer)
    roles = [s["role"] for s in outer]
    for i in range(n):
        if roles[i] != "interface":
            continue
        j = i + 1; run = []
        while roles[j % n] == "wall":
            run.append(j % n); j += 1
        if not run or roles[j % n] != "interface":
            continue
        Rr = dedup(np.vstack([outer[k]["pts"][:-1] for k in run] + [outer[run[-1]]["pts"][-1:]]))
        if not is_thin(Rr, thin_ratio):
            continue
        k = len(out)
        out.append(dict(k=k, kind="attached", faces=sorted({int(outer[m]["face"]) for m in run}), slit=None, mid=200 + k))
    return out


# ------------------------------------------------------------------ main entry
def label_boundary(P, quads, ws, roles_path, h=None):
    """name every boundary quad; see the module doc.  ws: workspace with domain/dom_*.json"""
    P = np.asarray(P, float); quads = np.asarray(quads)
    ws = Path(ws)
    levels = _load_levels(ws)
    R, faces = _read_roles(roles_path)
    h2d = _h2d(ws) or h or H2D_DEFAULT
    diag = float(np.linalg.norm(P.max(0) - P.min(0)))
    tol = 1e-9 * diag
    tag, dist = _classify(P, quads, levels, tol, diag)
    warns = []
    if (tag == -1).any():
        raise PatchError(f"{int((tag == -1).sum())} boundary quads on the axis line (tag -1)")
    far = np.flatnonzero((dist > 0.5 * h2d) & (tag > -10))
    if len(far):
        c = P[quads[far]].mean(1)
        raise PatchError(f"{len(far)} boundary quads farther than 0.5*h2d = {0.5 * h2d:.3g} from every domain segment "
                         f"(max {dist[far].max():.3g}); first: " + "; ".join(
                             f"quad {int(q)} at ({x[0]:.3f}, {x[1]:.3f}, {x[2]:.3f}) d={dist[q]:.3g}" for q, x in zip(far[:8], c[:8])))
    sec = _sector_decision(P, quads, tag, R)
    cyc = sec["decision"] == "cyclic"
    plane_names = {PLANE_A: ("periodic_a" if cyc else "symmetry_a", "cyclic" if cyc else "symmetry", "periodic_a" if cyc else "symmetry_a"),
                   PLANE_B: ("periodic_b" if cyc else "symmetry_b", "cyclic" if cyc else "symmetry", "periodic_b" if cyc else "symmetry_b")}
    present = {int(t) for t in np.unique(tag)}
    table, renames, isrc, ring_of = build_table(present, levels, R, faces, roles_path, plane_names, warns)
    names, types, roles, cad = [], [], [], {}
    pidx = {}
    for t in sorted(table, key=lambda t: (t < 0, t)):
        nm, ty, ro = table[t]
        if nm not in pidx:
            pidx[nm] = len(names); names.append(nm); types.append(ty); roles.append(ro); cad[nm] = []
        if t >= 0:
            cad[nm].append(int(t))
    lut = {t: pidx[table[t][0]] for t in table}
    idx = np.array([lut[int(t)] for t in tag], int)
    counts = np.bincount(idx, minlength=len(names))
    keep = [i for i in range(len(names)) if counts[i] > 0]          # zero-quad patches dropped
    remap = np.full(len(names), -1); remap[keep] = np.arange(len(keep))
    idx = remap[idx]
    names, types, roles = [names[i] for i in keep], [types[i] for i in keep], [roles[i] for i in keep]
    cad = {n: sorted(cad[n]) for n in names}
    f2p = {f: n for n, fs in cad.items() for f in fs}
    walls_ = thin_wall_map(levels[0]["loops"])
    for w in walls_:
        w["labels"] = sorted({f2p[f] for f in w["faces"] if f in f2p})
    ff = {}
    for n, r in zip(names, roles):
        ff.setdefault(r, []).append(n)
    sc = dist[tag > -10]
    rep = dict(counts={n: int(c) for n, c in zip(names, np.bincount(idx, minlength=len(names)))}, cad_faces=cad,
               sector_planes=sec, renames=renames, thin_walls=walls_, flowframe_patches=ff, h2d=h2d,
               max_dist=float(sc.max()) if len(sc) else 0.0, p99_dist=float(np.percentile(sc, 99)) if len(sc) else 0.0,
               interface_source={str(k): v for k, v in isrc.items()}, rings={str(k): v for k, v in ring_of.items()},
               warnings=warns, n_levels=len(levels))
    return Labels(names, types, roles, idx, dist, rep, roles_file=str(roles_path))


# ------------------------------------------------------------------ sidecar
def _phash(P):
    return hashlib.sha256(np.ascontiguousarray(P, dtype=np.float64).tobytes()).hexdigest()


def _domain_hash(ws):
    """sha256 over the domain/dom_*.json files (sorted file names + bytes): the segments the labels were
    measured against."""
    h = hashlib.sha256()
    for fn in sorted(glob.glob(f"{ws}/domain/dom_*.json")):
        h.update(Path(fn).name.encode() + b"\0" + Path(fn).read_bytes())
    return h.hexdigest()


def _file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_sidecar(ws, P, quads, labels, roles=None):
    """ws/cgrid/patches.json + ws/cgrid/boundary_patches.npz.  The labels also depend on the
    domain/dom_*.json files and the roles file, so their content hashes go into the sidecar next to the
    points hash (``roles`` defaults to the file ``label_boundary`` was given, via ``labels.roles_file``)."""
    d = Path(ws) / "cgrid"
    d.mkdir(parents=True, exist_ok=True)
    roles = roles or labels.roles_file
    rep = labels.report
    doc = dict(names=labels.names, types=labels.types, roles=labels.roles, counts=rep["counts"], cad_faces=rep["cad_faces"],
               sector=rep["sector_planes"], thin_walls=rep["thin_walls"], flowframe_patches=rep["flowframe_patches"],
               max_dist=rep["max_dist"], p99_dist=rep["p99_dist"], sha256=_phash(P), n_quads=int(len(labels.idx)),
               domain_sha256=_domain_hash(ws),
               roles_sha256=None if roles is None else _file_hash(roles),
               roles_path=None if roles is None else str(Path(roles).resolve()),
               report=rep)
    json.dump(doc, open(d / "patches.json", "w"), indent=1)
    keys = np.sort(np.asarray(quads), axis=1)
    order = np.lexsort(keys.T[::-1])
    np.savez(d / "boundary_patches.npz", keys=keys[order], idx=labels.idx[order], dist=labels.dist[order])


def load_sidecar(ws, P, roles=None):
    """Labels from the sidecar, or None if missing or written for other points, other domain/dom_*.json
    files or a different roles file content (compared against ``roles``, else against the roles file
    recorded when the sidecar was written)"""
    d = Path(ws) / "cgrid"
    try:
        doc = json.load(open(d / "patches.json"))
        Z = np.load(d / "boundary_patches.npz")
    except (OSError, ValueError):
        return None
    if doc.get("sha256") != _phash(P) or doc.get("domain_sha256") != _domain_hash(ws):
        return None
    rsha = doc.get("roles_sha256")
    if rsha is not None:
        rp = roles if roles is not None else doc.get("roles_path")
        if rp is not None:
            try:
                same = rsha == _file_hash(rp)
            except OSError:
                same = True                     # the roles file is gone, its content cannot have changed
            if not same:
                return None
    elif roles is not None:
        return None                             # roles given but unknown to the sidecar: relabel
    return Labels(doc["names"], doc["types"], doc["roles"], Z["idx"], Z["dist"], doc.get("report", {}), keys=Z["keys"])
