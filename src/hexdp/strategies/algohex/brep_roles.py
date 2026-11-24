"""Patch roles of the faces of a turbomachinery passage (a closed BREP solid): from a roles file, or inferred.

Roles: hub, shroud, inlet, outlet, periodic_a, periodic_b, blade (any other name in a roles file is kept as it is).

``roles.json`` (also the dtoo_passage format: ``face_roles`` = role per face in BREP order) may carry the role of every face:

    {"axis": [0, 0, 1], "nBlades": 24,                      # both optional
     "faces": {"<gmsh surface tag>": "hub", ...}            # tag = 1-based face order of the imported BREP
     # or  "faces": [{"centroid": [x, y, z], "role": "hub"}, ...]   (matched to the nearest face centroid)
    }

Without per-face roles (the tallies that dtoo_passage writes only count them) the roles are inferred from the
geometry of the surface mesh, with no label numbers:

* a face is a *revolution* face if its normals have no azimuthal component about the machine axis (hub, shroud,
  inlet, outlet); the axis is the coordinate axis that makes most of the area revolution;
* of the other faces, those that land on another non-revolution face when rotated by one pitch are the periodic
  sides (rotation by -pitch lands on the other side: periodic_a, +pitch: periodic_b; right-hand rule about the
  axis; the pitch comes from ``nBlades`` or is searched), the rest is the blade;
* revolution faces are grouped by tangent-continuous edges; the two groups that touch the blade are hub and shroud
  (hub = smaller mean radius), the remaining ones inlet and outlet (inlet = larger mean radius; this one choice is
  a convention, give per-face roles to override it).
"""

from __future__ import annotations

import collections
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROLE_LABELS = {"inlet": 1, "outlet": 2, "periodic_a": 3, "periodic_b": 4, "blade": 7, "hub": 8, "shroud": 9}
AXES = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}


def label_of(role: str, extra: dict) -> int:
    if role in ROLE_LABELS:
        return ROLE_LABELS[role]
    return extra.setdefault(role, 10 + len(extra))


def _frame(axis):
    a = np.asarray(axis, float)
    return a / np.linalg.norm(a)


def _rot(axis, ang):
    a = _frame(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K


def revolution_fraction(P, T, axis):
    """area-weighted fraction of a triangulated face whose normal has no azimuthal component about axis"""
    a = _frame(axis)
    n = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
    ar = np.linalg.norm(n, axis=1)
    n = n / np.maximum(ar, 1e-300)[:, None]
    m = (n * ar[:, None]).sum(0)
    m /= max(np.linalg.norm(m), 1e-300)
    if (n @ m).min() > 0.999 and abs(m @ a) < 0.999:   # a flat face that is not normal to the axis is no revolution
        return 0.0                                      # surface (a radial end face of a thin blade passes the test below)
    c = P[T].mean(1)
    rad = c - np.outer(c @ a, a)
    rn = np.linalg.norm(rad, axis=1)
    ephi = np.cross(a, rad) / np.maximum(rn, 1e-300)[:, None]
    ok = np.abs(np.einsum("ij,ij->i", n, ephi)) < 0.05
    return float((ar * ok).sum() / max(ar.sum(), 1e-300))


def densify(P, T):
    """nodes + triangle centroids + edge midpoints: sample points at about half the mesh size"""
    A, B, C = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
    return np.vstack([P[np.unique(T)], (A + B + C) / 3, (A + B) / 2, (B + C) / 2, (C + A) / 2])


def find_axis(faces, axis=None):
    """faces: {tag: (P, T)}; the axis is given, or the coordinate axis with the largest revolution area"""
    if axis is not None:
        return _frame(axis)
    best, best_s = None, -1.0
    for name, a in AXES.items():
        s = sum(revolution_fraction(P, T, a) * _area(P, T) for P, T in faces.values())
        if s > best_s:
            best, best_s = a, s
    return _frame(best)


def _area(P, T):
    return 0.5 * float(np.linalg.norm(np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]), axis=1).sum())


def periodic_sides(faces, rev, axis, h, n_blades=None):
    """{tag: 'periodic_a' | 'periodic_b'} among the non-revolution faces; the rotation by one pitch that makes most
    of their area land on each other is searched when n_blades is not given"""
    C = [t for t in faces if t not in rev]
    if len(C) < 2:
        return {}, None
    pts = {t: densify(*faces[t]) for t in C}
    tree = cKDTree(np.vstack([pts[t] for t in C]))
    tol = 0.4 * h
    cands = [int(n_blades)] if n_blades else list(range(2, 201))
    best, best_n = {}, None
    best_score = 0.0
    for n in cands:
        th = 2 * np.pi / n
        res, score = {}, 0.0
        for sgn, name in ((-1, "periodic_a"), (1, "periodic_b")):
            R = _rot(axis, sgn * th)
            for t in C:
                d, _ = tree.query(pts[t] @ R.T)
                if np.mean(d < tol) > 0.9:
                    res[t] = name if t not in res else res[t]
                    score += _area(*faces[t])
        # a side must have a partner of the other kind
        if {"periodic_a", "periodic_b"} <= set(res.values()) and score > best_score * 1.0001:
            best, best_n, best_score = res, n, score
    if best_n is None:
        return {}, None
    # a face that matches in both directions (e.g. n = 2) is ambiguous: keep faces matching exactly one
    return best, best_n


def infer(faces, edges, h, axis=None, n_blades=None):
    """faces {tag: (P, T)}, edges: [(tag_a, tag_b, smooth: bool)] face adjacencies through BREP curves.
    Returns ({tag: role}, info)"""
    ax = find_axis(faces, axis)
    rev = {t for t, (P, T) in faces.items() if revolution_fraction(P, T, ax) > 0.95}
    per, nb = periodic_sides(faces, rev, ax, h, n_blades)
    role = {t: r for t, r in per.items()}
    for t in faces:
        if t not in rev and t not in role:
            role[t] = "blade"
    blade = {t for t, r in role.items() if r == "blade"}
    # revolution faces grouped by smooth edges
    adj = collections.defaultdict(set)
    for a, b, smooth in edges:
        if smooth and a in rev and b in rev:
            adj[a].add(b); adj[b].add(a)
    comp, groups = {}, []
    for s in sorted(rev):
        if s in comp:
            continue
        g, st = [], [s]
        comp[s] = len(groups)
        while st:
            u = st.pop(); g.append(u)
            for w in adj[u]:
                if w not in comp:
                    comp[w] = len(groups); st.append(w)
        groups.append(g)
    touch = {comp[a if a in rev else b] for a, b, _ in edges
             if (a in rev and b in blade) or (b in rev and a in blade)}
    a = ax

    def mean_r(g):
        X = np.vstack([faces[t][0][np.unique(faces[t][1])] for t in g])
        return float(np.linalg.norm(X - np.outer(X @ a, a), axis=1).mean())

    walls = sorted(touch, key=lambda i: mean_r(groups[i]))
    rest = sorted((i for i in range(len(groups)) if i not in touch), key=lambda i: -mean_r(groups[i]))
    if len(walls) >= 1:
        for t in groups[walls[0]]:
            role[t] = "hub"
        for i in walls[1:]:
            for t in groups[i]:
                role[t] = "shroud"
    for k, i in enumerate(rest):
        for t in groups[i]:
            role[t] = "inlet" if k == 0 else "outlet"
    info = {"axis": ax.tolist(), "nBlades": nb, "revolution_faces": len(rev), "revolution_groups": len(groups),
            "groups_touching_blade": len(touch)}
    return role, info


def from_file(path, faces, h=None):
    """per-face roles of a roles file, or None when it has only tallies. faces {tag: (P, T)}"""
    d = json.load(open(path))
    if isinstance(d, list):                          # dtoo_passage faces.json: the role per face in BREP order
        d = {"faces": d}
    f = d.get("faces") or d.get("face_roles")           # face_roles: dtoo_passage roles.json (BREP face order)
    if not f:
        return None, d
    if isinstance(f, list) and isinstance(f[0], str):  # role per face, gmsh surface tags are 1-based BREP order
        tags = sorted(faces)
        if len(f) != len(tags):
            raise SystemExit(f"[brep] roles file lists {len(f)} faces, the BREP has {len(tags)}")
        return {t: r for t, r in zip(tags, f)}, d
    if isinstance(f, dict):
        return {int(k): v for k, v in f.items()}, d
    cen = {t: np.asarray(faces[t][0][np.unique(faces[t][1])]).mean(0) for t in faces}
    tags = list(cen)
    tree = cKDTree(np.array([cen[t] for t in tags]))
    out = {}
    for rec in f:
        _, i = tree.query(rec["centroid"])
        out[tags[i]] = rec["role"]
    return out, d


def load_roles_file(path):
    d = json.load(open(path)) if path and Path(path).exists() else {}
    if isinstance(d, list):
        return {"faces": d}
    if d.get("face_roles") and "faces" not in d:
        d = {**d, "faces": d["face_roles"]}
    return d
