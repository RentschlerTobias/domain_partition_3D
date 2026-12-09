"""Offline (numpy) versions of OpenFOAM checkMesh checks on an ascii polyMesh, for meshes written here and for
environments without OpenFOAM.

- ``coupled_points``: polyMesh::checkCoupledPoints. For every coupled (cyclic) owner patch face i, the points of
  the neighbour patch face i, transformed into the owner frame, must coincide with the owner face points with
  vertex 0 on vertex 0 and the order reversed (owner f[j] <-> neighbour f[(n - j) % n]), within
  ``matchTolerance`` (1e-4) times the face size (coupledPolyPatch::calcFaceTol).
- ``non_orthogonality``: angle between face area vector and owner -> neighbour centre (cyclic: neighbour centre
  across the transform), in degrees, per internal face and per face of both cyclic sides (as checkMesh counts
  them); checkMesh's average is acos of the mean cosine (``mean_deg``).
- ``cell_determinant``: primitiveMeshTools::cellDeterminant: |det(sum (S_f / avg|S_f|)^2)| over the internal
  and coupled faces of a cell, avg over the same faces, divided by 8 (a cube gives 1; matches checkMesh of ESI
  v2606 to all printed digits); plain boundary (wall, inlet, ...) faces are left out.

Face/cell centres follow primitiveMesh (triangle decomposition about the point average, pyramid decomposition
about the face-centre average)."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

MATCH_TOL = 1e-4


def _body(path: Path) -> str:
    t = Path(path).read_text()
    t = re.sub(r"/\*.*?\*/", "", t, flags=re.S)
    t = re.sub(r"//[^\n]*", "", t)
    t = re.sub(r"FoamFile\s*\{.*?\}", "", t, flags=re.S)
    return t


def _list(path: Path) -> str:
    t = _body(path)
    m = re.search(r"\d+\s*\(", t)
    return t[m.end(): t.rindex(")")]


def read_polymesh(poly) -> dict:
    """points, faces (list of int arrays), owner, neighbour, patches {name: dict} of an ascii polyMesh."""
    poly = Path(poly)
    P = np.array([s.split() for s in re.findall(r"\(([^()]*)\)", _list(poly / "points"))], dtype=float)
    faces = [np.array(s.split(), dtype=int) for s in re.findall(r"\d+\s*\(([^()]*)\)", _list(poly / "faces"))]
    owner = np.array(_list(poly / "owner").split(), dtype=int)
    neigh = np.array(_list(poly / "neighbour").split(), dtype=int)
    patches = {}
    b = _body(poly / "boundary")
    for name, body in re.findall(r"(\w+)\s*\{([^{}]*)\}", b):
        d = {}
        for k, v in re.findall(r"(\w+)\s+([^;]*);", body):
            d[k] = v.strip()
        d["nFaces"], d["startFace"] = int(d["nFaces"]), int(d["startFace"])
        patches[name] = d
    return {"points": P, "faces": faces, "owner": owner, "neighbour": neigh, "patches": patches}


def rotation_matrix(axis, angle_deg) -> np.ndarray:
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    t = np.radians(angle_deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


def _vec(s: str) -> np.ndarray:
    return np.array(s.strip("()").split(), dtype=float)


def _nbr_to_owner(pa: dict, pb: dict, ctr_a: np.ndarray, ctr_b: np.ndarray):
    """x -> owner-frame image of a neighbour patch point: the rotation about the patch axis (sign chosen so the
    neighbour face centres land on the owner face centres)."""
    if pa.get("transform") != "rotational":
        return lambda x: x
    ax, c = _vec(pa["rotationAxis"]), _vec(pa["rotationCentre"])
    best = None
    for ang in (float(pb["rotationAngle"]), float(pa["rotationAngle"])):
        R = rotation_matrix(ax, ang)
        err = np.abs((ctr_b - c) @ R.T + c - ctr_a).max()
        if best is None or err < best[0]:
            best = (err, R)
    R = best[1]
    return lambda x: (x - c) @ R.T + c


def face_geometry(P, faces):
    """face centres and area vectors (primitiveMesh::makeFaceCentresAndAreas)."""
    C = np.empty((len(faces), 3))
    S = np.empty((len(faces), 3))
    for i, f in enumerate(faces):
        X = P[f]
        if len(f) == 3:
            C[i] = X.mean(0)
            S[i] = 0.5 * np.cross(X[1] - X[0], X[2] - X[0])
            continue
        m = X.mean(0)
        Y = np.roll(X, -1, 0)
        n = np.cross(Y - X, m - X)
        a = np.linalg.norm(n, axis=1)
        C[i] = (a[:, None] * (X + Y + m)).sum(0) / (3 * a.sum())
        S[i] = 0.5 * n.sum(0)
    return C, S


def cell_centres(fC, fS, owner, neigh, n_cells):
    """cell centres and volumes (primitiveMesh::makeCellCentresAndVols)."""
    ni = len(neigh)
    cnt = np.bincount(owner, minlength=n_cells) + np.bincount(neigh, minlength=n_cells)
    est = np.zeros((n_cells, 3))
    np.add.at(est, owner, fC)
    np.add.at(est, neigh, fC[:ni])
    est /= cnt[:, None]
    vo = (fS * (fC - est[owner])).sum(1)
    vn = (fS[:ni] * (est[neigh] - fC[:ni])).sum(1)
    cc = np.zeros((n_cells, 3))
    vol = np.zeros(n_cells)
    np.add.at(cc, owner, vo[:, None] * (0.75 * fC + 0.25 * est[owner]))
    np.add.at(cc, neigh, vn[:, None] * (0.75 * fC[:ni] + 0.25 * est[neigh]))
    np.add.at(vol, owner, vo)
    np.add.at(vol, neigh, vn)
    return cc / vol[:, None], vol / 3


def _cyclic_pairs(m):
    """[(owner patch, neighbour patch)] of the cyclic patches (owner = lower patch index)."""
    names = list(m["patches"])
    out = []
    for i, n in enumerate(names):
        p = m["patches"][n]
        if p.get("type") == "cyclic" and names.index(p["neighbourPatch"]) > i:
            out.append((n, p["neighbourPatch"]))
    return out


def coupled_points(m) -> dict:
    """polyMesh::checkCoupledPoints: number of owner-side coupled faces whose points do not match the transformed
    neighbour face points (vertex 0 on vertex 0, reversed order), the average mismatch of the compared points
    (as checkMesh prints it), and the bad face ids per patch."""
    P, faces = m["points"], m["faces"]
    fC, _ = face_geometry(P, faces)
    n_bad, tot, npts, bad = 0, 0.0, 0, {}
    for na, nb in _cyclic_pairs(m):
        pa, pb = m["patches"][na], m["patches"][nb]
        if pa["nFaces"] != pb["nFaces"]:
            raise ValueError(f"cyclic {na}/{nb}: {pa['nFaces']} != {pb['nFaces']} faces")
        sa, sb, n = pa["startFace"], pb["startFace"], pa["nFaces"]
        tf = _nbr_to_owner(pa, pb, fC[sa:sa + n], fC[sb:sb + n])
        bad[na] = []
        for i in range(n):
            f, g = faces[sa + i], faces[sb + i]
            X, Y = P[f], tf(P[g])
            tol = MATCH_TOL * np.linalg.norm(X - fC[sa + i], axis=1).max()
            ok = len(f) == len(g)
            fp = 0
            for j in range(len(f) if ok else 0):
                d = float(np.linalg.norm(X[j] - Y[fp]))
                tot += d
                npts += 1
                if d > tol:
                    ok = False
                    break
                fp = (fp - 1) % len(g)
            if not ok:
                n_bad += 1
                bad[na].append(sa + i)
    return {"n_bad": n_bad, "avg_mismatch": tot / max(npts, 1), "bad_faces": bad}


def _coupled_neighbour_centres(m, fC, cc):
    """For owner-side cyclic faces: {face id: neighbour cell centre in the owner frame}, and the same for the
    neighbour-side faces (owner cell of the paired face, transformed into their frame)."""
    out = {}
    for na, nb in _cyclic_pairs(m):
        pa, pb = m["patches"][na], m["patches"][nb]
        sa, sb, n = pa["startFace"], pb["startFace"], pa["nFaces"]
        to_a = _nbr_to_owner(pa, pb, fC[sa:sa + n], fC[sb:sb + n])
        to_b = _nbr_to_owner(pb, pa, fC[sb:sb + n], fC[sa:sa + n])
        ow = m["owner"]
        for i in range(n):
            out[sa + i] = to_a(cc[ow[sb + i]][None])[0]
            out[sb + i] = to_b(cc[ow[sa + i]][None])[0]
    return out


def non_orthogonality(m) -> dict:
    """Non-orthogonality [deg] of internal and cyclic faces: {"faces": ids, "angle": deg, "mean_deg",
    "cell_centres": cc, "face_centres": fC}."""
    P, faces, owner, neigh = m["points"], m["faces"], m["owner"], m["neighbour"]
    nc = int(max(owner.max(), neigh.max() if len(neigh) else 0)) + 1
    fC, fS = face_geometry(P, faces)
    cc, _ = cell_centres(fC, fS, owner, neigh, nc)
    ni = len(neigh)
    ids = list(range(ni))
    d = list(cc[neigh] - cc[owner[:ni]])
    nbc = _coupled_neighbour_centres(m, fC, cc)
    for f in sorted(nbc):
        ids.append(f)
        d.append(nbc[f] - cc[owner[f]])
    ids = np.array(ids)
    d = np.array(d)
    S = fS[ids]
    c = np.clip((S * d).sum(1) / (np.linalg.norm(S, axis=1) * np.linalg.norm(d, axis=1)), -1, 1)
    return {"faces": ids, "angle": np.degrees(np.arccos(c)), "mean_deg": float(np.degrees(np.arccos(c.mean()))),
            "cell_centres": cc, "face_centres": fC}


def cell_determinant(m) -> np.ndarray:
    """primitiveMeshTools::cellDeterminant per cell (internal + coupled faces, normalised by their mean area)."""
    P, faces, owner, neigh = m["points"], m["faces"], m["owner"], m["neighbour"]
    nc = int(max(owner.max(), neigh.max() if len(neigh) else 0)) + 1
    _, fS = face_geometry(P, faces)
    use = np.zeros(len(faces), bool)
    use[: len(neigh)] = True
    for p in m["patches"].values():
        if p.get("type") in ("cyclic", "cyclicAMI", "processor"):
            use[p["startFace"]: p["startFace"] + p["nFaces"]] = True
    fi = np.r_[np.where(use)[0], np.arange(len(neigh))]
    ci = np.r_[owner[use], neigh]
    S = fS[fi]
    a = np.linalg.norm(S, axis=1)
    asum = np.bincount(ci, a, nc)
    cnt = np.bincount(ci, minlength=nc)
    avg = np.where(cnt > 0, asum / np.maximum(cnt, 1), 0.0)
    T = np.zeros((nc, 3, 3))
    s = S / np.where(avg[ci] > 0, avg[ci], 1)[:, None]
    np.add.at(T, ci, s[:, :, None] * s[:, None, :])
    det = np.abs(np.linalg.det(T)) / 8.0                  # ESI v2606 normalisation: a cube gives 1
    det[(cnt == 0) | (avg < 1e-300)] = 0.0
    return det
