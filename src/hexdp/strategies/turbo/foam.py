"""OpenFOAM polyMesh of a turbo_passage block structure: one patch per role, the periodic pair as ``cyclic``
patches with a rotational transform (the faces conform under the rotation by construction)."""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np

from hexdp.core.blockstructure import grid_cells
from hexdp.quality import check_mesh_openfoam as cmo

_ZONE_RE = re.compile(r"[A-Za-z][A-Za-z0-9_]*\Z")


def validate_zone(zone: str) -> None:
    if zone and not _ZONE_RE.match(zone):
        raise ValueError(f"zone {zone!r} must be a plain name [A-Za-z][A-Za-z0-9_]*")


PATCH_TYPE = {"hub": "wall", "shroud": "wall", "blade": "wall", "inlet": "patch", "outlet": "patch",
              "periodic_a": "cyclic", "periodic_b": "cyclic"}


def write_cell_zone(case, name: str, n_cells: int) -> Path:
    """constant/polyMesh/cellZones with one zone ``name`` holding all ``n_cells`` cells (ascii)."""
    labels = "\n".join(str(i) for i in range(n_cells))
    text = (cmo._POLY_HEADER.format(cls="regIOobject", obj="cellZones")
            + f"1\n(\n{name}\n{{\n    type            cellZone;\n    cellLabels      List<label> {n_cells}\n(\n{labels}\n)\n;\n}}\n)\n")
    f = Path(case) / "constant" / "polyMesh" / "cellZones"
    f.write_text(text)
    return f


def align_cyclic_vertices(faces, ni: int, ia, ib, P, rotate) -> None:
    """Start every periodic_b face (boundary face ``ib[k]``) at the image of vertex 0 of its periodic_a partner
    ``ia[k]`` (in place). OpenFOAM's coupled point check (polyMesh::checkCoupledPoints) wants the transformed
    neighbour face to start on the owner's vertex 0 and run the other way round; the reversed order holds by
    construction (both faces point out of their cells), only the start vertex has to be chosen."""
    B = faces[ni:]
    for a, b in zip(ia, ib):
        X = rotate(P[B[a]])
        k = int(np.argmin(np.linalg.norm(P[B[b]] - X[0], axis=1)))
        g = np.roll(B[b], -k)
        n = len(g)
        d = np.linalg.norm(P[g[(-np.arange(n)) % n]] - X, axis=1).max()   # g[0], g[n-1], ..., g[1] vs X
        size = np.linalg.norm(X - X.mean(0), axis=1).max()
        if d > 1e-6 * size + 1e-12:
            raise RuntimeError(f"periodic face {b} is not the rotated, reversed image of face {a} ({d:.3g})")
        B[b] = g


def write_foam(bs, case, zone: str = "") -> Path:
    validate_zone(zone)
    case = Path(case)
    hexes = np.vstack([grid_cells(G) for G in bs.grids])
    used, inv = np.unique(hexes, return_inverse=True)
    P = bs.fine_points[used]
    H = inv.reshape(hexes.shape)
    faces, owner, neigh = cmo.build_polymesh(P, H)
    nb = int((neigh < 0).sum())
    ni = len(faces) - nb
    o = np.lexsort((neigh[:ni], owner[:ni]))          # internal faces in upper triangular order
    faces[:ni], owner[:ni], neigh[:ni] = faces[:ni][o], owner[:ni][o], neigh[:ni][o]
    # role of every boundary face: node ids of the boundary quads per role
    names = bs.meta["surface_names"]
    role_of = {}
    fmap = bs.faces()
    remap = {int(u): i for i, u in enumerate(used)}
    for key, fi in bs.face_info.items():
        role = names.get(fi.surface, names.get(str(fi.surface)))
        b, ax, sd = fmap[key][0]
        G = bs.grids[b]
        idx = [slice(None)] * 3
        idx[ax] = -1 if sd else 0
        F = G[tuple(idx)]
        Q = np.stack([F[:-1, :-1], F[1:, :-1], F[1:, 1:], F[:-1, 1:]], -1).reshape(-1, 4)
        for q in Q:
            role_of[tuple(sorted(remap[int(x)] for x in q))] = role
    broles = [role_of[tuple(sorted(f))] for f in faces[ni:]]
    order = sorted(range(nb), key=lambda i: list(PATCH_TYPE).index(broles[i]))
    # cyclic: face k of periodic_b must be the image of face k of periodic_a
    ia = [i for i in order if broles[i] == "periodic_a"]
    ib = [i for i in order if broles[i] == "periodic_b"]
    if ia:
        from scipy.spatial import cKDTree

        tr = next(i for i in bs.interfaces if i.kind == "periodic").transform
        ps = bs._passage
        ca = P[faces[ni:][ia]].mean(1)
        cb = P[faces[ni:][ib]].mean(1)
        d, j = cKDTree(cb).query(ps.rotate(ca))
        if len(set(j.tolist())) != len(j):
            raise RuntimeError("periodic faces do not pair up one to one")
        ib_sorted = [ib[k] for k in j]
        align_cyclic_vertices(faces, ni, ia, ib_sorted, P, ps.rotate)
        order = [i for i in order if broles[i] not in ("periodic_a", "periodic_b")]
        pos = list(PATCH_TYPE).index("periodic_a")
        head = [i for i in order if list(PATCH_TYPE).index(broles[i]) < pos]
        tail = [i for i in order if list(PATCH_TYPE).index(broles[i]) > pos]
        order = head + ia + ib_sorted + tail
        del tr
    faces = np.vstack([faces[:ni], faces[ni:][order]])
    owner = np.r_[owner[:ni], owner[ni:][order]]
    neigh = np.r_[neigh[:ni], neigh[ni:][order]]
    cmo.write_case(case, P, faces, owner, neigh)
    counts = {r: sum(1 for x in broles if x == r) for r in PATCH_TYPE}
    tr = next(i for i in bs.interfaces if i.kind == "periodic").transform
    out = [cmo._POLY_HEADER.format(cls="polyBoundaryMesh", obj="boundary"), f"{len(PATCH_TYPE)}\n(\n"]
    start = ni
    for r, t in PATCH_TYPE.items():
        out.append(f"    {r}\n    {{\n        type            {t};\n")
        if t == "wall":
            out.append("        inGroups        1 ( wall );\n")
        if t == "cyclic":
            other = "periodic_b" if r == "periodic_a" else "periodic_a"
            ang = tr["angle_deg"] if r == "periodic_a" else -tr["angle_deg"]
            ax = " ".join(f"{x:.12g}" for x in tr["rotation_axis"])
            pt = " ".join(f"{x:.12g}" for x in tr["axis_point"])
            out.append(f"        inGroups        1 ( cyclic );\n        neighbourPatch  {other};\n"
                       f"        transform       rotational;\n        rotationAxis    ({ax});\n"
                       f"        rotationCentre  ({pt});\n        rotationAngle   {ang:.12g};\n")
        out.append(f"        nFaces          {counts[r]};\n        startFace       {start};\n    }}\n")
        start += counts[r]
    out.append(")\n")
    (case / "constant" / "polyMesh" / "boundary").write_text("".join(out))
    if zone:
        write_cell_zone(case, zone, len(H))
    return case


def check(bs, case, zone: str = "", mode: str = "always") -> dict:
    """Write the case; run checkMesh per ``mode`` (always | auto | never). Not run: checked false, mesh_ok None.
    In auto a failing checkMesh does not raise: checked true, mesh_ok false, the error text in ``error``."""
    validate_zone(zone)
    write_foam(bs, case, zone)
    run = mode == "always" or (mode == "auto" and cmo.foam_available())
    if not run:
        why = "check=never" if mode == "never" else f"OpenFOAM not found ({cmo.FOAM_BASHRC}), checkMesh skipped"
        if mode == "auto":
            warnings.warn(f"{why} [{case}]", stacklevel=2)
        return {"checked": False, "mesh_ok": None, "note": why}
    if not cmo.foam_available():
        raise cmo.MeshCheckError(f"check=always but OpenFOAM is not installed ({cmo.FOAM_BASHRC} missing)")
    try:
        text = cmo.run_checkmesh(Path(case))
    except cmo.MeshCheckError as e:
        if mode == "always":
            raise
        warnings.warn(f"checkMesh failed [{case}]: {str(e)[:200]}", stacklevel=2)
        return {"checked": True, "mesh_ok": False, "error": str(e)}
    (Path(case) / "checkMesh.log").write_text(text)
    rep = cmo.parse_report(text)
    rep["gate"] = cmo.evaluate(rep)
    rep["mesh_ok"] = "Mesh OK." in text
    rep["checked"] = True
    if mode == "auto" and not rep["mesh_ok"]:
        warnings.warn(f"checkMesh reports failed checks [{case}]", stacklevel=2)
    return rep
