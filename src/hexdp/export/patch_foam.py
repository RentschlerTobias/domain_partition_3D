"""OpenFOAM polyMesh of a phi_sweep mesh with the named boundary patches (L3 ``patch_foam``).

The mesh is exported exactly as the phi_sweep stage produced it (points and cells untouched): from the
stage's VTK file when its points are the fine points, else from the stacked fine grids.  Every boundary
face gets its patch through the L1 sidecar ``cgrid/patches.json`` (or a fresh ``label_boundary`` run,
which then writes the sidecar); a rotational periodic pair (``periodic_a`` / ``periodic_b``) is written
as ``cyclic`` patches with the rotation about the axis by the sector angle, everything else as
``wall`` / ``patch`` / ``symmetry``.  checkMesh runs per ``check`` mode (auto = when OpenFOAM is
installed); the report json next to the case holds the patch table, the patches.json report and the
checkMesh numbers.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np

from hexdp.core.blockstructure import grid_cells
from hexdp.quality import check_mesh_openfoam as cmo
from hexdp.strategies.phi_sweep import patches as pa


def _resolve_ws(p) -> Path:
    """ws around a patches pointer (the ws itself, its cgrid dir, or a file inside cgrid)."""
    p = Path(p)
    for cand in (p, p.parent, p.parent.parent):
        if (cand / "domain").is_dir():
            return cand
    return p


_OFF_AXES = np.array([[[0, 4], [3, 7]], [[1, 5], [2, 6]]])   # (i, j, k) hex corner -> node id


def _right_handed(pts, hexes):
    """hexes with every left-handed fine hex mirrored (the io/blocks_vtk._hex_signed check/flip that
    read_blocks_vtk applies to the structured grids, here per hex on its (i, j, k) corner grid;
    node sets and the points are untouched)."""
    from hexdp.io.blocks_vtk import _hex_signed

    hexes = np.asarray(hexes)
    sgn = np.array([_hex_signed(p[_OFF_AXES]) for p in pts[hexes]])
    out = hexes.copy()
    left = sgn < 0
    if left.any():                               # mirror the i/j axes: swap the base quad's winding
        out[left] = out[left][:, [0, 3, 2, 1, 4, 7, 6, 5]]
    return out


def _mesh(bs):
    """(points, hexes) of the phi_sweep mesh, points and cells untouched."""
    src = bs.meta.get("source")
    if src:
        try:
            pts, hexes = cmo.read_hex_mesh(Path(src))
        except cmo.MeshCheckError:
            pts = None
        if pts is not None and np.array_equal(pts, bs.fine_points):
            return pts, _right_handed(pts, hexes)   # the vtk point order, no compaction
    return np.asarray(bs.fine_points, float), np.vstack([grid_cells(G) for G in bs.grids])


def _rotate(o, k, ang):
    """Rodrigues rotation about the axis k through o by ``ang`` radians."""
    c, s = np.cos(ang), np.sin(ang)

    def f(X):
        v = np.atleast_2d(np.asarray(X, float)) - o
        return o + v * c + np.cross(k, v) * s + np.outer(v @ k, k) * (1 - c)

    return f


def _cyclic_meta(L, rp):
    """axis, centre and the sector angle (deg) of the roles file (same defaults as patches._sector_decision);
    the sign of the rotation is chosen from the face pairing."""
    o, k, ang = np.zeros(3), np.array([0.0, 0.0, 1.0]), np.radians(90.0)
    if rp:
        try:
            R = pa._read_roles(rp)[0]
            sec = R.get("sector_deg", [0.0, 90.0])
            ang = np.radians(float(sec[1]) - float(sec[0]))
            o = np.asarray(R.get("axis_origin", [0, 0, 0]), float)
            k = np.asarray(R.get("axis_dir", [0, 0, 1]), float)
        except (OSError, ValueError, KeyError, TypeError):
            pass
    k = k / np.linalg.norm(k)
    return o, k, float(np.degrees(ang))


def _write_boundary(case, L, bpatch, start, cyc) -> None:
    """constant/polyMesh/boundary with one entry per patch of ``L`` (generic writer)."""
    out = [cmo._POLY_HEADER.format(cls="polyBoundaryMesh", obj="boundary"), f"{len(L.names)}\n(\n"]
    for i, (name, typ) in enumerate(zip(L.names, L.types)):
        n = int((bpatch == i).sum())
        out.append(f"    {name}\n    {{\n        type            {typ};\n")
        if typ in ("wall", "symmetry", "cyclic"):
            out.append(f"        inGroups        1 ( {typ} );\n")
        if typ == "cyclic":
            other, axis, centre, ang = cyc[i]
            out.append(f"        neighbourPatch  {other};\n"
                       f"        transform       rotational;\n"
                       f"        rotationAxis    ({axis});\n"
                       f"        rotationCentre  ({centre});\n"
                       f"        rotationAngle   {ang:.12g};\n")
        out.append(f"        nFaces          {n};\n        startFace       {start};\n    }}\n")
        start += n
    out.append(")\n")
    (Path(case) / "constant" / "polyMesh" / "boundary").write_text("".join(out))


def write_patch_foam(bs, case_dir, ws=None, roles=None, check: str = "auto"):
    """OpenFOAM case of the phi_sweep mesh ``bs`` with the named patches -> (case_dir, report_json_path).

    ``ws``: workspace with domain/dom_*.json (default: around bs.meta["patches"]); ``roles``: roles file
    (default: bs.meta["roles"]).  ``check``: auto (only when OpenFOAM is installed) | always | never.
    """
    case = Path(case_dir)
    P, H = _mesh(bs)
    faces, owner, neigh = cmo.build_polymesh(P, H)
    nb = int((neigh < 0).sum())
    ni = len(faces) - nb
    o = np.lexsort((neigh[:ni], owner[:ni]))          # internal faces in upper triangular order
    faces[:ni], owner[:ni], neigh[:ni] = faces[:ni][o], owner[:ni][o], neigh[:ni][o]

    if ws is None:
        mp = bs.meta.get("patches")
        if not mp:
            raise pa.PatchError("no workspace: pass ws= or set bs.meta['patches']")
        ws = _resolve_ws(mp)
    rp = roles or bs.meta.get("roles")
    L = pa.load_sidecar(ws, P, rp)
    if L is None:
        quads = pa.boundary_quads(P, H)
        L = pa.label_boundary(P, quads, ws, rp)
        try:
            pa.write_sidecar(ws, P, quads, L, rp)     # cache the labelling for the next export
        except OSError:
            pass
    # map every boundary face to its patch by the sorted vertex key
    bnd = faces[ni:]
    if L.keys is not None:
        idx = L.for_quads(bnd)                        # every face must map, else PatchError
    else:
        lut = {tuple(q): int(p) for q, p in zip(np.sort(pa.boundary_quads(P, H), axis=1).tolist(), L.idx.tolist())}
        idx = np.array([lut.get(tuple(sorted(f)), -1) for f in bnd.tolist()])
        if (idx < 0).any():
            raise pa.PatchError(f"{int((idx < 0).sum())} boundary faces without a patch")
    order = np.argsort(idx, kind="stable")            # boundary faces grouped by patch
    faces[ni:], owner[ni:] = bnd[order], owner[ni:][order]
    bpatch = idx[order]

    cyc = {}
    cyc_names = [n for n, t in zip(L.names, L.types) if t == "cyclic"]
    if cyc_names:
        if len(cyc_names) != 2:
            raise pa.PatchError(f"cyclic needs a periodic pair, got {len(cyc_names)}: {cyc_names}")
        i0, i1 = L.names.index(cyc_names[0]), L.names.index(cyc_names[1])
        ia = np.flatnonzero(bpatch == i0)
        ib = np.flatnonzero(bpatch == i1)
        if len(ia) != len(ib):
            raise pa.PatchError(f"cyclic patches {cyc_names} have different face counts "
                                f"({len(ia)} vs {len(ib)})")
        o_ax, k_ax, ang = _cyclic_meta(L, rp)
        from scipy.spatial import cKDTree

        ca = P[faces[ni:][ia]].mean(1)
        cb = P[faces[ni:][ib]].mean(1)
        size = float(np.linalg.norm(P.max(0) - P.min(0)))
        rot, sg = None, 0.0
        for s in (+1.0, -1.0):                        # which way round the pair sits in the sector
            r = _rotate(o_ax, k_ax, s * np.radians(ang))
            d, j = cKDTree(cb).query(r(ca))
            if len(set(j.tolist())) == len(j) and d.max() <= 1e-6 * size:
                rot, sg = r, s
                break
        if rot is None:
            raise pa.PatchError(f"cyclic patches {cyc_names} do not pair up under the rotation by "
                                f"±{ang:g} deg about ({o_ax.tolist()}, {k_ax.tolist()})")
        from hexdp.strategies.turbo.foam import align_cyclic_vertices

        # face k of periodic_b must be the partner of face k of periodic_a (strategies/turbo/foam.py:
        # ib_sorted = [ib[k] for k in j] and the b block reordered), else face k couples to face k
        ib_sorted = ib[j]
        faces[ni:][ib] = faces[ni:][ib_sorted]
        owner[ni:][ib] = owner[ni:][ib_sorted]
        align_cyclic_vertices(faces, ni, ia.tolist(), ib.tolist(), P, rot)
        axis = " ".join(f"{x:.12g}" for x in k_ax)
        centre = " ".join(f"{x:.12g}" for x in o_ax)
        # each patch's angle maps it onto its neighbour (turbo_foam convention, checkMesh-validated)
        cyc[i0] = (cyc_names[1], axis, centre, sg * ang)
        cyc[i1] = (cyc_names[0], axis, centre, -sg * ang)

    cmo.write_case(case, P, faces, owner, neigh)
    _write_boundary(case, L, bpatch, ni, cyc)
    counts = {n: int(c) for n, c in zip(L.names, np.bincount(bpatch, minlength=len(L.names)))}

    rep = dict(L.report)
    rep["patches"] = {n: dict(type=t, nFaces=counts[n], startFace=ni + int(np.flatnonzero(bpatch == i)[0])
                              if counts[n] else -1)
                      for i, (n, t) in enumerate(zip(L.names, L.types))}
    rep["n_points"], rep["n_cells"], rep["n_faces"] = int(len(P)), int(len(H)), int(len(faces))
    run = check == "always" or (check == "auto" and cmo.foam_available())
    if not run:
        why = "check=never" if check == "never" else f"OpenFOAM not found ({cmo.FOAM_BASHRC}), checkMesh skipped"
        if check == "auto":
            warnings.warn(f"{why} [{case}]", stacklevel=2)
        rep["check"] = {"checked": False, "mesh_ok": None, "note": why}
    else:
        if not cmo.foam_available():
            raise cmo.MeshCheckError(f"check=always but OpenFOAM is not installed ({cmo.FOAM_BASHRC} missing)")
        try:
            text = cmo.run_checkmesh(case)
        except cmo.MeshCheckError as e:
            if check == "always":
                raise
            warnings.warn(f"checkMesh failed [{case}]: {str(e)[:200]}", stacklevel=2)
            rep["check"] = {"checked": True, "mesh_ok": False, "error": str(e)}
        else:
            (case / "checkMesh.log").write_text(text)
            r = cmo.parse_report(text)
            r["gate"] = cmo.evaluate(r)
            r["mesh_ok"] = "Mesh OK." in text
            r["checked"] = True
            if check == "auto" and not r["mesh_ok"]:
                warnings.warn(f"checkMesh reports failed checks [{case}]", stacklevel=2)
            rep["check"] = r
    js = case.with_suffix(".json")
    js.write_text(json.dumps(rep, indent=1, default=str))
    return case, js
