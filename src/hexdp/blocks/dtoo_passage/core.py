"""Generic part of the ``dtoo_passage`` stage: a closed periodic fluid passage solid with patch roles.

A machine adapter (``canada``, ``radmer``) turns a parameter vector into a :class:`Passage` (solid, one role per face
in TopExp order, rotation axis and number of blades); everything here is independent of the machine: role names, the
periodic-transform check, the validity / volume gates and the output files (``passage.brep``, ``passage.step``,
``roles.json``, ``passage_roles.vtu``, ``params.json``, ``report.json``).

Role names (generic): blade, hub, shroud, inlet, outlet, periodic_a, periodic_b. ``periodic_b`` is ``periodic_a``
rotated by ``angle`` about the axis (checked, sign included).
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROLES = ("blade", "hub", "shroud", "inlet", "outlet", "periodic_a", "periodic_b")


class PassageError(Exception):
    """Failure with a class: ``dtoo`` (dtOO could not build the geometry), ``occ`` (CAD kernel), ``no_passage``
    (Boolean result has no cell with all roles), ``invalid`` (BRepCheck / gates failed)."""

    def __init__(self, kind: str, msg: str = ""):
        super().__init__(f"{kind}: {msg}")
        self.kind, self.msg = kind, msg


@dataclass
class Passage:
    solid: object                      # TopoDS_Shape (one solid)
    face_roles: list                   # role per face of the solid in TopExp (TopAbs_FACE) order
    n_blades: int
    axis_origin: tuple = (0.0, 0.0, 0.0)
    axis_dir: tuple = (0.0, 0.0, 1.0)
    info: dict = field(default_factory=dict)   # adapter-specific numbers for report.json


# ---------------------------------------------------------------------------------------------- OCC helpers
def faces_of(shape) -> list:
    from OCC.Core.TopAbs import TopAbs_FACE
    from OCC.Core.TopExp import TopExp_Explorer
    e, out = TopExp_Explorer(shape, TopAbs_FACE), []
    while e.More():
        out.append(e.Current())
        e.Next()
    return out


def solids_of(shape) -> list:
    from OCC.Core.TopAbs import TopAbs_SOLID
    from OCC.Core.TopExp import TopExp_Explorer
    e, out = TopExp_Explorer(shape, TopAbs_SOLID), []
    while e.More():
        out.append(e.Current())
        e.Next()
    return out


def volume(shape) -> float:
    from OCC.Core.BRepGProp import brepgprop
    from OCC.Core.GProp import GProp_GProps
    p = GProp_GProps()
    brepgprop.VolumeProperties(shape, p, 1e-6)          # eps needed for B-spline faces
    return abs(p.Mass())


def is_valid(shape) -> bool:
    from OCC.Core.BRepCheck import BRepCheck_Analyzer
    return bool(BRepCheck_Analyzer(shape).IsValid())


def classify_faces(solid, inputs, modified) -> list:
    """Role of every face of ``solid`` by the Boolean history. ``inputs``: list of (face, role); ``modified(face)``
    returns the list of shapes the operation(s) turned ``face`` into (all stages chained by the adapter). A face that
    is no descendant of an input gets ``"UNMATCHED"``."""
    cands = [(role, [f] + list(modified(f))) for f, role in inputs]
    out = []
    for g in faces_of(solid):
        role = "UNMATCHED"
        for r, cs in cands:
            if any(g.IsSame(c) for c in cs):
                role = r
                break
        out.append(role)
    return out


def pick_passage(cells, face_roles_of, required=ROLES):
    """Among Boolean cells choose the passage: the smallest one that carries every role. ``face_roles_of(cell)`` ->
    role list. Returns (cell, roles, tallies per cell)."""
    best, tallies = None, []
    for c in cells:
        roles = face_roles_of(c)
        tally = {}
        for r in roles:
            tally[r] = tally.get(r, 0) + 1
        v = volume(c)
        tallies.append({"volume": round(v, 6), "roles": tally})
        if set(required) <= set(tally) and (best is None or v < best[3]):
            best = (c, roles, tally, v)
    if best is None:
        raise PassageError("no_passage", f"no Boolean cell carries all roles; cells: {tallies}")
    return best[0], best[1], tallies


# ---------------------------------------------------------------------------------------------- periodicity
def _surface_points(faces, deflection=0.005, max_pts=4000) -> np.ndarray:
    from OCC.Core.BRep import BRep_Tool
    from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh
    from OCC.Core.TopLoc import TopLoc_Location
    from OCC.Core.TopoDS import topods
    pts = []
    for f in faces:
        BRepMesh_IncrementalMesh(f, deflection, False, 0.3, True)
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation(topods.Face(f), loc)
        if tri is None:
            continue
        tr = loc.Transformation()
        for k in range(1, tri.NbNodes() + 1):
            p = tri.Node(k).Transformed(tr)
            pts.append((p.X(), p.Y(), p.Z()))
    a = np.array(pts)
    if len(a) > max_pts:
        a = a[np.linspace(0, len(a) - 1, max_pts).astype(int)]
    return a


def _rotate(points: np.ndarray, origin, axis, angle) -> np.ndarray:
    k = np.asarray(axis, float)
    k = k / np.linalg.norm(k)
    p = points - np.asarray(origin, float)
    c, s = math.cos(angle), math.sin(angle)
    return p * c + np.cross(k, p) * s + np.outer(p @ k, k) * (1 - c) + np.asarray(origin, float)


def _compound(faces):
    from OCC.Core.BRep import BRep_Builder
    from OCC.Core.TopoDS import TopoDS_Compound
    c, bld = TopoDS_Compound(), BRep_Builder()
    bld.MakeCompound(c)
    for f in faces:
        bld.Add(c, f)
    return c


def _dist_to(points: np.ndarray, shape) -> float:
    """Largest distance of the sample points to the faces of ``shape`` (true surface distance, not node distance)."""
    from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
    from OCC.Core.BRepExtrema import BRepExtrema_DistShapeShape
    from OCC.Core.gp import gp_Pnt
    worst = 0.0
    for p in points:
        d = BRepExtrema_DistShapeShape(BRepBuilderAPI_MakeVertex(gp_Pnt(*map(float, p))).Vertex(), shape)
        d.Perform()
        worst = max(worst, d.Value())
    return worst


def periodic_check(solid, roles, n_blades, origin=(0, 0, 0), axis=(0, 0, 1), n_samples=150) -> dict:
    """Find the rotation (about the axis, +-360/n_blades) that maps the periodic_a faces onto the periodic_b faces.
    Returns {"angle_rad", "angle_deg", "max_dev", "area_ratio"}; max_dev is the largest distance of rotated
    periodic_a surface samples to the periodic_b surface and vice versa (symmetric, true surface distance)."""
    fl = faces_of(solid)
    fa = [f for f, r in zip(fl, roles) if r == "periodic_a"]
    fb = [f for f, r in zip(fl, roles) if r == "periodic_b"]
    A, B = _surface_points(fa, max_pts=n_samples), _surface_points(fb, max_pts=n_samples)
    if not len(A) or not len(B):
        raise PassageError("invalid", "periodic_a / periodic_b faces missing")
    ca, cb = _compound(fa), _compound(fb)
    best = None
    for sgn in (1.0, -1.0):
        ang = sgn * 2 * math.pi / n_blades
        dev = _dist_to(_rotate(A, origin, axis, ang), cb)
        if best is not None and best[1] < dev:
            continue
        dev = max(dev, _dist_to(_rotate(B, origin, axis, -ang), ca))
        if best is None or dev < best[1]:
            best = (ang, dev)
    from OCC.Core.BRepGProp import brepgprop
    from OCC.Core.GProp import GProp_GProps

    def area(role):
        s = 0.0
        for f, r in zip(fl, roles):
            if r == role:
                p = GProp_GProps()
                brepgprop.SurfaceProperties(f, p)
                s += p.Mass()
        return s
    return {"angle_rad": best[0], "angle_deg": math.degrees(best[0]), "max_dev": best[1],
            "area_ratio": area("periodic_a") / max(area("periodic_b"), 1e-300)}


# ---------------------------------------------------------------------------------------------- output
def write_vtu(solid, roles, path, deflection=0.002):
    """Surface triangulation (ASCII VTU, cell data role_id) of the passage; no dependencies besides OCC."""
    from OCC.Core.BRep import BRep_Tool
    from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh
    from OCC.Core.TopAbs import TopAbs_REVERSED
    from OCC.Core.TopLoc import TopLoc_Location
    from OCC.Core.TopoDS import topods
    BRepMesh_IncrementalMesh(solid, deflection, False, 0.2, True)
    P, T, R = [], [], []
    for f, role in zip(faces_of(solid), roles):
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation(topods.Face(f), loc)
        if tri is None:
            continue
        tr, off = loc.Transformation(), len(P)
        for k in range(1, tri.NbNodes() + 1):
            p = tri.Node(k).Transformed(tr)
            P.append((p.X(), p.Y(), p.Z()))
        for k in range(1, tri.NbTriangles() + 1):
            a, b, c = tri.Triangle(k).Get()
            T.append((off + a - 1, off + c - 1, off + b - 1) if f.Orientation() == TopAbs_REVERSED
                     else (off + a - 1, off + b - 1, off + c - 1))
            R.append(ROLES.index(role) if role in ROLES else -1)
    n, m = len(P), len(T)
    ints = lambda a: " ".join(str(int(x)) for x in np.asarray(a).ravel())
    Path(path).write_text(
        '<?xml version="1.0"?>\n<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian">\n'
        f'<UnstructuredGrid><Piece NumberOfPoints="{n}" NumberOfCells="{m}">\n'
        '<Points><DataArray type="Float64" NumberOfComponents="3" format="ascii">\n'
        + " ".join(f"{x:.9g}" for x in np.asarray(P).ravel()) + '\n</DataArray></Points>\n<Cells>\n'
        '<DataArray type="Int64" Name="connectivity" format="ascii">\n' + ints(T) + '\n</DataArray>\n'
        '<DataArray type="Int64" Name="offsets" format="ascii">\n' + ints(3 * (np.arange(m) + 1)) + '\n</DataArray>\n'
        '<DataArray type="UInt8" Name="types" format="ascii">\n' + ints(np.full(m, 5)) + '\n</DataArray>\n</Cells>\n'
        '<CellData Scalars="role_id"><DataArray type="Int32" Name="role_id" format="ascii">\n' + ints(R) +
        '\n</DataArray></CellData>\n</Piece></UnstructuredGrid></VTKFile>\n')


def write_outputs(p: Passage, out: Path, params: dict, per: dict, report: dict):
    from OCC.Core.BRepTools import breptools
    from OCC.Core.STEPControl import STEPControl_AsIs, STEPControl_Writer
    out.mkdir(parents=True, exist_ok=True)
    breptools.Write(p.solid, str(out / "passage.brep"))
    w = STEPControl_Writer()
    w.Transfer(p.solid, STEPControl_AsIs)
    w.Write(str(out / "passage.step"))
    idx: dict = {}
    for i, r in enumerate(p.face_roles):
        idx.setdefault(r, []).append(i)
    (out / "roles.json").write_text(json.dumps({
        "roles": idx, "n_faces": len(p.face_roles), "face_roles": p.face_roles,
        "periodic": {"from": "periodic_a", "to": "periodic_b", "axis_origin": list(p.axis_origin),
                     "axis_dir": list(p.axis_dir), "angle_rad": per["angle_rad"], "angle_deg": per["angle_deg"],
                     "n_blades": p.n_blades},
        "face_index": "TopExp_Explorer(TopAbs_FACE) order of passage.brep"}, indent=1))
    (out / "params.json").write_text(json.dumps(params, indent=1))
    write_vtu(p.solid, p.face_roles, out / "passage_roles.vtu")


def run_passage(adapter, part: str, params: dict, out: Path, gate_dev: float = 1e-3) -> dict:
    """Build, check, write. Always writes report.json; returns it (status 'ok' or the failure class)."""
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rep = {"machine": adapter.name, "part": part, "status": "ok"}
    try:
        p = adapter.build(part, params, out)
        rep["seconds_build"] = round(time.time() - t0, 1)
        rep["valid"] = is_valid(p.solid)
        rep["n_faces"] = len(p.face_roles)
        rep["volume"] = round(volume(p.solid), 8)
        rep["roles"] = {r: p.face_roles.count(r) for r in sorted(set(p.face_roles))}
        per = periodic_check(p.solid, p.face_roles, p.n_blades, p.axis_origin, p.axis_dir)
        rep["periodic"] = {k: (round(v, 9) if isinstance(v, float) else v) for k, v in per.items()}
        rep["n_blades"] = p.n_blades
        rep.update(p.info)
        bad = []
        if not rep["valid"]:
            bad.append("BRepCheck invalid")
        if set(p.face_roles) != set(ROLES):
            bad.append(f"roles {sorted(set(p.face_roles))}")
        bbox_diag = _diag(p.solid)
        if per["max_dev"] > gate_dev * bbox_diag:
            bad.append(f"periodic deviation {per['max_dev']:.3g} > {gate_dev} x diag")
        if abs(per["area_ratio"] - 1) > 1e-3:
            bad.append(f"periodic area ratio {per['area_ratio']:.4f}")
        if "balance" in rep and abs(rep["balance"] - 1) > 1e-3:
            bad.append(f"volume balance {rep['balance']}")
        write_outputs(p, out, params, per, rep)
        if bad:
            rep["status"], rep["detail"] = "invalid", "; ".join(bad)
    except PassageError as ex:
        rep["status"], rep["detail"] = ex.kind, ex.msg[:600]
    except Exception as ex:                                       # noqa: BLE001 - class the failure, keep the log
        import traceback
        rep["status"] = "dtoo" if "condition" in str(ex) or "dtOO" in str(ex) else "error"
        rep["detail"] = f"{type(ex).__name__}: {str(ex)[:600]}"
        rep["traceback"] = traceback.format_exc()[-1500:]
    rep["seconds"] = round(time.time() - t0, 1)
    (out / "report.json").write_text(json.dumps(rep, indent=1))
    return rep


def _diag(shape) -> float:
    from OCC.Core.Bnd import Bnd_Box
    from OCC.Core.BRepBndLib import brepbndlib
    b = Bnd_Box()
    brepbndlib.Add(shape, b)
    x0, y0, z0, x1, y1, z1 = b.Get()
    return math.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2 + (z1 - z0) ** 2)
