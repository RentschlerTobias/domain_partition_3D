"""The CAD side of top-down blocking (pythonOCC): faces / edges / vertices of a solid with their adjacency,
exact projection of points onto them, sampling of edges, inside test.

Numbering: faces, edges and vertices in the order of a TopExp map of the solid (first occurrence), the same face
order as roles.json files written next to a STEP (hexdp.io.roles_file) and as hexdp.strategies.sweep.section_rz.
"""

from __future__ import annotations

import numpy as np


def read_shape(path):
    """STEP or BREP -> TopoDS_Shape"""
    from OCC.Core.BRep import BRep_Builder
    from OCC.Core.BRepTools import breptools
    from OCC.Core.TopoDS import TopoDS_Shape

    path = str(path)
    if path.lower().endswith((".step", ".stp")):
        from OCC.Core.STEPControl import STEPControl_Reader
        r = STEPControl_Reader()
        if r.ReadFile(path) != 1:
            raise ValueError(f"cannot read STEP {path}")
        r.TransferRoots()
        return r.OneShape()
    s = TopoDS_Shape()
    breptools.Read(s, path, BRep_Builder())
    if s.IsNull():
        raise ValueError(f"cannot read BREP {path}")
    return s


class OccCAD:
    """faces, edges, vertices of a shape; edge_faces[e] = set of faces at edge e; vert_edges[v] = edges at v"""

    def __init__(self, path):
        from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_VERTEX
        from OCC.Core.TopExp import topexp
        from OCC.Core.TopTools import (TopTools_IndexedDataMapOfShapeListOfShape, TopTools_IndexedMapOfShape)

        self.path = str(path)
        self.shape = read_shape(path)
        maps = {}
        for name, kind in (("F", TopAbs_FACE), ("E", TopAbs_EDGE), ("V", TopAbs_VERTEX)):
            m = TopTools_IndexedMapOfShape()
            topexp.MapShapes(self.shape, kind, m)
            maps[name] = m
        self._mF, self._mE, self._mV = maps["F"], maps["E"], maps["V"]
        self.faces = [self._mF.FindKey(i) for i in range(1, self._mF.Size() + 1)]
        self.edges = [self._mE.FindKey(i) for i in range(1, self._mE.Size() + 1)]
        self.verts = [self._mV.FindKey(i) for i in range(1, self._mV.Size() + 1)]
        ef = TopTools_IndexedDataMapOfShapeListOfShape()
        topexp.MapShapesAndAncestors(self.shape, TopAbs_EDGE, TopAbs_FACE, ef)
        self.edge_faces = []
        for e in self.edges:
            lst = ef.FindFromKey(e)
            self.edge_faces.append({self._mF.FindIndex(f) - 1 for f in _iter_list(lst)})
        ve = TopTools_IndexedDataMapOfShapeListOfShape()
        topexp.MapShapesAndAncestors(self.shape, TopAbs_VERTEX, TopAbs_EDGE, ve)
        self.vert_edges = []
        for v in self.verts:
            self.vert_edges.append({self._mE.FindIndex(e) - 1 for e in _iter_list(ve.FindFromKey(v))})
        self.vert_xyz = np.array([_pnt(v) for v in self.verts]) if self.verts else np.zeros((0, 3))
        self._surf, self._curve, self._samples = {}, {}, None

    # ------------------------------------------------------------------ queries
    def degenerated(self, e: int) -> bool:
        from OCC.Core.BRep import BRep_Tool
        from OCC.Core.TopoDS import topods
        return bool(BRep_Tool.Degenerated(topods.Edge(self.edges[e])))

    def edges_between(self, f1: int, f2: int) -> list[int]:
        return [e for e, fs in enumerate(self.edge_faces) if f1 in fs and f2 in fs and not self.degenerated(e)]

    def verts_of_faces(self, fs) -> list[int]:
        """CAD vertices that lie on every face in fs"""
        out = []
        for v, es in enumerate(self.vert_edges):
            on = set().union(*(self.edge_faces[e] for e in es)) if es else set()
            if set(fs) <= on:
                out.append(v)
        return out

    def face_samples(self, n: int = 12):
        """(points, face id) - n x n samples in the uv box of every face, inside the face"""
        if self._samples is None:
            from OCC.Core.BRepAdaptor import BRepAdaptor_Surface
            from OCC.Core.BRepClass import BRepClass_FaceClassifier
            from OCC.Core.TopAbs import TopAbs_IN, TopAbs_ON
            from OCC.Core.TopoDS import topods
            from OCC.Core.gp import gp_Pnt2d
            P, I = [], []
            for fi, f in enumerate(self.faces):
                F = topods.Face(f)
                s = BRepAdaptor_Surface(F)
                u0, u1, v0, v1 = s.FirstUParameter(), s.LastUParameter(), s.FirstVParameter(), s.LastVParameter()
                for u in np.linspace(u0, u1, n):
                    for v in np.linspace(v0, v1, n):
                        if BRepClass_FaceClassifier(F, gp_Pnt2d(u, v), 1e-7).State() in (TopAbs_IN, TopAbs_ON):
                            P.append(s.Value(u, v).Coord()); I.append(fi)
            self._samples = (np.array(P), np.array(I))
        return self._samples

    def nearest_faces(self, Q, cand: int = 3) -> tuple[np.ndarray, np.ndarray]:
        """for each point: the nearest face (exact distance among the faces of the `cand` nearest samples)"""
        from scipy.spatial import cKDTree
        P, I = self.face_samples()
        tree = cKDTree(P)
        Q = np.atleast_2d(np.asarray(Q, float))
        _, j = tree.query(Q, k=min(16, len(P)))
        fid, dist = np.empty(len(Q), int), np.empty(len(Q))
        for n, q in enumerate(Q):
            cands = list(dict.fromkeys(I[j[n]]))[:cand]
            ds = [self.distance_to_face(f, q) for f in cands]
            k = int(np.argmin(ds))
            fid[n], dist[n] = cands[k], ds[k]
        return fid, dist

    def distance_to_face(self, f: int, q) -> float:
        from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
        from OCC.Core.BRepExtrema import BRepExtrema_DistShapeShape
        from OCC.Core.gp import gp_Pnt
        d = BRepExtrema_DistShapeShape(BRepBuilderAPI_MakeVertex(gp_Pnt(*map(float, q))).Vertex(), self.faces[f])
        d.Perform()
        return float(d.Value())

    def project_face(self, f: int, Q) -> np.ndarray:
        """closest points on face f (its underlying surface, uv clamped to the face's uv box)"""
        from OCC.Core.ShapeAnalysis import ShapeAnalysis_Surface
        from OCC.Core.BRep import BRep_Tool
        from OCC.Core.BRepTools import breptools
        from OCC.Core.TopoDS import topods
        from OCC.Core.gp import gp_Pnt
        if f not in self._surf:
            F = topods.Face(self.faces[f])
            self._surf[f] = (ShapeAnalysis_Surface(BRep_Tool.Surface(F)), breptools.UVBounds(F))
        sa, (u0, u1, v0, v1) = self._surf[f]
        out = np.empty((len(Q), 3))
        for n, q in enumerate(np.asarray(Q, float)):
            uv = sa.ValueOfUV(gp_Pnt(*q), 1e-9)
            u, v = min(max(uv.X(), u0), u1), min(max(uv.Y(), v0), v1)
            out[n] = sa.Value(u, v).Coord()
        return out

    def face_uv(self, f: int, Q) -> np.ndarray:
        """surface parameters (u, v) of the closest points on face f (clamped to the face's uv box); on a
        periodic surface the values are unwrapped along Q (each within half a period of the one before)"""
        from OCC.Core.gp import gp_Pnt
        self.project_face(f, Q[:1])                       # fills the surface cache
        sa, (u0, u1, v0, v1) = self._surf[f]
        out = np.empty((len(Q), 2))
        for n, q in enumerate(np.asarray(Q, float)):
            uv = sa.ValueOfUV(gp_Pnt(*q), 1e-9)
            out[n] = uv.X(), uv.Y()
        S = sa.Surface()
        for k, (per, period, lo, hi) in enumerate(((S.IsUPeriodic(), S.UPeriod() if S.IsUPeriodic() else 0, u0, u1),
                                                   (S.IsVPeriodic(), S.VPeriod() if S.IsVPeriodic() else 0, v0, v1))):
            if per:
                d = np.diff(out[:, k])
                out[1:, k] = out[0, k] + np.cumsum(d - period * np.round(d / period))
            else:
                out[:, k] = np.clip(out[:, k], lo, hi)
        return out

    def face_eval(self, f: int, UV) -> np.ndarray:
        """points of face f's surface at the parameters UV (n, 2)"""
        sa = self._surf[f][0]
        return np.array([sa.Value(float(u), float(v)).Coord() for u, v in np.asarray(UV, float)])

    def face_uv_ok(self, f: int, Q, tol: float) -> bool:
        """True when the points Q lie on face f (within tol): their uv are meaningful"""
        P = self.project_face(f, Q)
        return bool(np.all(np.linalg.norm(P - np.asarray(Q, float), axis=1) <= tol))

    def face_normal(self, f: int, q) -> np.ndarray:
        """unit normal of face f at the closest point to q (orientation of the face respected)"""
        from OCC.Core.BRep import BRep_Tool
        from OCC.Core.GeomLProp import GeomLProp_SLProps
        from OCC.Core.TopAbs import TopAbs_REVERSED
        from OCC.Core.TopoDS import topods
        from OCC.Core.gp import gp_Pnt
        self.project_face(f, [q])                         # fills the surface cache
        sa, (u0, u1, v0, v1) = self._surf[f]
        uv = sa.ValueOfUV(gp_Pnt(*map(float, q)), 1e-9)
        u, v = min(max(uv.X(), u0), u1), min(max(uv.Y(), v0), v1)
        F = topods.Face(self.faces[f])
        pr = GeomLProp_SLProps(BRep_Tool.Surface(F), u, v, 1, 1e-9)
        if not pr.IsNormalDefined():
            return np.zeros(3)
        n = np.array(pr.Normal().Coord())
        return -n if F.Orientation() == TopAbs_REVERSED else n

    def candidate_faces(self, Q, k: int = 3) -> list[int]:
        """faces of the k nearest surface samples of each point (cheap pre-selection)"""
        from scipy.spatial import cKDTree
        P, I = self.face_samples()
        if not hasattr(self, "_stree"):
            self._stree = cKDTree(P)
        _, j = self._stree.query(np.atleast_2d(Q), k=min(24, len(P)))
        out = []
        for row in I[j]:
            out += list(dict.fromkeys(row.tolist()))[:k]
        return sorted(set(out))

    def _c(self, e: int):
        if e not in self._curve:
            from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
            from OCC.Core.TopoDS import topods
            c = BRepAdaptor_Curve(topods.Edge(self.edges[e]))
            t = np.linspace(c.FirstParameter(), c.LastParameter(), 2001)
            P = np.array([c.Value(x).Coord() for x in t])
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
            self._curve[e] = (P, s)
        return self._curve[e]

    def curve_param(self, e: int, Q) -> np.ndarray:
        """arc length of the closest point on edge e (dense polyline of the exact curve)"""
        P, s = self._c(e)
        out = []
        for q in np.atleast_2d(np.asarray(Q, float)):
            A, B = P[:-1], P[1:]
            d = B - A
            t = np.clip(((q - A) * d).sum(1) / np.maximum((d * d).sum(1), 1e-300), 0, 1)
            X = A + t[:, None] * d
            k = int(np.argmin(np.linalg.norm(X - q, axis=1)))
            out.append(s[k] + t[k] * (s[k + 1] - s[k]))
        return np.array(out)

    def curve_length(self, e: int) -> tuple[float, bool]:
        """(length, closed) of edge e"""
        P, s = self._c(e)
        return float(s[-1]), bool(np.linalg.norm(P[0] - P[-1]) <= 1e-9 * max(s[-1], 1e-300))

    def curve_points(self, e: int, s_values) -> np.ndarray:
        P, s = self._c(e)
        return np.c_[[np.interp(s_values, s, P[:, k]) for k in range(3)]].T

    def project_edge(self, e: int, Q) -> np.ndarray:
        return self.curve_points(e, self.curve_param(e, Q))

    def half_plane_section(self, deg: float, n: int = 200) -> dict:
        """Section with the half plane through the z axis at angle deg (from +x toward +y): {face id: [(r, z)
        polyline, ...]} - the meridional curves of every face this half plane cuts."""
        import math
        from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
        from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Section
        from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace
        from OCC.Core.TopAbs import TopAbs_EDGE
        from OCC.Core.TopExp import TopExp_Explorer
        from OCC.Core.TopoDS import topods
        from OCC.Core.gp import gp_Ax3, gp_Dir, gp_Pln, gp_Pnt
        p = math.radians(deg)
        er = np.array([math.cos(p), math.sin(p), 0.0])
        lo, hi = self.bbox()
        size = float(np.max(hi - lo))
        rmax = float(np.max(np.abs(np.r_[lo[:2], hi[:2]]))) * 1.5 + size
        ax = gp_Ax3(gp_Pnt(0, 0, 0), gp_Dir(-math.sin(p), math.cos(p), 0), gp_Dir(*er))
        plane = BRepBuilderAPI_MakeFace(gp_Pln(ax), 0.0, rmax, float(lo[2]) - size, float(hi[2]) + size).Face()
        out = {}
        for fi, F in enumerate(self.faces):
            sec = BRepAlgoAPI_Section(F, plane)
            sec.Build()
            ex = TopExp_Explorer(sec.Shape(), TopAbs_EDGE)
            while ex.More():
                c = BRepAdaptor_Curve(topods.Edge(ex.Current()))
                t = np.linspace(c.FirstParameter(), c.LastParameter(), n)
                P = np.array([c.Value(x).Coord() for x in t])
                out.setdefault(fi, []).append(np.c_[P @ er, P[:, 2]])
                ex.Next()
        return out

    def inside(self, Q, tol: float = 1e-7) -> np.ndarray:
        """True where a point is inside the solid (on the boundary counts as inside)"""
        from OCC.Core.BRepClass3d import BRepClass3d_SolidClassifier
        from OCC.Core.TopAbs import TopAbs_IN, TopAbs_ON
        from OCC.Core.gp import gp_Pnt
        out = []
        for q in np.atleast_2d(np.asarray(Q, float)):
            c = BRepClass3d_SolidClassifier(self.shape, gp_Pnt(*map(float, q)), tol)
            out.append(c.State() in (TopAbs_IN, TopAbs_ON))
        return np.array(out)

    def bbox(self):
        from OCC.Core.Bnd import Bnd_Box
        from OCC.Core.BRepBndLib import brepbndlib
        b = Bnd_Box()
        brepbndlib.AddOptimal(self.shape, b, False, False)
        x0, y0, z0, x1, y1, z1 = b.Get()
        return np.array([x0, y0, z0]), np.array([x1, y1, z1])


def _iter_list(lst):
    from OCC.Core.TopTools import TopTools_ListIteratorOfListOfShape
    it = TopTools_ListIteratorOfListOfShape(lst)
    while it.More():
        yield it.Value()
        it.Next()


def _pnt(v):
    from OCC.Core.BRep import BRep_Tool
    from OCC.Core.TopoDS import topods
    return np.array(BRep_Tool.Pnt(topods.Vertex(v)).Coord())
