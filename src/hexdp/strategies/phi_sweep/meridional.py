"""Closed meridional fluid domain per phi from unconnected wall faces with roles (pythonOCC).

Input: a STEP of faces that do NOT form a closed solid (walls with free edges, a far field, interface discs to
neighbouring components) and roles.json ({"faces": [{"index", "role", "label"}], "axis_dir": [0,0,1], "sector_deg"}).
For every phi the half plane through the (z) axis is cut with all faces. The planar rectangle
r in [0, R], z in [z_min, z_max] of the far field is split by all section curves (planar arrangement, arrangement2d; end points within tol are snapped), and
the fluid region is the piece that lies just inside the far field. Its boundary edges get roles:
  axis (r = 0), inlet (z = z_min of the far field), outlet (z = z_max), otherwise the role (and face index) of the
  nearest CAD face section (wall, far_field, interface).
Holes of the region (free bodies, e.g. rings of a diffuser) are inner loops. Nothing is canada-specific: the roles
decide, the geometry closes the domain (constructed lines only where no CAD face exists: axis, inlet, outlet).

Writes <out>/domain/dom_<phi>.json : {"phi", "phi_cut", "loops": [[{"role", "face", "pts": [[r, z], ...]}, ...]]}
loop 0 = outer boundary (counter-clockwise, fluid on the left), loops 1.. = holes (clockwise).

usage: python -m hexdp.strategies.phi_sweep.meridional --step cad.stp --roles roles.json --out DIR
       [--phi-step 2.5] [--sym-offset 0.25]
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np


def _items(sh, t):
    from OCC.Core.TopExp import TopExp_Explorer
    e = TopExp_Explorer(sh, t); o = []
    while e.More():
        o.append(e.Current()); e.Next()
    return o


def read_faces(step):
    from OCC.Core.STEPControl import STEPControl_Reader
    from OCC.Core.TopAbs import TopAbs_FACE
    from OCC.Core.TopoDS import topods
    if not os.path.isfile(step):                       # OCC segfaults on a missing file
        raise FileNotFoundError(step)
    r = STEPControl_Reader(); r.ReadFile(str(step)); r.TransferRoots()
    return [topods.Face(f) for f in _items(r.OneShape(), TopAbs_FACE)]


def sample_edge(e, ds):
    from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
    from OCC.Core.TopAbs import TopAbs_REVERSED
    from OCC.Core.TopoDS import topods
    a = BRepAdaptor_Curve(topods.Edge(e)); f0, f1 = a.FirstParameter(), a.LastParameter()
    t = np.linspace(f0, f1, 2001)
    P = np.array([a.Value(x).Coord() for x in t])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    n = max(2, int(math.ceil(s[-1] / ds)) + 1)
    u = np.linspace(0, s[-1], n)
    Q = np.c_[[np.interp(u, s, P[:, k]) for k in range(3)]].T
    if e.Orientation() == TopAbs_REVERSED:
        Q = Q[::-1]
    return Q


def plane(deg, size=(0.0, 100.0, -100.0, 100.0)):
    from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCC.Core.gp import gp_Ax3, gp_Dir, gp_Pln, gp_Pnt
    p = math.radians(deg)
    er = np.array([math.cos(p), math.sin(p), 0.0])
    ax = gp_Ax3(gp_Pnt(0, 0, 0), gp_Dir(-math.sin(p), math.cos(p), 0), gp_Dir(*er))
    return gp_Pln(ax), BRepBuilderAPI_MakeFace(gp_Pln(ax), *size).Face(), er


def face_sections(faces, deg, ds=0.01, ds_fine=None, fine=()):
    """per face: list of section polylines in (r, z); faces in ``fine`` are sampled with ds_fine"""
    from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Section
    from OCC.Core.TopAbs import TopAbs_EDGE
    _, pl, er = plane(deg)
    out = []
    for i, F in enumerate(faces):
        sc = BRepAlgoAPI_Section(F, pl); sc.Build()
        h = ds_fine if (ds_fine and i in fine) else ds
        S = []
        for e in _items(sc.Shape(), TopAbs_EDGE):
            Q = sample_edge(e, h); S.append(np.c_[Q @ er, Q[:, 2]])
        out.append(S)
    return out


def fluid_region(faces, roles, deg, tol=5e-4, ds_wall=0.002, ds=0.01, min_piece=0.02):
    """the meridional fluid region at phi = deg: list of loops of {"role", "face", "pts"} (see module doc)"""
    from .arrangement2d import region
    role = [None] * len(faces)
    for d in roles["faces"]:
        role[d["index"]] = d["role"]
    walls = {i for i, r in enumerate(role) if r == "wall"}
    secs = face_sections(faces, deg, ds, ds_wall, walls)
    far = [P for i, S in enumerate(secs) if role[i] == "far_field" for P in S]
    if not far:
        raise RuntimeError(f"phi {deg}: the far field does not cut the half plane")
    Pf = np.vstack(far)
    zmin, zmax = float(Pf[:, 1].min()), float(Pf[:, 1].max())
    R = float(np.vstack([P for S in secs for P in S])[:, 0].max()) * 1.2 + 1.0
    line = lambda a, b, n=200: np.c_[np.linspace(a[0], b[0], n), np.linspace(a[1], b[1], n)]
    polys = [((role[i], i), P) for i, S in enumerate(secs) for P in S if len(P) >= 2]
    polys += [(("axis", -1), line((0, zmin), (0, zmax), 2000)), (("inlet", -1), line((0, zmin), (R, zmin), 1000)),
              (("outlet", -1), line((0, zmax), (R, zmax), 1000))]
    Pl = max(far, key=len); q = Pl[len(Pl) // 2]
    probe = np.array([q[0] - 1e-3 * max(1.0, abs(q[0])), q[1]])
    loops = region(polys, probe, tol)
    out = []
    for L in loops:
        out.append([dict(role=t[0], face=int(t[1]), pts=P) for t, P in L])
    out = merge_same_tag(absorb_short(merge_same_tag(out), min_piece))
    for k, L in enumerate(out):
        a = loop_area(L)
        if (k == 0 and a < 0) or (k > 0 and a > 0):
            raise RuntimeError(f"phi {deg}: loop {k} has the wrong orientation")
    return out


def chain_loop(L, tol=1e-5):
    """orient the sampled edges of one wire head-to-tail"""
    if len(L) == 1:
        return L
    for k in range(len(L)):
        cur = L[k]["pts"]; nxt = L[(k + 1) % len(L)]["pts"]
        dt = min(np.linalg.norm(cur[-1] - nxt[0]), np.linalg.norm(cur[-1] - nxt[-1]))
        dh = min(np.linalg.norm(cur[0] - nxt[0]), np.linalg.norm(cur[0] - nxt[-1]))
        if dh < dt:
            L[k]["pts"] = cur[::-1]
    # snap ends together
    for k in range(len(L)):
        nxt = L[(k + 1) % len(L)]
        if np.linalg.norm(L[k]["pts"][-1] - nxt["pts"][0]) > 1e-3:
            raise RuntimeError("wire edges do not chain")
        L[k]["pts"][-1] = nxt["pts"][0]
    return L


def merge_same_tag(loops):
    """consecutive edges of one CAD face (or one constructed line) become one segment"""
    out = []
    for L in loops:
        if len(L) > 1:
            k0 = next((k for k in range(len(L)) if (L[k]["role"], L[k]["face"]) != (L[k - 1]["role"], L[k - 1]["face"])), None)
            if k0 is not None:
                L = L[k0:] + L[:k0]
        M = []
        for s in L:
            if M and (M[-1]["role"], M[-1]["face"]) == (s["role"], s["face"]):
                M[-1]["pts"] = np.vstack([M[-1]["pts"], s["pts"][1:]])
            else:
                M.append(dict(s))
        out.append(M)
    return out


def absorb_short(loops, min_piece):
    """pieces shorter than min_piece between two pieces of the same role (e.g. two nearly coincident CAD faces that
    cross each other many times) take the tag of the longer neighbour"""
    out = []
    for L in loops:
        n = len(L)
        ln = [float(np.sum(np.linalg.norm(np.diff(s["pts"], axis=0), axis=1))) for s in L]
        L = [dict(s) for s in L]
        for k in sorted(range(n), key=lambda k: ln[k]):
            if ln[k] >= min_piece or n < 3:
                continue
            a, b = L[k - 1], L[(k + 1) % n]
            if a["role"] != L[k]["role"] or b["role"] != L[k]["role"]:
                continue
            src = a if ln[k - 1] >= ln[(k + 1) % n] else b
            L[k]["face"] = src["face"]
        out.append(L)
    return out


def loop_area(L):
    P = np.vstack([s["pts"][:-1] for s in L])
    return 0.5 * np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1])


def phis(step, sector=(0.0, 90.0)):
    n = int(round((sector[1] - sector[0]) / step))
    return [sector[0] + step * i for i in range(n + 1)]


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--step", required=True)
    ap.add_argument("--roles", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--phi-step", type=float, default=2.5)
    ap.add_argument("--sym-offset", type=float, default=0.25,
                    help="deg; the sections at the sector ends are taken this far inside (face seams on the planes)")
    ap.add_argument("--phi", type=float, nargs="*", help="only these phi")
    a = ap.parse_args(argv)
    roles = json.load(open(a.roles))
    sector = roles.get("sector_deg", [0.0, 90.0])
    faces = read_faces(a.step)
    os.makedirs(f"{a.out}/domain", exist_ok=True)
    for deg in (a.phi or phis(a.phi_step, sector)):
        cut = min(max(deg, sector[0] + a.sym_offset), sector[1] - a.sym_offset)
        loops = fluid_region(faces, roles, cut)
        json.dump(dict(phi=deg, phi_cut=cut, loops=[[dict(s, pts=s["pts"].tolist()) for s in L] for L in loops]),
                  open(f"{a.out}/domain/dom_{deg:05.1f}.json", "w"))
        print(f"[meridional] phi {deg}: " + " | ".join(
            " ".join(f"{s['role'][:4]}{s['face'] if s['face'] >= 0 else ''}" for s in L) for L in loops), flush=True)


if __name__ == "__main__":
    main()
