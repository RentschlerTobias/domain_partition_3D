"""Adapter radMeridional (dtOO demo ``radMeridional``): geometry only, no dtOO mesh blocks.

Per blade row hub / shroud / inlet / outlet are surfaces over the channel's conformal map, periodic_a is the blade
mean plane shifted by half a pitch (C1 tanh continuation to inlet / outlet), periodic_b = periodic_a rotated by
-360/nBlades about z, the blade is the dtOO blade surface; the box is sewn and split by the blade
(BRepAlgoAPI_Splitter) and the passage is the cell with all seven roles. Gate: Pappus ring volume balance
(box + blade) * nBlades / ring == 1 within 1e-3.

Parameter file: {"configMeas": {...}, "configMeridional": {...}, "configGuideVane": {...}, "configRunner": {...}}
(each overrides keys of the demo configuration; ``{}`` = default machine).
"""

from __future__ import annotations

import importlib
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

from .core import ROLES, Passage, PassageError, classify_faces, is_valid, pick_passage, solids_of, volume

name = "radmer"
PARTS = {"gv": "configGuideVane", "ru": "configRunner"}
DEMO = os.environ.get("HEXDP_DTOO_RADMERIDIONAL", "/opt/stack/ext/dtOO/demo/radMeridional")
CONFIG = "ConfigOptimization"
# (fit, sew tol, uniform share of the blade along-parameter grid, see along_params); approx fits last: OCC hangs on
# some of them (the geometry stage has a time limit)
RETRIES = (("interp", 1e-4, 0.6), ("interp", 1e-4, 0.8), ("interp", 1e-5, 0.6), ("interp", 1e-4, 0.4),
           ("interp", 1e-3, 0.6), ("approx", 1e-4, 0.6), ("approx", 1e-5, 0.6))


def _imports():
    from hexdp.blocks import dtoo_radmeridional as M
    sys.path.insert(0, DEMO)
    M.import_builders()
    import dtOOPythonSWIG as dtOO
    return dtOO, importlib.import_module(CONFIG), importlib.import_module("radMeridional")


def blade(g, cfg, dtOO):
    """Geometry part of radMeridional.createBlade: meanplane, thickness, discreteAddNormal, conformal map
    uVw_phirMs. Returns {label_meanplane / label_blade: (uvw map, xyz geometry)}."""
    from dtOOPythonApp.builder import (analyticSurface_threePointMeanplaneFromRatio,
                                       scaOneD_scaCurve2dOneDPointConstruct,
                                       vec3dSurfaceTwoD_fivePointsBSplineThicknessDistribution)
    lab = cfg["label"]
    S = scaOneD_scaCurve2dOneDPointConstruct
    fl = g.fillInputList
    assert "adjustRadius" in cfg, "only the conformal-map variant (adjustRadius) is implemented"
    tE = any(u == 1.0 for u in cfg["u_te"])
    g.aG.push_back(g.radMeridionalContour.getRegChannel(cfg["regChannel"], 1) << "xyz_" + lab + "_channel")
    g.container = analyticSurface_threePointMeanplaneFromRatio(
        lab + "_meanplane", cfg["spanwiseCuts_mp"],
        alphaOne=S(*fl(cfg["alpha_1"]))(), alphaTwo=S(*fl(cfg["alpha_2"]))(), ratioX=S(*fl(cfg["ratioX"]))(),
        deltaY=S(*fl(cfg["deltaY"]))(), offX=S(*fl(cfg["offX"]))(), offY=S(*fl(cfg["offY"]))()).buildExtract(g.container)
    g.container = vec3dSurfaceTwoD_fivePointsBSplineThicknessDistribution(
        lab + "_thicknessDistribution", cfg["spanwiseCuts_td"],
        tLe=S(*fl(cfg["t_le"]))(), uLe=S(*fl(cfg["u_le"]))(), tMid=S(*fl(cfg["t_mid"]))(), uMid=S(*fl(cfg["u_mid"]))(),
        tTe=S(*fl(cfg["t_te"]))(), uTe=S(*fl(cfg["u_te"]))(), d=1).buildExtract(g.container)
    dAdd = dtOO.discreteAddNormal()
    js = dtOO.jsonPrimitive('{"option" : [{"name" : "debug", "value" : "false"}]}') \
        .appendAnalyticFunction("_tt", g.aF[lab + "_thicknessDistribution"]).appendInt("_nU", 61).appendInt("_nV", 41) \
        .appendInt("_order", 3).appendDtVector3("_nf", dtOO.dtVector3(0, 0, 1))
    if tE:
        js.appendBool("_closeU", True)
        js.appendReal("_closeSmooth", 1.0)
    dAdd.jInit(js, None, None, g.aF, None)
    b = dAdd.applyAnalyticFunction(g.aF[lab + "_meanplane"])
    b.setLabel(lab + "_blade")
    g.aF.push_back(b.clone())
    conMap = dtOO.uVw_phirMs()
    conMap.jInit(dtOO.jsonPrimitive().appendStr("label", "uVw_phirMs").appendInt("_nV", 31).appendInt("_nW", 11)
                 .appendBool("_adjustRadius", cfg["adjustRadius"])
                 .appendAnalyticGeometry("_rM2d", g.aG.get("xyz_" + lab + "_channel")), None, None, None, g.aG)
    out = {}
    for ii in (lab + "_meanplane", lab + "_blade"):
        uvw = dtOO.vec3dTwoD.MustConstDownCast(conMap.applyAnalyticFunction(g.aF[ii].clone()))
        ag = dtOO.vec3dTwoDInMap3dTo3d(uvw, dtOO.map3dTo3d.ConstDownCast(g.aG["xyz_" + lab + "_channel"]))
        ag.setLabel("xyz_" + ii)
        g.aG.push_back(ag.clone())
        out[ii] = (uvw.clone(), ag.clone())
    return out


def along_params(bl, n=None, n_dense=4001, spans=(0.0, 0.5, 1.0), uniform=None):
    """Along-parameter values for the blade fit grid: equidistributed in arc length + turning angle of the blade
    sections (max over a few span positions). Uniform parameter steps undersample a closed, pointed edge (dtOO
    closeU: the loop turns by ~180 deg within ~1 % of the parameter), the interpolating B-spline then oscillates
    there and the blade surface gets a wavy, hooked TE (2026-11-27, radMer runner shroud). ``uniform``: share of
    uniform parameter steps mixed in (a minimum spacing: grids clustered too hard at the tip gave BRepCheck-invalid
    passages after the split, 3 of 6 runners at 0.0, 0 of 6 at 0.6)."""
    n = int(n or 161)
    uniform = 0.6 if uniform is None else float(uniform)
    S = np.linspace(0.0, 1.0, n_dense)
    w = np.zeros(n_dense - 1)
    for t in spans:
        X = np.array([[(p := bl.getPointPercent(float(s), float(t))).x(), p.y(), p.z()] for s in S])
        d = np.diff(X, axis=0)
        ds = np.linalg.norm(d, axis=1)
        u = d / np.maximum(ds, 1e-300)[:, None]
        turn = np.r_[0.0, np.arccos(np.clip((u[1:] * u[:-1]).sum(1), -1, 1))]
        w = np.maximum(w, ds / max(ds.sum(), 1e-300) + turn / max(turn.sum(), 1e-300))
    w = (1 - uniform) * w / w.sum() + uniform / len(w)      # share of uniform parameter steps (min spacing)
    c = np.r_[0.0, np.cumsum(w)]
    out = np.interp(np.linspace(0, c[-1], n), c, S)
    out[0], out[-1] = 0.0, 1.0
    return out


def _face_from_grid(G, fit):
    from OCC.Core.Approx import Approx_ChordLength  # noqa: F401
    from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCC.Core.GeomAbs import GeomAbs_C2
    from OCC.Core.GeomAPI import GeomAPI_PointsToBSplineSurface
    from OCC.Core.TColgp import TColgp_Array2OfPnt
    a = TColgp_Array2OfPnt(1, len(G), 1, len(G[0]))
    for i, row in enumerate(G):
        for j, p in enumerate(row):
            a.SetValue(i + 1, j + 1, p)
    if fit == "interp":
        api = GeomAPI_PointsToBSplineSurface()
        api.Interpolate(a)                  # the approximations oscillate on ru grids
        s = api.Surface()
    else:
        s = GeomAPI_PointsToBSplineSurface(a, 3, 8, GeomAbs_C2, 1e-6).Surface()
    return BRepBuilderAPI_MakeFace(s, 1e-7).Face()


def _extend(G, k_cols):
    def ext(a, b, k):
        return type(a)(a.X() + k * (a.X() - b.X()), a.Y() + k * (a.Y() - b.Y()), a.Z() + k * (a.Z() - b.Z()))
    return [[ext(r[0], r[1], k_cols)] + r + [ext(r[-1], r[-2], k_cols)] for r in G]


def _passage(g, cfg, dtOO, fit, sew_tol, fuzzy=1e-4, uniform=0.6):
    from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Splitter
    from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeSolid, BRepBuilderAPI_Sewing, BRepBuilderAPI_Transform
    from OCC.Core.gp import gp_Ax1, gp_Dir, gp_Pnt, gp_Trsf
    from OCC.Core.TopAbs import TopAbs_SHELL
    from OCC.Core.TopExp import TopExp_Explorer
    from OCC.Core.TopoDS import topods
    from OCC.Core.TopTools import TopTools_ListOfShape
    Z = gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1))
    pt = lambda p: gp_Pnt(p.x(), p.y(), p.z())      # noqa: E731
    lab, nB = cfg["label"], int(cfg["nBlades"])
    o = blade(g, cfg, dtOO)
    ch = dtOO.map3dTo3d.ConstDownCast(g.aG["xyz_" + lab + "_channel"])
    mp_uvw, _ = o[lab + "_meanplane"]
    _, bl = o[lab + "_blade"]
    v0, v1 = ch.getVMin(), ch.getVMax()
    half = 0.5 * (ch.getUMax() - ch.getUMin()) / nB
    T = np.linspace(0, 1, 21)
    SS = np.linspace(0, 1, 201)
    V = np.linspace(v0, v1, 101)

    def u_of_v(v, q):
        """u along the periodic line: the meanplane inside its v range, outside a C1 continuation that leaves with
        the meanplane's slope and levels off (tanh, decay length 1/3 of the gap to the inlet / outlet)."""
        vl, vt = q[0, 1], q[-1, 1]
        if vl <= v <= vt:
            return float(np.interp(v, q[:, 1], q[:, 0]))
        k = 8
        if v < vl:
            sl = (q[k, 0] - q[0, 0]) / (q[k, 1] - q[0, 1])
            L = max((vl - v0) / 3, 1e-9)
            return float(q[0, 0] + sl * L * np.tanh((v - vl) / L))
        sl = (q[-1, 0] - q[-1 - k, 0]) / (q[-1, 1] - q[-1 - k, 1])
        L = max((v1 - vt) / 3, 1e-9)
        return float(q[-1, 0] + sl * L * np.tanh((v - vt) / L))

    fq, wdev = [], 0.0
    for t in T:
        q = np.array([[(p := mp_uvw.YdtPoint3Percent(s_, t)).x(), p.y(), p.z()] for s_ in SS])
        if q[-1, 1] < q[0, 1]:
            q = q[::-1]
        wdev = max(wdev, float(np.ptp(q[:, 2])))
        fq.append(q)
    fa = lambda v, j: u_of_v(v, fq[j]) + half                       # noqa: E731
    fw = lambda v, j: float(np.interp(v, fq[j][:, 1], fq[j][:, 2]))   # noqa: E731
    P = lambda u, v, w: pt(ch.getPoint(u, v, w))                    # noqa: E731
    G = [[P(fa(v, j), float(v), fw(v, j)) for v in V] for j in range(len(T))]
    per_a = [_face_from_grid([list(r) for r in zip(*G)], fit)]

    def rz(v, w):
        p = ch.getPoint(0.0, v, w)
        return float(np.hypot(p.x(), p.y())), p.z()
    Vf, Wf = np.linspace(v0, v1, 801), np.linspace(ch.getWMin(), ch.getWMax(), 201)
    loop = [rz(v, ch.getWMin()) for v in Vf] + [rz(v1, w) for w in Wf] + [rz(v, ch.getWMax()) for v in Vf[::-1]] \
        + [rz(v0, w) for w in Wf[::-1]]
    R, Zc = np.array(loop).T
    R2, Z2 = np.roll(R, -1), np.roll(Zc, -1)
    ring = abs(2 * np.pi * np.sum((R + R2) * (R * Z2 - R2 * Zc)) / 6)
    A_ = np.linspace(0, 1, 21)
    pitch = (ch.getUMax() - ch.getUMin()) / nB
    mk = lambda f: _face_from_grid(f, fit)                          # noqa: E731
    walls = {
        "hub": mk([[P(fa(v, 0) - a_ * pitch, v, fw(v, 0)) for a_ in A_] for v in V]),
        "shroud": mk([[P(fa(v, -1) - a_ * pitch, v, fw(v, -1)) for a_ in A_] for v in V]),
        "inlet": mk([[P(fa(v0, j) - a_ * pitch, v0, fw(v0, j)) for a_ in A_] for j in range(len(T))]),
        "outlet": mk([[P(fa(v1, j) - a_ * pitch, v1, fw(v1, j)) for a_ in A_] for j in range(len(T))])}
    rot = gp_Trsf()
    rot.SetRotation(Z, -2 * math.pi / nB)
    per_b = [BRepBuilderAPI_Transform(f, rot, True).Shape() for f in per_a]
    blade_f = _face_from_grid(_extend([[pt(bl.getPointPercent(s, t)) for t in T] for s in along_params(bl, uniform=uniform)],
                                      0.4), fit)    # crosses hub and shroud: the splitter cuts it
    box = [(f, r) for r, f in walls.items()] + [(f, "periodic_a") for f in per_a] + [(f, "periodic_b") for f in per_b]
    sew = BRepBuilderAPI_Sewing(sew_tol)
    for f, _ in box:
        sew.Add(f)
    sew.Perform()
    ex = TopExp_Explorer(sew.SewedShape(), TopAbs_SHELL)
    if not ex.More():
        raise PassageError("occ", "sewing produced no shell")
    solid = BRepBuilderAPI_MakeSolid(topods.Shell(ex.Current())).Solid()
    box_volume = volume(solid)
    sp = BRepAlgoAPI_Splitter()
    a1, t1 = TopTools_ListOfShape(), TopTools_ListOfShape()
    a1.Append(solid)
    t1.Append(blade_f)
    sp.SetArguments(a1)
    sp.SetTools(t1)
    sp.SetFuzzyValue(fuzzy)
    sp.SetRunParallel(False)
    sp.Build()
    if sp.HasErrors():
        raise PassageError("occ", "Splitter reported errors")

    def modified(f):
        out = []
        m = sew.Modified(f)
        for c in ([m] if not m.IsNull() else []) + [f]:
            out += [c] + [x for x in sp.Modified(c)]
        return out
    inputs = box + [(blade_f, "blade")]
    cells = solids_of(sp.Shape())
    best, roles, tallies = pick_passage(cells, lambda c: classify_faces(c, inputs, modified), ROLES)
    # the other cells (blade solid cut off by hub / shroud) close the volume balance with the ring volume
    other = sum(volume(c) for c in cells if not c.IsSame(best))
    v = volume(best)
    info = {"ring_pappus": round(float(ring), 6), "passage_volume": round(v, 6), "balance":
            round((v + other) * nB / ring, 5), "box_volume": round(box_volume, 6), "cells": tallies,
            "meanplane_w_spread": round(wdev, 6)}
    return Passage(best, roles, nB, info=info)


def build(part: str, params: dict, out: Path) -> Passage:
    if part not in PARTS:
        raise PassageError("error", f"part must be one of {sorted(PARTS)}")
    try:
        dtOO, CO, radMeridional = _imports()
    except ImportError as ex:
        raise PassageError("dtoo", f"dtOO not importable: {ex}")
    meas, mer, gv, ru, lay = CO.Config().getConfig()
    secs = {"configMeas": meas, "configMeridional": mer, "configGuideVane": gv, "configRunner": ru}
    for k, d in secs.items():
        unknown = set(params.get(k, {})) - set(d)
        if unknown:
            raise PassageError("error", f"{k}: unknown keys {sorted(unknown)}")
        d.update(params.get(k, {}))
    cfg = secs[PARTS[part]]
    cwd = os.getcwd()
    wd = Path(out) / "dtoo_work"
    wd.mkdir(parents=True, exist_ok=True)
    os.chdir(wd)                                    # dtOO writes build.log into the cwd
    try:
        t0 = time.time()
        try:
            tries = []
            last = None
            for fit, st, un in RETRIES:
                try:
                    g = radMeridional.radMeridional()           # fresh dtOO containers per attempt (0.3 s)
                    g.createMeridional(mer, *CO.ConfigOptimization(meas).getCurves())
                    p = _passage(g, cfg, dtOO, fit, st, uniform=un)
                except PassageError as ex:
                    print(f"radmer try fit={fit} sew_tol={st} uniform={un}: {ex}", flush=True)
                    tries.append([fit, st, un, ex.kind])
                    last = ex
                    continue
                ok = abs(p.info["balance"] - 1) < 1e-3 and is_valid(p.solid)
                tries.append([fit, st, un, ok, p.info["balance"]])
                print(f"radmer try fit={fit} sew_tol={st} uniform={un}: ok={ok} balance={p.info['balance']} "
                      f"t={time.time() - t0:.1f}s", flush=True)
                if ok:
                    p.info["tries"] = tries
                    p.info["seconds_geometry"] = round(time.time() - t0, 1)
                    return p
                last = p
            if isinstance(last, Passage):
                last.info["tries"] = tries
                return last
            raise last
        except PassageError:
            raise
        except Exception as ex:                     # dtOO failures arrive as exceptions with 'condition' texts
            lines = str(ex).splitlines()
            msg = " | ".join(x.strip() for x in lines if any(k in x for k in ("condition", "line '", "file '", "[ ")))
            raise PassageError("dtoo", (msg or f"{type(ex).__name__}: {ex}")[:500])
    finally:
        os.chdir(cwd)
        for f in wd.glob("*_debug.msh"):
            f.unlink()
