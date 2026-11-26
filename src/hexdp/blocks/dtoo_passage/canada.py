"""Adapter canada (kinetic turbine, dtOO machine ``canada`` state E1_12685): STEP route.

dtOO's ``gv_writeStep`` / ``ru_writeStep`` plugins write the passage surfaces as STEP faces (no mesh blocks are
created); a Boolean volume maker (BOPAlgo_MakerVolume, fuzzy 1e-4) turns the picked faces into the passage cell and
the Boolean history gives every face its role.

Parameter file: flat {constValue label: value} (e.g. cV_gv_ratio_0.5), applied after loading the state. The case is
read from $HEXDP_CANADA_CASE (default /opt/stack/cases/canada/case) and copied; nothing is written there.

Which STEP faces are the passage surfaces and their roles are the only canada-specific facts (STEP_FACES).
"""

from __future__ import annotations

import os
import shutil
import time
from pathlib import Path

from .core import ROLES, Passage, PassageError, classify_faces, faces_of, pick_passage, solids_of

name = "canada"
STATE = "E1_12685"
CASE = os.environ.get("HEXDP_CANADA_CASE", "/opt/stack/cases/canada/case")
COPY = ("machine.xml", "machineSave.xml", "init.xml", f"{STATE}.xml", "xml", "geo")
ROLE_ORDER = ("blade", "periodic_a", "periodic_b", "hub", "shroud", "inlet", "outlet")
# STEP face index -> role (order of ROLE_ORDER). gv: faces 0-6; ru: the plain blade is face 0, the rest 5-10
# (faces 1-4 are the blade's tip / fillet variants that the passage does not use).
STEP_FACES = {"gv": (0, 1, 2, 3, 4, 5, 6), "ru": (0, 5, 6, 7, 8, 9, 10)}
FUZZY = 1e-4


def _build_step(part: str, params: dict, wd: Path) -> tuple:
    from dtOOPythonSWIG import (baseContainer, dtXmlParser, labeledVectorHandlingAnalyticFunction,
                                labeledVectorHandlingAnalyticGeometry, labeledVectorHandlingBoundedVolume,
                                labeledVectorHandlingConstValue, labeledVectorHandlingDtCase,
                                labeledVectorHandlingDtPlugin, logMe)
    cwd = os.getcwd()
    os.chdir(wd)
    try:
        logMe.initLog("build.log")
        parser = dtXmlParser.init("machine.xml", "machineSave.xml").reference()
        parser.parse()
        cV = labeledVectorHandlingConstValue()
        parser.createConstValue(cV)
        parser.loadStateToConst(STATE, cV)
        for k, v in params.items():
            cV.get(k).setValue(float(v))
        bC, aF, aG = baseContainer(), labeledVectorHandlingAnalyticFunction(), labeledVectorHandlingAnalyticGeometry()
        bV, dC, dP = labeledVectorHandlingBoundedVolume(), labeledVectorHandlingDtCase(), labeledVectorHandlingDtPlugin()
        parser.createAnalyticFunction(bC, cV, aF)
        parser.createAnalyticGeometry(bC, cV, aF, aG)
        parser.createPlugin(bC, cV, aF, aG, bV, dC, dP)           # no createBoundedVolume: geometry only
        dP.get(f"{part}_writeStep").apply()
        return wd, int(round(cV.get(f"cV_{part}_nBlades").getValue()))
    finally:
        os.chdir(cwd)


def build(part: str, params: dict, out: Path) -> Passage:
    if part not in STEP_FACES:
        raise PassageError("error", f"part must be one of {sorted(STEP_FACES)}")
    case = Path(CASE)
    if not (case / "machine.xml").exists():
        raise PassageError("error", f"canada case not found: {case} (set HEXDP_CANADA_CASE)")
    try:
        import dtOOPythonSWIG  # noqa: F401
    except ImportError as ex:
        raise PassageError("dtoo", f"dtOO not importable: {ex}")
    wd = Path(out) / "dtoo_work"
    wd.mkdir(parents=True, exist_ok=True)
    for f in COPY:
        src = case / f
        if src.is_dir():
            shutil.copytree(src, wd / f, dirs_exist_ok=True)
        else:
            shutil.copy(src, wd / f)
    t0 = time.time()
    try:
        _, nB = _build_step(part, params, wd)
    except Exception as ex:
        lines = str(ex).splitlines()
        msg = " | ".join(x.strip() for x in lines if any(k in x for k in ("condition", "line '", "file '", "[ ")))
        raise PassageError("dtoo", (msg or f"{type(ex).__name__}: {ex}")[:500])
    t_geo = time.time() - t0
    steps = sorted(wd.glob(f"*_{part}.stp"))
    if not steps:
        raise PassageError("dtoo", f"{part}_writeStep wrote no STEP file")
    from OCC.Core.BOPAlgo import BOPAlgo_MakerVolume
    from OCC.Core.STEPControl import STEPControl_Reader
    from OCC.Core.TopTools import TopTools_ListOfShape
    r = STEPControl_Reader()
    r.ReadFile(str(steps[0]))
    r.TransferRoots()
    fl = faces_of(r.OneShape())
    pick = STEP_FACES[part]
    if len(fl) <= max(pick):
        raise PassageError("dtoo", f"STEP has {len(fl)} faces, expected > {max(pick)}")
    inputs = [(fl[i], role) for i, role in zip(pick, ROLE_ORDER)]
    args = TopTools_ListOfShape()
    for f, _ in inputs:
        args.Append(f)
    mv = BOPAlgo_MakerVolume()
    mv.SetArguments(args)
    mv.SetRunParallel(False)
    mv.SetIntersect(True)
    mv.SetFuzzyValue(FUZZY)
    mv.Perform()
    if mv.HasErrors():
        raise PassageError("occ", "BOPAlgo_MakerVolume reported errors")
    cells = solids_of(mv.Shape())
    best, roles, tallies = pick_passage(cells, lambda c: classify_faces(c, inputs, lambda f: list(mv.Modified(f))),
                                        ROLES)
    return Passage(best, roles, nB, info={"step_file": steps[0].name, "step_faces": len(fl), "cells": tallies,
                                          "seconds_geometry": round(t_geo, 1)})
