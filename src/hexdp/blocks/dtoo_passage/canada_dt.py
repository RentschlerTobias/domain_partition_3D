"""Adapter canada, draft tube (diffuser + bypass around it): dtOO geometry -> wall STEP + face roles.

dtOO's ``cad_writeStep`` plugin writes the draft-tube surfaces (thin diffuser walls with their bevels, mantle, hub
chain, far field and the two interface discs to the guide vane / runner) as unconnected STEP faces. They are NOT a
closed solid: the generic stage ``hexdp.blocks.meridional`` closes the fluid domain per meridional half plane from
these faces and their roles.

The only canada-specific facts are the face order of ``cad_writeStep`` (CAD_FACES) and the role of every label.
Roles (generic): ``wall``, ``far_field``, ``interface`` (a disc shared with another component; the region behind it
is not part of this domain). Constructed later from the far field: ``inlet`` / ``outlet`` lines at its axial ends,
``axis``, ``symmetry_a`` / ``symmetry_b`` at the sector ends.

usage: python -m hexdp.blocks.dtoo_passage.canada_dt params.json OUTDIR
       (needs /opt/venv-dtoo, LD_LIBRARY_PATH=/dtOO-install/lib)
writes OUTDIR/cad_blk.stp, OUTDIR/roles.json, OUTDIR/params.json, OUTDIR/report.json
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path

from .canada import CASE, COPY, STATE
from .core import PassageError, faces_of

# cad_writeStep labels in STEP face order (aS_ingvrudtout_inlet / _outlet of the plugin list write no face)
CAD_FACES = (
    ("aS_skinCorpus_dtIn", "wall"), ("aS_skinCorpus_dt2In", "wall"), ("aS_skinCorpus_dt3In", "wall"),
    ("aS_skinCorpus_dtOut", "wall"), ("aS_skinCorpus_dt2Out", "wall"), ("aS_skinCorpus_dt3Out", "wall"),
    ("aS_bevelFront_dt2", "wall"), ("aS_bevelBack_dt2", "wall"), ("aS_bevelBack_dt", "wall"),
    ("aS_bevelFront_dt3", "wall"), ("aS_bevelBack_dt3", "wall"),
    ("aS_gv_ru_shroudOut", "wall"), ("aS_shroud_tip", "wall"), ("aS_gv_hub_bulb", "wall"),
    ("aS_dt_hub_0", "wall"), ("aS_dt_hub_1", "wall"), ("aS_dt_hubEnd", "wall"),
    ("aS_skinCorpus_farMid", "far_field"),
    ("aS_gv_inlet_full", "interface"), ("aS_ru_outlet_full", "interface"),
)


def build(params: dict, out: Path) -> dict:
    out = Path(out)
    case = Path(CASE)
    if not (case / "machine.xml").exists():
        raise PassageError("error", f"canada case not found: {case} (set HEXDP_CANADA_CASE)")
    wd = out / "dtoo_work"
    wd.mkdir(parents=True, exist_ok=True)
    for f in COPY:
        src = case / f
        if src.is_dir():
            shutil.copytree(src, wd / f, dirs_exist_ok=True)
        else:
            shutil.copy(src, wd / f)
    from dtOOPythonSWIG import (baseContainer, dtXmlParser, labeledVectorHandlingAnalyticFunction,
                                labeledVectorHandlingAnalyticGeometry, labeledVectorHandlingBoundedVolume,
                                labeledVectorHandlingConstValue, labeledVectorHandlingDtCase,
                                labeledVectorHandlingDtPlugin, logMe)
    t0 = time.time()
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
        parser.createPlugin(bC, cV, aF, aG, bV, dC, dP)
        dP.get("cad_writeStep").apply()
    except Exception as ex:
        lines = str(ex).splitlines()
        msg = " | ".join(x.strip() for x in lines if any(k in x for k in ("condition", "line '", "file '", "[ ")))
        raise PassageError("dtoo", (msg or f"{type(ex).__name__}: {ex}")[:500])
    finally:
        os.chdir(cwd)
    t_geo = time.time() - t0
    step = wd / "cad_blk.stp"
    if not step.exists():
        raise PassageError("dtoo", "cad_writeStep wrote no STEP file")
    from OCC.Core.STEPControl import STEPControl_Reader
    r = STEPControl_Reader()
    r.ReadFile(str(step))
    r.TransferRoots()
    nf = len(faces_of(r.OneShape()))
    if nf != len(CAD_FACES):
        raise PassageError("invalid", f"cad_blk.stp has {nf} faces, expected {len(CAD_FACES)}")
    shutil.copy(step, out / "cad_blk.stp")
    roles = {"faces": [{"index": i, "label": lab, "role": role} for i, (lab, role) in enumerate(CAD_FACES)],
             "axis_origin": [0.0, 0.0, 0.0], "axis_dir": [0.0, 0.0, 1.0], "sector_deg": [0.0, 90.0]}
    json.dump(roles, open(out / "roles.json", "w"), indent=1)
    json.dump(params, open(out / "params.json", "w"), indent=1)
    rep = {"ok": True, "seconds_geometry": round(t_geo, 1), "faces": nf}
    json.dump(rep, open(out / "report.json", "w"), indent=1)
    return rep


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2:
        print(__doc__)
        return 2
    params = json.load(open(argv[0]))
    out = Path(argv[1])
    out.mkdir(parents=True, exist_ok=True)
    try:
        rep = build(params, out)
    except PassageError as ex:
        rep = {"ok": False, "kind": ex.kind, "error": ex.msg}
        json.dump(rep, open(out / "report.json", "w"), indent=1)
    print(json.dumps(rep), flush=True)
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
