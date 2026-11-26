"""dtOO stage of the building block ``dtoo_rotor`` (dtOO environment): build a dtOO machine for a parameter file and sample the
blade and fillet surfaces into rotor.npz (see build.py for the format).

    python -m hexdp.blocks.dtoo_rotor PARAMS.json --case /dtOO/demo/tistos --out rotor.npz

The machine template is copied to <out dir>/dtoo_case (dtOO reads and writes relative to it). The defaults are
the names of the tistos machine: the blade + fillet surfaces are the inner faces (v = 0) of the volumes
PREFIX{Blade,Rounding}_meshBlock_closed_{patch}_rot, the patches in cyclic order around the blade; the number of
blades and the hub length come from constants of the machine.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np


def build(case_dir: Path, params: dict, adjust_plugin: str | None, state: str = "templateState",
          geometry_only: bool = False):
    from dtOOPythonSWIG import (baseContainer, dtXmlParser, labeledVectorHandlingAnalyticFunction,
                                labeledVectorHandlingAnalyticGeometry, labeledVectorHandlingBoundedVolume,
                                labeledVectorHandlingConstValue, labeledVectorHandlingDtCase,
                                labeledVectorHandlingDtPlugin, logMe)
    os.chdir(case_dir)
    logMe.initLog("build.log")
    parser = dtXmlParser.init("machine.xml", "machineSave.xml").reference()
    parser.parse()
    cV = labeledVectorHandlingConstValue()
    parser.createConstValue(cV)
    parser.loadStateToConst(state, cV)
    for k, v in params.items():
        cV.get(k).setValue(float(v))

    def once():
        bC, aF, aG = baseContainer(), labeledVectorHandlingAnalyticFunction(), labeledVectorHandlingAnalyticGeometry()
        bV, dC, dP = labeledVectorHandlingBoundedVolume(), labeledVectorHandlingDtCase(), labeledVectorHandlingDtPlugin()
        parser.createAnalyticFunction(bC, cV, aF)
        parser.createAnalyticGeometry(bC, cV, aF, aG)
        if not geometry_only:
            parser.createBoundedVolume(bC, cV, aF, aG, bV)
        parser.createPlugin(bC, cV, aF, aG, bV, dC, dP)
        return cV, aG, dP
    cV, aG, dP = once()
    if adjust_plugin:
        dP.get(adjust_plugin).apply()
        cV, aG, dP = once()
    return cV, aG


def load_machine(name: str) -> dict:
    """Machine adapter: a JSON file (hexdp/blocks/machines/NAME.json, or a path) with the dtOO case, state, constants
    and the surface patches (labels, parameter ranges, orientation) of a machine whose blade and fillet are analytic
    surfaces of the geometry (no meshing volumes)."""
    f = Path(name)
    if not f.exists():
        f = Path(__file__).parent / "machines" / f"{name}.json"
    spec = json.loads(f.read_text())
    if spec.get("case_env") and os.environ.get(spec["case_env"]):
        spec["case"] = os.environ[spec["case_env"]]
    return spec


def sample_patch(aG, p: dict, nu: int, nw: int) -> np.ndarray:
    """Patch (nu, nw, 3): u along the patch (in cyclic order around the section), w outward, from a dtOO surface
    (map2dTo3d) with parameter range p['u'] along u (default 0..1), optional swap / flip_along."""
    from dtOOPythonSWIG import map2dTo3d
    m = map2dTo3d.MustDownCast(aG.get(p["label"]))
    a0, a1 = p.get("u", (0.0, 1.0))
    A = np.linspace(a0, a1, nu)
    if p.get("flip_along"):
        A = A[::-1]
    W = np.linspace(0, 1, nw)
    X = np.empty((nu, nw, 3))
    for i, a in enumerate(A):
        for j, w in enumerate(W):
            q = m.getPointPercent(w, a) if p.get("swap") else m.getPointPercent(a, w)
            X[i, j] = (q.x(), q.y(), q.z())
    return X


def check_chain(stages: list, r_hub: float, tol: float = 1e-4):
    """The sampled patches must form a closed loop at the root (on the hub), continue stage by stage and share the
    outer edges with the next stage's roots: raise on a wrong orientation instead of building a bad blocking."""
    for k, st in enumerate(stages):
        for i, P in enumerate(st):
            Q = st[(i + 1) % len(st)]
            if np.linalg.norm(P[-1, 0] - Q[0, 0]) > tol:
                raise ValueError(f"stage {k}: patch {i} does not end where patch {(i + 1) % len(st)} starts "
                                 f"({np.linalg.norm(P[-1, 0] - Q[0, 0]):.2e})")
        if k + 1 < len(stages):
            for i, (P, Q) in enumerate(zip(st, stages[k + 1])):
                d = np.abs(P[:, -1] - Q[:, 0]).max()
                if d > tol:
                    raise ValueError(f"stage {k}: patch {i} outer edge differs from stage {k + 1} root by {d:.2e}")
    root = np.concatenate([P[:, 0] for P in stages[0]])
    dr = np.abs(np.hypot(root[:, 0], root[:, 1]) - r_hub).max()
    if dr > tol:
        raise ValueError(f"fillet roots are not on the hub radius {r_hub} (max deviation {dr:.2e})")


def main_machine(a):
    t0 = time.time()
    out = Path(a.out).absolute()
    spec = load_machine(a.machine)
    params = json.loads(Path(a.params).read_text())
    case_dir = out.parent / "dtoo_case"
    if not case_dir.exists():
        case_dir.mkdir(parents=True)
        for f in spec.get("copy") or os.listdir(spec["case"]):
            s = Path(spec["case"]) / f
            if s.is_dir():
                shutil.copytree(s, case_dir / f, dirs_exist_ok=True)
            else:
                shutil.copy(s, case_dir / f)
    cV, aG = build(case_dir, params, None, state=spec["state"], geometry_only=True)
    print(f"[rotor] dtOO build {time.time() - t0:.1f} s", flush=True)
    stages = [[sample_patch(aG, p, a.nu, a.nw) for p in st] for st in spec["stages"]]
    r_hub = float(cV.get(spec["r_hub_const"]).getValue())
    check_chain(stages, r_hub)
    z0, z1 = (float(cV.get(c).getValue()) for c in spec["z_consts"])
    nb = int(round(cV.get(spec["nblades_const"]).getValue()))
    np.savez(out, fillet=np.array(stages[0]), blade=np.array(stages[1]), r_hub=r_hub, z0=z0, z1=z1, nb=nb,
             n_loops=int(spec.get("loops", nb)), params=json.dumps(params), patches=a.machine)
    print(f"[rotor] {out}: r_hub {r_hub:.4f}, z {z0}..{z1}, {nb} blades ({spec.get('loops', nb)} in the solid), "
          f"patches {len(stages[1])} x {stages[1][0].shape} ({time.time() - t0:.1f} s)")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("params")
    ap.add_argument("--case", default="/dtOO/demo/tistos", help="dtOO machine template directory")
    ap.add_argument("--out", required=True)
    ap.add_argument("--prefix", default="tV_ruWithRounding")
    ap.add_argument("--patches", default="0_0,le_0,le_1,0_2,te_0,te_1", help="patch names in cyclic order")
    ap.add_argument("--nblades-const", default="cV_ru_nBlades")
    ap.add_argument("--z-consts", default="cV_ruMech_z_hub_0,cV_ruMech_z_hub_1")
    ap.add_argument("--adjust-plugin", default="ru_adjustDomain", help="plugin applied once before the final "
                    "build ('' = none)")
    ap.add_argument("--nu", type=int, default=201, help="samples along a patch")
    ap.add_argument("--nw", type=int, default=61, help="samples from the hub to the tip")
    ap.add_argument("--machine", default="", help="machine adapter (name in hexdp/blocks/machines or a JSON path): "
                    "patches from analytic surfaces of the geometry instead of the O-grid volumes of --prefix")
    a = ap.parse_args(argv)
    if a.machine:
        return main_machine(a)
    t0 = time.time()
    out = Path(a.out).absolute()
    params = json.loads(Path(a.params).read_text())
    case_dir = out.parent / "dtoo_case"
    if not case_dir.exists():
        shutil.copytree(a.case, case_dir)
    cV, aG = build(case_dir, params, a.adjust_plugin or None)
    from dtOOPythonSWIG import map3dTo3d
    print(f"[rotor] dtOO build {time.time() - t0:.1f} s", flush=True)
    U, W = np.linspace(0, 1, a.nu), np.linspace(0, 1, a.nw)
    surf = {}
    for part, key in (("Rounding", "fillet"), ("Blade", "blade")):
        stack = []
        for p in a.patches.split(","):
            m = map3dTo3d.MustDownCast(aG.get(f"{a.prefix}{part}_meshBlock_closed_{p}_rot"))
            X = np.empty((a.nu, a.nw, 3))
            for i, u in enumerate(U):
                for j, w in enumerate(W):
                    q = m.getPointPercent(u, 0.0, w)
                    X[i, j] = (q.x(), q.y(), q.z())
            stack.append(X)
        surf[key] = np.array(stack)
    z0, z1 = (float(cV.get(c).getValue()) for c in a.z_consts.split(","))
    nb = int(round(cV.get(a.nblades_const).getValue()))
    r_hub = float(np.hypot(surf["fillet"][:, :, 0, 0], surf["fillet"][:, :, 0, 1]).mean())
    np.savez(out, fillet=surf["fillet"], blade=surf["blade"], r_hub=r_hub, z0=z0, z1=z1, nb=nb,
             params=json.dumps(params), patches=a.patches)
    print(f"[rotor] {out}: r_hub {r_hub:.4f}, z {z0}..{z1}, {nb} blades, patches {surf['blade'].shape} "
          f"({time.time() - t0:.1f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
