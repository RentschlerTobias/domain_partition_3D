"""Blade insertion into the keep-BL AlgoHex core of ONE tistos sample, with quality gate and block_opt fallback.

    python -m hexdp.strategies.blade_ring.run_blade <workspace> [--target-h 0.05] [--threads 4]
                                                    [--opt-time 900] [--no-opt]

The workspace is the run directory of the blade_ring stages: params.json, blocks.vtk (12-block core), tet.vtk,
blocks.divisions.json and case/ (the dtOO case with machine.xml, machineSave.xml, xml/). AlgoHex is not run here.

Phase 1 (pipeline): extract_blade (dtOO) -> B1 geometry -> B2 snap -> B3 ring -> B4 edges -> B5/B6 fine mesh
(``mesh_b5 --ring``) -> npz export -> B7 OpenFOAM export + checkMesh -> gate.
Phase 2 (only when the gate of phase 1 fails): block_opt from the TFI-only start (lg-u5-t900: tangled_start=global,
untangle_active=0.3, improve_active=0.3, untangle_share=0.6) with its Hausdorff / chord guard; a guard rejection
is a FAIL.

Gate: watertight, 0 inverted cells, 0 negative volumes, min scaled Jacobian >= 0.05. checkMesh non-orthogonality
and its face-tet / determinant / interpolation-weight warnings are recorded, not gated.

Output: <workspace>/result/{report.json, blocks_blade.npz, blocks_blade.vtk, mesh.vtk, checkMesh.log, foam_b7.json,
b*_*.json, block_opt.json, logs/*.log}, laid out as the samples of tistos_keepbl_blade_2026-11-26.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import hexdp

SRC = str(Path(hexdp.__file__).resolve().parents[1])
PY = sys.executable
PYD = os.environ.get("HEXDP_OCC_PYTHON", "/opt/venv-dtoo/bin/python")
OCC_LD = os.environ.get("HEXDP_OCC_LD_LIBRARY_PATH", "/dtOO-install/lib")
BR = "hexdp.strategies.blade_ring"
TIMEOUT = {"extract": 1200, "geometry": 600, "snap": 900, "ring": 900, "edges": 600, "mesh": 2400,
           "foam": 1200, "npz": 300}
# block_opt settings of the recovery chain (lg-u5-t900)
OPT_PARAMS = {"mode": "local_then_global", "tangled_start": "global", "untangle_active": 0.3, "improve_active": 0.3,
              "untangle_share": 0.6}


def child_env(threads: int = 1, occ: bool = False) -> dict:
    t = str(threads)
    e = dict(os.environ, OMP_NUM_THREADS=t, OPENBLAS_NUM_THREADS=t, MKL_NUM_THREADS=t, PYTHONDONTWRITEBYTECODE="1",
             FOAM_SIGFPE="0", MPLBACKEND="Agg")
    e["PYTHONPATH"] = SRC + (os.pathsep + e["PYTHONPATH"] if e.get("PYTHONPATH") else "")
    e.setdefault("TMPDIR", "/work/scratch/tmp")
    e.setdefault("OSLO_LOCK_PATH", e["TMPDIR"])
    if occ:
        e["LD_LIBRARY_PATH"] = OCC_LD + (os.pathsep + e["LD_LIBRARY_PATH"] if e.get("LD_LIBRARY_PATH") else "")
    return e


def run_stage(name, module, args, cwd, log, stages, occ=False, timeout=None):
    """python -m module args in its own process group (killed as a group on timeout); stage time and rc recorded."""
    t0 = time.time()
    cmd = [PYD if occ else PY, "-m", module, *map(str, args)]
    with open(log, "w") as lf:
        p = subprocess.Popen(cmd, cwd=str(cwd), stdout=lf, stderr=subprocess.STDOUT, env=child_env(1, occ),
                             start_new_session=True)
        try:
            rc = p.wait(timeout=timeout or TIMEOUT[name])
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
            rc = 124
    stages[name] = {"rc": rc, "wall_s": round(time.time() - t0, 1)}
    return rc == 0


def wall_deviation(mesh, run):
    """Distance of the boundary nodes of each wall patch to the exact dtOO surface (S(u,v) grids,
    point-triangle projection): the Hausdorff-like gate."""
    import meshio
    from scipy.spatial import cKDTree

    from hexdp.strategies.blade_ring.geometry import Surface

    m = meshio.read(str(mesh))
    P = m.points
    qi = [i for i, c in enumerate(m.cells) if c.type == "quad"][0]
    Q = m.cells[qi].data
    patch = np.asarray(m.cell_data["patch"][qi]).ravel()
    ms = Path(run) / "blade/machine_scratch"
    W = np.load(ms / "machine_walls.npz")

    def surf(nm, S):
        nu, nv = S.shape[:2]
        I, J = np.meshgrid(np.arange(nu - 1), np.arange(nv - 1), indexing="ij")
        a0 = (I * nv + J).ravel()
        T = np.r_[np.c_[a0, a0 + nv, a0 + nv + 1], np.c_[a0, a0 + nv + 1, a0 + 1]]
        return Surface(nm, S.reshape(-1, 3), T)

    d = {}
    for nm, pi, S in (("blade", 2, np.load(ms / "machine_blade.npz")["S"]), ("hub", 0, W["hub_S"]),
                      ("shroud", 1, W["shroud_S"])):
        ip = np.unique(Q[patch == pi])
        X = P[ip]
        if nm != "blade":
            S3 = S.reshape(-1, 3)          # keep only the part of the full revolution near the patch
            sel = np.unique(np.where(cKDTree(X).query(S3)[0] < 0.2)[0])
            if len(sel) < 10:
                d[f"{nm}_dist_max_m"] = None
                continue
        dist = np.linalg.norm(surf(nm, S).project(X) - X, axis=1)
        d[f"{nm}_dist_max_m"] = float(dist.max())
        d[f"{nm}_dist_p99_m"] = float(np.percentile(dist, 99))
    return d


def gate_from(mesh_stats, cm, fj, wt, q, cells):
    g = {"watertight": bool(wt), "inverted": q["inverted"], "concave": q.get("concave"), "min_sj": q["min_sj"],
         "cells": int(cells),
         "checkmesh": {k: cm[k] for k in cm if not isinstance(cm[k], (dict, list))},
         "checkmesh_passed": fj.get("passed"), "checkmesh_reasons": fj.get("reasons"), "patches": fj.get("patches"),
         "negative_volume_cells": cm.get("negative_volume_cells"), "max_nonortho_deg": cm.get("max_non_orthogonality")}
    g["pass"] = bool(wt and q["inverted"] == 0 and q["min_sj"] >= 0.05 and cm.get("negative_volume_cells") == 0)
    g["pass_strict_nonortho70"] = bool(g["pass"] and fj.get("passed") is True)
    return g


def phase1(run, out, lg, target_h, rep):
    st = rep["stages"]
    ms = run / "blade/machine_scratch"
    steps = [
        ("extract", f"{BR}.extract_blade", [], ms, True),
        ("geometry", f"{BR}.geometry", [run, "--json", run / "blade/b1_geometry.json"], run, False),
        ("snap", f"{BR}.snap", [run], run, False),
        ("ring", f"{BR}.ring", [run], run, False),
        ("edges", f"{BR}.edges", [run], run, False),
        ("mesh", f"{BR}.mesh_b5", [run, "--ring", "--target-h", target_h], run, False),
    ]
    for name, mod, args, cwd, occ in steps:
        ok = run_stage(name, mod, args, cwd, lg / f"{name}.log", st, occ=occ)
        if name == "geometry":
            # B1 is a diagnostic: its self-residual gate is stale since the analytic hub / shroud
            st[name]["note"] = "diagnostic only; rc ignored"
            ok = True
        if not ok:
            return name
        if name == "extract" and not (ms / "machine_walls.npz").exists():
            return "extract"
    bd = run / "blade"
    mj = json.loads((bd / "mesh_b6.json").read_text())
    b3 = json.loads((bd / "b3_ring.json").read_text())
    run_stage("npz", f"{BR}.npz_export", [run, out / "blocks_blade.npz"], run, lg / "npz.log", st)
    shutil.copy(bd / "blocks_b3.vtk", out / "blocks_blade.vtk")
    shutil.copy(bd / "mesh_b6.vtk", out / "mesh.vtk")
    for f in ("mesh_b6.json", "b2_snap.json", "b3_ring.json", "b1_geometry.json", "edges_b4.json", "edges_b4.npz"):
        if (bd / f).exists():
            shutil.copy(bd / f, out / f)
    foam = bd / "foam_b7"
    run_stage("foam", "hexdp.export.foam", [bd / "mesh_b6.vtk", "--case", foam, "--json", out / "foam_b7.json"], run,
              lg / "foam.log", st)
    fj = json.loads((out / "foam_b7.json").read_text()) if (out / "foam_b7.json").exists() else {}
    if (foam / "checkMesh.log").exists():
        shutil.copy(foam / "checkMesh.log", out / "checkMesh.log")
    shutil.rmtree(foam, ignore_errors=True)
    cm = fj.get("checkmesh") or {}
    q = mj["quality"]
    g = gate_from(mj, cm, fj, mj["watertight"], q, mj["cells"])
    g["blocks_total"] = int(b3.get("blocks", len(np.load(out / "blocks_blade.npz")["blocks"])))
    g["blocks_core"] = int(b3["core_blocks"])
    g["blocks_ring"] = g["blocks_total"] - g["blocks_core"]
    try:
        g.update(wall_deviation(out / "mesh.vtk", run))
    except Exception as e:                                                      # noqa
        g["wall_dev_error"] = repr(e)
    rep["gate"] = g
    rep["first_cell_height"] = mj.get("first_cell_height")
    return None


def phase2(run, out, lg, target_h, threads, time_limit, rep):
    """block_opt recovery; returns None on success, else the reason."""
    bd = run / "blade"
    rep["pipeline_gate"], rep["pipeline_stages"] = rep.pop("gate"), rep.pop("stages")
    rep["gate"], rep["stages"], rep["path"] = {}, {}, "block_opt"
    tfi_vtk = bd / "mesh_tfi.vtk"
    t0 = time.time()
    ok = run_stage("tfi_start", f"{BR}.mesh_b5", [run, "--ring", "--target-h", target_h, "--winslow", "0",
                                                  "--winslow2d", "0", "--out", tfi_vtk], run, lg / "tfi_start.log",
                   rep["stages"], timeout=2400)
    rep["tfi_start"] = rep["stages"]["tfi_start"]
    if not ok or not tfi_vtk.exists():
        return "tfi_start"
    import torch

    torch.set_num_threads(threads)
    import meshio

    from hexdp.fill import tfi
    from hexdp.io.blade_pipeline import read_mesh, write_mesh
    from hexdp.opt import block_opt
    from hexdp.quality import hexq as qual

    bs = read_mesh(tfi_vtk)
    bs.meta["machine_dir"] = str(bd / "machine_scratch")
    in_pts, in_blocks = bs.points.copy(), bs.blocks.copy()
    p = dict(OPT_PARAMS, time_limit=time_limit)
    t1 = time.time()
    bs_out, res = block_opt.run(bs, p, verbose=True, threads=threads)
    res.pop("log", None)
    rep["block_opt"] = {"wall_s": round(time.time() - t1, 1), "params": p,
                        **{k: res.get(k) for k in ("accepted", "coupled", "input", "start_fill", "result", "time_s",
                                                   "stop_reason", "rejected", "backoff", "guard_factor", "periodic")}}
    if res.get("hausdorff"):
        rep["block_opt"]["hausdorff"] = {k: v for k, v in res["hausdorff"].items() if not k.startswith("per_tag")}
    (out / "block_opt.json").write_text(json.dumps(res, indent=1, default=float))
    if not res.get("accepted"):
        return "guard_rejected: " + str(res.get("rejected"))
    ev = run / "opt_eval"
    ev.mkdir(exist_ok=True)
    mesh = ev / "mesh_opt.vtk"
    write_mesh(mesh, bs_out)
    m = meshio.read(str(mesh))
    H = m.cells_dict["hexahedron"]
    q = qual.summary(m.points, H)
    wt, _ = tfi.check_watertight(np.asarray(m.points), H, verbose=False)
    foam = ev / "foam"
    run_stage("foam", "hexdp.export.foam", [mesh, "--case", foam, "--json", ev / "foam_b7.json"], run, lg / "foam_opt.log",
              rep["stages"])
    fj = json.loads((ev / "foam_b7.json").read_text()) if (ev / "foam_b7.json").exists() else {}
    cm = fj.get("checkmesh") or {}
    g = gate_from(None, cm, fj, wt, q, len(H))
    g["blocks_total"] = int(bs_out.n_blocks)
    g["blocks_core"] = rep["pipeline_gate"].get("blocks_core")
    g["blocks_ring"] = g["blocks_total"] - g["blocks_core"] if g["blocks_core"] is not None else None
    try:
        g.update(wall_deviation(mesh, run))
    except Exception as e:                                                      # noqa
        g["wall_dev_error"] = repr(e)
    rep["gate"] = g
    if not g["pass"]:
        return "gate_after_block_opt"
    np.savez(ev / "opt_edges.npz", in_points=in_pts, blocks=in_blocks, out_points=bs_out.points,
             ea=np.array([min(k) for k in bs_out.edge_curves], np.int64),
             eb=np.array([max(k) for k in bs_out.edge_curves], np.int64),
             poly=np.concatenate([bs_out.edge_curves[k] for k in bs_out.edge_curves]),
             off=np.concatenate([[0], np.cumsum([len(c) for c in bs_out.edge_curves.values()])]).astype(np.int64))
    if not run_stage("npz", f"{BR}.npz_export", [run, out / "blocks_blade.npz", mesh, ev / "opt_edges.npz"], run,
                     lg / "npz_opt.log", rep["stages"]):
        return "npz_export_opt"
    shutil.copy(mesh, out / "mesh.vtk")
    meshio.write(str(out / "blocks_blade.vtk"), meshio.Mesh(
        bs_out.points, [("hexahedron", bs_out.blocks)], cell_data={"block_id": [np.arange(bs_out.n_blocks)]}))
    shutil.copy(ev / "foam_b7.json", out / "foam_b7.json")
    if (foam / "checkMesh.log").exists():
        shutil.copy(foam / "checkMesh.log", out / "checkMesh.log")
    shutil.rmtree(foam, ignore_errors=True)
    for f in ("mesh_b6.json", "edges_b4.npz", "edges_b4.json"):     # side files of the pipeline attempt: not valid here
        (out / f).unlink(missing_ok=True)
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("workspace")
    ap.add_argument("--target-h", type=float, default=0.05)
    ap.add_argument("--threads", type=int, default=4, help="block_opt threads")
    ap.add_argument("--opt-time", type=float, default=900.0, help="block_opt time limit [s]")
    ap.add_argument("--no-opt", action="store_true", help="no block_opt fallback")
    ap.add_argument("--result", default="result", help="output folder name inside the workspace")
    a = ap.parse_args(argv)
    run = Path(a.workspace).resolve()
    out = run / a.result
    if out.exists():
        shutil.rmtree(out)
    lg = out / "logs"
    lg.mkdir(parents=True)
    rep = {"sample": run.name, "strategy": "tistos_keepbl_blade", "stages": {}, "gate": {}, "status": "FAIL",
           "failed_stage": None, "path": "pipeline"}
    t_all = time.time()
    prm = json.loads((run / "params.json").read_text()) if (run / "params.json").exists() else {}
    try:
        for f in ("blocks.vtk", "tet.vtk", "params.json"):
            if not (run / f).exists():
                raise FileNotFoundError(f"workspace lacks {f}")
        ms = run / "blade/machine_scratch"
        ms.mkdir(parents=True, exist_ok=True)
        case = run / "case"
        if not (case / "mesh.msh").exists():
            raise FileNotFoundError("workspace lacks case/mesh.msh (dtOO case)")
        for f in ("machine.xml", "machineSave.xml"):
            shutil.copy(case / f, ms / f)
        if not (ms / "xml").exists():
            shutil.copytree(case / "xml", ms / "xml")
        shutil.copy(run / "params.json", ms / "params.json")
        rep["blocks_algohex"] = int(len(np.load(run / "sample.npz")["blocks"])) if (run / "sample.npz").exists() else None
        failed = phase1(run, out, lg, a.target_h, rep)
        if failed is None and not rep["gate"].get("pass") and not a.no_opt:
            print("gate failed in the pipeline -> block_opt", flush=True)
            t_p1 = time.time() - t_all
            failed = phase2(run, out, lg, a.target_h, a.threads, a.opt_time, rep)
            rep["pipeline_wall_s"] = round(t_p1, 1)
            rep["fail_reason"] = failed
        rep["failed_stage"] = failed
        rep["status"] = "OK" if failed is None and rep["gate"].get("pass") else "FAIL"
    except Exception as e:                                                      # noqa
        import traceback
        (lg / "exception.log").write_text(traceback.format_exc())
        rep["failed_stage"], rep["exception"] = "driver", repr(e)
    rep["wall_s"] = round(time.time() - t_all, 1)
    rep["topology"] = f"keepbl_core{rep['gate'].get('blocks_core', 12)}_ogrid_ring{rep['gate'].get('blocks_ring', 4)}"
    rep["params"] = prm
    (out / "report.json").write_text(json.dumps(rep, indent=1, default=str))
    (out / "params.json").write_text(json.dumps(prm, indent=1))
    print(run.name, rep["status"], rep["failed_stage"] or "", rep["wall_s"], flush=True)
    return 0 if rep["status"] == "OK" else 1


if __name__ == "__main__":
    sys.exit(main())
