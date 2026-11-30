"""Dataset generation for a parametrised geometry family: one hexdp workflow file per component.

A family workflow is an ordinary hexdp workflow (``hexdp run file.yaml --set dir=...`` blocks ONE prepared
geometry) with an extra ``family`` section that says how a sample is made from nothing but a seed:

    family:
      component: gv                         # name of the component (report / dataset)
      topology: c5                          # topology flag stored with every sample
      sampler: {kind: canada, seed: 20261127}     # or {kind: box, reals: {...}, integers: {...}, choices: {...}}
      geometry: {stage: dtoo_passage, machine: canada, part: gv, timeout_s: 300}
      gate: {min_sj: 0.05}
      recovery: {name: block_opt, params: {...}}   # applied when the gate fails; a guard rejection = FAIL
      checkmesh: true

One sample (``run_sample``):  parameters -> geometry (dtOO, own process, time limit) -> block structure (the
workflow's strategy + ops) -> validity gate -> (recovery, gate again) -> fine mesh + OpenFOAM checkMesh ->
sample.npz + report.json + blocks.vtk + mesh.vtk.  ``python -m hexdp.datagen`` has the CLI (sample / batch).

Gate (every sample of a dataset passes it): conforming (no non-manifold / hanging / sheet-count issues), watertight
boundary, 0 inverted cells, min scaled Jacobian >= gate.min_sj, 0 negative volumes in checkMesh. checkMesh
non-orthogonality and its other warnings are flagged in the report, not gated.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import traceback
from pathlib import Path

import numpy as np
import yaml

SRC = Path(__file__).resolve().parents[2]            # <tree>/src: the dtOO subprocess imports this hexdp
DTOO_LIB = os.environ.get("HEXDP_DTOO_LIB", "/dtOO-install/lib")
DTOO_SCRIPTS = os.environ.get("HEXDP_DTOO_SCRIPTS", "/dtOO-install/scripts/python")
DTOO_PYTHON = os.environ.get("HEXDP_OCC_PYTHON", "/opt/venv-dtoo/bin/python")

# lg-u5-t900: the block_opt recovery settings of the tistos keep-BL blade dataset (2026-11-26)
RECOVERY_DEFAULT = {"mode": "local_then_global", "tangled_start": "global", "untangle_active": 0.3,
                    "improve_active": 0.3, "untangle_share": 0.6, "time_limit": 900, "threads": 4}


class SampleError(RuntimeError):
    def __init__(self, status, msg):
        super().__init__(msg)
        self.status = status


# ------------------------------------------------------------------------------------------ workflow + params
def load_family(path) -> dict:
    wf = yaml.safe_load(Path(path).read_text())
    if "family" not in wf:
        raise ValueError(f"{path}: no 'family' section (not a family workflow)")
    return wf


def sample_params(fam: dict, n: int, seed: int | None = None) -> list[dict]:
    """n parameter sets of the family's sampler (scrambled Sobol in the parameter box, seeded)."""
    s = fam["sampler"]
    seed = int(s.get("seed", 0) if seed is None else seed)
    if s["kind"] == "canada":
        from hexdp.blocks.dtoo_passage.sampler import canada_samples
        rows, _box = canada_samples(n, seed)
        return rows
    if s["kind"] == "radmer":
        return _radmer_rows(n, seed)[0]
    if s["kind"] == "box":
        return box_samples(s, n, seed)
    raise ValueError(f"unknown sampler kind {s['kind']!r}")


def _radmer_rows(n: int, seed: int) -> tuple[list, dict]:
    """radMeridional box (dtoo_passage.sampler.radmer_samples): the defaults come from the dtOO demo
    configuration, which imports dtOO -> sampled in a dtOO process, rows read back from its files."""
    import tempfile
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as td:
        subprocess.run([DTOO_PYTHON, "-m", "hexdp.blocks.dtoo_passage", "sample", "--machine", "radmer",
                        "--n", str(n), "--seed", str(seed), "--out", td], check=True, env=_dtoo_env(),
                       stdout=subprocess.DEVNULL)
        rows = [json.loads((Path(td) / f"s_{i:02d}" / "params.json").read_text()) for i in range(n)]
        box = json.loads((Path(td) / "box.json").read_text())["box"]
    return rows, box


def box_samples(s: dict, n: int, seed: int) -> list[dict]:
    """Generic parameter box (kind ``box``): one scrambled-Sobol dimension per parameter.

        sampler: {kind: box, seed: 1,
                  reals:    {name: [lower, upper], ...},       # uniform in [lower, upper]
                  integers: {name: [lower, upper], ...},       # uniform integers, both bounds included
                  choices:  {name: [a, b, ...], ...}}          # one of the options, equal chances
    A row is {name: value}; the geometry stage applies it to its case (names are the case's parameter names)."""
    from scipy.stats import qmc
    reals, ints, choices = s.get("reals") or {}, s.get("integers") or {}, s.get("choices") or {}
    names = list(reals) + list(ints) + list(choices)
    if not names:
        return [{} for _ in range(n)]
    u = qmc.Sobol(d=len(names), scramble=True, seed=seed).random(n)
    rows = []
    for row in u:
        d, k = {}, 0
        for name, (lo, hi) in reals.items():
            d[name] = float(lo + row[k] * (hi - lo)); k += 1
        for name, (lo, hi) in ints.items():
            d[name] = int(min(hi, lo + int(row[k] * (hi - lo + 1)))); k += 1
        for name, opts in choices.items():
            d[name] = opts[min(len(opts) - 1, int(row[k] * len(opts)))]; k += 1
        rows.append(d)
    return rows


def sampler_box(fam: dict) -> dict:
    if fam["sampler"]["kind"] == "canada":
        from hexdp.blocks.dtoo_passage.sampler import canada_box
        labels, lo, hi, c = canada_box()
        return {k: [float(a), float(b), float(x)] for k, a, b, x in zip(labels, lo, hi, c)}
    if fam["sampler"]["kind"] == "radmer":
        return _radmer_rows(1, 0)[1]
    if fam["sampler"]["kind"] == "box":
        s = fam["sampler"]
        return {**{k: list(v) for k, v in (s.get("reals") or {}).items()},
                **{k: list(v) for k, v in (s.get("integers") or {}).items()},
                **{k: list(v) for k, v in (s.get("choices") or {}).items()}}
    return {}


# ------------------------------------------------------------------------------------------ geometry stage
def _dtoo_env(extra_path: list | None = None):
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = DTOO_LIB + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    env["PYTHONPATH"] = ":".join([str(SRC)] + [str(x) for x in extra_path or []] + [DTOO_SCRIPTS, DTOO_LIB])
    return env


def geometry_stage(g: dict, params_file: Path, out: Path) -> dict:
    """Build the component geometry from the parameter file in a dtOO process with a time limit.
    Returns {rc, wall_s, status, files}. Stages: dtoo_passage (passage.brep + roles.json), canada_dt
    (cad_blk.stp + roles.json), axmach (walls/walls.step + walls/roles.json of an axmach case), none (the
    parameter file is the geometry: the strategy builds it)."""
    stage = g.get("stage", "none")
    if stage == "none":
        return {"rc": 0, "wall_s": 0.0, "status": "ok", "stage": "none"}
    out.mkdir(parents=True, exist_ok=True)
    extra: list = []
    if stage == "dtoo_passage":
        cmd = [DTOO_PYTHON, "-m", "hexdp.blocks.dtoo_passage", "--machine", g["machine"], "--part", g["part"],
               str(params_file), "--out", str(out)]
        need = ["passage.brep", "roles.json"]
    elif stage == "canada_dt":
        cmd = [DTOO_PYTHON, "-m", "hexdp.blocks.dtoo_passage.canada_dt", str(params_file), str(out)]
        need = ["cad_blk.stp", "roles.json"]
    elif stage == "axmach":
        # axmach (parametric axial machine kit): the case file + the sampled overrides -> walls/walls.step +
        # walls/roles.json (+ passage.step, roles.json); the repository: HEXDP_AXMACH or geometry.repo
        repo = Path(os.environ.get("HEXDP_AXMACH") or g.get("repo", "/opt/stack/axmach"))
        extra.append(repo)
        case = Path(g["case"]) if Path(g["case"]).is_absolute() else repo / g["case"]
        cmd = [DTOO_PYTHON, "-m", "axmach.export", "hexdp_input", str(case), str(params_file), str(out)]
        need = g.get("need", ["walls/walls.step", "walls/roles.json"])
    else:
        raise ValueError(f"unknown geometry stage {stage!r}")
    t = time.time()
    with open(out / "geometry.log", "w") as log:
        p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=_dtoo_env(extra), cwd=out,
                             start_new_session=True)
        try:
            rc = p.wait(timeout=float(g.get("timeout_s", 300)))
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, 9)
            p.wait()
            rc = "timeout"
    rep = {"rc": rc, "wall_s": round(time.time() - t, 1), "stage": stage}
    rj = out / "report.json"
    if rj.exists():
        try:
            gr = json.loads(rj.read_text())
            rep["geometry_status"] = gr.get("status")
            if gr.get("error"):
                rep["error"] = str(gr.get("error"))[-500:]
        except ValueError:
            pass
    rep["status"] = "ok" if rc == 0 and all((out / f).exists() for f in need) else (
        "timeout" if rc == "timeout" else "failed")
    if g.get("drop", True):                     # dtOO working copies are big and reproducible
        for d in ("dtoo_work",):
            shutil.rmtree(out / d, ignore_errors=True)
    return rep


# ------------------------------------------------------------------------------------------ block structure
def run_strategy(wf: dict, wf_path: Path, values: dict, ws: Path, cores: int, cpu_list: str | None):
    """The workflow's chain (strategy + ops, no exporters) in this process; returns (bs, geo, case, timings)."""
    from hexdp import registry
    from hexdp.contracts import Context
    from hexdp.core.geometry import PatchRole, RoleSource
    from hexdp.io.gmsh_model import load
    from hexdp.pipeline.case import parse
    from hexdp.pipeline.chain import Stage, run_chain

    data = {k: v for k, v in wf.items() if k != "family"}
    data["workspace"] = str(ws)
    declared = data.get("parameters") or {}
    case = parse(data, wf_path.parent, wf_path, {k: v for k, v in values.items() if k in declared})
    geo = load(case.geometry, mesh_size=case.mesh_size)
    for key, role in case.roles.items():
        tags = [t for t, s in geo.surfaces.items() if str(t) == str(key) or s.name == key]
        geo.set_role(tags, PatchRole(role), RoleSource.MANUAL)
    ctx = Context(ws, cores=cores, timeout_s=case.timeout_s, cpu_list=cpu_list)
    (ws / "case.json").write_text(json.dumps({"case": case.name, "geometry": str(case.geometry),
                                              "parameters": case.parameters}))
    stages = lambda kind, specs: [Stage(registry.load(kind, s.name), s.params) for s in specs]  # noqa: E731
    timings: dict = {}
    os.chdir(wf_path.parent)        # relative plugin paths (e.g. a pinned template) are relative to the workflow
    res = run_chain(geo, ctx, strategies=stages("strategies", case.strategies), ops=stages("ops", case.ops),
                    discretiser=stages("discretisers", [case.discretiser])[0] if case.discretiser else None,
                    filler=stages("fillers", [case.filler])[0] if case.filler else None, timings=timings)
    return res.blocks, geo, case, res.strategy, timings, ctx


# ------------------------------------------------------------------------------------------ gate
def fine_cells(bs):
    from hexdp.core.blockstructure import grid_cells, hex_corner_jacobians
    H, bid, sj = [], [], []
    for b, G in enumerate(bs.grids):
        c = grid_cells(G)
        H.append(c)
        bid.append(np.full(len(c), b))
        sj.append(hex_corner_jacobians(bs.fine_points[c]).min(1))
    return np.vstack(H), np.concatenate(bid), np.concatenate(sj)


def conforming(bs, H) -> dict:
    """Fine mesh conforming: no boundary face that coincides with another boundary face (an interface whose two
    sides were not welded), every cell face shared by at most two cells. Coincident node pairs are only reported:
    a pinch point/edge of the domain (two walls touching) has them in a valid mesh."""
    from scipy.spatial import cKDTree
    from hexdp.datagen.sample_npz import FACES
    used = np.unique(H)
    X = bs.fine_points[used]
    diag = float(np.linalg.norm(X.max(0) - X.min(0)))
    pairs = cKDTree(X).query_pairs(1e-9 * diag)
    F = np.sort(H[:, np.array(FACES)].reshape(-1, 4), 1)
    u, cnt = np.unique(F, axis=0, return_counts=True)
    bnd = u[cnt == 1]
    C = bs.fine_points[bnd].mean(1)
    tree = cKDTree(C)
    close = tree.query_pairs(1e-9 * diag)
    same = 0
    for i, j in close:                     # same centroid: same 4 corner positions?
        A = np.sort(np.round(bs.fine_points[bnd[i]] / (1e-9 * diag)), 0)
        B = np.sort(np.round(bs.fine_points[bnd[j]] / (1e-9 * diag)), 0)
        same += int(np.abs(A - B).max() <= 1)
    return {"duplicate_nodes": len(pairs), "coincident_boundary_faces": same, "faces_over_2": int((cnt > 2).sum()),
            "ok": same == 0 and not (cnt > 2).any()}


def gate(bs, min_sj: float) -> dict:
    from hexdp.core.blockstructure import invalid
    from hexdp.datagen.sample_npz import boundary_quads, watertight
    H, _bid, sj = fine_cells(bs)
    issues = bs.check()
    kinds: dict = {}
    for i in issues:
        kinds[i.kind] = kinds.get(i.kind, 0) + 1
    struct_bad = {k: v for k, v in kinds.items() if k in ("nonmanifold_face", "hanging_vertex", "degenerate",
                                                          "sheet_counts", "orientation")}
    q, _roles = boundary_quads(bs)
    wt = watertight(q)
    cf = conforming(bs, H)
    g = {"blocks": int(bs.n_blocks), "cells": int(len(H)), "inverted": int((sj <= 0).sum()),
         "min_sj": float(sj.min()), "sj_p1": float(np.percentile(sj, 1)), "issues": kinds,
         "structure_ok": not struct_bad and not invalid([i for i in issues if i.kind != "inverted_cells"]),
         "watertight": wt["ok"], "watertight_detail": wt, "conforming": cf["ok"], "conforming_detail": cf,
         "min_sj_gate": min_sj}
    g["pass_mesh"] = bool(g["structure_ok"] and g["watertight"] and g["conforming"] and g["inverted"] == 0
                          and g["min_sj"] >= min_sj)
    return g


# ------------------------------------------------------------------------------------------ outputs
def write_mesh_vtk(bs, path):
    """Fine hex mesh (cell data block_id, sj) + boundary quads (cell data patch = role id)."""
    import meshio
    from hexdp.datagen.sample_npz import boundary_quads, role_id
    H, bid, sj = fine_cells(bs)
    q, roles = boundary_quads(bs)
    rid = np.array([role_id(r) for r in roles])
    m = meshio.Mesh(bs.fine_points, [("hexahedron", H), ("quad", q)],
                    cell_data={"block_id": [bid, np.full(len(q), -1)], "sj": [sj, np.zeros(len(q))],
                               "patch": [np.full(len(H), -1), rid]})
    meshio.write(str(path), m, binary=True)


def write_blocks_vtk(bs, path):
    """Coarse block lattice (corners + hexes, cell data block_id)."""
    import meshio
    meshio.write(str(path), meshio.Mesh(bs.points, [("hexahedron", bs.blocks)],
                                        cell_data={"block_id": [np.arange(bs.n_blocks)]}), binary=False)


def checkmesh(bs, strategy: str, case_dir: Path) -> dict:
    """OpenFOAM checkMesh: turbo passages with the cyclic pair, otherwise every boundary face in one patch."""
    from hexdp.quality import check_mesh_openfoam as cmo
    if strategy == "turbo_passage" and getattr(bs, "_passage", None) is not None:
        from hexdp.strategies.turbo.foam import check
        rep = check(bs, case_dir)
        rep["patches"] = "roles, periodic pair cyclic"
    else:
        H, _b, _s = fine_cells(bs)
        used, inv = np.unique(H, return_inverse=True)
        faces, owner, neigh = cmo.build_polymesh(bs.fine_points[used], inv.reshape(H.shape))
        cmo.write_case(case_dir, bs.fine_points[used], faces, owner, neigh)
        text = cmo.run_checkmesh(case_dir)
        (case_dir / "checkMesh.log").write_text(text)
        rep = cmo.parse_report(text)
        rep["gate"] = cmo.evaluate(rep)
        rep["mesh_ok"] = "Mesh OK." in text
        rep["patches"] = "one boundary patch"
    return rep


# ------------------------------------------------------------------------------------------ recovery
def _recover(bs, gt, fam, min_sj, rep, out, ctx):
    """block_opt attempts in the order of ``family.recovery`` (one dict or a list), each from the pipeline
    structure; the first result that its guard accepts AND that passes the gate is taken. A guard rejection is
    never used. Raises SampleError fail_guard (no accepted result) / fail_gate (accepted but below the gate)."""
    from hexdp.opt.block_opt import run as block_opt
    chain = fam["recovery"] if isinstance(fam["recovery"], list) else [fam["recovery"]]
    tries = []
    rep["stages"]["block_opt"] = tries
    passage = getattr(bs, "_passage", None)
    any_accepted = False
    for n, r in enumerate(chain):
        if r.get("name", "block_opt") != "block_opt":
            raise ValueError(f"unknown recovery {r.get('name')!r}")
        p = {**RECOVERY_DEFAULT, **(r.get("params") or {})}
        for k in ("dofs", "local_dofs"):
            if isinstance(p.get(k), str):
                p[k] = tuple(x.strip() for x in p[k].split(",") if x.strip())
        threads = int(p.pop("threads", 4))
        t = time.time()
        bs2, orep = block_opt(bs, p, verbose=False, threads=threads, workspace=ctx.workspace)
        orep.pop("log", None)
        (out / f"block_opt_{n}.json").write_text(json.dumps(orep, indent=1, default=float))
        tr = {"label": r.get("label", f"try{n}"), "wall_s": round(time.time() - t, 1), "accepted": orep.get("accepted"),
              "input": orep.get("input"), "result": orep.get("result"), "rejected": orep.get("rejected"),
              "hausdorff": {k: (orep.get("hausdorff") or {}).get(k) for k in ("before", "after", "ratio")},
              "stop_reason": orep.get("stop_reason"), "params": {**p, "threads": threads}}
        tries.append(tr)
        if not orep.get("accepted"):
            continue
        any_accepted = True
        if passage is not None and getattr(bs2, "_passage", None) is None:
            bs2._passage = passage
        # block_opt keeps the topology: transform entries it does not write (e.g. the axis point of a
        # periodic pair, needed by the cyclic export) come from the input
        for i_in, i_out in zip(bs.interfaces, bs2.interfaces):
            if i_in.kind == i_out.kind and isinstance(i_in.transform, dict):
                i_out.transform = {**i_in.transform, **(i_out.transform or {})}
        t = time.time()
        g2 = gate(bs2, min_sj)
        tr["gate"] = {k: g2[k] for k in ("min_sj", "inverted", "watertight", "conforming", "structure_ok", "pass_mesh")}
        tr["gate_wall_s"] = round(time.time() - t, 1)
        if g2["pass_mesh"]:
            rep["path"] = f"block_opt:{tr['label']}"
            rep["stages"]["gate_block_opt"] = g2
            return bs2, g2
    if not any_accepted:
        raise SampleError("fail_guard", "every block_opt result was rejected by its guard")
    raise SampleError("fail_gate", "block_opt results accepted by the guard stay below the gate")


# ------------------------------------------------------------------------------------------ one sample
def run_sample(wf_path, out, params: dict | None = None, params_file=None, sample_id: str | None = None,
               cores: int = 1, cpu_list: str | None = None, keep_foam: bool = False) -> dict:
    """Everything for one sample into ``out``; returns (and writes) report.json. Never raises."""
    wf_path = Path(wf_path).resolve()
    wf = load_family(wf_path)
    fam = wf["family"]
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rep = {"sample": sample_id or out.name, "component": fam.get("component"), "workflow": str(wf_path),
           "topology": fam.get("topology", ""), "stages": {}, "status": "running", "hexdp_src": str(SRC)}
    try:
        pf = out / "params.json"
        if params is not None:
            pf.write_text(json.dumps(params, indent=1))
        elif params_file:
            shutil.copyfile(params_file, pf)
        elif not pf.exists():
            pf.write_text("{}")
        prm = json.loads(pf.read_text())
        # 1 geometry
        g = geometry_stage(fam.get("geometry", {}), pf, out / "geo")
        rep["stages"]["geometry"] = g
        if g["status"] != "ok":
            raise SampleError("fail_geometry", f"geometry stage {g['status']} (rc {g['rc']})")
        # 2 block structure
        t = time.time()
        values = {"dir": str(out / "geo"), "params": str(pf), "sample": rep["sample"]}
        try:
            bs, _geo, case, strategy, timings, ctx = run_strategy(wf, wf_path, values, out / "ws", cores, cpu_list)
        except Exception as exc:  # noqa: BLE001
            rep["stages"]["strategy"] = {"wall_s": round(time.time() - t, 1), "error": f"{type(exc).__name__}: {exc}",
                                         "traceback": traceback.format_exc()[-3000:]}
            raise SampleError("fail_strategy", str(exc)) from exc
        rep["strategy"] = strategy
        rep["stages"]["strategy"] = {"wall_s": round(time.time() - t, 1), "timings": timings}
        # 3 gate, recovery
        min_sj = float(fam.get("gate", {}).get("min_sj", 0.05))
        t = time.time()
        gt = gate(bs, min_sj)
        rep["stages"]["gate_pipeline"] = {**gt, "wall_s": round(time.time() - t, 1)}
        rep["path"] = "pipeline"
        topo = {k: v for k, v in gt["issues"].items() if k in ("nonmanifold_face", "hanging_vertex", "sheet_counts")}
        if topo:
            # block_opt moves nodes but keeps the topology: these defects cannot be recovered, do not spend its time
            raise SampleError("fail_structure", f"block topology not valid: {topo} (no recovery)")
        if not gt["pass_mesh"] and fam.get("recovery"):
            bs, gt = _recover(bs, gt, fam, min_sj, rep, out, ctx)
        # 4 checkMesh
        cm = {}
        if fam.get("checkmesh", True):
            t = time.time()
            cdir = out / "foam"
            try:
                cm = checkmesh(bs, strategy, cdir)
            except Exception as exc:  # noqa: BLE001
                cm = {"error": f"{type(exc).__name__}: {exc}"}
            if (cdir / "checkMesh.log").exists():
                shutil.copyfile(cdir / "checkMesh.log", out / "checkMesh.log")
            if not keep_foam:
                shutil.rmtree(cdir, ignore_errors=True)
            cm["wall_s"] = round(time.time() - t, 1)
            rep["stages"]["checkmesh"] = cm
        neg = cm.get("negative_volume_cells")
        final = {k: gt[k] for k in ("blocks", "cells", "inverted", "min_sj", "sj_p1", "watertight", "conforming",
                                    "structure_ok")}
        final.update(negative_volume_cells=neg, max_non_orthogonality=cm.get("max_non_orthogonality"),
                     average_non_orthogonality=cm.get("average_non_orthogonality"),
                     max_skewness=cm.get("max_skewness"), checkmesh_mesh_ok=cm.get("mesh_ok"),
                     checkmesh_failed=cm.get("failed_mesh_checks"), min_sj_gate=min_sj)
        final["pass"] = bool(gt["pass_mesh"] and (neg == 0 if fam.get("checkmesh", True) else True))
        final["pass_strict_nonortho70"] = bool(final["pass"] and (cm.get("max_non_orthogonality") or 999) <= 70)
        rep["gate"] = final
        # 5 outputs (also for failed gates: they help diagnosis; the dataset index lists passing samples only)
        t = time.time()
        from hexdp.datagen import sample_npz
        write_blocks_vtk(bs, out / "blocks.vtk")
        write_mesh_vtk(bs, out / "mesh.vtk")
        d = sample_npz.build(bs, params=prm, quality={"gate": final, "path": rep["path"]},
                             provenance={"workflow": str(wf_path), "sample": rep["sample"], "hexdp_src": str(SRC),
                                         "path": rep["path"]},
                             topology=rep["topology"], strategy=strategy)
        sample_npz.write(out / "sample.npz", d)
        rep["stages"]["npz"] = {"wall_s": round(time.time() - t, 1), "signed_volume": sample_npz.signed_volume(d),
                                "surface_tris": int(len(d["surface_tris"]))}
        rep["status"] = "ok" if final["pass"] else "fail_gate"
    except SampleError as exc:
        rep["status"], rep["error"] = exc.status, str(exc)
    except Exception as exc:  # noqa: BLE001
        rep["status"], rep["error"] = "error", f"{type(exc).__name__}: {exc}"
        rep["traceback"] = traceback.format_exc()[-4000:]
    rep["time_s"] = round(time.time() - t0, 1)
    (out / "report.json").write_text(json.dumps(rep, indent=1, default=float))
    return rep
