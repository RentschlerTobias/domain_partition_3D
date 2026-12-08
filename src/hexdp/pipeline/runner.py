"""Run a case: load the geometry and plugins, run the chain in the case workspace, write the report.

Workspace layout (``case.workspace``):

    status.json      state (running / done / failed), pid, start, end, error
    report.json      strategy, scores, timings, block-structure summary, outputs, reference comparison
    mesh.json        result manifest for the UI: strategy, ops, metrics, trace / stage references
    trace.jsonl      real-time event log (hydroAI trace contract v1: live tail and replay share it)
    decisions.json   the decision log of the run
    <stage logs and outputs of the plugins>

A run reuses what the workspace already holds (each plugin skips stages whose output exists), so
running a case again resumes it; ``fresh=True`` refuses to run into a non-empty workspace.
"""

from __future__ import annotations

import json
import os
import shutil
import time
import traceback
from pathlib import Path

from hexdp import __version__, registry
from hexdp.contracts import Context
from hexdp.core.geometry import PatchRole, RoleSource
from hexdp.pipeline.case import Case
from hexdp.pipeline.chain import Stage, run_chain


def _write(path: Path, data: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, default=str))
    os.replace(tmp, path)


def status(workspace) -> dict:
    p = Path(workspace) / "status.json"
    if not p.exists():
        return {"state": "new"}
    st = json.loads(p.read_text())
    if st.get("state") == "running" and st.get("pid") and not _alive(st["pid"]):
        st["state"] = "died"
    return st


def _alive(pid: int) -> bool:
    """True while the process runs; a finished child its parent has not reaped yet (zombie) counts as ended."""
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        return stat[stat.rindex(")") + 2] != "Z"
    except (OSError, IndexError):
        return True


def _stages(kind: str, specs) -> list[Stage]:
    return [Stage(registry.load(kind, s.name), s.params) for s in specs]


def compare_reference(summary: dict, ref: dict) -> dict:
    """Reference checks: blocks exact; min_sj within abs 1e-3 unless ref gives min_sj_tol."""
    out = {}
    if "blocks" in ref:
        out["blocks"] = {"ref": ref["blocks"], "got": summary["blocks"], "ok": summary["blocks"] == ref["blocks"]}
    if "min_sj" in ref:
        got = summary.get("min_sj_fine")
        tol = ref.get("min_sj_tol", 1e-3)
        out["min_sj"] = {"ref": ref["min_sj"], "got": got, "ok": got is not None and abs(got - ref["min_sj"]) <= tol}
    return out


def check_accept(summary: dict, accept: dict) -> dict:
    """Acceptance of a workflow run: valid (bool), blocks (n or [lo, hi]), min_sj (lower bound of the fine
    cells' scaled Jacobian), max_blocks."""
    out = {}
    if "valid" in accept:
        out["valid"] = {"want": accept["valid"], "got": summary.get("valid"),
                        "ok": summary.get("valid") == accept["valid"]}
    if "blocks" in accept:
        want = accept["blocks"]
        lo, hi = (want, want) if isinstance(want, int) else want
        out["blocks"] = {"want": want, "got": summary["blocks"], "ok": lo <= summary["blocks"] <= hi}
    if "max_blocks" in accept:
        out["max_blocks"] = {"want": accept["max_blocks"], "got": summary["blocks"],
                             "ok": summary["blocks"] <= accept["max_blocks"]}
    if "min_sj" in accept:
        got = summary.get("min_sj_fine")
        out["min_sj"] = {"want": accept["min_sj"], "got": got, "ok": got is not None and got >= accept["min_sj"]}
    unknown = sorted(set(accept) - {"valid", "blocks", "max_blocks", "min_sj"})
    if unknown:
        out["unknown"] = {"want": unknown, "got": None, "ok": False}
    return out


def _mesh_manifest(case: Case, report: dict, ctx: Context, metrics: dict, t0: float, bs=None) -> dict:
    """The <workspace>/mesh.json manifest: what the UI needs after a run (strategy, ops, quality,
    and where the live / replay artefacts are: trace.jsonl, stages/index.json, the last stage web
    payload, blocks.json)."""
    summary = report.get("blocks") or {}
    min_sj = summary.get("min_sj_fine")
    if min_sj is None:
        min_sj = summary.get("min_sj_coarse")
    m = {"blocks": int(summary.get("blocks") or metrics.get("blocks") or 0),
         "fine_cells": int(summary.get("fine_cells") or metrics.get("fine_cells") or 0),
         "min_sj": float(min_sj) if min_sj is not None else float(metrics.get("min_sj") or 0.0),
         "min_sj_coarse": float(summary.get("min_sj_coarse") or metrics.get("min_sj_coarse") or 0.0),
         "inverted": int(metrics.get("inverted") or 0)}
    final_web = None
    for rec in reversed(list(ctx.steps)):
        if rec.get("web"):
            final_web = rec["web"]
            break
    accepted = bool(report.get("accepted")) if report.get("accept") else report.get("state") == "done"
    # exporter outputs, relative to the workspace (outside it: dropped), e.g. {"vtk": ["out/vtk.vtk"]}
    ws = Path(ctx.workspace).resolve()
    outputs: dict = {}
    for name, paths in (report.get("outputs") or {}).items():
        rel = []
        for p in paths or []:
            try:
                rel.append(Path(p).resolve().relative_to(ws).as_posix())
            except ValueError:
                continue
        if rel:
            outputs[str(name)] = rel
    wall_first_cell = None
    try:
        from hexdp.io.wall_distance import wall_first_cell as _wfc

        if bs is not None and bs.grids and bs.fine_points is not None:
            wall_first_cell = _wfc(bs) or None
    except Exception:
        wall_first_cell = None
    man = {"schema": "hydroai.mesh/v1", "case": case.name, "status": report.get("state"),
            "accepted": bool(accepted), "strategy": report.get("strategy", ""),
            "ops": [k.split(":", 1)[1] for k in (report.get("timings") or {}) if k.startswith("op:")],
            "geometry": str(case.geometry), "roles": str(case.roles or ""),
            "metrics": m, "trace_jsonl": "trace.jsonl", "stages_index": "stages/index.json",
            "final_stage_web": final_web, "blocks_json": "blocks.json", "outputs": outputs,
            "wall_s": round(time.time() - t0, 4)}
    if wall_first_cell:
        man["wall_first_cell"] = wall_first_cell
    return man


def run_case(case: Case, fresh: bool = False) -> dict:
    ws = case.workspace
    if fresh and ws.exists() and any(ws.iterdir()):
        raise FileExistsError(f"workspace not empty: {ws}")
    ws.mkdir(parents=True, exist_ok=True)
    st = status(ws)
    if st.get("state") == "running" and st.get("pid") != os.getpid():
        raise RuntimeError(f"case '{case.name}' is already running (pid {st.get('pid')}) in {ws}")
    t0 = time.time()
    _write(ws / "status.json", {"state": "running", "pid": os.getpid(), "start": t0, "case": str(case.path)})
    report = {"case": case.name, "case_file": str(case.path), "geometry": str(case.geometry),
              "hexdp": __version__, "workspace": str(ws)}
    if case.parameters:
        report["parameters"] = case.parameters
    timings: dict[str, float] = {}
    metrics: dict = {}
    ctx = Context(ws, cores=case.cores, timeout_s=case.timeout_s, cpu_list=case.cpu_list,
                  save_stages=case.save_stages, run_id=case.name)
    res = None
    try:
        for f in case.reuse:
            dst = ws / f.name
            if not dst.exists():
                (shutil.copytree if f.is_dir() else shutil.copy2)(f, dst)
        from hexdp.io.gmsh_model import load

        geo = load(case.geometry, mesh_size=case.mesh_size)
        for key, role in case.roles.items():
            tags = [t for t, s in geo.surfaces.items() if str(t) == str(key) or s.name == key]
            if not tags:
                raise ValueError(f"roles: no surface with tag or name '{key}'")
            geo.set_role(tags, PatchRole(role), RoleSource.MANUAL)
        report["geometry_summary"] = geo.summary()
        _write(ws / "case.json", {"case": case.name, "geometry": str(case.geometry), "parameters": case.parameters})
        strategies = (_stages("strategies", case.strategies) if case.strategies
                      else [Stage(registry.load("strategies", n)) for n in registry.names("strategies")])
        res = run_chain(
            geo, ctx,
            detectors=_stages("detectors", case.detectors),
            strategies=strategies,
            ops=_stages("ops", case.ops),
            discretiser=_stages("discretisers", [case.discretiser])[0] if case.discretiser else None,
            filler=_stages("fillers", [case.filler])[0] if case.filler else None,
            exporters=_stages("exporters", case.exporters),
            timings=timings,
        )
        summary = res.blocks.summary(geo)
        from hexdp.quality.hexq import structure_quality

        q = structure_quality(res.blocks)
        metrics.update(blocks=int(res.blocks.n_blocks), fine_cells=int(summary.get("fine_cells") or 0),
                       min_sj=float(q["min_sj"]), min_sj_coarse=float(summary.get("min_sj_coarse") or 0.0),
                       inverted=int(q["inverted"]))
        report.update(state="done", strategy=res.strategy,
                      scores={n: {"value": s.value, "reasons": s.reasons, "missing": s.missing} for n, s in res.scores.items()},
                      features=[{"kind": f.kind, "confidence": f.confidence, "reasons": f.reasons} for f in res.features],
                      timings=res.timings, outputs=res.outputs, blocks=summary,
                      reference=compare_reference(summary, case.reference),
                      warnings=list(res.blocks.meta.get("warnings") or []),
                      stages=list(res.blocks.meta.get("stages") or []))
        if case.accept:
            report["accept"] = check_accept(summary, case.accept)
            report["accepted"] = all(v["ok"] for v in report["accept"].values())
        res.blocks.save(ws / "blocks.json")
    except Exception as exc:
        report.update(state="failed", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc(),
                      timings=timings)
    report["time_s"] = round(time.time() - t0, 2)
    try:
        manifest = _mesh_manifest(case, report, ctx, metrics, t0, bs=getattr(res, "blocks", None))
        _write(ws / "mesh.json", manifest)
        ctx.emit_trace("hexdp.completed" if report.get("state") == "done" else "hexdp.failed",
                       title=("meshing completed" if report.get("state") == "done"
                              else f"meshing failed: {report.get('error', '')}"),
                       metrics=manifest["metrics"],
                       detail={"case": case.name, "strategy": manifest["strategy"],
                               "ops": manifest["ops"], "error": report.get("error")},
                       knowledge="scaled_jacobian_gate")
    except Exception:  # the manifest and the trace must never break the run
        pass
    _write(ws / "report.json", report)
    _write(ws / "status.json", {"state": report["state"], "pid": os.getpid(), "start": t0, "end": time.time(),
                                "case": str(case.path), "error": report.get("error")})
    return report
