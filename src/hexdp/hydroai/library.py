"""Index a workflow dataset as provenance nodes (sample geometry -> mesh), with web previews of chosen runs.

Dataset layout (as in ui_data/cases):

    WORKFLOWS/<dataset component>/<workflow>/workflow.yaml, summary.csv, runs/<workflow>_<sample>/
        runs/…/out/vtk.vtk            final mesh
        runs/…/stages/index.json      steps of the chain (+ their .vtk / .json)
    SAMPLES/<dataset component>/<sample>/params.json   the machine parameters of the sample

The runs only store absolute paths of the machine they ran on, so a run is linked to its sample through the
dataset component and the sample id (the folder names).

Output (OUT, e.g. PROJECT/meshes/library):

    index.json                        {schema, created, source, workflows: [...], nodes: [...]}
    previews/<node hash>/mesh.json|bin              final mesh
    previews/<node hash>/stages.json                steps, each with its preview
    previews/<node hash>/stages/<NN>.json|bin

    python -m hexdp.hydroai.library WORKFLOWS SAMPLES OUT [--previews first|all|none|s11,s12]
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import yaml

from . import components as C
from . import node as N
from . import preview as PV

SCHEMA = 1


def _bool(x):
    return str(x).strip().lower() in ("true", "1", "yes")


def _float(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def read_summary(path):
    """Rows of summary.csv by sample."""
    if not path.is_file():
        return {}
    with path.open(newline="", encoding="utf-8") as f:
        return {r["sample"]: r for r in csv.DictReader(f)}


def _method(wf):
    """The method part of a workflow (what determines the mesh besides the geometry)."""
    keep = ("strategy", "detectors", "ops", "discretiser", "filler", "params", "mesh_size")
    return {k: wf.get(k) for k in keep if wf.get(k) is not None}


def _names(entries):
    out = []
    for e in entries or []:
        out.append(e if isinstance(e, str) else (e or {}).get("name", "?"))
    return out


def scan(workflows, samples):
    """(workflow entries, nodes) of a dataset; no previews yet."""
    workflows, samples = Path(workflows), Path(samples)
    wf_entries, nodes, geo_seen = [], [], set()
    for wf_file in sorted(workflows.glob("*/*/workflow.yaml")):
        wf_dir = wf_file.parent
        dcomp = wf_dir.parent.name
        wf = yaml.safe_load(wf_file.read_text(encoding="utf-8")) or {}
        target = wf.get("target") or {}
        comp, kind = (target.get("component"), target.get("kind", "cfd")) if target else C.hydroai_component(dcomp)
        rows = read_summary(wf_dir / "summary.csv")
        name = wf_dir.name
        tool = {"name": "hexdp", "version": str((wf.get("origin") or {}).get("hexdp", ""))}
        method = _method(wf)
        entry = {"name": name, "dataset_component": dcomp, "component": comp, "kind": kind,
                 "strategy": _names(wf.get("strategy")), "ops": _names(wf.get("ops")), "exporters": _names(wf.get("exporters")),
                 "accept": wf.get("accept") or {}, "file": str(wf_file.resolve()), "runs": 0, "accepted": 0}
        for run in sorted((wf_dir / "runs").glob(f"{name}_*")):
            if not run.is_dir():
                continue
            sample = run.name[len(name) + 1:]
            pfile = samples / dcomp / sample / "params.json"
            params = json.loads(pfile.read_text(encoding="utf-8")) if pfile.is_file() else {}
            rel = C.relevant(dcomp, params)
            phash = N.params_hash(rel)
            geo_id = N.node_id("geometry", {"component": dcomp, "params": phash})
            if params and geo_id not in geo_seen:
                geo_seen.add(geo_id)
                nodes.append(N.make_node("geometry", {"component": dcomp, "params": phash}, component=comp, dataset_component=dcomp,
                                         tool={"name": "axmach"}, config={"sample": sample},
                                         outputs=[str(p) for p in (pfile.parent / "passage.step", pfile.parent / "roles.json") if p.exists()],
                                         status="done", sample=sample, params=rel, params_hash=phash))
            row = rows.get(sample, {})
            accepted = _bool(row.get("accepted"))
            status = "accepted" if accepted else (row.get("state") or "unknown")
            metrics = {k: v for k, v in {"min_sj": _float(row.get("min_sj_fine")), "blocks": _float(row.get("blocks")),
                                          "cells": _float(row.get("fine_cells")), "time_s": _float(row.get("time_s"))}.items() if v is not None}
            stage_index = run / "stages" / "index.json"
            mesh = N.make_node(
                "mesh", {"component": dcomp, "kind": kind, "workflow": name, "method": N.digest(method), "params": phash, "tool": tool},
                component=comp, kind=kind, dataset_component=dcomp, tool=tool,
                config={"workflow": name, "sample": sample}, workflow=name, sample=sample,
                inputs=[{"id": geo_id, "role": "passage"}] if params else [],
                outputs=[str(p) for p in (run / "out" / "vtk.vtk",) if p.exists()],
                status=status, metrics=metrics, retention="full",
                params=rel, params_hash=phash, run=str(run.resolve()),
                stages=len(json.loads(stage_index.read_text())) if stage_index.is_file() else 0,
                note=row.get("stages", ""), preview=None)
            nodes.append(mesh)
            entry["runs"] += 1
            entry["accepted"] += accepted
        wf_entries.append(entry)
    return wf_entries, nodes


def make_preview(mesh_node, out):
    """Previews of one mesh node (final mesh and every stage file); returns the folder name below out/previews."""
    run = Path(mesh_node["run"])
    folder = mesh_node["id"].split(":", 1)[1]
    dest = Path(out) / "previews" / folder
    final = run / "out" / "vtk.vtk"
    if final.is_file():
        PV.convert(final, dest, "mesh", extra={"node": mesh_node["id"]})
    steps = []
    idx = run / "stages" / "index.json"
    if idx.is_file():
        for st in json.loads(idx.read_text(encoding="utf-8")):
            vtk = [f for f in st.get("files", []) if f.endswith(".vtk")]
            entry = {k: st.get(k) for k in ("n", "method", "label", "note", "blocks") if st.get(k) is not None}
            if vtk and (run / "stages" / vtk[0]).is_file():
                name = f"{int(st.get('n', len(steps) + 1)):02d}"
                meta = PV.convert(run / "stages" / vtk[0], dest / "stages", name)
                entry.update(preview=f"stages/{name}.json", stats=meta["stats"])
            steps.append(entry)
        if final.is_file():
            steps.append({"n": len(steps) + 1, "method": "fill", "label": "final mesh", "note": "fine hex mesh", "preview": "mesh.json"})
        (dest / "stages.json").write_text(json.dumps(steps, indent=1) + "\n", encoding="utf-8")
    return folder


def _chosen(nodes, how):
    """Mesh nodes that get a preview: none | all | first (first accepted run per workflow) | comma list of samples."""
    meshes = [n for n in nodes if n["type"] == "mesh"]
    if how == "none":
        return []
    if how == "all":
        return meshes
    if how == "first":
        out, seen = [], set()
        for n in meshes:
            if n["workflow"] not in seen and n["status"] == "accepted":
                seen.add(n["workflow"])
                out.append(n)
        return out
    wanted = {s.strip() for s in how.split(",") if s.strip()}
    return [n for n in meshes if n["sample"] in wanted]


def build_library(workflows, samples, out, previews="first", log=print):
    """Write OUT/index.json (and the previews); returns the index dict. Existing previews are kept."""
    out = Path(out)
    wf_entries, nodes = scan(workflows, samples)
    chosen = {n["id"] for n in _chosen(nodes, previews)}
    for n in nodes:
        if n["type"] != "mesh":
            continue
        folder = n["id"].split(":", 1)[1]
        if n["id"] in chosen and not (out / "previews" / folder / "mesh.json").is_file():
            log(f"preview {n['workflow']} {n['sample']}")
            make_preview(n, out)
        if (out / "previews" / folder / "mesh.json").is_file():
            n["preview"] = f"previews/{folder}"
    index = {"schema": SCHEMA, "created": N.make_node("result", {})["created"], "tool": N.tool_info(),
             "source": {"workflows": str(Path(workflows).resolve()), "samples": str(Path(samples).resolve())},
             "workflows": wf_entries, "nodes": nodes}
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "index.json.tmp"
    tmp.write_text(json.dumps(index, indent=1) + "\n", encoding="utf-8")
    tmp.replace(out / "index.json")
    return index


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m hexdp.hydroai.library", description=__doc__.split("\n\n")[0])
    ap.add_argument("workflows", type=Path, help="folder <component>/<workflow>/workflow.yaml (e.g. ui_data/cases/workflows)")
    ap.add_argument("samples", type=Path, help="folder <component>/<sample>/params.json (e.g. .../data/axmach_2026-12)")
    ap.add_argument("out", type=Path, help="output folder (e.g. PROJECT/meshes/library)")
    ap.add_argument("--previews", default="first", help="first (default: one accepted run per workflow) | all | none | s11,s12")
    a = ap.parse_args(argv)
    idx = build_library(a.workflows, a.samples, a.out, a.previews)
    meshes = [n for n in idx["nodes"] if n["type"] == "mesh"]
    print(f"{len(idx['workflows'])} workflows, {len(meshes)} meshes ({sum(1 for n in meshes if n['preview'])} with preview) -> {a.out / 'index.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
