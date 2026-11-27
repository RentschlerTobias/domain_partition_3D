"""Strategy plugin ``tistos_keepbl_blade``: the whole tistos keep-BL chain with the blade inserted, for one sample.

    dtOO case (case/mesh.msh) -> tet_prep -> AlgoHex -> beam collapse -> divisions (tfi) -> core sample.npz
    -> blade_ring B1-B7 (O-ring round the blade, exact dtOO geometry, fine mesh, checkMesh) -> gate
    -> block_opt recovery when the gate fails (``run_blade``).

Every stage is skipped when its output is already in the workspace (``reuse:`` of a workflow copies the files of
an earlier run in), so AlgoHex (minutes to hours) is not rerun for a sample that has hex_hex_x.ovm / blocks.vtk.
The result folder ``<workspace>/result`` holds report.json (gate, stages, path), blocks_blade.npz / .vtk, mesh.vtk,
checkMesh.log, ... (see ``run_blade``). The returned block structure is the final one (core + ring blocks).
"""

from __future__ import annotations

import json
import os
import shutil
import types
from pathlib import Path

from hexdp.contracts import ParamSpec, Score
from hexdp.core.geometry import Source
from hexdp.pipeline.legacy import run_module


class TistosKeepBLBladeStrategy:
    """keep-BL AlgoHex core (12 blocks) + blade O-ring (4 blocks) = 16 blocks on the exact dtOO geometry."""

    name = "tistos_keepbl_blade"
    params = {
        "target_h": ParamSpec(0.05, "target cell size of the fine mesh", unit="m", lower=0),
        "n": ParamSpec(2000, "AlgoHex sizing parameter -n (only if the core has to be generated)", lower=1),
        "hausdorff_tol": ParamSpec(0.1, "beam collapse: absolute Hausdorff tolerance (keep-BL datagen value)",
                                   lower=0),
        "dtoo_demo": ParamSpec("/dtOO/demo/tistos", "dtOO tistos demo case copied to build case/ when it is missing",
                               kind="path"),
        "opt_fallback": ParamSpec(True, "block_opt recovery (lg-u5-t900) when the gate fails"),
        "opt_time": ParamSpec(900.0, "block_opt time limit", unit="s", lower=0),
        "opt_threads": ParamSpec(4, "block_opt threads (the job's cores are used when 0)", lower=0),
        "timeout_dtoo": ParamSpec(1800, "dtOO mesh generation", unit="s", lower=1),
        "timeout_blade": ParamSpec(14400, "blade insertion + block_opt in total", unit="s", lower=1),
    }

    def applicable(self, geo, features):
        if geo.source is Source.PARAMS and geo.path:
            return Score(0.9, ["tistos keep-BL runner passage: the geometry is the dtOO parameter file"])
        return Score.no("expects the dtOO parameter file (params.json) of a tistos sample",
                        missing=("tistos params.json",))

    def _stage_timeout(self, ctx, seconds):
        class _T:
            def __enter__(s):
                s.old, ctx.timeout_s = ctx.timeout_s, seconds
            def __exit__(s, *a):
                ctx.timeout_s = s.old
        return _T()

    def run(self, geo, features, params, ctx):
        from hexdp.io.blocks_vtk import read_blocks_vtk

        ws = ctx.workspace
        pj = ws / "params.json"
        if not pj.exists():
            shutil.copyfile(geo.path, pj)
        case = ws / "case"
        if not (case / "mesh.msh").exists():
            shutil.rmtree(case, ignore_errors=True)
            shutil.copytree(params["dtoo_demo"], case)
            with self._stage_timeout(ctx, params["timeout_dtoo"]):
                run_module(ctx, "hexdp.strategies.blade_ring.dtoo_case", ["../params.json"], "dtoo.log", cwd=case,
                           occ=True)
            ctx.decide("tistos_keepbl_blade", "dtOO mesh generated", [str(case / "mesh.msh")])
        else:
            ctx.decide("tistos_keepbl_blade", "reuse case/mesh.msh", [str(case)])
        blocks = ws / "blocks.vtk"
        if not blocks.exists() or not (ws / "tet.vtk").exists():
            from hexdp.strategies.algohex.plugin import AlgoHexStrategy
            ah = AlgoHexStrategy()
            p = {k: v.default for k, v in ah.params.items()}
            p.update(n=params["n"], hausdorff_tol=params["hausdorff_tol"], tet_prep="v5", keep_prisms=True,
                     threads=ctx.cores)
            g = types.SimpleNamespace(path=str(case / "mesh.msh"))
            ah.run(g, features, p, ctx)
        else:
            ctx.decide("tistos_keepbl_blade", "reuse core blocks.vtk / tet.vtk", [str(blocks)])
        if not (ws / "blocks.divisions.json").exists():
            run_module(ctx, "hexdp.fill.tfi",
                       [blocks, "--input-vtk", ws / "tet.vtk", "--target-h", params["target_h"], "--require-lattices",
                        "--solve-divisions", "--apply-divisions", "--out", ws / "tfi.vtk"], "tfi.log")
        if not (ws / "sample.npz").exists():
            run_module(ctx, "hexdp.io.sample_export",
                       [blocks, "--tet", ws / "tet.vtk", "--target-h", params["target_h"], "--n", params["n"],
                        "--params", pj, "--out", ws / "sample.npz", "--check"], "export.log")
        args = [ws, "--target-h", params["target_h"], "--opt-time", params["opt_time"],
                "--threads", params["opt_threads"] or ctx.cores]
        if not params["opt_fallback"]:
            args.append("--no-opt")
        res = ws / "result"
        if not (res / "report.json").exists():
            try:
                with self._stage_timeout(ctx, params["timeout_blade"]):
                    run_module(ctx, "hexdp.strategies.blade_ring.run_blade", args, "blade.log")
            except Exception:
                if not (res / "report.json").exists():
                    raise
                # run_blade exits 1 for a FAIL with a report: the report below carries the reason
        rep = json.loads((res / "report.json").read_text())
        ctx.decide("tistos_keepbl_blade", f"{rep['status']} via {rep.get('path')}",
                   [f"gate {json.dumps({k: rep['gate'].get(k) for k in ('pass', 'min_sj', 'inverted', 'max_nonortho_deg', 'cells')})}",
                    f"failed_stage {rep.get('failed_stage')}"])
        if rep["status"] != "OK":
            raise RuntimeError(f"blade insertion FAILED at {rep.get('failed_stage')} (see {res}/report.json)")
        bs = read_blocks_vtk(res / "blocks_blade.vtk")
        bs.meta["source"] = str(res / "mesh.vtk")
        bs.meta["blade_report"] = str(res / "report.json")
        return bs
