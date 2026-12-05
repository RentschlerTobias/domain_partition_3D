"""Op plugin ``gate_block_opt``: the recovery chain of a workflow. If the block structure fails the validity gate
(inverted cells, or min scaled Jacobian below ``min_sj``), run ``block_opt`` on it; otherwise pass it through.

block_opt keeps the topology and the cell counts. Its own Hausdorff / chord guard decides whether its result is
accepted; a rejected result means the input is kept (and the gate stays failed). The decision and the block_opt
report go to the workspace (``gate_block_opt.json``).
"""

from __future__ import annotations

import json


from hexdp.contracts import ParamSpec, Score

# the night-run recovery settings (lg-u5-t900): local_then_global, tangled start global, active-set untangling
RECOVERY = {"mode": "local_then_global", "tangled_start": "global", "untangle_active": 0.3, "improve_active": 0.3,
            "untangle_share": 0.6}


def fine_gate(bs, min_sj):
    """(passed, min scaled Jacobian, inverted cells) over all fine cells."""
    from hexdp.core.blockstructure import grid_cells, hex_corner_jacobians

    js, inv = [], 0
    for G in bs.grids:
        J = hex_corner_jacobians(bs.fine_points[grid_cells(G)]).min(1)
        js.append(float(J.min()))
        inv += int((J <= 0).sum())
    m = min(js)
    return (inv == 0 and m >= min_sj), m, inv


class GateBlockOptOp:
    """block_opt only when the validity gate fails (0 inverted cells, min sJ >= min_sj)."""

    name = "gate_block_opt"
    params = {
        "min_sj": ParamSpec(0.05, "gate: min scaled Jacobian of the fine cells", lower=0),
        "time_limit": ParamSpec(900.0, "block_opt time limit", unit="s", lower=0),
        "threads": ParamSpec(4, "block_opt torch threads", lower=1),
        "max_inverted": ParamSpec(-1, "run block_opt only when at most this many fine cells are inverted (a time "
                                  "budget for datasets: heavily tangled starts were never recovered; -1 = always)"),
        "use_coupled_start": ParamSpec(False, "use block_opt's coupled start (TFI re-fill with matched periodic sides) "
                                       "when the optimised result is rejected and the start passes the gate; off: "
                                       "the start is not checked by the Hausdorff guard (blade deviation seen: "
                                       "1.2e-3 of the diagonal vs 7e-5 for turbo_passage)"),
        "cad_surfaces": ParamSpec(True, "give block_opt the CAD faces (triangulated) as reference surfaces"),
        "cad_size_rel": ParamSpec(0.001, "element size of that triangulation, fraction of the bounding box diagonal",
                                  lower=1e-5),
        "stop_sj": ParamSpec(0.1, "block_opt stops as soon as min sJ reaches this (saves time; 0 = run to the limit)",
                             lower=0),
    }

    def applicable(self, bs, geo):
        if not bs.grids:
            return Score.no("needs the fine block grids", missing=("fine grids",))
        return Score(0.5, ["gate check, block_opt on failure"])

    def apply(self, bs, geo, params, ctx):
        from hexdp.opt import block_opt

        ok, m, inv = fine_gate(bs, params["min_sj"])
        hopeless = params["max_inverted"] >= 0 and inv > params["max_inverted"]
        rep = {"input": {"min_sj": m, "inverted": inv, "gate": ok}, "ran": not ok and not hopeless,
               "skipped_inverted": bool(not ok and hopeless)}
        if not ok and not hopeless:
            p = dict(RECOVERY, time_limit=params["time_limit"], stop_sj=params["stop_sj"])
            names = bs.meta.get("surface_names") or {}
            path = str(getattr(geo, "path", "") or "")
            if (params["cad_surfaces"] and names and not bs.meta.get("reference_surfaces")
                    and path.lower().endswith((".step", ".stp", ".brep"))):
                # block_opt's reference surfaces = the CAD faces themselves (the surface tags are CAD face tags;
                # a strategy that names its own reference surfaces, e.g. composite, is left to block_opt; else the start boundary, against
                # which every tangential node move on a curved wall counts as a Hausdorff growth)
                from hexdp.opt.surfaces import write_cad_npz
                write_cad_npz(path, list(names), ctx.workspace / "cad_surfaces.npz", params["cad_size_rel"])
            bs_in = bs
            block_opt.emit_baseline(ctx, bs)     # educational stage: blocks / min sJ before the recovery
            out, r = block_opt.run(bs, p, verbose=True, threads=params["threads"], workspace=ctx.workspace)
            r.pop("log", None)
            if r.get("trace") or out is not bs or r["result"]["min_sj"] > r["input"]["min_sj"]:
                block_opt.emit_progress(ctx, r)  # the vertices moved: show how min sJ rose
            rep["block_opt"] = r
            # block_opt's own contract: a rejected result keeps the input, or, when the periodic sides were coupled,
            # the coupled start (its TFI re-fill with both periodic sides matched). That start is used when it
            # passes the gate (flag coupled_start); a rejected optimised result is never used.
            use_start = (params["use_coupled_start"] and not r.get("accepted") and r.get("coupled") and out is not bs
                         and fine_gate(out, params["min_sj"])[0])
            rep["coupled_start"] = bool(use_start)
            if r.get("accepted") or use_start:
                # block_opt keeps topology and counts: carry the strategy's roles, interfaces and helpers over.
                # The strategy's roles and periodic interface (with its transform) stay valid: block_opt moves
                # nodes only, so the corner ids and the face keys are the same
                faces = out.faces()
                if all(k in faces for k in bs.face_info):
                    out.face_info = dict(bs.face_info)
                    out.interfaces = list(bs.interfaces)
                else:
                    raise RuntimeError("gate_block_opt: block_opt renumbered the block faces; roles cannot be kept")
                for k, v in bs.meta.items():
                    out.meta.setdefault(k, v)
                for k in ("_passage", "_roles"):
                    if hasattr(bs, k):
                        setattr(out, k, getattr(bs, k))
                out.meta["block_opt"] = True
                bs = out
            ok2, m2, inv2 = fine_gate(bs, params["min_sj"])
            rep["output"] = {"min_sj": m2, "inverted": inv2, "gate": ok2, "accepted": bool(r.get("accepted")),
                             "coupled_start": bool(use_start)}
            block_opt.emit_result(ctx, bs_in, bs, r,
                                  r["result"] if (r.get("accepted") or use_start) else r["input"])
        if rep["ran"]:
            r = rep["block_opt"]
            why = r.get("rejected") or (r.get("periodic") or {}).get("coupled_result_rejected") or ""
            if not r.get("accepted") and not rep["coupled_start"]:
                bs.meta.setdefault("warnings", []).append(
                    f"gate_block_opt: block_opt result rejected ({why or 'no improvement'}; stop: "
                    f"{r.get('stop_reason')}, its result min sJ {(r.get('result') or {}).get('min_sj', float('nan')):.4f}, "
                    f"{(r.get('result') or {}).get('inverted')} inverted) - the input is returned unchanged")
            elif not rep["output"]["gate"]:
                bs.meta.setdefault("warnings", []).append(
                    f"gate_block_opt: block_opt accepted but the gate still fails (min sJ {rep['output']['min_sj']:.4f}, "
                    f"{rep['output']['inverted']} inverted; stop: {r.get('stop_reason')}) - more time_limit, another "
                    "start layout or another topology")
        elif rep["skipped_inverted"]:
            bs.meta.setdefault("warnings", []).append(
                f"gate_block_opt: skipped, {inv} inverted cells > max_inverted {params['max_inverted']}")
        out_q = rep.get("output") or rep["input"]
        bs.meta.setdefault("stages", []).append(
            {"stage": "gate_block_opt", "action": "pass" if ok else ("skipped" if hopeless else
                                                                     ("accepted" if rep["output"]["accepted"] or rep["coupled_start"]
                                                                      else "rejected")),
             "min_sj": float(out_q["min_sj"]), "inverted": int(out_q["inverted"])})
        (ctx.workspace / "gate_block_opt.json").write_text(json.dumps(rep, indent=1, default=float))
        what = "pass" if ok else ("skipped: too many inverted cells" if hopeless else "block_opt")
        ctx.decide("gate_block_opt", what,
                   [f"input min sJ {m:.4f}, inverted {inv}"] + ([f"output {rep['output']}"] if "output" in rep else []))
        return bs
