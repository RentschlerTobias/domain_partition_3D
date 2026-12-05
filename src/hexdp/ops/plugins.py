"""Op plugin ``block_collapse``: collapse whole block sheets of a block structure, guarded by the CAD.

Wraps ops/block_collapse.py (canada blocking study): CAD classification of nodes, edges and faces
(cad_export, pythonOCC), topological sheet collapse with closure-relation checks, TFI re-fit, quality
and Hausdorff guards, beam search over collapse sequences.
"""

from __future__ import annotations

import copy
import json
import os

from hexdp.contracts import ParamSpec, Score
from hexdp.io.blocks_vtk import read_blocks_vtk, write_blocks_vtk
from hexdp.pipeline.legacy import run_module


def _read_collapse_records(out):
    """records.json of the block_collapse subprocess (beam candidates, winning path, baseline eval) and
    the lightweight dual-sheet geometry (records.json ``sheet_geoms`` or the sheets_viz.json fallback)."""
    recs = {}
    rec_file = out / "records.json"
    if rec_file.exists():
        try:
            recs = json.loads(rec_file.read_text())
        except Exception:
            recs = {}
    geoms = recs.get("sheet_geoms") or {}
    viz = out / "sheets_viz.json"
    if not geoms and viz.exists():
        try:
            geoms = json.loads(viz.read_text())
        except Exception:
            geoms = {}
    return recs, geoms


def _rejected_candidates(records, limit=3):
    """Up to ``limit`` informative rejected beam candidates, one per distinct rejection reason
    (topology, min sJ floor, Hausdorff deviation, ...)."""
    out, seen = [], set()
    for rec in records or []:
        if rec.get("result") != "reject":
            continue
        reason = rec.get("reason") or "guard"
        if reason in seen:
            continue
        seen.add(reason)
        out.append(rec)
        if len(out) >= limit:
            break
    return out


def _sheet_highlight(sheets, geoms, origin, status):
    """The marked sheet faces / dual loop for one candidate sheet (CAD coordinates; the stage web exporter
    transforms them to viewer space), or None when nothing is known about the sheet."""
    sid, g = None, {}
    for s in sheets or []:
        if origin is not None and sorted(s.get("origin") or []) == sorted(origin):
            sid = s.get("id")
            break
    if sid is not None:
        for entry in (geoms.get("sheets") or []):
            if entry.get("id") == sid:
                g = entry
                break
    if not g and origin is not None:
        for entry in (geoms.get("path") or []):
            if sorted(entry.get("sheet_origin") or []) == sorted(origin):
                g = entry
                break
    if sid is None and not g:
        return None
    return {"sheet_id": int(sid) if sid is not None else -1, "status": status,
            "quads": g.get("quads") or [], "dual_loop": g.get("dual_loop") or []}


def _state_eval(out, k, h):
    """The quality eval of the beam-path state after ``k`` collapses (path{k}_h<h>.json), or None."""
    f = out / f"path{k}_h{h}.json"
    if not f.exists():
        return None
    try:
        return json.loads(f.read_text()).get("eval") or None
    except Exception:
        return None


class BlockCollapseOp:
    """Remove block sheets while every CAD entity keeps its blocks and quality / Hausdorff stay in bounds."""

    name = "block_collapse"
    params = {
        "h": ParamSpec(0.0, "TFI fill cell size (<= 0: keep the input resolution)", unit="m"),
        "tol": ParamSpec(0.01, "CAD classification distance tolerance", unit="m", lower=0),
        "sj_floor": ParamSpec("0.05", "min scaled Jacobian: a number, or 'input' = not below the input"),
        "htol": ParamSpec(0.01, "allowed Hausdorff increase over the baseline re-fit", unit="m", lower=0),
        "width": ParamSpec(4, "beam width", lower=1),
        "depth": ParamSpec(8, "beam depth", lower=1),
        "workers": ParamSpec(8, "worker processes", lower=1),
        "cad": ParamSpec("", "CAD solid for the classification (default: the geometry's file)", kind="path"),
    }

    def applicable(self, bs, geo):
        if not bs.grids:
            return Score.no("needs the fine block grids (a filled block structure)", missing=("fine grids",))
        if not (getattr(geo, "exact", False) or bs.meta.get("cad")):
            return Score.no("classifies against exact CAD faces", missing=("CAD geometry",))
        n_sheets = len(bs.sheets())
        return Score(0.6, [f"{bs.n_blocks} blocks in {n_sheets} sheets with fine grids; CAD available for the guards",
                           "tries to remove whole sheets (each removes its blocks) while every CAD face, curve and "
                           "point keeps its blocks; how many go is known only after the run (minutes)"])

    def apply(self, bs, geo, params, ctx):
        ws = ctx.workspace
        cad_src = params["cad"] or bs.meta.get("cad") or geo.path
        cad = ws / "cad.npz"
        if not cad.exists():
            run_module(ctx, "hexdp.io.cad_export", [cad_src, cad], "cad_export.log", occ=True)
        src = bs.meta.get("source")
        if not (src and os.path.exists(src)):           # write the structure only if it has no file yet
            src = ws / "blocks_in.vtk"
            write_blocks_vtk(bs, src)
        out = ws / "block_collapse"
        best = out / f"best_h{float(params['h'])}_tfi.vtk"   # block_collapse names it after str(h)
        if not best.exists():
            run_module(ctx, "hexdp.ops.block_collapse",
                       ["--vtk", src, "--cad", cad, "--out", out, "--field", bs.meta.get("block_field", "block"),
                        "--h", params["h"], "--tol", params["tol"], "--sj-floor", params["sj_floor"],
                        "--htol", params["htol"], "--width", params["width"], "--depth", params["depth"],
                        "--workers", params["workers"]], "block_collapse.log")
        h = float(params["h"])
        # ---- educational trace: the dual sheets the beam search sees and the baseline (before any collapse)
        recs, geoms = _read_collapse_records(out)
        sheets = recs.get("sheets") or []
        base_eval = recs.get("baseline") or {}
        base_blocks = int(base_eval.get("blocks", bs.n_blocks))
        base_sj = float(base_eval.get("min_sj", 0.0))
        ctx.emit_trace("block_collapse.sheets_detected", title=f"{len(sheets)} dual sheets detected",
                       metrics={"sheets": len(sheets), "blocks": base_blocks, "min_sj": base_sj},
                       detail={"guard": recs.get("guard", {}),
                               "sheets": [dict(id=s.get("id"), n=s.get("n"), kinds=s.get("kinds"),
                                               blocks2d=s.get("blocks2d"), origin=s.get("origin"))
                                          for s in sheets[:8]],
                               "beam": {"width": params["width"], "depth": params["depth"]}},
                       knowledge="dual_sheet_collapse")
        for cand in _rejected_candidates(recs.get("records"), 3):
            ctx.emit_trace("block_collapse.beam_rejected",
                           title=f"Collapse candidate rejected: {cand.get('reason') or 'guard'}",
                           metrics={"blocks_before": base_blocks, "min_sj_before": base_sj,
                                    "sheet_n": int(cand.get("sheet_n") or 0)},
                           view={"sheet_highlight": _sheet_highlight(sheets, geoms, cand.get("sheet_origin"), "rejected")},
                           detail={"reason": cand.get("reason"), "detail": cand.get("detail"),
                                   "depth": cand.get("depth"), "variant": cand.get("variant")},
                           knowledge="dual_sheet_collapse")
        ctx.step("block_collapse", "baseline", files=[out / f"baseline_h{h}_coarse.vtk", out / f"baseline_h{h}_block_edges.vtk"],
                 title="Dual-sheet collapse baseline",
                 metrics={"blocks": base_blocks, "min_sj": base_sj, "inverted": 0},
                 sheet_highlight=_sheet_highlight(sheets, geoms, sheets[0].get("origin") if sheets else None, "candidate"),
                 note="the input re-filled by the collapse pipeline (no collapse yet)")
        if not best.exists():                          # no sheet could be removed within the guards
            why = ""
            if recs:
                n = len(recs.get("records") or [])
                why = f" ({n} candidate collapses rejected, see block_collapse.log)"
            res = copy.copy(bs)                        # the same blocks, own meta (the input stays as it was)
            res.meta = {**bs.meta, "warnings": [*(bs.meta.get("warnings") or []),
                        f"block_collapse: no admissible collapse{why}; the block structure is unchanged "
                        f"({bs.n_blocks} blocks)"]}
            return res
        best_path = recs.get("best_path") or []
        for k, ent in enumerate(best_path, 1):
            f = out / f"path{k}_h{h}_coarse.vtk"
            if not f.exists() and k == len(best_path):     # the last step is the chosen result
                f = out / f"best_h{h}_coarse.vtk"
            if not f.exists():
                continue
            before = _state_eval(out, k - 1, h) or base_eval
            after = _state_eval(out, k, h) or recs.get("best") or {}
            sid = next((s.get("id") for s in sheets
                        if sorted(s.get("origin") or []) == sorted(ent.get("sheet_origin") or [])), k - 1)
            ctx.step("block_collapse", f"collapse{k}", files=[f, f.with_name(f.name.replace("_coarse", "_block_edges"))],
                     title=f"Collapsed dual sheet #{sid} ({before.get('blocks')} -> {after.get('blocks')} blocks)",
                     metrics={"blocks": int(after.get("blocks", 0)), "blocks_before": int(before.get("blocks", 0)),
                              "min_sj": float(after.get("min_sj", 0.0)),
                              "min_sj_before": float(before.get("min_sj", 0.0)),
                              "inverted": int(after.get("inverted", 0))},
                     sheet_highlight=_sheet_highlight(sheets, geoms, ent.get("sheet_origin"), "collapsed"),
                     note=f"after sheet collapse {k} of the chosen path (sheet {sid}, variant {ent.get('variant')})")
        if not best_path:                              # legacy records without a winning path
            for k, f in enumerate(sorted(out.glob(f"path*_h{h}_coarse.vtk"), key=lambda p: int(p.name[4:].split("_")[0])), 1):
                ctx.step("block_collapse", f"collapse{k}", files=[f, f.with_name(f.name.replace("_coarse", "_block_edges"))],
                         note=f"after sheet collapse {k} of the chosen path")
        res = read_blocks_vtk(best)
        res.meta.update({k: v for k, v in bs.meta.items() if k not in ("source", "block_field")})
        res.meta["source"] = str(best)
        return res
