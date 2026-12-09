"""Strategy plugin ``turbo_passage``: structured block structure of a periodic blade passage (fluid, boundary
layer at blade, hub and shroud) from the passage CAD and its patch roles.

Topology (default ``c5``): a C-grid around the blade with a wake cut from the trailing edge to the outlet, in
every blade-to-blade layer, times one block layer from hub to shroud: 5 blocks for every passage of a family
(wake lower, lower side, LE cap, upper side, wake upper). The count comes from the method, not from the sample.
See hexdp.strategies.turbo (passage, layer, layout2d, build) for the construction.
"""

from __future__ import annotations

import json

import numpy as np

from hexdp.contracts import ParamSpec, Score

TOPOLOGIES = ("c5", "o4w", "o4", "h6")

# named c5 layouts (same 5-block topology, different vertex / cut placement), see layout2d.build_c5
LAYOUTS = {
    # main default: TE vertex at the largest mu, Hermite wake cut (axial at the outlet)
    "main": {"c5": {}},
    # periodic-relative wake cut, outer wake nodes at the cut's mu, graded wake, outer side nodes following the
    # blade nodes, wake resolution doubled (dev set: runner 11/20 with n_te 32, 9/20 with 16; night T2 29/34 valid
    # with n_te 16 vs 25/34 with main)
    "periodic": {"c5": {"cut": "periodic", "outer_uniform": 0.0, "wake_grading": True, "outer_side": "follow"},
                 "n_te": 32},
    # the same with the default wake resolution (night T2 set: 29/34 with 16 wake cells, 24/34 with 32)
    "periodic16": {"c5": {"cut": "periodic", "outer_uniform": 0.0, "wake_grading": True, "outer_side": "follow"}},
    # TE vertex at the camber tip, cut leaving the TE in the TE direction, then following the periodic sides, wake
    # resolution doubled (a guide vane wake turns with the periodic sides behind it), outer side nodes following
    "camber": {"c5": {"te_point": "camber", "cut": "blend", "outer_uniform": 0.0, "wake_grading": True,
                      "outer_side": "follow"}, "n_te": 32},
}


def _c5_options(value) -> dict:
    if not value:
        return {}
    return dict(value) if isinstance(value, dict) else json.loads(value)


# what each topology does around the blade, for the educational trace (knowledge: turbo_topology_selection)
_TOPOLOGY_TEXT = {
    "c5": "C-grid, 5 blocks: the grid lines wrap the leading edge in a C and leave the trailing edge along a wake "
          "cut to the outlet; LE cap (blade LE -> inlet), lower / upper side (blade side -> periodic side), "
          "wake lower / upper (either side of the cut, TE -> outlet)",
    "o4w": "O4W, 4 blocks: an O-grid around the blade plus a wake block downstream of the trailing edge",
    "o4": "O4, 4 blocks: one O-grid around the blade without a wake block",
    "h6": "H6, 6 blocks: H-blocks around the blade passage without an O-grid",
}


def _emit_roles_analysed(ctx, bs, info, topology):
    """Educational trace: how the passage was read - pitch angle and blade count, the 1-passage periodic
    interface periodic_a -> periodic_b, and the meridional (z, r) channel bounds (knowledge:
    periodicity_and_wake_cut)."""
    pitch = float(info.get("pitch_deg", 0.0))
    blade_count = int(round(360.0 / abs(pitch))) if pitch else 0
    tr = bs.interfaces[0].transform if bs.interfaces else {}
    axis = np.asarray(tr.get("rotation_axis", (0.0, 0.0, 1.0)), float)
    point = np.asarray(tr.get("axis_point", (0.0, 0.0, 0.0)), float)
    d = np.asarray(bs.points, float) - point
    z = d @ axis
    r = np.linalg.norm(d - z[:, None] * axis[None, :], axis=1)
    pm = info.get("periodic_match") or {}
    ctx.emit_trace(
        "turbo_passage.roles_analysed", title="Passage roles and periodicity analysed",
        metrics={"pitch_deg": round(pitch, 6), "blade_count": blade_count,
                 "n_layers": int(info.get("n_layers", 0)),
                 "periodic_nodes_a": int(pm.get("nodes_a", 0)), "periodic_nodes_b": int(pm.get("nodes_b", 0)),
                 "periodic_match_max_dist": float(pm.get("max_dist", 0.0))},
        detail={"topology": topology, "template": _TOPOLOGY_TEXT.get(topology, ""),
                "periodic_mapping": f"periodic_a -> periodic_b, rotation {-pitch:g} deg about the axis",
                "meridional_bounds": {"z": [float(z.min()), float(z.max())],
                                      "r": [float(r.min()), float(r.max())]},
                "roles": {str(k): [str(t) for t in v] for k, v in (info.get("roles") or {}).items()},
                "notes": list(info.get("notes", []))},
        knowledge="periodicity_and_wake_cut")


def _emit_span_stacking(ctx, info, params, topology):
    """Educational trace: the span layers stack from hub to shroud with two-sided boundary-layer
    clustering and Winslow elliptic smoothing (knowledge: span_layer_stacking)."""
    ctx.emit_trace(
        "turbo_passage.span_stacking",
        title=f"Span layers stacked Hub -> Shroud ({topology.upper()})",
        metrics={"n_span": int(params["n_span"]), "n_layers": int(info.get("n_layers", 0)),
                 "span_first": bool(params["span_first"]), "bl_first": bool(params["bl_first"]),
                 "smooth_iters": int(params["smooth_iters"]), "cells": int(info.get("cells", 0))},
        detail={"topology": topology,
                "stacking": f"{info.get('n_layers', 0)} layers stacked from hub to shroud: the 2D block "
                            "layout is the same at every layer and is lifted along the span",
                "clustering": f"two-sided boundary-layer clustering at hub and shroud (span_first "
                              f"{bool(params['span_first'])}, bl_first {bool(params['bl_first'])})",
                "smoothing": f"Winslow elliptic smoothing, {params['smooth_iters']} iterations",
                "counts": dict(info.get("counts", {}) or {})},
        knowledge="span_layer_stacking")


def _emit_quality_gate(ctx, info, params, topology, best):
    """Educational trace: the gate the chosen layout had to pass (0 inverted fine cells, min sJ >=
    ``gate_sj``) (knowledge: scaled_jacobian_gate)."""
    inverted = int(-best[0][1])
    min_sj = float(best[0][2])
    passed = bool(best[0][0]) and min_sj >= params["gate_sj"]
    ctx.emit_trace(
        "turbo_passage.quality_gate",
        title=f"Layout gate: min sJ {min_sj:.4f} ({'passed' if passed else 'below gate'})",
        metrics={"blocks": int(info.get("blocks", 0)), "min_sj": min_sj, "inverted": inverted,
                 "gate_sj": float(params["gate_sj"])},
        detail={"topology": topology, "layout": info.get("layout"),
                "gate": f"min_sj >= {params['gate_sj']} with 0 inverted fine cells",
                "passed": passed, "layouts_tried": list(info.get("layout_tries", []) or [])},
        knowledge="scaled_jacobian_gate")


class TurboPassageStrategy:
    """Periodic turbomachinery blade passage (hub, shroud, inlet, outlet, periodic pair, blade): blade-to-blade
    C-grid layers on surfaces of revolution stacked hub -> shroud, periodic faces conforming by construction."""

    name = "turbo_passage"
    params = {
        "roles": ParamSpec("", "roles file labelling hub, shroud, inlet, outlet, periodic_a, periodic_b, blade "
                               "(formats: hexdp.io.roles_file); empty: roles.json next to the CAD, else found from "
                               "the face graph and the periodic rotation", kind="path"),
        "topology": ParamSpec("c5", "blade-to-blade layout", choices=TOPOLOGIES),
        "n_le": ParamSpec(20, "cells around the leading edge cap (= inlet)", lower=2),
        "n_side": ParamSpec(40, "cells along each blade side (= periodic sides)", lower=2),
        "n_te": ParamSpec(16, "cells along the wake cut (c5) / trailing edge cap", lower=2),
        "n_r": ParamSpec(24, "cells blade -> periodic/inlet (wall-normal sheet)", lower=2),
        "n_span": ParamSpec(24, "cells hub -> shroud", lower=2),
        "span_first": ParamSpec(0.01, "first cell at hub and shroud, fraction of the channel height", lower=0, upper=0.5),
        "bl_first": ParamSpec(0.01, "first cell at the blade, fraction of the wall-normal grid line", lower=0, upper=0.5),
        "smooth_iters": ParamSpec(5000, "max. Winslow iterations per layer", lower=1),
        # c5 layout options (layout2d.build_c5); the defaults keep the behaviour of main
        "te_point": ParamSpec("max_mu", "c5 trailing edge vertex: max_mu, chord, or camber (the point farthest along "
                              "the camber line at the TE: the same physical place on every layer)",
                              choices=("max_mu", "chord", "camber")),
        "cut": ParamSpec("hermite", "c5 wake cut: hermite (axial at the outlet), periodic (keeps its relative "
                         "position between the periodic sides), blend (leaves the TE in the TE direction, then "
                         "turns onto the periodic-relative curve)", choices=("hermite", "periodic", "blend")),
        "cut_blend": ParamSpec(0.3, "cut=blend: fraction of the wake over which the cut turns onto the "
                               "periodic-relative curve", lower=0.01, upper=1.0),
        "outer_uniform": ParamSpec(1.0, "c5: 1 = outer wake nodes uniform in mu, 0 = at the mu of the cut nodes",
                                   lower=0.0, upper=1.0),
        "wake_grading": ParamSpec(False, "c5: the blade-normal grading fades out along the wake cut"),
        "outer_side": ParamSpec("blend", "c5: outer side nodes blend (blade mu and uniform) or follow (the mu of the "
                                "blade nodes they face, shifted to reach the inlet corner)", choices=("blend", "follow")),
        "layouts": ParamSpec("custom,periodic16,camber", "comma list of c5 layouts (topology c5 only; o4w has no "
                             "layouts) tried in order until one passes the gate, e.g. "
                             "'custom,camber,periodic': custom = the options above; presets: main (= the defaults), "
                             "periodic (cut periodic, wake_grading, outer_side follow, n_te 32), periodic16 (the "
                             "same with n_te 16), camber (te_point camber, cut blend, wake_grading, outer_side follow, "
                             "n_te 32)"),
        "gate_sj": ParamSpec(0.05, "gate for the layout choice: min scaled Jacobian of the fine cells; when no layout "
                             "passes, the best one is returned with a warning (job_result 'warnings'), not an error",
                             lower=0),
        "c5": ParamSpec("", "options of the c5 layout as JSON or a dict (layout2d.build_c5), e.g. "
                            "{\"cut\": \"periodic\", \"outer_uniform\": 0, \"wake_grading\": true}; empty: defaults"),
    }

    def applicable(self, geo, features):
        from hexdp.core.geometry import Source

        if geo.source is not Source.CAD or not geo.path:
            return Score.no("needs the passage as CAD (BREP/STEP) for exact face evaluation", missing=("cad",))
        try:
            from hexdp.io import roles_file
            from hexdp.strategies.turbo.passage import Cad, identify_roles, read_roles

            with Cad(geo.path) as cad:
                rf = roles_file.resolve(geo.path)
                if rf is not None:
                    roles = {k: v for k, v in read_roles(rf, cad.faces).items() if v}
                    need = {"hub", "shroud", "inlet", "outlet", "periodic_a", "periodic_b", "blade"}
                    if not need <= set(roles):
                        return Score.no(f"not a periodic blade passage: {rf.name} names no "
                                        f"{', '.join(sorted(need - set(roles)))}")
                    notes = [f"roles from {rf.name}"]
                else:
                    roles, notes = identify_roles(cad)
        except Exception as exc:  # noqa: BLE001 - the reason goes to the score
            return Score.no(f"not a periodic blade passage: {exc}")
        return Score(0.9, ["closed periodic blade passage: " + ", ".join(f"{k}={v}" for k, v in roles.items())] + notes)

    def run(self, geo, features, params, ctx):
        """Build with the first layout of ``layouts`` that passes the gate (0 inverted fine cells, min sJ >=
        ``gate_sj``); when none passes, the best one (fewest inverted cells, then highest min sJ) is returned and
        the workflow's recovery op (gate_block_opt) takes over. Every layout has the same 5-block topology."""
        from hexdp.io import roles_file
        from hexdp.strategies.turbo.build import TurboParams, build_passage, fine_quality
        from hexdp.strategies.turbo.layout2d import Counts

        tries, best = [], None
        for name in [x.strip() for x in str(params["layouts"]).split(",") if x.strip()]:
            if name == "custom":
                c5 = {"te_point": params["te_point"], "cut": params["cut"], "cut_blend": params["cut_blend"],
                      "outer_uniform": params["outer_uniform"], "wake_grading": params["wake_grading"],
                      "outer_side": params["outer_side"]}
                c5.update(_c5_options(params.get("c5")))      # explicit JSON options win
                n_te = params["n_te"]
            elif name in LAYOUTS:
                c5, n_te = dict(LAYOUTS[name]["c5"]), LAYOUTS[name].get("n_te", params["n_te"])
            else:
                raise ValueError(f"turbo_passage: unknown layout {name!r} (custom, {', '.join(LAYOUTS)})")
            prm = TurboParams(topology=params["topology"],
                              counts=Counts(n_le=params["n_le"], n_side=params["n_side"], n_te=n_te,
                                            n_r=params["n_r"]),
                              n_span=params["n_span"], span_first=params["span_first"], bl_first=params["bl_first"],
                              smooth_iters=params["smooth_iters"], c5=c5)
            try:
                bs, info = build_passage(geo.path, roles_file.resolve(geo.path, params["roles"]), prm)
            except Exception as exc:  # noqa: BLE001 - a layout that fails to build is skipped
                tries.append({"layout": name, "error": f"{type(exc).__name__}: {exc}"})
                continue
            q = fine_quality(bs)
            tries.append({"layout": name, "min_sj": q["min_sj"], "inverted": q["inverted"], "n_te": n_te})
            info.update(layout=name, layout_c5=c5)
            key = (q["inverted"] == 0, -q["inverted"], q["min_sj"])
            if best is None or key > best[0]:
                best = (key, bs, info)
            if q["inverted"] == 0 and q["min_sj"] >= params["gate_sj"]:
                break
            if params["topology"] != "c5":      # the presets change c5 options only: one layout for o4w/o4/h6
                break
        if best is None:
            raise RuntimeError(f"turbo_passage: no layout built: {tries}")
        _, bs, info = best
        info["layout_tries"] = tries
        topology = params["topology"]
        _emit_roles_analysed(ctx, bs, info, topology)
        for name, (X, blocks, span) in info.pop("_layers", {}).items():      # the chosen layout only
            Q, ids = [], []
            for b, (_, I) in enumerate(blocks):
                q = np.stack([I[:-1, :-1], I[1:, :-1], I[1:, 1:], I[:-1, 1:]], -1).reshape(-1, 4)
                Q.append(q)
                ids.append(np.full(len(q), b))
            ctx.step("turbo_passage", f"layer2d_{name}", quads=(X, np.vstack(Q), np.concatenate(ids)),
                     title=f"Turbo {topology.upper()} 2D block layout ({info['layout']}, {name})",
                     metrics={"blocks": len(blocks), "topology": topology},
                     knowledge="turbo_topology_selection",
                     surface={"kind": "revolution", "span": float(span), "label": name},
                     note=f"2D block layout of the {name} layer (layout {info['layout']}), the same for every layer; "
                          "the 3D blocks stack these layers from hub to shroud")
        _emit_span_stacking(ctx, info, params, topology)
        _emit_quality_gate(ctx, info, params, topology, best)
        if not best[0][0] or best[0][2] < params["gate_sj"]:
            bs.meta.setdefault("warnings", []).append(
                f"turbo_passage: no layout passed the gate (0 inverted, min sJ >= {params['gate_sj']}); best "
                f"returned: layout {info['layout']}, min sJ {best[0][2]:.4f}, {-best[0][1]} inverted - try other "
                "c5 options or presets via 'layouts', or add the op gate_block_opt after the strategy (run_strategy "
                "ops, block_op, or save_workflow op_params): it runs block_opt only when the gate fails")
        bs.meta.setdefault("stages", []).append(
            {"stage": "turbo_passage", "layout": info["layout"], "min_sj": float(best[0][2]),
             "inverted": int(-best[0][1]),
             "tried": ", ".join(f"{t['layout']}: " + (f"sJ {t['min_sj']:.3f}, {t['inverted']} inv" if "error" not in t
                                                     else "build failed") for t in tries)})
        bs.meta["turbo"] = info
        (ctx.workspace / "turbo_passage.json").write_text(json.dumps(info, indent=1, default=float))
        ctx.decide("turbo_passage", f"{info['blocks']} blocks ({params['topology']}, layout {info['layout']})",
                   [f"pitch {info['pitch_deg']:.4f} deg, rotation fit rms {info['rotation_rms']:.1e}",
                    f"periodic node match {info['periodic_match']}", f"layouts tried: {tries}", *info["notes"]])
        return bs


class TurboSectorStrategy:
    """Bladeless periodic sector of a channel of revolution (draft tube, diffuser): one block, graded at hub and
    shroud, periodic faces conforming by construction (hexdp.strategies.turbo.sector)."""

    name = "turbo_sector"
    params = {
        "roles": ParamSpec("", "roles file labelling the faces hub, shroud, inlet, outlet, periodic_a, periodic_b "
                               "(formats: hexdp.io.roles_file); empty: roles.json next to the CAD", kind="path"),
        "n_t": ParamSpec(60, "cells inlet -> outlet", lower=2),
        "n_span": ParamSpec(24, "cells hub -> shroud", lower=2),
        "n_theta": ParamSpec(24, "cells over the sector angle", lower=2),
        "span_first": ParamSpec(0.01, "first cell at hub and shroud, fraction of the channel height", lower=0,
                                upper=0.5),
    }

    def applicable(self, geo, features):
        from hexdp.core.geometry import Source

        if geo.source is not Source.CAD or not geo.path:
            return Score.no("needs the sector as CAD (BREP/STEP)", missing=("cad",))
        from hexdp.io import roles_file
        from hexdp.strategies.turbo.sector import ROLES as SECTOR_ROLES

        rf = roles_file.default_path(geo.path)
        if rf is None:
            return Score(0.3, ["bladeless periodic sector of revolution: needs the face labels hub, shroud, inlet, "
                               "outlet, periodic_a, periodic_b (parameter roles; no roles.json next to the CAD)"],
                         ["roles file"])
        try:
            labels = set(roles_file.face_labels(rf, len(geo.surfaces) or None))
        except ValueError as exc:
            return Score(0.2, [f"roles file {rf.name}: {exc}"], ["roles file"])
        if "blade" in labels:
            return Score.no(f"{rf.name} labels a blade face: a blade passage, use turbo_passage")
        lack = [r for r in SECTOR_ROLES if r not in labels]
        if lack:
            return Score.no(f"{rf.name} has no face labelled {', '.join(lack)}: not a bladeless sector between "
                            f"hub, shroud, inlet, outlet and a periodic pair (labels: {', '.join(sorted(labels))})")
        extra = sorted(labels - set(SECTOR_ROLES))
        if extra:
            return Score.no(f"{rf.name} has faces besides the six sector roles ({', '.join(extra)}): the domain is "
                            "more than one channel of revolution")
        return Score(0.9, [f"bladeless periodic sector of revolution, roles from {rf.name}: one block, periodic faces "
                           "conforming by construction"])

    def run(self, geo, features, params, ctx):
        from hexdp.io import roles_file
        from hexdp.strategies.turbo.sector import build_sector

        rf = roles_file.resolve(geo.path, params["roles"])
        if rf is None:
            raise ValueError("turbo_sector needs a roles file (parameter roles, or roles.json next to the CAD) "
                             "labelling the faces hub, shroud, inlet, outlet, periodic_a, periodic_b")
        bs, info = build_sector(geo.path, rf, n_t=params["n_t"], n_span=params["n_span"],
                                n_theta=params["n_theta"], span_first=params["span_first"])
        (ctx.workspace / "turbo_sector.json").write_text(json.dumps(info, indent=1, default=float))
        ctx.decide("turbo_sector", "1 block", [f"pitch {info['pitch_deg']:.4f} deg", *info["notes"]])
        return bs


class TurboFoamExporter:
    """OpenFOAM polyMesh of a turbo_passage / turbo_sector result (one patch per role, the periodic pair as cyclic
    patches) and optionally checkMesh; writes <path>.json with the checkMesh numbers. ``keep``: keep the polyMesh
    (<path>/constant/polyMesh, path = <workspace>/out/turbo_foam). ``zone``: one cellZone of that name with all cells.
    ``check``: auto (only when OpenFOAM is installed) | always | never."""

    name = "turbo_foam"
    params = {"keep": ParamSpec(False, "keep the OpenFOAM case (else only checkMesh.log and the json stay)"),
              "zone": ParamSpec("", "name of a cellZone holding all cells (constant/polyMesh/cellZones); empty: none"),
              "check": ParamSpec("auto", "run checkMesh: auto (if OpenFOAM is installed), always (error if missing), never",
                                 choices=("auto", "always", "never"))}
    formats = ("openfoam",)

    def write(self, bs, path, params, ctx):
        import shutil
        from pathlib import Path

        from hexdp.strategies.turbo import foam

        case = Path(path)
        rep = foam.check(bs, case, zone=params["zone"], mode=params["check"])
        js = case.with_suffix(".json")
        js.write_text(json.dumps(rep, indent=1, default=str))
        log = case / "checkMesh.log"
        if not params["keep"]:
            outs = [js]
            if log.exists():
                shutil.copy(log, case.with_name(case.name + "_checkMesh.log"))
                outs.append(case.with_name(case.name + "_checkMesh.log"))
            shutil.rmtree(case, ignore_errors=True)
            return outs
        return [js, case / "constant" / "polyMesh"]
