"""Strategy plugin ``turbo_passage``: structured block structure of a periodic blade passage (fluid, boundary
layer at blade, hub and shroud) from the passage CAD and its patch roles.

Topology (default ``c5``): a C-grid around the blade with a wake cut from the trailing edge to the outlet, in
every blade-to-blade layer, times one block layer from hub to shroud: 5 blocks for every passage of a family
(wake lower, lower side, LE cap, upper side, wake upper). The count comes from the method, not from the sample.
See hexdp.strategies.turbo (passage, layer, layout2d, build) for the construction.
"""

from __future__ import annotations

import json

from hexdp.contracts import ParamSpec, Score

TOPOLOGIES = ("c5", "o4w", "o4", "h6")


def _c5_options(value) -> dict:
    if not value:
        return {}
    return dict(value) if isinstance(value, dict) else json.loads(value)


class TurboPassageStrategy:
    """Periodic turbomachinery blade passage (hub, shroud, inlet, outlet, periodic pair, blade): blade-to-blade
    C-grid layers on surfaces of revolution stacked hub -> shroud, periodic faces conforming by construction."""

    name = "turbo_passage"
    params = {
        "roles": ParamSpec("", "roles file (list of roles in face order, or {role: [faces]}); empty: found from "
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
        "c5": ParamSpec("", "options of the c5 layout as JSON or a dict (layout2d.build_c5), e.g. "
                            "{\"cut\": \"periodic\", \"outer_uniform\": 0, \"wake_grading\": true}; empty: defaults"),
    }

    def applicable(self, geo, features):
        from hexdp.core.geometry import Source

        if geo.source is not Source.CAD or not geo.path:
            return Score.no("needs the passage as CAD (BREP/STEP) for exact face evaluation", missing=("cad",))
        try:
            from hexdp.strategies.turbo.passage import Cad, identify_roles

            with Cad(geo.path) as cad:
                roles, notes = identify_roles(cad)
        except Exception as exc:  # noqa: BLE001 - the reason goes to the score
            return Score.no(f"not a periodic blade passage: {exc}")
        return Score(0.9, ["closed periodic blade passage: " + ", ".join(f"{k}={v}" for k, v in roles.items())] + notes)

    def run(self, geo, features, params, ctx):
        from hexdp.strategies.turbo.build import TurboParams, build_passage
        from hexdp.strategies.turbo.layout2d import Counts

        prm = TurboParams(topology=params["topology"],
                          counts=Counts(n_le=params["n_le"], n_side=params["n_side"], n_te=params["n_te"],
                                        n_r=params["n_r"]),
                          n_span=params["n_span"], span_first=params["span_first"], bl_first=params["bl_first"],
                          smooth_iters=params["smooth_iters"], c5=_c5_options(params.get("c5")))
        bs, info = build_passage(geo.path, params["roles"] or None, prm)
        (ctx.workspace / "turbo_passage.json").write_text(json.dumps(info, indent=1, default=float))
        ctx.decide("turbo_passage", f"{info['blocks']} blocks ({prm.topology})",
                   [f"pitch {info['pitch_deg']:.4f} deg, rotation fit rms {info['rotation_rms']:.1e}",
                    f"periodic node match {info['periodic_match']}", *info["notes"]])
        return bs
