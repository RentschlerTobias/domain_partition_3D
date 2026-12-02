"""Strategy plugin ``composite``: a block structure assembled from building blocks (plugin kind ``blocks``) that a
workflow lists as ``steps``:

    strategy:
      - name: composite
        params:
          steps:
            - {id: rotor, use: dtoo_rotor, params: {fillet: true}}          # inputs: the case geometry
            - {id: hub_surface, use: band_layout, from: [rotor], params: {h: 0.04}}
            - {id: hub, use: revolve_fill, from: [hub_surface], params: {r_bore: 0.15}}
            - {id: blades, use: section_sweep, from: [hub_surface, rotor], params: {h: 0.04}}

Every step gets the results of the steps named in ``from`` (and ``geometry``, the case geometry) and returns a
result; the results that are parts (hexdp.blocks.Part, or a list of parts) are composed into one conforming block structure (coincident
fine nodes merged), boundary faces named by their parts.
"""

from __future__ import annotations

import json
import time

from hexdp import registry
from hexdp.blocks import Part, compose
from hexdp.contracts import ParamSpec, Score, resolve_params


class CompositeStrategy:
    """Block structure from building blocks: input, surface layouts, fills and sweeps per sub-domain, composed at
    conforming interfaces. The steps come from the workflow (params.steps)."""

    name = "composite"
    params = {"steps": ParamSpec([], "list of {id, use, from, params}: building blocks in order"),
              "untangle": ParamSpec(0, "rounds of local untangling of the composed fine mesh (0 = off; boundary nodes "
                                    "and block corners stay fixed)", lower=0)}

    def applicable(self, geo, features):
        return Score(0.3, ["composes building blocks as the workflow lists them (needs params.steps)"])

    def run(self, geo, features, params, ctx):
        steps = params["steps"]
        if not steps:
            raise ValueError("composite: no steps given (params.steps)")
        results, parts, log = {"geometry": geo}, [], []
        for st in steps:
            sid, use = st["id"], st["use"]
            plugin = registry.load("blocks", use)
            src = st.get("from", [])
            src = [src] if isinstance(src, str) else list(src)
            missing = [s for s in src if s not in results]
            if missing:
                raise ValueError(f"step {sid}: unknown input(s) {missing}; known: {sorted(results)}")
            inputs = {"geometry": geo, **{s: results[s] for s in src}}
            t = time.time()
            out = plugin.run(inputs, resolve_params(plugin.params, st.get("params")), ctx)
            results[sid] = out
            new = [out] if isinstance(out, Part) else (
                list(out) if isinstance(out, (list, tuple)) and out and all(isinstance(p, Part) for p in out) else [])
            parts += new
            log.append({"id": sid, "use": use, "time_s": round(time.time() - t, 2),
                        **({"part": new[0].info if len(new) == 1 else {"parts": len(new)}} if new else {})})
            ctx.decide("composite", f"{sid} ({use})", [json.dumps(log[-1], default=float)])
        if not parts:
            raise ValueError("composite: no step produced a part")
        bs, info = compose(parts)
        files = [r["surfaces_file"] for r in results.values() if isinstance(r, dict) and r.get("surfaces_file")]
        if files:            # the exact surfaces the parts were built on: block_opt's reference (opt.surfaces.auto)
            bs.meta["reference_surfaces"] = files[0]
        if params.get("untangle"):
            from hexdp.blocks.untangle import untangle_structure
            t = time.time()
            info["untangle"] = untangle_structure(bs, rounds=int(params["untangle"]))
            ctx.decide("composite", "untangle", [json.dumps(info["untangle"]), f"{time.time() - t:.1f} s"])
        (ctx.workspace / "composite.json").write_text(json.dumps({"steps": log, **info}, indent=1, default=float))
        return bs
