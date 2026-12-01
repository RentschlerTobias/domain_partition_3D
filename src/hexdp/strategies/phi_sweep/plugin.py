"""Strategy plugin ``phi_sweep``: C-grid phi sweep of a meridional fluid domain closed from wall faces + roles.

Input: a STEP of (unconnected) faces and a roles file (default: ``roles.json`` next to the STEP;
{"faces": [{"index", "role"}], "axis_dir", "sector_deg"}), roles ``wall``, ``far_field``, ``interface``.
Stages (all outputs in the workspace, reused when present):
  1. meridional (pythonOCC): per phi the half-plane sections of all faces, closed into the fluid region by a planar
     arrangement; constructed lines axis / inlet / outlet -> domain/dom_<phi>.json
  2. thin2d: thin walls -> slits (rings: free slits; the wall between two interfaces: boundary mid-curve + attached
     lip slit) -> sections/, cgrid/walls/, cgrid/walls.json
  3. 2D layout: greedy guarded chord collapse (collapse2d --layer-slits: a free slit whose sides each touch only one
     block gets a middle vertex, else its two layer blocks share all corners), or the merges of a family template
  4. sweep3d_c: O/C layer of n_L cells around every thin wall, phi sweep, quarter butterfly on the axis, TFI fill,
     local untangling -> cgrid/sweep_tfi_blocks.vtk
No label numbers: only roles and geometry decide. The domain must be sweepable about z with the same section
topology at every phi (checked in stage 2) over a 90 deg sector (the butterfly splits it at 45 deg).
"""
from __future__ import annotations

import json
from pathlib import Path

from hexdp.contracts import ParamSpec, Score
from hexdp.io.blocks_vtk import read_blocks_vtk
from hexdp.pipeline.legacy import run_module

PARAMS = {
    "roles": ParamSpec("", "roles JSON of the STEP faces (default: roles.json next to the STEP)", kind="path"),
    "phi_step": ParamSpec(2.5, "angle between the meridional sections", unit="deg", lower=0.1),
    "sym_offset": ParamSpec(0.25, "sections at the sector ends are cut this far inside (CAD face seams)", unit="deg",
                            lower=0.0, upper=2.0),
    "thin_ratio": ParamSpec(0.08, "a closed wall polygon is a thin wall when 2A/P < thin_ratio * P/2", lower=0.0,
                            upper=0.5),
    "h2d": ParamSpec(0.1, "2D cell size of the section mesh", unit="m", lower=0),
    "a_core": ParamSpec(0.45, "relative size of the butterfly core on the axis", lower=0.05, upper=0.95),
    "collapse_guard": ParamSpec(0.05, "min scaled Jacobian a 2D chord collapse must keep", lower=0, upper=1),
    "collapse_h": ParamSpec(0.15, "cell size of the collapse guard re-fit", unit="m", lower=0),
    "template": ParamSpec("", "layout_final.json of a reference sample: reuse its merges (same block count for a "
                          "family); empty = greedy collapse on this sample", kind="path"),
    "blunt": ParamSpec(0.0, "knife edges: cut the wall where it is thinner than blunt * wall thickness (changes the "
                       "geometry; 0.1 lifts the canada ring-3 knife TE from sJ 0.036 to 0.054)", lower=0.0, upper=0.5),
    "workers": ParamSpec(2, "worker processes", lower=1),
}


def roles_path(geo_path, params):
    p = Path(params.get("roles") or "")
    return p if str(p) not in ("", ".") else Path(geo_path).with_name("roles.json")


def _wall_step_hint(path) -> str:
    """Name STEPs below the geometry's folder that come with a phi_sweep roles file (an input generator may write
    the fluid domain and the wall faces side by side)."""
    base = Path(path).parent
    found = []
    for st in sorted([*base.glob("*/*.st*p"), *base.glob("*.st*p")]):
        rf = st.with_name("roles.json")
        if st.resolve() == Path(path).resolve() or not rf.is_file():
            continue
        try:
            d = json.load(open(rf))
        except Exception:  # noqa: BLE001
            continue
        if isinstance(d, dict) and isinstance(d.get("faces"), list) and d["faces"] and isinstance(d["faces"][0], dict):
            found.append(str(st.relative_to(base)))
    return f"; a wall-face STEP with such a roles file is next to it: {', '.join(found)}" if found else ""


class PhiSweepStrategy:
    """Closed meridional domain from wall faces + roles, thin walls as O/C-layers, 2.5D phi sweep."""

    name = "phi_sweep"
    params = dict(PARAMS)

    def applicable(self, geo, features):
        from hexdp.backends import available
        if not available("occ"):
            return Score.no("pythonOCC is not installed (meridional sections of the CAD faces)",
                            missing=("backend occ",))
        path = getattr(geo, "path", None)
        if not path or not str(path).lower().endswith((".stp", ".step")):
            return Score.no("phi_sweep reads a STEP of wall faces", missing=("STEP file",))
        rp = roles_path(path, {})
        if not rp.exists():
            return Score(0.1, ["needs a roles file (parameter roles)"], ["roles.json with wall/far_field/interface"])
        d = json.load(open(rp))
        if not (isinstance(d, dict) and isinstance(d.get("faces"), list) and d["faces"]
                and isinstance(d["faces"][0], dict)):
            return Score.no(f"phi_sweep reads a STEP of wall faces with a roles file {{\"faces\": [{{index, role, "
                            f"label}}], \"axis_dir\", \"sector_deg\"}} (roles wall / far_field / interface); "
                            f"{rp.name} next to this geometry has another format (a fluid-domain roles file?)"
                            + _wall_step_hint(path),
                            missing=("wall-face STEP + phi_sweep roles file",))
        roles = {r.get("role") for r in d["faces"]}
        if "far_field" not in roles:
            return Score.no("no face with role far_field: the meridional domain cannot be closed")
        ax = d.get("axis_dir", [0, 0, 1])
        if abs(abs(ax[2]) - 1) > 1e-6:
            return Score.no(f"phi_sweep sweeps about z; the roles file gives the axis {ax}")
        return Score(0.8, ["roles with far field; sweep about z over the sector of the roles file"])

    def run(self, geo, features, params, ctx):
        ws = Path(ctx.workspace)
        rp = roles_path(geo.path, params)
        if not (ws / "domain").is_dir() or not any((ws / "domain").glob("dom_*.json")):
            run_module(ctx, "hexdp.strategies.phi_sweep.meridional",
                       ["--step", geo.path, "--roles", rp, "--out", ws, "--phi-step", params["phi_step"],
                        "--sym-offset", params["sym_offset"]], "meridional.log", occ=True)
        if not (ws / "cgrid" / "walls.json").exists():
            run_module(ctx, "hexdp.strategies.phi_sweep.thin2d", ["--dir", ws, "--thin-ratio", params["thin_ratio"]],
                       "thin2d.log")
        if not (ws / "layout_final.json").exists():
            if params["template"]:
                run_module(ctx, "hexdp.strategies.phi_sweep.layout_template",
                           ["--dir", ws, "--template", params["template"]], "layout_template.log")
            else:
                run_module(ctx, "hexdp.strategies.sweep.collapse2d",
                           [params["collapse_guard"], params["collapse_h"], "--dir", ws, "--workers",
                            params["workers"], "--layer-slits"], "collapse2d.log")
        out = ws / "cgrid" / "sweep_tfi_blocks.vtk"
        if not out.exists():
            run_module(ctx, "hexdp.strategies.cgrid.sweep3d_c",
                       [params["h2d"], params["a_core"], "--cgrid-dir", ws / "cgrid", "--sweep-dir", ws,
                        "--workers", params["workers"]], "sweep3d_c.log", cwd=ws / "cgrid",
                       env={"HEXDP_CG_BLUNT": str(params["blunt"])})
        bs = read_blocks_vtk(out)
        bs.meta["cad"] = str(geo.path)
        bs.meta["roles"] = str(rp)
        return bs

