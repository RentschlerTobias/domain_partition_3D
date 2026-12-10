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

import numpy as np

from hexdp.contracts import ParamSpec, Score
from hexdp.io.blocks_vtk import read_blocks_vtk
from hexdp.pipeline.legacy import run_module
from hexdp.strategies.phi_sweep import patches as pa

PARAMS = {
    "wall_cad": ParamSpec("", "STEP of the wall faces (with a phi_sweep roles.json next to it); empty: the geometry "
                          "itself when it is such a STEP, else the one wall-face STEP below the geometry's folder "
                          "(e.g. walls/walls.step next to a closed fluid domain)", kind="path"),
    "roles": ParamSpec("", "roles JSON of the wall faces (default: roles.json next to the wall STEP)", kind="path"),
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
    "workers": ParamSpec(2, "worker processes of the 2D collapse and the sweep, inside the job's CPUs (more workers, up "
                         "to the core count: shorter run time, same result)", lower=1),
}


def roles_path(geo_path, params):
    p = Path(params.get("roles") or "")
    return p if str(p) not in ("", ".") else Path(geo_path).with_name("roles.json")


def _fine_hexes(bs):
    import hexdp.core.blockstructure as blk

    return np.vstack([blk.grid_cells(G) for G in bs.grids])


def _boundary_quads(bs, ws):
    """The boundary quads the patch sidecar/labelling is keyed on: those of cgrid/boundary_pts.npz when they
    belong to these fine points, else the fine boundary faces of the hexes of the block VTK."""
    f = Path(ws) / "cgrid" / "boundary_pts.npz"
    if f.exists():
        Z = np.load(f)
        if "quads" in Z and "pts" in Z \
                and np.array_equal(np.asarray(Z["pts"], float), np.asarray(bs.fine_points, float)):
            return np.asarray(Z["quads"], np.int64)
    return pa.boundary_quads(bs.fine_points, _fine_hexes(bs))


def attach_patches(bs, ws, roles_path, ctx):
    """Name the boundary quads of the fine mesh with OpenFOAM patches (metadata only: the mesh is not touched,
    ``face_info`` stays unset so the block_opt/gate/recovery behaviour is unchanged).

    Reuses ``ws/cgrid/patches.json`` (+ ``boundary_patches.npz``) when it was written for these fine points,
    else labels the quads via ``patches.label_boundary`` and writes the sidecar. Any failure (a PatchError or
    anything else in the labelling) only logs a warning through ``ctx.decide``: ``bs`` is returned unchanged.
    Sets ``bs.meta["patches"]`` (the sidecar path) and ``bs.meta["patch_names"]`` on success.
    """
    try:
        if bs.fine_points is None:
            raise pa.PatchError("no fine points in the block structure")
        quads = _boundary_quads(bs, ws)
        labels = pa.load_sidecar(ws, bs.fine_points)
        if labels is None:
            labels = pa.label_boundary(bs.fine_points, quads, ws, roles_path)
            pa.write_sidecar(ws, bs.fine_points, quads, labels)
        bs.meta["patches"] = str(Path(ws) / "cgrid" / "patches.json")
        bs.meta["patch_names"] = list(labels.names)
    except Exception as e:  # noqa: BLE001  (a patch naming failure must not lose the mesh)
        ctx.decide("phi_sweep", "patch naming skipped, the surface.web.json roles stay as they are",
                   [f"{type(e).__name__}: {e}"])


def _is_wall_roles(rf) -> bool:
    """A phi_sweep roles file: {"faces": [{index, role, label}, ...], ...}."""
    try:
        d = json.load(open(rf))
    except Exception:  # noqa: BLE001
        return False
    return isinstance(d, dict) and isinstance(d.get("faces"), list) and bool(d["faces"]) \
        and isinstance(d["faces"][0], dict)


def _wall_steps(path) -> list[Path]:
    """STEPs below the geometry's folder (not the geometry) that come with a phi_sweep roles file: an input
    generator may write the closed fluid domain and its wall faces side by side."""
    base = Path(path).parent
    return [st for st in sorted([*base.glob("*/*.st*p"), *base.glob("*.st*p")])
            if st.resolve() != Path(path).resolve() and _is_wall_roles(st.with_name("roles.json"))]


def _wall_step_hint(path) -> str:
    found = [str(st.relative_to(Path(path).parent)) for st in _wall_steps(path)]
    return f"; a wall-face STEP with such a roles file is next to it: {', '.join(found)}" if found else ""


def wall_input(geo_path, params) -> tuple[Path | None, str]:
    """(wall STEP, how it was found): parameter wall_cad, else the geometry, else the one wall STEP below its
    folder; (None, why not) when there is none or more than one."""
    given = str(params.get("wall_cad") or "")
    if given not in ("", "."):
        return Path(given), "parameter wall_cad"
    p = Path(geo_path)
    if p.suffix.lower() in (".stp", ".step") and _is_wall_roles(roles_path(p, params)):
        return p, "the geometry"
    found = _wall_steps(p)
    if len(found) == 1:
        return found[0], f"{found[0].relative_to(p.parent)} next to the geometry (parameter wall_cad)"
    if len(found) > 1:
        return None, f"several wall-face STEPs next to the geometry ({', '.join(str(f) for f in found)}): set wall_cad"
    return None, ""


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
        if not path:
            return Score.no("phi_sweep reads a STEP of wall faces", missing=("STEP file",))
        step, how = wall_input(path, {})
        if step is not None and how != "the geometry":   # a closed fluid domain with its wall faces next to it
            sc = self._wall_score(step, {})
            if sc.ok:
                return Score(sc.value, [f"wall faces from {how}", *sc.reasons], sc.missing)
        if not str(path).lower().endswith((".stp", ".step")):
            return Score.no("phi_sweep reads a STEP of wall faces" + (f" ({how})" if how else ""),
                            missing=("STEP file",))
        return self._wall_score(path, {})

    def _wall_score(self, path, params):
        rp = roles_path(path, params)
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
        step, how = wall_input(geo.path, params)
        if step is None:
            raise ValueError("phi_sweep: no wall-face STEP: " + (how or "set wall_cad"))
        rp = roles_path(step, params)
        ctx.decide("phi_sweep", f"wall faces {step.name}", [f"from {how}", f"roles {rp}"])
        if not (ws / "domain").is_dir() or not any((ws / "domain").glob("dom_*.json")):
            run_module(ctx, "hexdp.strategies.phi_sweep.meridional",
                       ["--step", step, "--roles", rp, "--out", ws, "--phi-step", params["phi_step"],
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
        from hexdp.strategies.sweep.plugin import sweep_steps

        sweep_steps(ctx, "phi_sweep", ws / "cgrid")
        bs = read_blocks_vtk(out)
        bs.meta["cad"] = str(step)
        bs.meta["roles"] = str(rp)
        attach_patches(bs, ws, rp, ctx)
        return bs

