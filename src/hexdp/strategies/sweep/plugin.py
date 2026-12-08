"""Strategy plugins ``sweep`` and ``cgrid``: 2.5D phi sweep of a meridional (r-z) block layout.

``sweep``: r-z sections of the CAD domain at phi = 0, step, ..., phi_max (section_rz, pythonOCC) ->
2D layout with greedy chord collapse (collapse2d) -> sweep of every 2D block over [0, 45] and [45, 90]
deg plus a quarter butterfly on the axis, TFI fill (sweep3d).

``cgrid``: as ``sweep`` plus C-layers around thin walls (baffles): wall detection and sections in the
wall CAD (wall_faces, pythonOCC) -> C-grid layout and sweep (sweep3d_c).

Both sweep about the z axis over a 90 deg sector (the 45 deg split of the butterfly) at any position (the start
angle comes from the ``sweep`` detector); applicable() checks that. A domain that reaches the axis gets the
butterfly there; a domain away from the axis (an annulus, e.g. with a hub) needs none and is swept block by block.
Faces are taken from the CAD itself; the roles file is not used. Stage outputs in the workspace are reused.
"""

from __future__ import annotations

from hexdp.contracts import ParamSpec, Score
from hexdp.core.geometry import Source
from hexdp.io.blocks_vtk import read_blocks_vtk
from hexdp.pipeline.legacy import run_module

SWEEP_PARAMS = {
    "phi_step": ParamSpec(2.5, "angle between r-z sections", unit="deg", lower=0.1),
    "phi_max": ParamSpec(90.0, "sector angle (the layout assumes a 45 deg mid section)", unit="deg", choices=(90.0,)),
    "h2d": ParamSpec(0.1, "2D cell size of the section mesh", unit="m", lower=0),
    "a_core": ParamSpec(0.45, "relative size of the butterfly core on the axis", lower=0.05, upper=0.95),
    "collapse_guard": ParamSpec(0.1, "min scaled Jacobian a chord collapse must keep", lower=0, upper=1),
    "collapse_h": ParamSpec(0.15, "cell size of the collapse guard re-fit", unit="m", lower=0),
    "workers": ParamSpec(8, "worker processes", lower=1),
}


def _sweep_score(geo, features, name):
    import numpy as np

    rej = next((f for f in features if f.kind == "sweep_rejected"), None)
    if rej is not None:                     # the geometric reason first: it holds for any source
        return Score.no("sweep test failed: " + "; ".join(rej.reasons[1:]))
    if geo.source is not Source.CAD:
        return Score.no(f"{name} slices exact CAD faces (STEP/BREP)", missing=("CAD domain solid",))
    sw = next((f for f in features if f.kind == "sweep"), None)
    if sw is None:
        return Score(0.1, ["no sweep test result: assumes a rotational 0-90 deg sector"],
                     missing=["sweep feature (add the 'sweep' detector)"])
    a, p = np.array(sw.data["axis_direction"]), np.array(sw.data["axis_point"])
    scale = float(np.linalg.norm(np.subtract(*geo.bbox())))
    if abs(abs(a[2]) - 1) > 1e-3 or np.linalg.norm(p[:2]) > 1e-3 * scale:
        return Score.no(f"{name} sweeps about the z axis through the origin; the axis is {np.round(a, 3).tolist()} "
                        f"through {np.round(p, 3).tolist()}", missing=("transform to the z axis",))
    if abs(sw.data["angular_span_deg"] - 90.0) > 0.5:
        return Score.no(f"{name} needs a 90 deg sector (45 deg mid section), the domain spans "
                        f"{sw.data['angular_span_deg']:.1f} deg")
    return Score(round(0.8 * sw.confidence + 0.1, 3), ["sweep test passed"] + sw.reasons)


def sector_start(features, phi_max=90.0) -> float:
    """Start angle (deg) of the swept sector: the mid angle of the ``sweep`` detector minus phi_max / 2 (the mid
    angle is exact for a faceted sector, the ends are not); 0 when unknown."""
    sw = next((f for f in features if f.kind == "sweep"), None)
    if sw is None or "mid_deg" not in sw.data:
        return 0.0
    phi0 = float(sw.data["mid_deg"]) - phi_max / 2
    phi0 = (phi0 + 180.0) % 360.0 - 180.0
    return 0.0 if abs(phi0) < 1e-3 else phi0


def rotate_vtk_about_z(src, dst, deg):
    """Copy of a VTK mesh rotated by deg about the z axis (sector frame -> CAD frame)."""
    import meshio
    import numpy as np
    m = meshio.read(src)
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    P = np.asarray(m.points, float).copy()
    P[:, :2] = P[:, :2] @ np.array([[c, s], [-s, c]])
    m.points = P
    meshio.write(dst, m, binary=True)
    return dst


def prepare_sections_and_layout(geo, params, ctx, phi0=0.0):
    """sections/ and layout_final.json in the workspace (reused when present). The sections are cut at
    phi0 + [0, phi_max] and stored in the sector frame [0, phi_max]."""
    ws = ctx.workspace
    if not (ws / "sections").is_dir() or not any((ws / "sections").glob("sec_*.json")):
        n = int(round(params["phi_max"] / params["phi_step"]))
        phis = [f"{params['phi_step'] * i:g}" for i in range(n + 1)]
        if phi0:
            ctx.decide("sweep", f"the sector starts at {phi0:.2f} deg: sections in the sector frame, result rotated back",
                       [])
        run_module(ctx, "hexdp.strategies.sweep.section_rz", ["--brep", geo.path, "--phi0", f"{phi0:.6f}", *phis],
                   "section_rz.log", occ=True)
    else:
        ctx.decide("sweep", "reuse sections/", [str(ws / "sections")])
    if not (ws / "layout_final.json").exists():
        run_module(ctx, "hexdp.strategies.sweep.collapse2d",
                   [params["collapse_guard"], params["collapse_h"], "--dir", ws, "--workers", params["workers"]],
                   "collapse2d.log")
    else:
        ctx.decide("sweep", "reuse layout_final.json", [str(ws / "layout_final.json")])


class SweepStrategy:
    """2.5D phi sweep of a collapsed r-z section layout, quarter butterfly on the axis, TFI fill."""

    name = "sweep"
    params = dict(SWEEP_PARAMS)

    def applicable(self, geo, features):
        from hexdp.backends import available
        if not available("occ"):
            return Score.no("pythonOCC is not installed (exact CAD sections; see docs/backends.md)",
                            missing=("backend occ",))
        return _sweep_score(geo, features, self.name)

    def run(self, geo, features, params, ctx):
        phi0 = sector_start(features, params["phi_max"])
        prepare_sections_and_layout(geo, params, ctx, phi0)
        out = ctx.workspace / "sweep_tfi_blocks.vtk"
        if not out.exists():
            run_module(ctx, "hexdp.strategies.sweep.sweep3d", [params["h2d"], params["a_core"], "--dir", ctx.workspace],
                       "sweep3d.log")
        if phi0:
            import json
            fr = ctx.workspace / "sections" / "frame.json"
            phi0 = json.loads(fr.read_text())["phi0_deg"] if fr.exists() else phi0   # snapped to the CAD
        sweep_steps(ctx, "sweep", ctx.workspace, phi0)    # after the snap: the blocks are rotated by the snapped phi0
        if phi0:
            out = rotate_vtk_about_z(out, ctx.workspace / "sweep_tfi_blocks_cad_frame.vtk", phi0)
        bs = read_blocks_vtk(out)
        bs.meta["cad"] = geo.path
        return bs


class CGridStrategy:
    """Sweep with C-layers (graded wall layer) around thin walls, which stay inside the domain as baffles."""

    name = "cgrid"
    params = dict(SWEEP_PARAMS, wall_cad=ParamSpec("", "CAD with the thin walls (STEP); required", kind="path"))

    def applicable(self, geo, features):
        from hexdp.backends import available
        if not available("occ"):
            return Score.no("pythonOCC is not installed (exact CAD sections; see docs/backends.md)",
                            missing=("backend occ",))
        s = _sweep_score(geo, features, self.name)
        if not s.ok:
            return s
        walls = next((f for f in features if f.kind == "thin_wall"), None)
        if walls is None:
            return Score(s.value * 0.9, s.reasons + ["needs the wall CAD as parameter wall_cad"],
                         s.missing + ["thin_wall feature (detector, plan step 3)"])
        return Score(min(1.0, s.value + 0.1), s.reasons + walls.reasons, s.missing)

    def run(self, geo, features, params, ctx):
        if not params["wall_cad"]:
            raise ValueError("cgrid needs parameter wall_cad (the STEP with the thin walls)")
        if sector_start(features, params["phi_max"]):
            raise ValueError("cgrid needs the sector at 0..90 deg (the wall sections are not rotated yet); "
                             f"this one starts at {sector_start(features, params['phi_max']):.1f} deg")
        prepare_sections_and_layout(geo, params, ctx)
        cg = ctx.workspace / "cgrid"
        cg.mkdir(exist_ok=True)
        if not (cg / "walls.json").exists():
            run_module(ctx, "hexdp.strategies.cgrid.wall_faces",
                       ["--step", params["wall_cad"], "--brep", geo.path, "--out", cg], "wall_faces.log", cwd=cg, occ=True)
        out = cg / "sweep_tfi_blocks.vtk"
        if not out.exists():
            run_module(ctx, "hexdp.strategies.cgrid.sweep3d_c",
                       [params["h2d"], params["a_core"], "--cgrid-dir", cg, "--sweep-dir", ctx.workspace,
                        "--workers", params["workers"]], "sweep3d_c.log", cwd=cg)
        sweep_steps(ctx, "cgrid", cg)
        bs = read_blocks_vtk(out)
        bs.meta["cad"] = geo.path
        return bs


def _layout_phi(path) -> float | None:
    """Angle in the file name `..._phi<deg>.vtk`; integer or decimal (`_phi12.5`), None if absent.
    Writers may truncate fractional angles to integers in the name, so the name is only as exact as they made it."""
    import re
    m = re.search(r"_phi(\d+(?:\.\d+)?)\.vtk$", str(path))
    return float(m.group(1)) if m else None


def _layout_quads(path):
    """(points (n, 2) = (r, z), quads (m, 4), block ids) of a layout2d VTK, None if unreadable."""
    import meshio
    import numpy as np
    try:
        m = meshio.read(path)
        idx = [i for i, c in enumerate(m.cells) if c.type == "quad"]
        Q = np.vstack([m.cells[i].data for i in idx])
        blk = m.cell_data.get("block")
        ids = np.concatenate([np.asarray(blk[i]).ravel() for i in idx]) if blk else None
        return np.asarray(m.points, float)[:, :2], Q, ids
    except Exception:                       # unreadable / foreign file: the plain files step still covers it
        return None


def sweep_steps(ctx, method, d, phi0=0.0):
    """The steps of a sweep for a step-by-step view: the 2D block layouts of the meridional sections, then the
    swept blocks with straight edges (before the TFI that bends them onto the CAD)."""
    from pathlib import Path

    d = Path(d)
    lay = sorted(d.glob("layout2d*_phi*.vtk"))
    if lay:
        ctx.step(method, "layout2d", files=lay, note="2D block layout of the meridional sections (one file per angle)")
        for f in lay:       # one step (web.json + trace event) per section, placed in 3D at phi (CAD frame)
            phi, q = _layout_phi(f), _layout_quads(f)
            if phi is None or q is None:
                continue
            ctx.step(method, (f"layout2d_phi{int(phi):02d}" if phi == int(phi) else f"layout2d_phi{phi:g}".replace(".", "p")), quads=q, surface={"kind": "meridional", "phi_deg": phi + phi0},
                     title=f"{method}: meridional section at phi {phi + phi0:g} deg",
                     note=f"2D block layout of the meridional (r, z) section at phi {phi + phi0:g} deg (CAD frame)")
    if (d / "sweep_noTFI_blocks.vtk").exists():
        ctx.step(method, "swept", files=[d / "sweep_noTFI_blocks.vtk", d / "sweep_block_edges.vtk"],
                 note="blocks swept about the axis, before the TFI onto the CAD")
