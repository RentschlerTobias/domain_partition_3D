"""Building block ``ogrid_runner``: block structure of a runner SOLID (blades with root fillet on a hub ring, free tip)
with an O-grid around every blade, made for one periodic sector and turned into the full rotor.

Input: the rotor surfaces (rotor_npz / dtoo_rotor result with ``surfaces_file``): hub radius (or hub contour
``hub_zr``), ring ends z0, z1, bore radius, blade count, and per blade four patches [side_a, le, side_b, te] of the
fillet (from the hub up to the blade side) and of the blade (from the fillet to the tip).

Topology of a sector (blocks: 4 hub + 5 below the cut + 5 blade = 14)::

             tip
         +---------+          blade B: section = O-grid (4 O-blocks along the wall + 1 core along the camber),
         |  blade  |          swept on the rows of the blade surface from the CUT row of the fillet to the tip
         |  O-grid |
      cut ' ------- '         the cut row is where the fillet has turned ``lift_deg`` (45) up from the hub; the blade
     ____/|  stem   |\\____   blocks continue straight down (radially) from it to the bore ("stem"), so no block edge
  hub  A  |  O-grid |  A      runs along the near-tangent fillet foot
     -----+---------+-----
             bore             hub A: O-grid on the hub surface between the fillet and the sector boundary
                              (4 blocks, one per wall patch), its first ring = the lower fillet from the cut row to the
                              foot; radial lines down to the bore

The hub surface O-grid's sector boundary is the two ring ends and two periodic lines (the camber line moved by half a
pitch, copies of each other by one pitch); the full rotor is the sector turned ``nb`` times (coincident nodes merged).

Every cross-section is a 2D grid in unrolled coordinates (x = rho phi, z, r) of its surface row (hexdp.blocks.ogrid2d);
all sections have the same counts, the wall nodes at the same arc fractions, so the span edges run along the blade.
Boundary names: hub_surface, hub_bore, hub_z0, hub_z1, periodic_a, periodic_b (sector only), blade, blade_tip.
"""

from __future__ import annotations

import numpy as np

from hexdp.blocks import Part
from hexdp.blocks.geom import rot_z
from hexdp.blocks.ogrid2d import (camber_points, cap_patches, closed, core_ring_order, hub_grid, periodic_line,
                                  quad_sj, section_grid, sector_outline)
from hexdp.contracts import ParamSpec


class OgridError(RuntimeError):
    pass


# ------------------------------------------------------------------------------------------------ surfaces
class BladeSurface:
    """The fillet and blade patches stacked into one surface per patch, rows from the fillet foot (row 0) to the
    tip; ``sigma`` = mean arc length along the span up to each row, ``n_fillet`` = rows of the fillet."""

    def __init__(self, fillet, blade):
        F, B = np.asarray(fillet, float), np.asarray(blade, float)
        self.S = np.concatenate([F, B[:, :, 1:]], axis=2)                  # (4, nu, rows, 3)
        self.n_fillet = F.shape[2]
        step = np.linalg.norm(np.diff(self.S, axis=2), axis=-1).mean(axis=(0, 1))
        self.sigma = np.r_[0.0, np.cumsum(step)]

    def row(self, sig):
        """The four patch curves (nu, 3) at span position ``sig`` (linear between rows)."""
        j = float(np.interp(sig, self.sigma, np.arange(len(self.sigma))))
        j0 = min(int(np.floor(j)), len(self.sigma) - 2)
        t = j - j0
        return [(1 - t) * self.S[k, :, j0] + t * self.S[k, :, j0 + 1] for k in range(4)]

    def sigma_fillet_top(self):
        return float(self.sigma[self.n_fillet - 1])

    def sigma_at_slope(self, deg):
        """Span position in the fillet where its surface has turned ``deg`` up from the hub (mean over the columns):
        the angle of a row step between the radial rise and the step along the hub."""
        F = self.S[:, :, :self.n_fillet]
        r = np.hypot(F[..., 0], F[..., 1])
        ph = np.unwrap(np.arctan2(F[..., 1], F[..., 0]), axis=2)
        d_r = np.diff(r, axis=2)
        d_s = np.hypot(0.5 * (r[..., 1:] + r[..., :-1]) * np.diff(ph, axis=2), np.diff(F[..., 2], axis=2))
        ang = np.degrees(np.arctan2(d_r, d_s)).mean(axis=(0, 1))          # per row step
        mid = 0.5 * (self.sigma[1:self.n_fillet] + self.sigma[:self.n_fillet - 1])
        if deg <= ang[0]:
            return 0.0
        if deg >= ang[-1]:
            return self.sigma_fillet_top()
        return float(np.interp(deg, np.maximum.accumulate(ang), mid))


def unroll(P3, rho, phi_ref):
    """3D points -> (x = rho (phi - phi_ref), z, r), phi - phi_ref wrapped to (-pi, pi]."""
    P3 = np.asarray(P3, float)
    ph = np.angle(np.exp(1j * (np.arctan2(P3[..., 1], P3[..., 0]) - phi_ref)))
    return np.stack([rho * ph, P3[..., 2], np.hypot(P3[..., 0], P3[..., 1])], -1)


def roll(X, rho, phi_ref):
    """(x, z, r) -> 3D points."""
    ph = X[..., 0] / rho + phi_ref
    return np.stack([X[..., 2] * np.cos(ph), X[..., 2] * np.sin(ph), X[..., 1]], -1)


# ------------------------------------------------------------------------------------------------ node ids
def section_ids(n_side, n_cap, n_o):
    """Node numbering of a section grid: ring ids (N, n_o + 1), core ids (n_side + 1, n_cap + 1) (the core boundary
    shares the ring's inner row), node count."""
    N = 2 * (n_side + n_cap)
    ring = np.arange(N * (n_o + 1)).reshape(N, n_o + 1)
    core = -np.ones((n_side + 1, n_cap + 1), int)
    nxt = ring.size
    core[1:-1, 1:-1] = np.arange(nxt, nxt + (n_side - 1) * (n_cap - 1)).reshape(n_side - 1, n_cap - 1)
    order = core_ring_order(np.stack(np.meshgrid(np.arange(n_side + 1), np.arange(n_cap + 1), indexing="ij"), -1))
    for i, (a, b) in enumerate(order):
        core[a, b] = ring[i, n_o]
    return ring, core, nxt + (n_side - 1) * (n_cap - 1)


def section_points(sec, n_nodes, ring_ids, core_ids):
    """Coordinates of a section grid in the order of section_ids."""
    X = np.empty((n_nodes, sec.ring.shape[-1]))
    X[ring_ids] = sec.ring
    X[core_ids] = sec.core
    return X


def wall_ranges(n_side, n_cap):
    """Ring index ranges [i0, i1] of the four wall patches (the last ends at N = index 0 again)."""
    j = [0, n_side, n_side + n_cap, 2 * n_side + n_cap, 2 * (n_side + n_cap)]
    return list(zip(j[:-1], j[1:]))


# ------------------------------------------------------------------------------------------------ the sector
def counts(surf, sig_cut, h, phi_ref, R, pitch, z0, z1, prm):
    """Cell counts of the sections: n_side from the longest blade side over the span; n_cap (cells around a cap,
    across the core, and along a ring end of the hub O-grid) so that a ring end cell is ``cap_factor`` times as
    long as a periodic-line cell (a cap block fans out from the short cap to the wide ring end: much coarser ends
    make its lines leave the wall at a slant), at least 3."""
    longest = 0.0
    for sig in (sig_cut, surf.sigma[-1]):
        P = surf.row(sig)
        rho = float(np.mean([np.hypot(p[:, 0], p[:, 1]).mean() for p in P]))
        cp = cap_patches([unroll(p, rho, phi_ref) for p in P], prm["kappa"])
        longest = max(longest, *(float(np.linalg.norm(np.diff(c[:, :2], axis=0), axis=1).sum()) for c in (cp[0], cp[2])))
    n_side = int(prm["n_side"]) or max(3, int(np.ceil(longest / h)))
    if int(prm["n_cap"]):
        return n_side, int(prm["n_cap"])
    sec, _ = level_section(surf.row(0.0), phi_ref, n_side, 3, prm, rho=R)
    x_p = periodic_line(camber_points(sec)[:, :2], pitch, z0, z1, prm["fade"])
    zz = np.linspace(z0, z1, 501)
    L_per = float(np.hypot(np.diff(x_p(zz)), np.diff(zz)).sum())
    return n_side, max(3, int(np.ceil(pitch * n_side / (prm["cap_factor"] * L_per))))


def best_hub_grid(wall, outline, joints, n_out):
    """The hub O-grid with the ring-end nodes fixed (equal spacing) and with them sliding to meet the grid lines at
    right angles (helps where a cap comes close to its ring end and its block becomes a thin fan); the better one
    by the smallest scaled Jacobian. Returns (grid, slid)."""
    N = len(wall)
    ends = list(range(joints[1] + 1, joints[2])) + list(range(joints[3] + 1, N))
    fixed = hub_grid(wall, outline, n_out)
    slid = hub_grid(wall, outline, n_out, slide=ends)
    if quad_sj(closed(slid)).min() > quad_sj(closed(fixed)).min():
        return slid, True
    return fixed, False


def level_section(patches3, phi_ref, n_side, n_cap, prm, rho=None):
    """Section grid of one surface row: unrolled on its mean radius (or ``rho``), caps re-split, O-grid + core."""
    if rho is None:
        rho = float(np.mean([np.hypot(p[:, 0], p[:, 1]).mean() for p in patches3]))
    U = [unroll(p, rho, phi_ref) for p in patches3]
    sec = section_grid(cap_patches(U, prm["kappa"]), n_side, n_cap, n_o=int(prm["n_o"]))
    return sec, rho


def build_sector(z, prm, log=None):
    """Hub part and blade part of the sector of blade 0. ``z``: the rotor surfaces (npz-like mapping)."""
    log = log if log is not None else {}
    h = float(prm["h"])
    nb = int(z["nb"])
    R = float(z["r_hub"])
    r_bore = float(prm["r_bore"]) or float(z["r_bore"])
    z0, z1 = float(z["z0"]), float(z["z1"])
    if "hub_zr" in getattr(z, "files", z):
        hz = np.asarray(z["hub_zr"], float)
        r_hub = lambda zz: np.interp(zz, hz[:, 0], hz[:, 1])             # noqa: E731
    else:
        r_hub = lambda zz: np.full(np.shape(zz), R)                       # noqa: E731
    surf = BladeSurface(z["fillet"], z["blade"])
    foot = surf.row(0.0)
    c3 = np.vstack(foot).mean(axis=0)
    phi_ref = float(np.arctan2(c3[1], c3[0]))
    sig_cut = surf.sigma_at_slope(float(prm["lift_deg"]))
    pitch = 2 * np.pi * R / nb
    n_side, n_cap = counts(surf, sig_cut, h, phi_ref, R, pitch, z0, z1, prm)
    n_o = int(prm["n_o"])
    ring_ids, core_ids, n_sec = section_ids(n_side, n_cap, n_o)
    N = 2 * (n_side + n_cap)
    log.update(n_side=n_side, n_cap=n_cap, n_o=n_o, sigma_cut=sig_cut)

    # --- span levels of the blade sweep: cut row -> fillet top -> tip
    s_ft, s_tip = surf.sigma_fillet_top(), float(surf.sigma[-1])
    n_f = max(2, int(np.ceil((s_ft - sig_cut) / h))) if s_ft > sig_cut + 1e-9 else 0
    n_b = max(2, int(np.ceil((s_tip - s_ft) / h)))
    sigs = np.r_[np.linspace(sig_cut, s_ft, n_f + 1)[:-1] if n_f else [], np.linspace(s_ft, s_tip, n_b + 1)]
    sections, worst = [], 1.0
    for sg in sigs:
        sec, rho = level_section(surf.row(sg), phi_ref, n_side, n_cap, prm)
        q = min(quad_sj(closed(sec.ring[..., :2])).min(), quad_sj(sec.core[..., :2]).min())
        worst = min(worst, float(q))
        sections.append(roll(section_points(sec, n_sec, ring_ids, core_ids), rho, phi_ref))
    log.update(levels=len(sigs), section_min_sj=worst)
    cut = sections[0]

    # --- hub surface O-grid: ring 0 = cut row (on the fillet), ring 1 = fillet foot, then out to the sector boundary
    foot_sec, _ = level_section(foot, phi_ref, n_side, n_cap, prm, rho=R)
    foot_u = foot_sec.ring[:, 0]
    foot3 = roll(foot_u, R, phi_ref)
    cam = camber_points(foot_sec)[:, :2]
    outline = sector_outline(foot_u[:, :2], foot_sec.joints, cam, pitch, z0, z1, n_side, n_cap, prm["fade"], 0.0)
    n_out = int(prm["n_out"]) or max(2, int(np.ceil(np.linalg.norm(outline - foot_u[:, :2], axis=1).mean() / h)))
    X2, slid = best_hub_grid(foot_u[:, :2], outline, foot_sec.joints, n_out)
    outline = X2[:, -1]
    log.update(n_out=n_out, ends_slide=slid, hub_min_sj_2d=float(quad_sj(closed(X2)).min()))
    top = np.empty((N, n_out + 2, 3))
    top[:, 0] = cut[ring_ids[:, 0]]
    top[:, 1] = foot3
    ph = X2[:, 1:, 0] / R + phi_ref
    rr = r_hub(X2[:, 1:, 1])
    top[:, 2:] = np.stack([rr * np.cos(ph), rr * np.sin(ph), X2[:, 1:, 1]], -1)

    # --- radial lines from the top (hub surface / cut row) down to the bore
    n_r = int(prm["n_r"]) or max(2, int(np.ceil((R - r_bore) / h)))
    t = np.linspace(0.0, 1.0, n_r + 1)

    def down(T):
        """Radial lines from points T (..., 3) to the bore: (..., n_r + 1, 3)."""
        rT = np.hypot(T[..., 0], T[..., 1])[..., None]
        f = (1 - t) + t * r_bore / rT
        return np.stack([T[..., None, 0] * f, T[..., None, 1] * f, np.broadcast_to(T[..., None, 2], f.shape)], -1)

    hubP = down(top)                                                      # (N, n_out + 2, n_r + 1, 3)
    # below the hub surface the O-grid beyond the foot ring is made again on every radial level (unrolled on that
    # level's radius): radial lines at constant (phi, z) would squeeze the cells in phi towards the bore
    worst_level = 1.0
    for k in range(1, n_r + 1):
        rho = (1 - t[k]) * R + t[k] * r_bore
        Xk = hub_grid(foot_u[:, :2] * [rho / R, 1.0], outline * [rho / R, 1.0], n_out, X_init=X2 * [rho / R, 1.0])
        worst_level = min(worst_level, float(quad_sj(closed(Xk)).min()))
        ph = Xk[:, 1:, 0] / rho + phi_ref
        rr = (1 - t[k]) * r_hub(Xk[:, 1:, 1]) + t[k] * r_bore
        hubP[:, 2:, k] = np.stack([rr * np.cos(ph), rr * np.sin(ph), Xk[:, 1:, 1]], -1)
    log.update(hub_min_sj_2d_levels=worst_level)
    hub_ids = np.arange(hubP[..., 0].size).reshape(hubP.shape[:3])
    hub_grids = []
    for i0, i1 in wall_ranges(n_side, n_cap):
        I = [i % N for i in range(i0, i1 + 1)]
        hub_grids.append(hub_ids[I])
    stemP = down(cut)                                                     # (n_sec, n_r + 1, 3)
    # --- blade part: stem (cut row -> bore) + sweep (cut row -> tip); stem level 0 = the cut row
    stem_ids = np.arange(n_sec * (n_r + 1)).reshape(n_sec, n_r + 1)
    sweepP = np.stack(sections[1:], 1)                                    # (n_sec, levels - 1, 3)
    sweep_ids = np.c_[stem_ids[:, :1], stem_ids.size + np.arange(sweepP[:, :, 0].size).reshape(n_sec, -1)]
    bladeP = np.vstack([stemP.reshape(-1, 3), sweepP.reshape(-1, 3)])
    blade_grids = []
    for ids in (stem_ids, sweep_ids):
        for i0, i1 in wall_ranges(n_side, n_cap):
            I = [i % N for i in range(i0, i1 + 1)]
            blade_grids.append(ids[ring_ids[I]])                          # (ni + 1, n_o + 1, levels)
        blade_grids.append(ids[core_ids])
    log.update(n_r=n_r, blocks_hub=len(hub_grids), blocks_blade=len(blade_grids))

    # --- boundary names by node sets
    roles_hub = {"hub_bore": hubP[:, :, -1].reshape(-1, 3), "hub_surface": top.reshape(-1, 3)}
    side_rng = wall_ranges(n_side, n_cap)
    out_nodes = hubP[:, -1]                                               # (N, n_r + 1, 3) on the sector boundary
    end_pts = [out_nodes[[i % N for i in range(a, b + 1)]].reshape(-1, 3) for a, b in (side_rng[1], side_rng[3])]
    per_pts = [out_nodes[[i % N for i in range(a, b + 1)]].reshape(-1, 3) for a, b in (side_rng[0], side_rng[2])]
    for e in end_pts:
        roles_hub["hub_z0" if abs(e[0, 2] - z0) < abs(e[0, 2] - z1) else "hub_z1"] = e
    for p in per_pts:
        phm = np.angle(np.exp(1j * (np.arctan2(p[:, 1], p[:, 0]) - phi_ref))).mean()
        roles_hub["periodic_a" if phm > 0 else "periodic_b"] = p
    roles_blade = {"hub_bore": stemP[:, -1], "blade_tip": sections[-1],
                   "blade": sweepP[ring_ids[:, 0]].reshape(-1, 3)}
    roles_blade["blade"] = np.vstack([roles_blade["blade"], cut[ring_ids[:, 0]]])
    hub = Part("hub", hubP.reshape(-1, 3), hub_grids, node_set_labeller(roles_hub, h),
               {"blocks": len(hub_grids)})
    blade = Part("blade", bladeP, blade_grids, node_set_labeller(roles_blade, h), {"blocks": len(blade_grids)})
    return hub, blade


def node_set_labeller(roles, h):
    """Boundary face classifier: a face gets the first role all of whose nodes are role nodes (KD-tree, tolerance
    1e-6 h)."""
    from scipy.spatial import cKDTree

    trees = [(name, cKDTree(np.asarray(P, float).reshape(-1, 3))) for name, P in roles.items()]
    tol = 1e-6 * h

    def label(F):
        for name, tree in trees:
            d, _ = tree.query(np.asarray(F, float).reshape(-1, 3))
            if d.max() < tol:
                return name
        return None
    return label


def rotated(part, angle, suffix):
    """A copy of a part turned about the z axis (boundary names of the copy from the original's classifier)."""
    lab = part.label

    def label(F):
        return lab(rot_z(np.asarray(F, float), -angle)) if lab else None
    return Part(f"{part.name}{suffix}", rot_z(part.points, angle), part.grids, label, dict(part.info))


class OgridRunner:
    """Runner solid (blades with root fillet, hub ring, free tip): O-grid around every blade, hub O-grid on the
    sector, blade stem down to the bore; one sector or the full rotor."""

    name = "ogrid_runner"
    params = {
        "h": ParamSpec(0.06, "fine cell size", unit="m", lower=1e-6),
        "sectors": ParamSpec(0, "sectors in the mesh: 1 = one periodic sector, 0 = the full rotor (nb)", lower=0),
        "lift_deg": ParamSpec(45.0, "the blade blocks start at the fillet row that has turned this far up from the hub "
                              "(below it the fillet is the first ring of the hub O-grid)", lower=5, upper=85),
        "kappa": ParamSpec(1.5, "cap length: a cap block ends where its arc length is kappa x the distance across",
                           lower=1.0),
        "n_o": ParamSpec(1, "cells across the O-layer inside the blade", lower=1),
        "n_side": ParamSpec(0, "cells along a blade side (0: longest side / h)", lower=0),
        "n_cap": ParamSpec(0, "cells around a cap = across the core = along a ring end (0: ring end cells "
                           "cap_factor x as long as the periodic-line cells, at least 3)", lower=0),
        "cap_factor": ParamSpec(2.0, "n_cap auto: ring end cell length / periodic-line cell length", lower=0.5),
        "fade": ParamSpec(0.5, "periodic lines beyond the blade: the camber slope fades to axial over this share of "
                          "the ring overhang", lower=0.01, upper=1.0),
        "n_out": ParamSpec(0, "hub O-grid cells from the fillet foot to the sector boundary (0: distance / h)", lower=0),
        "n_r": ParamSpec(0, "radial cells from the hub to the bore (0: (r_hub - r_bore) / h)", lower=0),
        "r_bore": ParamSpec(0.0, "bore radius (0: from the surface file)", unit="m", lower=0),
    }

    def run(self, inputs, params, ctx=None):
        src = next(v for v in inputs.values() if isinstance(v, dict) and v.get("surfaces_file"))
        z = np.load(src["surfaces_file"])
        log = {}
        hub, blade = build_sector(z, params, log)
        nb = int(z["nb"])
        k = int(params["sectors"]) or nb
        parts = []
        for s in range(min(k, nb)):
            a = 2 * np.pi * s / nb
            parts += [rotated(hub, a, f"_{s}"), rotated(blade, a, f"_{s}")] if s else [hub, blade]
        if ctx is not None:
            import json
            ctx.decide("ogrid_runner", f"{len(parts) // 2} sector(s)", [json.dumps(log, default=float)])
        return parts
