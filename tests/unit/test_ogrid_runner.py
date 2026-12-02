"""O-grid runner solid (hexdp.blocks.ogrid2d / ogrid_rotor): section and hub grids on simple shapes, the sector on a
synthetic runner (elliptic blade with a root fillet on a cylindrical hub)."""

import numpy as np

from hexdp.blocks.ogrid2d import (WallLoop, closed, core_ring_order, hub_grid, quad_sj, section_grid,
                                  sector_outline, camber_points)
from hexdp.blocks.ogrid_rotor import section_ids


def ellipse_patches(a=0.4, b=0.04, n=400, cx=0.0, cz=0.0, angle=0.0):
    """A thin ellipse (chord 2a, thickness 2b) as four patches [side_a, le, side_b, te], counter-clockwise, the
    joints 10 % of the points away from the apexes (like axmach's patch_bounds)."""
    t = np.linspace(0.0, 2 * np.pi, n, endpoint=False)
    P = np.c_[a * np.cos(t), b * np.sin(t)]                       # TE apex at t = 0, LE apex at t = pi
    c, s = np.cos(angle), np.sin(angle)
    P = P @ np.array([[c, s], [-s, c]]) + [cx, cz]
    band = n // 10
    bounds = [band, n // 2 - band, n // 2 + band, n - band]
    return [P[np.arange(i0, i1 + 1) % n] for i0, i1 in zip(bounds, bounds[1:] + [bounds[0] + n])]


def test_cap_joints_short_caps():
    loop = WallLoop(ellipse_patches())
    J = loop.cap_joints(1.5)
    assert np.all(np.diff(J) > 0)
    cap = J[2] - J[1]
    assert cap < 0.25 * loop.L                                    # the caps cover the noses only


def test_section_grid_valid_on_thin_profile():
    loop = WallLoop(ellipse_patches())
    sec = section_grid(loop.arcs(loop.cap_joints(1.5)), n_side=16, n_cap=5, n_o=1)
    assert sec.ring.shape == (2 * (16 + 5), 2, 2)
    assert sec.core.shape == (17, 6, 2)
    assert sec.min_sj() > 0.4
    np.testing.assert_allclose(sec.ring[:, -1], core_ring_order(sec.core))     # the core boundary is the ring's


def test_section_ids_share_core_boundary():
    ring, core, n = section_ids(6, 3, 2)
    assert n == ring.size + 5 * 2
    np.testing.assert_array_equal(core_ring_order(core), ring[:, -1])
    assert len(np.unique(core)) == core.size


def test_sector_outline_periodic_images_and_hub_grid():
    pitch, z0, z1 = 1.2, -0.6, 0.6
    loop = WallLoop(ellipse_patches(angle=0.6))
    sec = section_grid(loop.arcs(loop.cap_joints(1.5)), n_side=16, n_cap=6)
    W = sec.ring[:, 0]
    out = sector_outline(W, sec.joints, camber_points(sec), pitch, z0, z1, 16, 6, fade=0.5, project=0.0)
    ja, jb = sec.joints[0], sec.joints[1]
    lo_or_hi = out[ja:jb + 1]
    other = out[sec.joints[2]:sec.joints[3] + 1][::-1]
    shift = np.abs(other[:, 0] - lo_or_hi[:, 0])
    np.testing.assert_allclose(shift, pitch, atol=1e-9)             # one line is the other moved by one pitch
    np.testing.assert_allclose(other[:, 1], lo_or_hi[:, 1], atol=1e-9)
    X = hub_grid(W, out, 6)
    assert quad_sj(closed(X)).min() > 0.2


def synthetic_rotor(nb=4, R=0.5, r_tip=1.5, nu=41, nw_f=13, nw_b=21):
    """Surfaces of a straight elliptic blade (staggered 40 deg) with a quarter-circle root fillet (radius rf,
    meeting the hub at 15 deg) on a cylindrical hub: the rotor_surfaces.npz layout."""
    rf = 0.03
    phi = np.radians(np.linspace(15.0, 90.0, nw_f))
    heights, offsets = rf * (1 - np.cos(phi)), rf * (1 - np.sin(phi))

    def rows(hs, ds):
        out = np.empty((4, nu, len(hs), 3))
        for j, (hh, d) in enumerate(zip(hs, ds)):
            pts = ellipse_patches(a=0.3 + d, b=0.03 + d, n=800, cz=0.5, angle=np.radians(40))
            r = R + hh
            for k, p in enumerate(pts):
                s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
                q = np.c_[[np.interp(np.linspace(0, s[-1], nu), s, p[:, c]) for c in range(2)]].T
                ph = q[:, 0] / R
                out[k, :, j] = np.c_[r * np.cos(ph), r * np.sin(ph), q[:, 1]]
        return out
    fillet = rows(heights, offsets)
    blade = rows(np.linspace(heights[-1], r_tip - R, nw_b), np.zeros(nw_b))
    return {"r_hub": R, "z0": 0.0, "z1": 1.0, "nb": nb, "r_bore": 0.25, "fillet": fillet, "blade": blade}


def test_sector_and_rotor_valid():
    from hexdp.blocks import compose
    from hexdp.blocks.ogrid_rotor import OgridRunner, build_sector
    from hexdp.contracts import resolve_params
    from hexdp.ops.bstruct import hex_sj

    z = synthetic_rotor()
    prm = resolve_params(OgridRunner.params, {"h": 0.08})
    log = {}
    hub, blade = build_sector(z, prm, log)
    assert len(hub.grids) == 4 and len(blade.grids) == 10
    bs, _ = compose([hub, blade])
    sj = min(float(hex_sj(bs.fine_points[G]).min()) for G in bs.grids)
    assert sj > 0.1, log
    names = set(bs.meta["surface_names"].values())
    assert {"hub_surface", "hub_bore", "hub_z0", "hub_z1", "periodic_a", "periodic_b", "blade", "blade_tip"} <= names
    # full rotor: the periodic faces of neighbouring sectors merge, no periodic names left
    from hexdp.blocks.ogrid_rotor import rotated
    parts = []
    for s in range(4):
        a = 2 * np.pi * s / 4
        parts += [rotated(hub, a, f"_{s}"), rotated(blade, a, f"_{s}")]
    bs4, _ = compose(parts)
    assert bs4.n_blocks == 56
    names4 = set(bs4.meta["surface_names"].values())
    assert "periodic_a" not in names4 and "periodic_b" not in names4
    assert all(f in bs4.face_info for f in bs4.boundary_faces())
