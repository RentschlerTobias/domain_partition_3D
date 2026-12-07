"""Building blocks band_layout + revolve_fill + section_sweep composed into a solid rotor, on a synthetic rotor (no
dtOO): hub cylinder + 4 staggered elliptic blades with a fillet that widens the footprint on the hub."""
import numpy as np
import pytest

pytest.importorskip("matplotlib", reason="rotor block sweep needs matplotlib")

from hexdp.blocks import compose
from hexdp.blocks.band import band_layout
from hexdp.blocks.revolve import revolve_fill
from hexdp.blocks.rotor import rotor_description
from hexdp.blocks.sweep import section_sweep


def synthetic_rotor(nb=4, r_hub=0.5, r_fil=0.6, r_tip=1.4, nu=41, nw=9):
    t_cut = np.linspace(0, 2 * np.pi, 7)                 # 6 patches around the profile
    st = np.radians(55)                                  # stagger
    xc, zc = 0.0, 1.25

    def ring(r, a, b):
        out = []
        for k in range(6):
            t = np.linspace(t_cut[k], t_cut[k + 1], nu)
            x0, z0 = a * np.cos(t), b * np.sin(t)
            x = xc + x0 * np.cos(st) - z0 * np.sin(st)
            z = zc + x0 * np.sin(st) + z0 * np.cos(st)
            phi = x / r_hub
            out.append(np.c_[r * np.cos(phi), r * np.sin(phi), z])
        return out

    def patches(r0, r1, a0, a1, b0, b1):
        W = np.linspace(0, 1, nw)
        rings = [ring(r0 + w * (r1 - r0), a0 + w * (a1 - a0), b0 + w * (b1 - b0)) for w in W]
        return np.array([np.stack([rings[j][k] for j in range(nw)], axis=1) for k in range(6)])
    return dict(r_hub=r_hub, z0=0.0, z1=2.5, nb=nb,
                fillet=patches(r_hub, r_fil, 0.36, 0.3, 0.14, 0.08), blade=patches(r_fil, r_tip, 0.3, 0.3, 0.08, 0.08))


@pytest.mark.parametrize("fillet, r_bore", [(True, 0.0), (True, 0.15), (False, 0.0), (False, 0.15)])
def test_synthetic_rotor_is_valid_and_closed(fillet, r_bore):
    rot = rotor_description(synthetic_rotor(), fillet=fillet)
    band = band_layout(rot, h=0.06, core_pairing=r_bore == 0)
    hub = revolve_fill(band, r_bore=r_bore)
    blades = section_sweep(band, rot["stages"], h=0.06)
    bs, info = compose([hub, blades])
    s = bs.summary()
    assert s["valid"], s["issues"]
    assert bs.boundary_topology() == {"chi": 2 if r_bore == 0 else 0, "components": 1}   # a bore: a torus
    names = {bs.meta["surface_names"][fi.surface] for fi in bs.face_info.values()}
    assert names == {"hub_z0", "hub_z1", "hub_mantle", "blade", "blade_tip"} | ({"hub_bore"} if r_bore else set())


def test_dataset_export_is_a_closed_outward_boundary(tmp_path):
    from hexdp.contracts import Context
    from hexdp.export.dataset import DatasetExporter
    rot = rotor_description(synthetic_rotor(), fillet=True)
    band = band_layout(rot, h=0.08, core_pairing=False)
    bs, _ = compose([revolve_fill(band, r_bore=0.15), section_sweep(band, rot["stages"], h=0.08)])
    ex = DatasetExporter()
    f = ex.write(bs, tmp_path / "s", {"n_points": 500, "seed": 1, "edge_samples": 5}, Context(tmp_path))[0]
    z = np.load(f)
    V, T = z["bnd_vertices"].astype(float), z["bnd_triangles"]
    D = np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    dset = set(map(tuple, D))
    assert len(dset) == len(D) and all((b, a) in dset for a, b in D)                                  # closed, oriented
    assert np.einsum("ij,ij->i", V[T[:, 0]], np.cross(V[T[:, 1]], V[T[:, 2]])).sum() > 0             # outward
    assert z["surf_points"].shape == (500, 3) and z["blocks"].shape[1] == 8 and z["edge_curves"].shape[1:] == (5, 3)
    # the same edges in the tistos form: two absolute Bezier control points, mode 0/1/2 per edge
    assert z["edge_ctrl"].shape == (z["edge_curves"].shape[0], 2, 3)
    assert z["edge_bezier_mode"].shape == (z["edge_curves"].shape[0],)
    assert set(np.unique(z["edge_bezier_mode"])) <= {0, 1, 2}


def test_single_blade_in_full_hub_description():
    z = dict(synthetic_rotor())
    z["n_loops"] = 1                                     # a hub with ONE blade of nb = 4
    rot = rotor_description(z)
    assert len(rot["loops"]) == 1 and rot["symmetry"] == 1


def test_check_chain_accepts_synthetic_rotor_and_rejects_wrong_orientation():
    from hexdp.blocks.dtoo_rotor import check_chain
    z = synthetic_rotor()
    f, b = list(z["fillet"]), list(z["blade"])
    check_chain([f, b], z["r_hub"])
    with pytest.raises(ValueError):
        check_chain([f, [p[::-1] for p in b]], z["r_hub"])            # a patch traversed backwards
    with pytest.raises(ValueError):
        check_chain([f, b], z["r_hub"] + 0.01)                        # fillet root off the hub


def test_machine_adapter_is_loadable():
    from hexdp.blocks.dtoo_rotor import load_machine
    spec = load_machine("canada_ru")
    assert len(spec["stages"]) == 2 and len(spec["stages"][0]) == len(spec["stages"][1])


def test_shear_search_never_worse_than_plain():
    rot = rotor_description(synthetic_rotor())
    a = band_layout(rot, h=0.08)
    b = band_layout(rot, h=0.08, shear_search=True, sj_target=2.0)       # unreachable target: searches all shears
    assert b["min_sj"] >= a["min_sj"] - 1e-12


def test_narrow_patches_none_for_round_profile_and_found_for_strip():
    from hexdp.blocks.sweep import narrow_patches
    z = synthetic_rotor()
    assert narrow_patches(list(z["fillet"])) == []
    f = [np.array(p) for p in z["fillet"]]
    # patch 5 becomes a wide closure at the root that is only a thin strip at the outer edge
    top = f[5][:, -1]
    f[5][:, -1] = top[0] + 0.01 * (top - top[0])
    found = narrow_patches(f)
    assert [k for k, _ in found] == [5] and found[0][1] > 0


def test_respace_moves_anchors_and_keeps_order():
    from hexdp.blocks.sweep import _respace
    nodes = [(0, j) for j in range(7)]
    PHI = {n: 0.1 * j for j, (_, _) in enumerate(nodes) for n in [nodes[j]]}
    out = _respace(PHI, [(nodes, [0, 3, 6])], {nodes[3]: 0.1}, 3)
    assert out[nodes[3]] == pytest.approx(0.4) and out[nodes[6]] == pytest.approx(0.6)
    assert all(out[nodes[j]] < out[nodes[j + 1]] for j in range(6))
    assert _respace(PHI, [(nodes, [0, 3, 6])], {nodes[3]: 0.5}, 3) is None      # passes the end anchor: order lost



def test_respace_in_arc_length_keeps_arc_spacing():
    from hexdp.blocks.sweep import _respace
    # patch 0 is 1 long, patch 1 is 4 long: the side runs from 0.5 over the joint to 1.5
    nodes = [(0, j) for j in range(3)]
    PHI = {nodes[0]: 0.5, nodes[1]: 1.0, nodes[2]: 1.5}              # arc 0.5, 1.0, 3.0
    out = _respace(PHI, [(nodes, [0, 2])], {nodes[0]: 0.25}, 2, Lq=[1.0, 4.0])
    # corner to arc 0.75; the middle node keeps its arc fraction 0.2 between the ends: 0.75 + 0.2 * 2.25 = 1.2
    assert out[nodes[0]] == pytest.approx(0.75) and out[nodes[2]] == pytest.approx(1.5)
    assert out[nodes[1]] == pytest.approx(1.0 + 0.2 / 4.0)


def _rounded_square_level(r, a=0.18, rad=0.12, n=400):
    """A rounded square (u = r phi, z): the square [-a, a]^2 offset by rad, on the cylinder of radius r, cut into 4
    patches at the side middles (tangent-continuous joints, the rounded corner in the middle of each patch)."""
    from hexdp.blocks.sweep import _Loop
    t = np.linspace(0, 1, n)
    ang = np.linspace(0, np.pi / 2, n)
    tmpl = np.vstack([np.c_[np.full(n, a + rad), a * t][:-1],                       # half side up
                      np.c_[a + rad * np.cos(ang), a + rad * np.sin(ang)][:-1],      # rounded corner
                      np.c_[a * (1 - t), np.full(n, a + rad)]])                     # half side left
    curves = []
    for q in range(4):
        c, s_ = np.cos(q * np.pi / 2), np.sin(q * np.pi / 2)
        U = tmpl @ np.array([[c, s_], [-s_, c]])
        curves.append(np.c_[r * np.cos(U[:, 0] / r), r * np.sin(U[:, 0] / r), U[:, 1]])
    return curves, _Loop(curves)


def test_corner_frame_sine_on_corner_and_flat():
    from hexdp.blocks.sweep import corner_frame
    curves, lp = _rounded_square_level(1.0, rad=0.002)                      # nearly sharp corners
    # a sharp corner lies at a patch's middle (patches start at side middles); neighbours 0.05 away on both sides
    s_corner = lp.arc(0.5)
    _, sine, _ = corner_frame(lp, s_corner, [(-0.05, -1.0), (0.05, 1.0)], np.array([0.0, 0.08]))
    assert sine[0] == pytest.approx(1.0, abs=0.02)                         # 90 deg corner
    assert abs(sine[1]) < 0.05                                             # moved onto a straight side: ~180 deg


def _ring(corner_pos, m=8):
    """Boundary nodes of a section grid as a ring: 4 corners at the given patch coordinates, m cells per side (equal
    patch-coordinate steps); returns PHI, sides (corners = the sides' end anchors), corners."""
    PHI, sides, corners = {}, [], []
    for q in range(4):
        x0, x1 = corner_pos[q], corner_pos[(q + 1) % 4]
        x1 = x1 + 4 if x1 < x0 else x1
        nodes = [((q * m + j) % (4 * m), 0) for j in range(m + 1)]
        for j, n in enumerate(nodes):
            PHI[n] = (x0 + (x1 - x0) * j / m) % 4
        sides.append((nodes, [0, m]))
        corners.append(nodes[0])
    return PHI, sides, corners


def test_slide_corners_moves_a_flat_corner_onto_the_round_and_is_smooth():
    from hexdp.blocks.sweep import corner_frame, slide_corners, _Loop
    root, _ = _rounded_square_level(1.0)
    levels = [_rounded_square_level(1.0 + 0.05 * l)[0] for l in range(1, 9)]
    # corners in the patch middles (the rounded corners), except the first: on the straight side before its rounded
    # corner (the corner arc spans 0.33 .. 0.67 of the patch)
    PHI, sides, corners = _ring([0.2, 1.5, 2.5, 3.5])
    out = slide_corners(levels, PHI, corners, sides, root)
    c = corners[0]
    sh = np.array([o.get(c, 0.0) for o in out])
    assert np.all(sh >= 0) and np.all(sh[-3:] > 0.15)                      # towards the rounded corner (+ patch coord)
    assert np.all(np.diff(sh) > -1e-9) and np.max(np.diff(sh)) < 0.15      # glides out from the root, no jumps
    lp = _Loop(levels[-1])
    nb = [(sides[3][0][-2], sides[3][0][0]), (sides[0][0][1], sides[0][0][-1])]

    def sine(x):
        s_c = lp.arc(PHI[c])
        nbr = [(lp.rel(lp.arc(PHI[n1]) - s_c), lp.rel(lp.arc(PHI[nA]) - s_c)) for n1, nA in nb]
        return corner_frame(lp, s_c, nbr, np.array([lp.arc(PHI[c] + x) - s_c]))[1][0]
    assert sine(sh[-1]) > 2 * sine(0.0)
    # corners already in the middle of their rounded corner stay close (their neighbour spacing changes a little)
    for c2 in corners[1:]:
        assert max(abs(o.get(c2, 0.0)) for o in out) < 0.1
    # reach: never past 0.45 of the way to the next corner of a side
    assert sh.max() <= 0.45 * (1.5 - 0.2) + 1e-9
