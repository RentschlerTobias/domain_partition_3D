"""turbo_passage: roles, rotation, meridional map, distributions and a full build on a synthetic axial passage
(annular sector hub r=1 .. shroud r=2, z 0..1, 60 deg pitch, an elliptic blade through the span)."""
import numpy as np
import pytest

gmsh = pytest.importorskip("gmsh")

from hexdp.strategies.turbo.layout2d import Counts, one_sided, two_sided  # noqa: E402


def make_passage(path, pitch_deg=60.0):
    gmsh.initialize(interruptible=False)
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        gmsh.clear()
        occ = gmsh.model.occ
        outer = occ.addCylinder(0, 0, -1, 0, 0, 3, 2.0)
        inner = occ.addCylinder(0, 0, -1, 0, 0, 3, 1.0)
        occ.rotate([(3, outer), (3, inner)], 0, 0, 0, 0, 0, 1, np.pi)   # cylinder seams away from the sector
        ring, _ = occ.cut([(3, outer)], [(3, inner)])
        h = np.radians(pitch_deg / 2)
        # wedge between the two periodic half planes theta = +-h, z in [0, 1]
        box = occ.addBox(0, -3, 0, 3, 6, 1)
        cut1 = occ.addBox(0, 0, -1, 4, 4, 3)
        occ.rotate([(3, cut1)], 0, 0, 0, 0, 0, 1, h)
        cut2 = occ.addBox(0, -4, -1, 4, 4, 3)
        occ.rotate([(3, cut2)], 0, 0, 0, 0, 0, 1, -h)
        wedge, _ = occ.cut([(3, box)], [(3, cut1), (3, cut2)])
        sector, _ = occ.intersect(ring, wedge)
        blade = occ.addCylinder(0.5, 0, 0.5, 2.0, 0, 0, 0.18)
        occ.dilate([(3, blade)], 0, 0, 0.5, 1.0, 0.35, 1.0)
        occ.rotate([(3, blade)], 0, 0, 0.5, 1, 0, 0, np.radians(20))
        passage, _ = occ.cut(sector, [(3, blade)])
        occ.synchronize()
        gmsh.write(str(path))
    finally:
        gmsh.finalize()
    return path


@pytest.fixture(scope="module")
def passage(tmp_path_factory):
    return make_passage(tmp_path_factory.mktemp("turbo") / "passage.brep")


def test_distributions():
    d = one_sided(20, 0.01)
    assert d[0] == 0 and abs(d[-1] - 1) < 1e-12 and abs(d[1] - 0.01) < 1e-6 and np.all(np.diff(d) > 0)
    d = two_sided(20, 0.01)
    assert abs(d[1] - 0.01) < 1e-6 and abs((1 - d[-2]) - 0.01) < 1e-6 and np.all(np.diff(d) > 0)
    assert np.allclose(one_sided(10, 0.5), np.linspace(0, 1, 11))


def test_roles_rotation_meridional(passage):
    from hexdp.strategies.turbo.passage import Cad, analyse, identify_roles

    with Cad(passage) as cad:
        roles, _ = identify_roles(cad)
        assert len(roles["blade"]) == 1 and all(len(roles[r]) == 1 for r in roles)
        ps = analyse(cad, roles)
        assert abs(abs(np.degrees(ps.pitch)) - 60.0) < 1e-6
        assert abs(abs(ps.axis[2]) - 1) < 1e-9 and np.linalg.norm(ps.point[:2]) < 1e-9
        assert max(ps.wall_dev.values()) < 1e-6
        # hub = smaller radius, inlet = smaller z (axial channel), whichever way the axis points
        hz = cad.face_samples(roles["hub"][0], 5)
        assert np.hypot(hz[:, 0], hz[:, 1]).max() < 1.0 + 1e-6
        t = np.random.default_rng(0).random(50)
        s = np.random.default_rng(1).random(50)
        t2, s2 = ps.merid.ts(ps.merid.zr(t, s))
        assert np.abs(t2 - t).max() < 1e-9 and np.abs(s2 - s).max() < 1e-9


@pytest.mark.parametrize("topology,blocks", [("c5", 5), ("o4w", 4)])
def test_build(passage, topology, blocks):
    from hexdp.strategies.turbo.build import TurboParams, build_passage, cad_distance, fine_quality

    prm = TurboParams(topology=topology, counts=Counts(n_le=16, n_side=20, n_te=10, n_r=12), n_span=6,
                      smooth_iters=2000)
    bs, info = build_passage(passage, None, prm)
    assert bs.n_blocks == blocks
    fq = fine_quality(bs)
    assert fq["inverted"] == 0 and fq["min_sj"] > 0.05
    assert not [i for i in bs.check() if i.kind != "t_junction"]
    assert info["periodic_match"]["max_dist"] < 1e-12
    assert info["faces_per_role"]["periodic_a"] == info["faces_per_role"]["periodic_b"] > 0
    d = cad_distance(bs, passage, mesh_size_rel=0.05)
    assert d["hausdorff_rel"] < 0.02


def test_plugin_contract():
    from hexdp.contracts import validate
    from hexdp.strategies.turbo.plugin import TurboPassageStrategy

    assert validate("strategies", TurboPassageStrategy()) == []
