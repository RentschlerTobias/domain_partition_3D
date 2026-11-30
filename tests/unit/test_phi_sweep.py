"""Generic parts of the phi_sweep strategy: planar arrangement, thin-wall mid-curves, slit model, distances."""
import numpy as np
import pytest

from hexdp.strategies.phi_sweep import arrangement2d as A
from hexdp.strategies.phi_sweep import thin2d as T
from hexdp.strategies.phi_sweep.hausdorff import boundary_quads, point_tri


def line(a, b, n=50):
    return np.c_[np.linspace(a[0], b[0], n), np.linspace(a[1], b[1], n)]


def ring(x0, x1, y0, t, n=60):
    """thin closed rectangle as 4 pieces (two skins + two caps)"""
    return [("wall", line((x0, y0), (x1, y0), n)), ("wall", line((x1, y0), (x1, y0 + t), 5)),
            ("wall", line((x1, y0 + t), (x0, y0 + t), n)), ("wall", line((x0, y0 + t), (x0, y0), 5))]


def box_polys():
    """unit-ish domain: axis x=0, inlet y=0, outlet y=4, far field x=3 (overshooting the in/outlet lines)"""
    return [("axis", line((0, 0), (0, 4))), ("inlet", line((0, 0), (10, 0))), ("outlet", line((0, 4), (10, 4))),
            ("far", line((3, -0.2), (3, 4.2)))]


def test_region_box_with_ring_and_dangling():
    polys = box_polys() + ring(1.0, 2.0, 2.0, 0.05) + [("stub", line((0.5, 0.5), (0.8, 0.8)))]
    loops = A.region(polys, probe=np.array([2.99, 1.0]))
    assert len(loops) == 2                                     # outer + ring hole
    assert [t for t, _ in loops[0]] == ["axis", "inlet", "far", "outlet"] or \
        sorted({t for t, _ in loops[0]}) == ["axis", "far", "inlet", "outlet"]
    assert {t for t, _ in loops[1]} == {"wall"}
    P = A.cycle_pts([(0, 0, p, t) for t, p in loops[0]], [(k, True) for k in range(len(loops[0]))])
    assert A.signed_area(P) == pytest.approx(12.0, rel=1e-6)   # 3 x 4, stub pruned, ring is a hole
    H = np.vstack([p[:-1] for _, p in loops[1]])
    assert A.signed_area(H) == pytest.approx(-0.05, rel=1e-6)


def test_region_snaps_small_gap_and_rejects_open_domain():
    small = box_polys()
    small[3] = ("far", line((3, 1e-4), (3, 4.0 - 1e-4)))       # gap 1e-4 < tol at both ends
    loops = A.region(small, probe=np.array([2.99, 1.0]), tol=5e-4)
    assert len(loops) == 1
    big = box_polys() + [("wall", line((1.5, 0), (1.5, 3.0)))]   # dangling inner wall: pruned, fine
    assert len(A.region(big, probe=np.array([2.99, 1.0]))) == 1
    gap = box_polys()
    gap[3] = ("far", line((3, 0.05), (3, 4.2)))                  # gap 0.05 > tol: no bounded face with the probe
    with pytest.raises(RuntimeError):
        A.region(gap, probe=np.array([2.99, 1.0]))


def test_midcurve_flat_caps_and_knife():
    P = np.vstack([line((0, 0), (2, 0), 200)[:-1], line((2, 0), (2, 0.06), 7)[:-1],
                   line((2, 0.06), (0, 0.06), 200)[:-1], line((0, 0.06), (0, 0), 7)[:-1]])
    M, info = T.midcurve(P)
    assert np.allclose(M[:, 1], 0.03, atol=2e-3)
    assert sorted([M[0, 0], M[-1, 0]]) == pytest.approx([0.0, 2.0], abs=0.01)
    # lens (two knife edges): thickness 0.08 in the middle
    x = np.linspace(0, 2, 300); y = 0.04 * np.sin(np.pi * x / 2)
    L = np.vstack([np.c_[x, y][:-1], np.c_[x[::-1], -y[::-1]][:-1]])
    M, info = T.midcurve(L)
    assert np.abs(M[:, 1]).max() < 5e-3
    assert sorted([M[0, 0], M[-1, 0]]) == pytest.approx([0.0, 2.0], abs=0.02)


def test_is_thin():
    sq = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    assert not T.is_thin(sq)
    assert T.is_thin(np.array([[0, 0], [2, 0], [2, 0.05], [0, 0.05]], float))


def seg(role, face, P):
    return dict(role=role, face=face, pts=np.asarray(P, float))


def test_slit_model_attached_and_free():
    """outer loop CCW: inlet, far field, outlet, axis down to a hub, interface 1 out to a thin wall that rises above
    interface 2 (a lip), back along its outer side and down to interface 2; plus one free ring"""
    t = 0.06
    outer = [
        seg("inlet", -1, line((0, 0), (4, 0))),
        seg("far_field", 10, line((4, 0), (4, 6))),
        seg("outlet", -1, line((4, 6), (0, 6))),
        seg("axis", -1, line((0, 6), (0, 3))),
        seg("interface", 20, line((0, 3), (1.5, 3))),               # downstream interface (runner outlet)
        seg("wall", 1, line((1.5, 3), (1.5, 4.5), 100)),            # lip inner skin
        seg("wall", 2, line((1.5, 4.5), (1.5 + t, 4.5), 5)),        # lip cap
        seg("wall", 3, line((1.5 + t, 4.5), (1.5 + t, 1.0), 200)),  # outer skin + mantle
        seg("wall", 4, line((1.5 + t, 1.0), (1.5, 1.0), 5)),        # end cap at the upstream interface
        seg("interface", 21, line((1.5, 1.0), (0, 1.0))),           # upstream interface (guide vane inlet)
        seg("axis", -1, line((0, 1.0), (0, 0))),
    ]
    hole = [seg("wall", 5, p) for _, p in ring(2.5, 3.5, 3.0, 0.05)][::-1]
    hole = [dict(h, pts=h["pts"][::-1]) for h in hole]
    sec, walls, thick = T.slit_model([outer, hole])
    faces = [s["face"] for s in sec["loops"][0]]
    assert faces == [-2, 10, -3, -1, 20, 201, 21, -1]             # wall run -> one mid-curve boundary (wall 1)
    assert len(sec["slits"]) == 2                                 # free ring + attached lip
    lip = next(s for s in sec["slits"] if s["pts"][:, 1].max() > 4.3)
    mid = sec["loops"][0][5]["pts"]
    assert np.linalg.norm(lip["pts"][0] - mid[0]) < 1e-9          # the lip slit starts where the boundary mid-curve does
    assert abs(mid[0, 1] - 3.0) < 1e-6 and abs(mid[0, 0] - (1.5 + t / 2)) < 5e-3
    assert abs(mid[-1, 1] - 1.0) < 0.02
    assert [w["closed"] for w in walls] == [True, False]
    assert walls[1]["trimmed"] == [0, 1]                          # the end cap face is not part of the layer wall


def test_point_tri_matches_sampling():
    rng = np.random.default_rng(1)
    A_, B_, C_ = rng.random((3, 50, 3)); p = rng.random((50, 3)) * 2 - 0.5
    d = point_tri(p, A_, B_, C_)
    u = np.linspace(0, 1, 201); U, W = np.meshgrid(u, u); m = U + W <= 1; U, W = U[m], W[m]
    ref = np.array([np.min(np.linalg.norm(A_[i] + np.outer(U, B_[i] - A_[i]) + np.outer(W, C_[i] - A_[i]) - p[i], axis=1))
                    for i in range(50)])
    assert np.all(d <= ref + 1e-12) and np.all(ref - d < 5e-3)


def test_boundary_quads_two_hexes():
    P = np.array([[x, y, z] for z in (0, 1) for y in (0, 1) for x in (0, 1, 2)], float)
    idx = lambda x, y, z: x + 3 * y + 6 * z
    H = np.array([[idx(i, 0, 0), idx(i + 1, 0, 0), idx(i + 1, 1, 0), idx(i, 1, 0),
                   idx(i, 0, 1), idx(i + 1, 0, 1), idx(i + 1, 1, 1), idx(i, 1, 1)] for i in (0, 1)])
    assert len(boundary_quads(H)) == 10


def test_merge_and_absorb_short_pieces():
    from hexdp.strategies.phi_sweep.meridional import absorb_short, merge_same_tag
    L = [seg("wall", 11, line((0, 0), (0, 1))), seg("wall", 12, line((0, 1), (0, 1.005), 3)),
         seg("wall", 11, line((0, 1.005), (0, 2))), seg("wall", 12, line((0, 2), (0.3, 2))),
         seg("interface", 18, line((0.3, 2), (0, 0)))]
    out = merge_same_tag(absorb_short(merge_same_tag([L]), 0.02))[0]
    assert [(s["role"], s["face"]) for s in out] == [("wall", 11), ("wall", 12), ("interface", 18)]
    assert len(out[0]["pts"]) == 50 + 2 + 49                      # the 5 mm sliver of face 12 joined face 11


def test_blunt_removes_the_knife_apex():
    from hexdp.strategies.cgrid import cgrid2d
    x = np.linspace(0, 1, 501); y = 0.05 * np.sin(np.pi * x)            # lens, knife apexes at x = 0 and 1
    W = np.vstack([np.c_[x, y][:-1], np.c_[x[::-1], -y[::-1]][:-1]])
    W = np.vstack([W, W[:1]])
    old = cgrid2d.BLUNT
    try:
        cgrid2d.BLUNT = 0.2
        Q, removed = cgrid2d.blunt(W, True, 0.1)
    finally:
        cgrid2d.BLUNT = old
    assert removed > 0
    assert Q[:, 0].max() < 0.99 and Q[:, 0].min() > 0.01                 # both apexes are gone, not kept as spikes


# ------------------------------------------------------------------ free slit (ring) layer topology
def _ring_layout(slit_mid=()):
    """rectangle 0 <= r <= 4, 0 <= z <= 10 with one free slit (a ring) at r = 2, z = 3 .. 7"""
    from hexdp.strategies.sweep.layout2d import Layout, abstract
    line = lambda a, b: np.c_[np.linspace(a[0], b[0], 60), np.linspace(a[1], b[1], 60)]  # noqa: E731
    corners = [(0, 0), (4, 0), (4, 10), (0, 10)]
    outer = [dict(pts=line(corners[k], corners[(k + 1) % 4]), face=k, start="cad", slit=None) for k in range(4)]
    P = line((2.0, 3.0), (2.0, 7.0))
    ring = [dict(pts=P, face=100, start="tip", slit=(0, 0)), dict(pts=P[::-1], face=100, start="tip", slit=(0, 1))]
    ml = [outer, ring]
    lay = Layout(ml, abstract(ml, slit_mid=slit_mid), [])
    assert lay.valid()[0]
    nb = lay.arrangement()
    return lay, nb


def test_free_slit_touching_one_block_per_side_is_detected_and_split():
    from hexdp.strategies.sweep.layout2d import Mesh2D
    lay, nb = _ring_layout()
    assert lay.degenerate_slits() == [1]           # its C-layer would be 2 blocks with the same 4 corners
    lay2, nb2 = _ring_layout(slit_mid=[1])
    assert lay2.degenerate_slits() == [] and not lay2.tjunctions and nb2 > nb
    # the slit_mid vertex is inside the slit: the fine mesh has one node copy per side there (no pinch)
    m = Mesh2D(lay2, 0.5)
    vid = [i for i, (li, ei) in enumerate(lay2.verts) if lay2.absd[li]["edges"][ei]["vkind"] == "slit_mid"]
    I, J = m.oi[lay2.vij[vid[0]][0]], m.oj[lay2.vij[vid[0]][1]]
    assert {k for k in m.keys if k[:2] == (I, J)} == {(I, J, 0), (I, J, 1)}
    # every side of the ring now touches two blocks -> four layer blocks with different corner pairs
    E = lay2.edge_list()
    sides = {}
    for g, (a, b, D, li, ei) in enumerate(E):
        if li == 1:
            sides.setdefault(lay2.absd[1]["edges"][ei]["seg"], []).append(g)
    assert all(len(v) == 2 for v in sides.values())
