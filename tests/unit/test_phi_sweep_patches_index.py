"""The pruned segment search of phi_sweep.patches must equal the brute-force reference exactly (ties included)."""
import numpy as np
import pytest

from hexdp.strategies.phi_sweep import patches as pt


def _polylines(rng, n, npts, snap=None):
    segs = []
    for i in range(n):
        c = rng.uniform(0, 10, 2)
        w = np.cumsum(rng.normal(0, 0.15, (npts, 2)), axis=0) + c
        if snap:
            w = np.round(w / snap) * snap
        segs.append(dict(tag=i, pts=w))
    return segs


def _same(cpts, segs):
    j0, s0, n0 = pt._score_level_brute(cpts, segs)
    j1, s1, n1 = pt._score_level(cpts, segs)
    assert j1.dtype == j0.dtype and s1.dtype == s0.dtype and n1.dtype == n0.dtype
    np.testing.assert_array_equal(j1, j0)
    np.testing.assert_array_equal(s1, s0)
    np.testing.assert_array_equal(n1, n0)


@pytest.mark.parametrize("seed", range(4))
def test_random(seed):
    rng = np.random.default_rng(seed)
    segs = _polylines(rng, 12, 40)
    c = rng.uniform(-1, 11, (3000, 1, 2)) + rng.normal(0, 0.05, (3000, 3, 2))
    _same(c, segs)


def test_ties_duplicate_and_shared_polylines():
    rng = np.random.default_rng(7)
    segs = _polylines(rng, 6, 20, snap=0.25)
    segs += [dict(tag=100 + i, pts=s["pts"].copy()) for i, s in enumerate(segs[:3])]     # identical copies -> exact ties
    segs.insert(0, dict(tag=50, pts=segs[4]["pts"][::-1].copy()))                         # reversed copy, tie with a later one
    c = np.round(rng.uniform(0, 10, (2000, 3, 2)) / 0.25) * 0.25                          # lattice points: many equal distances
    _same(c, segs)
    j = pt._score_level(c, segs)[0]
    assert (j == pt._score_level_brute(c, segs)[0]).all()


def test_degenerate_and_far():
    rng = np.random.default_rng(3)
    segs = _polylines(rng, 5, 6)
    segs.append(dict(tag=9, pts=np.array([[3.0, 3.0], [3.0, 3.0]])))                      # zero-length edge
    c = rng.uniform(-50, 60, (500, 3, 2))
    _same(c, segs)
    _same(c[:10], segs)


def test_classify_same_as_brute(monkeypatch):
    rng = np.random.default_rng(1)
    phis = [0.0, 30.0, 60.0, 90.0]
    levels = [dict(phi=p, segs=_polylines(rng, 8, 30), loops=[]) for p in phis]
    n = 4000
    ph = np.radians(rng.choice(phis, n))
    r, z = rng.uniform(0, 10, n), rng.uniform(0, 10, n)
    P, quads = [], []
    for i in range(n):                       # constant-phi quad edges: 2 nodes at one level plus 2 at the next
        for a, zz in ((r[i], z[i]), (r[i] + 0.1, z[i]), (r[i] + 0.1, z[i] + 0.1), (r[i], z[i] + 0.1)):
            P.append([a * np.cos(ph[i]), a * np.sin(ph[i]), zz])
        quads.append([4 * i, 4 * i + 1, 4 * i + 2, 4 * i + 3])
    P = np.array(P); quads = np.array(quads)
    t1, d1 = pt._classify(P, quads, levels, 1e-12, 20.0)
    monkeypatch.setattr(pt, "_score_level", pt._score_level_brute)
    t0, d0 = pt._classify(P, quads, levels, 1e-12, 20.0)
    np.testing.assert_array_equal(t1, t0)
    np.testing.assert_array_equal(d1, d0)
    assert (t1 != 0).any()


def test_timing_report(capsys):
    import time
    rng = np.random.default_rng(5)
    segs = _polylines(rng, 30, 200)
    c = rng.uniform(0, 10, (20000, 1, 2)) + rng.normal(0, 0.05, (20000, 3, 2))
    t = time.perf_counter(); pt._score_level_brute(c, segs); tb = time.perf_counter() - t
    t = time.perf_counter(); pt._score_level(c, segs); ti = time.perf_counter() - t
    with capsys.disabled():
        print(f"\n[timing] 20000 candidates, 30 polylines x 199 edges: brute {tb:.2f}s, pruned {ti:.2f}s")
