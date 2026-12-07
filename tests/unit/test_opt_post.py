import numpy as np
import torch
import pytest

pytest.importorskip("numba", reason="post-optimization module needs numba")

from hexdp.opt import tmop_nodes as tm
from hexdp.opt.post import Mesh, optimize, quality, hausdorff


def box(n=6, size=1.0):
    g = np.linspace(0, size, n + 1)
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    x = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    idx = np.arange((n + 1) ** 3).reshape(n + 1, n + 1, n + 1)
    h = []
    for i in range(n):
        for j in range(n):
            for k in range(n):
                h.append([idx[i, j, k], idx[i + 1, j, k], idx[i + 1, j + 1, k], idx[i, j + 1, k],
                          idx[i, j, k + 1], idx[i + 1, j, k + 1], idx[i + 1, j + 1, k + 1], idx[i, j + 1, k + 1]])
    return x, np.array(h), idx


def test_corner_jacobian_unit_cube():
    x, h, _ = box(1)
    A = tm.corner_jacobians(torch.as_tensor(x), torch.as_tensor(h))
    assert torch.allclose(torch.linalg.det(A), torch.ones(1, 8, dtype=torch.float64))
    sj = tm.scaled_jacobian(torch.as_tensor(x), torch.as_tensor(h))
    assert float(sj.min()) == pytest.approx(1.0)


def test_metrics_zero_at_identity():
    T = torch.eye(3, dtype=torch.float64)[None, None]
    assert float(tm.mu2(T)) == pytest.approx(0, abs=1e-12)
    assert float(tm.mu10(T)) == pytest.approx(0, abs=1e-12)
    S = 2 * T
    assert float(tm.mu2(S)) == pytest.approx(0, abs=1e-12)     # shape only
    assert float(tm.mu10(S)) > 0.1                              # volume penalised


def _perturbed(n=6, amp=0.35, seed=1):
    x, h, idx = box(n)
    rng = np.random.default_rng(seed)
    inner = idx[1:-1, 1:-1, 1:-1].ravel()
    xp = x.copy()
    xp[inner] += rng.uniform(-amp, amp, (len(inner), 3)) / n
    return x, xp, h, idx


def test_smoothing_improves_and_keeps_boundary():
    x, xp, h, idx = _perturbed()
    m = Mesh(xp, h)
    m.x0 = xp.copy()
    q0 = quality(xp, h)
    # target = ideal uniform box
    r = optimize(m, metric="mu2", iters=60, outer=3, target_x=x)
    q1 = r.report["after"]
    assert q1["mean_sj"] > q0["mean_sj"]
    assert q1["n_inverted"] == 0
    # corners fixed, boundary nodes stay on the box surface
    corners = [idx[i, j, k] for i in (0, -1) for j in (0, -1) for k in (0, -1)]
    assert np.allclose(r.x[corners], xp[corners])
    bn = np.unique(m.bfaces)
    on = (np.isclose(r.x[bn], 0) | np.isclose(r.x[bn], 1)).any(1)
    assert on.all()


def test_untangle_from_inverted_cell():
    x, xp, h, idx = _perturbed(amp=0.0)
    c = idx[3, 3, 3]
    xp[c] = xp[idx[4, 4, 4]] + np.array([0.05, 0.05, 0.05]) / 6        # push through the opposite corner: tangled
    assert quality(xp, h)["n_inverted"] > 0
    m = Mesh(x, h)
    m.x0 = xp.copy()
    r = optimize(m, metric="mu2", iters=200, outer=10, target_x=x)
    assert r.report["after"]["n_inverted"] == 0


def test_periodic_coupling_exact():
    x, xp, h, idx = _perturbed()
    master = idx[0].ravel()
    slave = idx[-1].ravel()
    t = np.array([1.0, 0, 0])
    xp[slave] = xp[master] + t
    m = Mesh(xp, h, periodic=(master, slave, np.eye(3), t))
    m.x0 = xp.copy()
    r = optimize(m, metric="mu2", iters=40, outer=2, target_x=x)
    assert np.allclose(r.x[slave], r.x[master] + t, atol=1e-13)
    assert r.report["after"]["n_inverted"] == 0


def test_feature_curve_nodes_slide_on_curve():
    x, xp, h, idx = _perturbed()
    # move edge nodes along the edge only (keeps them on the curve), optimiser must keep them on the edge
    edge = idx[1:-1, 0, 0]
    xp[edge, 0] += 0.04
    m = Mesh(xp, h)
    m.x0 = xp.copy()
    r = optimize(m, metric="mu2", iters=40, outer=4, target_x=x)
    assert np.allclose(r.x[edge, 1:], 0, atol=1e-9)
    hd = hausdorff(m, r.x)
    assert hd["new_to_start_max"] < 1e-9
