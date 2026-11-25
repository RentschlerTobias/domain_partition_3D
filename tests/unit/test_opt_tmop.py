"""TMOP functions on single cells (hexdp.opt.tmop)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from hexdp.core.blockstructure import hex_corner_jacobians  # noqa: E402
from hexdp.opt import tmop  # noqa: E402

UNIT = np.array([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)], float)


def _A(X):
    return tmop.corner_jacobians(torch.as_tensor(np.asarray(X, float)[None]))


def _rot(a, b):
    ca, sa, cb, sb = np.cos(a), np.sin(a), np.cos(b), np.sin(b)
    return np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]]) @ np.array([[1, 0, 0], [0, cb, -sb], [0, sb, cb]])


def test_scaled_jacobian_matches_numpy():
    rng = np.random.default_rng(0)
    X = UNIT + 0.15 * rng.standard_normal((8, 3))
    sj = tmop.scaled_jacobian(_A(X)).numpy()[0]
    assert np.allclose(sj, hex_corner_jacobians(X[None])[0], atol=1e-14)


@pytest.mark.parametrize("name", list(tmop.METRICS))
def test_zero_at_target(name):
    T = torch.eye(3, dtype=torch.float64)[None]
    assert abs(float(tmop.metric(T, name))) < 1e-14


@pytest.mark.parametrize("name", ["mu2", "mu50"])
def test_shape_invariant_to_scale_and_rotation(name):
    T = torch.as_tensor(2.7 * _rot(0.4, 1.1))[None]
    assert abs(float(tmop.metric(T, name))) < 1e-12
    # a sheared cell is penalised, its scaled copy the same
    S = torch.tensor([[[1.0, 0.6, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]], dtype=torch.float64)
    m1, m2 = float(tmop.metric(S, name)), float(tmop.metric(3.0 * S, name))
    assert m1 > 0.01 and abs(m1 - m2) < 1e-12


@pytest.mark.parametrize("name", ["mu10", "mu80", "mu94", "garanzha"])
def test_volume_shape_minimum_at_unit_scale(name):
    s = torch.linspace(0.5, 1.5, 101, dtype=torch.float64)
    T = s[:, None, None] * torch.eye(3, dtype=torch.float64)
    m = tmop.metric(T, name)
    assert abs(float(s[int(m.argmin())]) - 1.0) < 0.011


@pytest.mark.parametrize("name", ["mu2", "mu10", "mu98"])
def test_barrier(name):
    """the barrier functions grow without bound as a cell flattens (tau -> 0+)"""
    vals = [float(tmop.metric(torch.diag(torch.tensor([1.0, 1.0, t], dtype=torch.float64))[None], name))
            for t in (1e-1, 1e-3, 1e-6)]
    assert vals[0] < vals[1] < vals[2] and vals[2] > (10 if name == "mu10" else 1e3)


def test_tangled_cell_regularised():
    """an inverted corner: plain barrier is nan/inf, the regularised one is finite and its gradient
    moves the folded node back (det grows)"""
    X = UNIT.copy()
    X[6] = (0.3, 0.3, -0.4)                    # top corner pushed through the bottom face
    sj = hex_corner_jacobians(X[None])[0]
    assert sj.min() < 0
    Xt = torch.as_tensor(X, dtype=torch.float64).clone().requires_grad_(True)
    A = tmop.corner_jacobians(Xt[None])
    plain = tmop.metric(A, "mu2", eps=0.0)
    assert not torch.isfinite(plain).all()
    e = tmop.energy(A, torch.eye(3, dtype=torch.float64)[None, None], "mu2", eps=0.1)
    assert torch.isfinite(e)
    e.backward()
    # gradient descent on node 6 only untangles the cell
    with torch.no_grad():
        Y = Xt.detach().clone()
        g = Xt.grad.clone()
        g[[0, 1, 2, 3, 4, 5, 7]] = 0
    for _ in range(400):
        Y = Y.clone().requires_grad_(True)
        e = tmop.energy(tmop.corner_jacobians(Y[None]), torch.eye(3, dtype=torch.float64)[None, None], "mu2", eps=0.05)
        e.backward()
        with torch.no_grad():
            step = Y.grad.clone()
            step[[0, 1, 2, 3, 4, 5, 7]] = 0
            Y = Y - 0.05 * step
    sj1 = hex_corner_jacobians(Y.detach().numpy()[None])[0]
    assert sj1.min() > 0.3


@pytest.mark.parametrize("name", ["mu14", "garanzha"])
def test_untangling_nonbarrier(name):
    X = UNIT.copy()
    X[6] = (0.3, 0.3, -0.4)
    Y = torch.as_tensor(X)
    free = torch.zeros(8, 1, dtype=torch.float64)
    free[6] = 1
    for _ in range(600):
        Y = Y.clone().requires_grad_(True)
        e = tmop.energy(tmop.corner_jacobians(Y[None]), tmop.target_inverse(torch.ones(1, 8, 3, dtype=torch.float64)), name,
                        eps=0.05 if name == "garanzha" else 0.0)
        e.backward()
        with torch.no_grad():
            Y = Y - 0.05 * Y.grad * free
    assert hex_corner_jacobians(Y.detach().numpy()[None])[0].min() > 0.3


def test_reference_frames():
    """the unit cube is the ideal of every function with the default target (orientation included)"""
    A = _A(UNIT)
    Winv = tmop.target_inverse(torch.ones(1, 8, 3, dtype=torch.float64))
    for name in tmop.METRICS:
        assert abs(float(tmop.energy(A, Winv, name))) < 1e-12


def test_targets():
    X = UNIT * np.array([2.0, 1.0, 0.5])
    A = _A(X)
    L = tmop.lengths_init(A)
    assert torch.allclose(L[0, 0], torch.tensor([2.0, 1.0, 0.5], dtype=torch.float64))
    # init target: the start cell itself is ideal
    assert float(tmop.energy(A, tmop.target_inverse(L), "mu2")) < 1e-14
    C = tmop.lengths_cube(A)
    assert torch.allclose(C, torch.ones_like(C))           # (2 * 1 * 0.5)^(1/3)
    B = tmop.lengths_bl(A, torch.tensor([2]), 0.01)
    # the k edges (axis 2) of every corner get the first height, the others the cube size
    for c in range(8):
        for e in range(3):
            want = 0.01 if tmop.EDGE_AXIS[c][e] == 2 else 1.0
            assert abs(float(B[0, c, e]) - want) < 1e-14


def test_grid_cells_order():
    from hexdp.core.blockstructure import grid_cells
    G = np.arange(3 * 4 * 2).reshape(3, 4, 2)
    P = np.random.default_rng(1).random((G.size, 3))
    ref = P[grid_cells(G)]
    got = tmop.grid_cells(torch.as_tensor(P[G])).numpy()
    assert np.array_equal(ref, got)
