"""The torch TFI equals the numpy TFI of hexdp (hexdp.opt.tfi_torch)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from hexdp.blocks.geom import tfi as tfi2_np  # noqa: E402
from hexdp.fill.tfi import tfi as tfi3_np  # noqa: E402
from hexdp.opt import tfi_torch as tt  # noqa: E402


def test_tfi3_equals_numpy():
    rng = np.random.default_rng(3)
    for dims in ((2, 2, 2), (5, 3, 7), (4, 12, 35)):
        X = rng.standard_normal((*dims, 3))
        ref = tfi3_np(X.copy())
        got = tt.tfi3(torch.as_tensor(X)).numpy()
        assert np.abs(ref - got).max() < 1e-12
        if min(dims) > 2:
            assert np.abs(ref[1:-1, 1:-1, 1:-1] - tt.tfi3_interior(torch.as_tensor(X)).numpy()).max() < 1e-12


def test_tfi3_batched():
    rng = np.random.default_rng(4)
    X = rng.standard_normal((6, 4, 5, 3, 3))
    got = tt.tfi3(torch.as_tensor(X)).numpy()
    for b in range(6):
        assert np.abs(tfi3_np(X[b].copy()) - got[b]).max() < 1e-12


def test_coons2_equals_numpy():
    rng = np.random.default_rng(5)
    for dims in ((3, 3), (5, 9), (12, 35)):
        L = rng.standard_normal((*dims, 3))
        ref = tfi2_np(L.copy())
        got = tt.coons2(torch.as_tensor(L)[None]).numpy()[0]
        assert np.abs(ref[1:-1, 1:-1] - got).max() < 1e-12


def test_tfi3_of_coons_faces_reproduces_trilinear():
    """a trilinear block (straight edges, Coons faces) is reproduced exactly"""
    C = np.random.default_rng(6).standard_normal((2, 2, 2, 3))
    n = (4, 6, 5)
    u, v, w = (np.linspace(0, 1, k) for k in n)
    U, V, W = np.meshgrid(u, v, w, indexing="ij")
    X = sum(((U if i else 1 - U) * (V if j else 1 - V) * (W if k else 1 - W))[..., None] * C[i, j, k]
            for i in (0, 1) for j in (0, 1) for k in (0, 1))
    Y = X.copy()
    Y[1:-1, 1:-1, 1:-1] = 0
    assert np.abs(tt.tfi3(torch.as_tensor(Y)).numpy() - X).max() < 1e-12


def test_bezier_and_sampling():
    P0 = torch.tensor([[0.0, 0, 0]], dtype=torch.float64)
    P1 = torch.tensor([[3.0, 0, 0]], dtype=torch.float64)
    C1, C2 = P0 + torch.tensor([1.0, 0, 0]), P0 + torch.tensor([2.0, 0, 0])
    B = tt.bezier(P0, C1, C2, P1, torch.linspace(0, 1, 7, dtype=torch.float64))
    assert torch.allclose(B[0, :, 0], torch.linspace(0, 3, 7, dtype=torch.float64))
    s = tt.arclength(B)
    q = torch.tensor([[0.0, 0.25, 0.5, 1.0]], dtype=torch.float64)
    assert torch.allclose(tt.sample_at(B, s, q)[0, :, 0], 3 * q[0])


def test_warp():
    t = torch.linspace(0, 1, 11, dtype=torch.float64)[None].repeat(3, 1)
    z = torch.zeros(3, dtype=torch.float64)
    assert torch.allclose(tt.warp(t, z, z), t, atol=1e-14)
    g = tt.warp(t, torch.tensor([2.0, -2.0, 0.0], dtype=torch.float64), torch.tensor([0.0, 0.0, -1.0], dtype=torch.float64))
    assert (g[:, 1:] > g[:, :-1]).all() and torch.allclose(g[:, 0], z) and torch.allclose(g[:, -1], z + 1)
    d = g[:, 1:] - g[:, :-1]
    assert d[0, -1] > d[0, 0] and d[1, -1] < d[1, 0]            # growth along / against the edge
    assert d[2, 0] < d[2, 5] and d[2, -1] < d[2, 5]             # beta < 0: denser at both ends
