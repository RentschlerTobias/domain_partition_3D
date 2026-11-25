"""block_opt on small synthetic block structures (hexdp.opt.dof, hexdp.opt.block_opt)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from hexdp.blocks.geom import tfi as tfi2_np  # noqa: E402
from hexdp.core.blockstructure import FaceInfo, hex_corner_jacobians  # noqa: E402
from hexdp.core.geometry import PatchRole  # noqa: E402
from hexdp.fill.tfi import tfi as tfi3_np  # noqa: E402
from hexdp.io.blocks_vtk import from_grids  # noqa: E402
from hexdp.opt import block_opt, dof  # noqa: E402


def _two_blocks(n=(4, 3, 3), shear=0.0, bend=0.0):
    """two blocks side by side along x on [0,2]x[0,1]x[0,1], one fine grid each, shared nodes; the shared
    interface x=1 is sheared in y by `shear` at z=1 (an interior plane), the whole box bent by `bend`."""
    ni, nj, nk = n
    x = np.linspace(0, 2, 2 * ni + 1)
    y = np.linspace(0, 1, nj + 1)
    z = np.linspace(0, 1, nk + 1)
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    P = np.stack([X, Y, Z], -1)
    mid = np.clip(1 - np.abs(X - 1), 0, 1)                 # 1 on the interface, 0 at the ends
    P[..., 1] += shear * mid * Z * (Y > 0) * (Y < 1)       # inner nodes only: the boundary stays the box
    P[..., 2] += bend * np.sin(np.pi * X / 2)
    ids = np.arange(P[..., 0].size).reshape(X.shape)
    grids = [ids[:ni + 1], ids[ni:]]
    bs = from_grids(P.reshape(-1, 3), grids)
    for key, users in bs.faces().items():
        if len(users) == 1:
            bs.face_info[key] = FaceInfo(PatchRole.WALL, 1)
    bs.meta["surface_names"] = {1: "box"}
    return bs


def test_model_reproduces_start_and_numpy_tfi():
    bs = _two_blocks(bend=0.2)
    for bubble in (True, False):
        M = dof.BlockModel(bs, bubble=bubble)
        Y = M.fill().numpy()
        if bubble:
            assert np.abs(Y - M.P0).max() < 1e-12
        # the operator equals the numpy chain edges -> geom.tfi faces -> fill.tfi.tfi per block
        ref = M.P0.copy()
        for f in M.faces:
            F = f["ids"]
            if min(F.shape) > 2:
                L = Y[F].copy()
                ref_f = tfi2_np(L.copy())
                if bubble:
                    ref_f[1:-1, 1:-1] += (M.Zoff.numpy()[F])[1:-1, 1:-1]
                ref[F[1:-1, 1:-1]] = ref_f[1:-1, 1:-1]
        for G in M.grids:
            X = ref[G].copy()
            T = tfi3_np(X.copy())
            if bubble:
                T[1:-1, 1:-1, 1:-1] += M.Zoff.numpy()[G][1:-1, 1:-1, 1:-1]
            ref[G[1:-1, 1:-1, 1:-1]] = T[1:-1, 1:-1, 1:-1]
        assert np.abs(ref - Y).max() < 1e-12


def test_tfi_mode_equals_numpy_tfi_from_edges():
    bs = _two_blocks(n=(3, 4, 2), bend=0.3)
    M = dof.BlockModel(bs, bubble=False)
    Y = M.fill().numpy()
    for G in M.grids:
        X = M.P0[G].copy()
        # faces from their edges (2D Coons), then the block (3D)
        for ax in range(3):
            for sd in (0, -1):
                sl = [slice(None)] * 3
                sl[ax] = sd
                X[tuple(sl)] = tfi2_np(X[tuple(sl)].copy())
        X = tfi3_np(X)
        assert np.abs(X - Y[G]).max() < 1e-12


def test_classification_and_sheets():
    bs = _two_blocks()
    M = dof.BlockModel(bs)
    kinds = M.info["vertices"]
    # the 12 box corners and the box edges are features of the box surface (90 deg creases)
    assert kinds.get("fixed", 0) == 8 and kinds.get("curve", 0) == 4
    assert M.info["edges"]["feature"] == 12 + 4          # 12 box edges, the 4 split ones in 2 halves
    assert len(M.sheets) == 4                             # x splits into two sheets (two blocks), y, z
    assert M.sheet_orientable.all()


def _box8(n=3, move=(0.0, 0.0, 0.0)):
    """2 x 2 x 2 blocks on the unit cube, n cells per block and axis; the centre vertex moved by `move` with
    the fine grid following trilinearly per block."""
    x = np.linspace(0, 1, 2 * n + 1)
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    P = np.stack([X, Y, Z], -1)
    w = np.clip(1 - 2 * np.abs(X - 0.5), 0, 1) * np.clip(1 - 2 * np.abs(Y - 0.5), 0, 1) * np.clip(1 - 2 * np.abs(Z - 0.5), 0, 1)
    P = P + w[..., None] * np.asarray(move)
    ids = np.arange(X.size).reshape(X.shape)
    grids = [ids[i * n:(i + 1) * n + 1, j * n:(j + 1) * n + 1, k * n:(k + 1) * n + 1]
             for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    bs = from_grids(P.reshape(-1, 3), grids)
    for key, users in bs.faces().items():
        if len(users) == 1:
            bs.face_info[key] = FaceInfo(PatchRole.WALL, 1)
    return bs


def _on_unit_cube(B):
    return np.minimum.reduce([np.abs(B[:, 0]), np.abs(B[:, 0] - 1), np.abs(B[:, 1]), np.abs(B[:, 1] - 1),
                              np.abs(B[:, 2]), np.abs(B[:, 2] - 1)]).max()


@pytest.mark.parametrize("fill", ["tfi", "delta"])
def test_untangle_and_improve_synthetic(fill):
    """the centre vertex pushed through a block face: block_opt untangles and improves the structure, the
    boundary stays on the cube"""
    bs = _box8(move=(0.62, 0.55, 0.0))
    sj = hex_corner_jacobians(bs.fine_points[np.vstack([dof.grid_cells(G) for G in bs.grids])]).min(1)
    assert sj.min() < 0
    out, rep = block_opt.run(bs, {"iterations": 80, "time_limit": 60, "fill": fill}, verbose=False, threads=2)
    assert rep["accepted"] and rep["result"]["inverted"] == 0 and rep["result"]["min_sj"] > 0.5
    M = dof.BlockModel(bs)
    assert _on_unit_cube(out.fine_points[M.bnode]) < 1e-9
    assert out.n_blocks == bs.n_blocks and len(out.fine_points) == len(bs.fine_points)


def test_surface_vertex_stays_on_surface():
    """a vertex on a cube face (not on an edge) slides in its plane"""
    bs = _box8(n=2)
    M = dof.BlockModel(bs)
    assert M.info["vertices"]["surface"] == 6 and M.info["vertices"]["inner"] == 1
    with torch.no_grad():
        M.xv[:] = 0.3                                 # push every free vertex off diagonally
    M.reproject()
    Y = M.fill().numpy()
    assert _on_unit_cube(Y[M.bnode]) < 1e-9


def test_curve_vertex_slides_on_its_curve():
    bs = _two_blocks()
    M = dof.BlockModel(bs)
    with torch.no_grad():
        M.xs[:] = 0.4
    M.reproject()
    Y = M.fill().numpy()
    V = Y[M.vfine[M.curve_v]]
    # the curve vertices are the interface corners on the box edges x in (0, 2), y, z in {0, 1}: they moved in x only
    V0 = M.P0[M.vfine[M.curve_v]]
    assert np.abs(V - V0)[:, 1:].max() < 1e-12 and np.abs(V - V0)[:, 0].min() > 0.05
