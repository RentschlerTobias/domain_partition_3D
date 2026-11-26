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


# ------------------------------------------------------------------ local (worst-k max-min) mode
def _box_nb(nb=4, n=2, vert=(1, 1, 1), move=(0.0, 0.0, 0.0)):
    """nb^3 blocks on the unit cube, n cells per block and axis; the block vertex with block index `vert`
    moved by `move` (fraction of the block size), the fine grid following trilinearly in its 8 blocks."""
    x = np.linspace(0, 1, nb * n + 1)
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    P = np.stack([X, Y, Z], -1)
    c = np.asarray(vert) / nb
    w = np.ones_like(X)
    for ax, A in enumerate((X, Y, Z)):
        w = w * np.clip(1 - nb * np.abs(A - c[ax]), 0, 1)
    P = P + w[..., None] * (np.asarray(move) / nb)
    ids = np.arange(X.size).reshape(X.shape)
    grids = [ids[i * n:(i + 1) * n + 1, j * n:(j + 1) * n + 1, k * n:(k + 1) * n + 1]
             for i in range(nb) for j in range(nb) for k in range(nb)]
    bs = from_grids(P.reshape(-1, 3), grids)
    for key, users in bs.faces().items():
        if len(users) == 1:
            bs.face_info[key] = FaceInfo(PatchRole.WALL, 1)
    return bs


def _sj_cells(P, bs):
    return hex_corner_jacobians(np.asarray(P)[np.vstack([dof.grid_cells(G) for G in bs.grids])]).min(1)


def test_affected_nodes_match_perturbation():
    """the structural influence (sparsity of the fill operator) covers every node a dof change moves, and
    nodes outside it stay bit-identical"""
    bs = _box_nb(nb=3, n=2, move=(0.3, 0.2, 0.1))
    M = dof.BlockModel(bs)
    M.freeze_projection()
    with torch.no_grad():
        Y0 = M.fill().clone()
    verts, edges = M.sources_of_cells([0], ring=0)
    fv, fe, fs = M.free_dofs(verts, edges, ("vertices", "edges", "grading"))
    assert len(fv) and len(fe)
    params = M.params(("vertices", "edges", "grading"))
    idx = torch.as_tensor(M.dof_masks(params, fv, fe, fs))
    x = torch.cat([p.detach().reshape(-1) for p in params])
    x[idx] += 0.05 * torch.randn(len(idx), dtype=x.dtype, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        o = 0
        for p in params:
            p.copy_(x[o:o + p.numel()].reshape(p.shape))
            o += p.numel()
        Y1 = M.fill()
    moved = (Y1 != Y0).any(1).numpy()
    aff = M.affected_nodes(fv, fe, fs)
    assert moved.any() and not (moved & ~aff).any()
    assert (~aff).sum() > 0


def test_local_raises_min_and_keeps_frozen_bit_identical():
    """a deliberately bad corner (one inner vertex pushed towards a neighbour): the local mode raises the
    minimum, the region it never freed is bit-identical to the input, frozen block vertices do not move"""
    bs = _box_nb(nb=4, n=2, vert=(1, 1, 1), move=(0.35, 0.315, 0.28))
    sj0 = _sj_cells(bs.fine_points, bs)
    assert 0 < sj0.min() < 0.3
    out, rep = block_opt.run(bs, {"mode": "local", "time_limit": 60, "local_ring": 0, "local_ring_max": 1,
                                  "local_dofs": ("vertices", "edges"),
                                  "fill": "delta", "hausdorff_max": 1e6}, verbose=False, threads=2)
    assert rep["mode"] == "local" and rep["accepted"] and rep["rounds"] >= 1
    sj1 = _sj_cells(out.fine_points, bs)
    assert sj1.min() > sj0.min() + 0.05 and (sj1 > 0).all()
    assert 0 < rep["dofs_freed_total"] < rep["dofs_total"]
    same = (out.fine_points == bs.fine_points).all(1)
    assert 0 < rep["touched_nodes"] < len(bs.fine_points)
    assert same.sum() >= len(bs.fine_points) - rep["touched_nodes"]
    # the far corner block (index 3,3,3) is untouched bit by bit
    G = bs.grids[-1]
    assert (out.fine_points[G.ravel()] == bs.fine_points[G.ravel()]).all()
    moved_v = np.linalg.norm(out.points - bs.points, axis=1) > 0
    assert 0 < moved_v.sum() < len(bs.points)
    # the boundary stays on the cube
    M = dof.BlockModel(bs)
    assert _on_unit_cube(out.fine_points[M.bnode]) < 1e-9


def test_local_then_global_and_global_stall():
    bs = _box_nb(nb=3, n=2, vert=(1, 1, 1), move=(0.35, 0.315, 0.28))
    sj0 = _sj_cells(bs.fine_points, bs).min()
    _, rep = block_opt.run(bs, {"mode": "local_then_global", "time_limit": 40, "iterations": 40,
                                "hausdorff_max": 1e6, "stop_sj": 0.9},
                           verbose=False, threads=2)
    assert rep["accepted"] and rep["result"]["min_sj"] > sj0 and rep["mode"] == "local_then_global"
    assert rep["local_s"] > 0 and rep["stop_reason"].startswith("target")      # local reached it: no global
    _, rep = block_opt.run(bs, {"mode": "local_then_global", "time_limit": 40, "iterations": 20, "local_rounds": 1,
                                "hausdorff_max": 1e6}, verbose=False, threads=2)
    assert rep["accepted"] and rep["rounds"] == 1 and rep["global_s"] > 0
    _, rep = block_opt.run(bs, {"time_limit": 60, "iterations": 10000, "stall_iters": 5, "stall_tol": 10.0,
                                "hausdorff_max": 1e6},
                           verbose=False, threads=2)
    assert rep["stop_reason"].startswith("stall") and rep["time_s"] < 60


def test_local_untangles_a_tangled_start():
    """a block vertex pushed past its neighbours (tangled cells): local mode on a tangled start (max-min
    rounds that never tangle a valid cell, then the global untangling for what is left) ends valid"""
    bs = _box_nb(nb=4, n=2, vert=(1, 1, 1), move=(0.9, 0.85, 0.8))
    sj0 = _sj_cells(bs.fine_points, bs)
    assert sj0.min() < 0
    out, rep = block_opt.run(bs, {"mode": "local", "time_limit": 60, "local_ring": 0, "local_ring_max": 2,
                                  "local_stall_rounds": 3, "fill": "delta", "hausdorff_max": 1e6},
                             verbose=False, threads=2)
    sj1 = _sj_cells(out.fine_points, bs)
    assert rep["accepted"] and (sj1 > 0).all() and rep["rounds"] >= 1


def test_tangled_start_global_with_active_sets():
    """tangled start, tangled_start=global: the global untangling (active cells only) first, then local
    rounds, then the improve on the active cells; ends valid and better than the start"""
    bs = _box_nb(nb=4, n=2, vert=(1, 1, 1), move=(0.9, 0.85, 0.8))
    sj0 = _sj_cells(bs.fine_points, bs)
    assert sj0.min() < 0
    out, rep = block_opt.run(bs, {"mode": "local_then_global", "time_limit": 60, "iterations": 40,
                                  "tangled_start": "global", "untangle_active": 0.3, "improve_active": 0.5,
                                  "hausdorff_max": 1e6}, verbose=False, threads=2)
    sj1 = _sj_cells(out.fine_points, bs)
    assert rep["accepted"] and (sj1 > 0).all() and rep["untangle_s"] is not None
    assert rep["result"]["inverted"] == 0


def test_local_untangle_round_reduces_inverted():
    """a tangled start, local mode with tangled rounds only (no global untangling time left): the
    regularised untangling on the region removes inverted cells and the round is accepted"""
    bs = _box_nb(nb=4, n=2, vert=(1, 1, 1), move=(0.9, 0.85, 0.8))
    inv0 = int((_sj_cells(bs.fine_points, bs) <= 0).sum())
    _, rep = block_opt.run(bs, {"mode": "local", "time_limit": 60, "local_rounds": 3, "local_stall_rounds": 3,
                                "local_untangle": True, "hausdorff_max": 1e6}, verbose=False, threads=2)
    assert rep["local"][0]["untangle"] and any(r["accepted"] for r in rep["local"] if r.get("untangle"))
    assert rep["result"]["inverted"] < inv0


def test_untangled_guard_factor_reported():
    """an untangled tangled start is judged with the untangled_guard factor (reported in the result)"""
    bs = _box_nb(nb=3, n=2, vert=(1, 1, 1), move=(0.9, 0.85, 0.8))
    _, rep = block_opt.run(bs, {"mode": "global", "time_limit": 30, "iterations": 10, "untangled_guard": 0.7},
                           verbose=False, threads=2)
    assert rep["result"]["inverted"] == 0 and rep["guard_factor"] == 1.7


def test_rejected_result_is_not_written():
    """a result the Hausdorff guard rejects (hausdorff_max < 0: every result) leaves the input unchanged"""
    bs = _box_nb(nb=3, n=2, vert=(1, 1, 1), move=(0.35, 0.315, 0.28))
    out, rep = block_opt.run(bs, {"mode": "global", "time_limit": 20, "iterations": 10, "hausdorff_max": -1.0},
                             verbose=False, threads=2)
    assert not rep["accepted"] and "rejected" in rep
    assert np.array_equal(out.fine_points, bs.fine_points)
