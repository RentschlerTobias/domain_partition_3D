"""Periodic coupling of block_opt (hexdp.opt.periodic, BlockModel(periodic=...))."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from hexdp.core.blockstructure import FaceInfo, grid_cells  # noqa: E402
from hexdp.core.geometry import PatchRole  # noqa: E402
from hexdp.io.blocks_vtk import from_grids  # noqa: E402
from hexdp.opt import block_opt, periodic  # noqa: E402
from hexdp.opt.dof import BlockModel  # noqa: E402


def _sector(perturb=0.0, nt=4, nr=3, nz=3, pitch=90.0):
    """annular sector r 1..2, theta 0..pitch, z 0..1 as two blocks split at pitch/2; side b = theta 0,
    side a = theta pitch. perturb: the inner nodes of side a move inside their plane (r, z), so the
    sides do not match."""
    th = np.radians(np.linspace(0, pitch, 2 * nt + 1))
    r = np.linspace(1, 2, nr + 1)
    z = np.linspace(0, 1, nz + 1)
    T, Rr, Z = np.meshgrid(th, r, z, indexing="ij")
    if perturb:
        m = (np.arange(2 * nt + 1) == 2 * nt)[:, None, None] & (Rr > 1) & (Rr < 2) & (Z > 0) & (Z < 1)
        Rr = Rr + perturb * m * np.sin(3 * Z)
        Z = Z + 0.5 * perturb * m * np.cos(2 * Rr)
    P = np.stack([Rr * np.cos(T), Rr * np.sin(T), Z], -1).transpose(1, 0, 2, 3)     # (r, theta, z): right-handed
    ids = np.arange(T.size).reshape(P.shape[:3])
    bs = from_grids(P.reshape(-1, 3), [ids[:, :nt + 1], ids[:, nt:]])
    for key, users in bs.faces().items():
        if len(users) != 1:
            continue
        b, ax, sd = users[0]
        if ax == 1 and ((b == 0 and sd == 0) or (b == 1 and sd == 1)):
            tag = 4 if b == 0 else 3
            bs.face_info[key] = FaceInfo(PatchRole.PERIODIC, tag)
        else:
            bs.face_info[key] = FaceInfo(PatchRole.WALL, 1 + ax * 10 + sd)
    bs.meta["surface_names"] = {3: "periodic_a", 4: "periodic_b", 1: "hub_tip", 2: "x", 11: "inner", 12: "outer",
                                21: "z0", 22: "z1"}
    return bs


def test_detect_rotation_and_match():
    bs = _sector()
    assert block_opt.quality(bs.fine_points, np.vstack([grid_cells(G) for G in bs.grids]))["inverted"] == 0
    sides = periodic.periodic_sides(bs)
    assert sides and len(sides[0]) == 1 and len(sides[1]) == 1
    rot = periodic.detect_rotation(bs, sides)
    assert abs(rot["angle_deg"] - 90.0) < 1e-9 and np.allclose(rot["axis"], [0, 0, 1])
    R = periodic.rotation_matrix(rot["axis"], rot["angle"])
    m = periodic.match_faces(bs, R, sides)
    assert m["ok"] and m["corner_dist_max"] < 1e-12
    assert periodic.mismatch(bs, m, R) < 1e-12


@pytest.mark.parametrize("init", ["mean", "master"])
def test_coupled_fill_is_exactly_periodic(init):
    bs = _sector(perturb=0.08)
    _, cfg, rep = block_opt.periodic_setup(bs, "auto", verbose=False)
    assert rep["coupled"]
    M = BlockModel(bs, periodic=cfg, periodic_init=init)
    assert M.per_info["start_mismatch"] > 1e-3
    M.reproject()
    Y = M.fill()
    assert M.periodic_mismatch(Y) < 1e-10 * M.scale
    # gradients reach the master dofs only; a random dof move keeps the coupling
    with torch.no_grad():
        for x in (M.xv, M.xe, M.xg, M.xs):
            x.add_(0.05 * torch.randn_like(x))
    assert M.periodic_mismatch(M.fill()) == 0.0


@pytest.mark.parametrize("mode", ["global", "local_then_global"])
def test_block_opt_keeps_periodic(mode):
    bs = _sector(perturb=0.08)
    out, res = block_opt.run(bs, {"mode": mode, "time_limit": 20, "iterations": 30}, verbose=False, threads=2)
    assert res["coupled"] and res["periodic"]["coupled"]
    assert res["periodic"]["mismatch_input"] > 1e-3
    scale = float(np.ptp(out.fine_points, axis=0).max())
    assert res["periodic"]["mismatch_after"] < 1e-10 * scale
    assert res["result"]["inverted"] == 0
    itf = [i for i in out.interfaces if i.kind == "periodic"]
    assert itf and abs(itf[0].transform["angle_deg"] - 90.0) < 1e-9


def test_periodic_off():
    bs = _sector(perturb=0.08)
    _, cfg, rep = block_opt.periodic_setup(bs, "off")
    assert cfg is None and rep is None
