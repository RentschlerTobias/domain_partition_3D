"""blade_pipeline mesh layout <-> BlockStructure (hexdp.io.blade_pipeline)."""
import numpy as np
import pytest

meshio = pytest.importorskip("meshio")
from hexdp.core.blockstructure import grid_cells  # noqa: E402
from hexdp.io import blade_pipeline as bp  # noqa: E402
from hexdp.opt import periodic  # noqa: E402


def _write_sector(path, nt=3, nr=2, nz=2):
    th = np.radians(np.linspace(0, 90, 2 * nt + 1))
    r = np.linspace(1, 2, nr + 1)
    z = np.linspace(0, 1, nz + 1)
    T, Rr, Z = np.meshgrid(th, r, z, indexing="ij")
    P = np.stack([Rr * np.cos(T), Rr * np.sin(T), Z], -1).transpose(1, 0, 2, 3)      # (r, theta, z)
    ids = np.arange(T.size).reshape(P.shape[:3])
    grids = [ids[:, :nt + 1], ids[:, nt:]]
    H = np.vstack([grid_cells(G) for G in grids])
    bid = np.concatenate([np.full(len(grid_cells(G)), b) for b, G in enumerate(grids)])
    Q, pid = [], []

    def quads(F, name):
        q = np.stack([F[:-1, :-1], F[1:, :-1], F[1:, 1:], F[:-1, 1:]], -1).reshape(-1, 4)
        Q.append(q)
        pid.append(np.full(len(q), bp.PATCHES.index(name)))
    quads(ids[0], "hub")
    quads(ids[-1], "shroud")
    quads(ids[:, 0], "periodic_b")
    quads(ids[:, -1], "periodic_a")
    quads(ids[:, :, 0], "inlet")
    quads(ids[:, :, -1], "outlet")
    Q, pid = np.vstack(Q), np.concatenate(pid)
    meshio.write(str(path), meshio.Mesh(P.reshape(-1, 3), [("hexahedron", H), ("quad", Q)],
                                        cell_data={"block_id": [bid, np.zeros(len(Q), int)],
                                                   "patch": [np.full(len(H), -1), pid]}))
    return len(H), len(Q)


def test_read_write_roundtrip(tmp_path):
    nh, nq = _write_sector(tmp_path / "m.vtk")
    bs = bp.read_mesh(tmp_path / "m.vtk")
    assert bs.n_blocks == 2 and len(bs.face_info) == 10
    names = bs.meta["surface_names"]
    assert set(names.values()) == {"hub", "shroud", "inlet", "outlet", "periodic_a", "periodic_b"}
    itf = [i for i in bs.interfaces if i.kind == "periodic"]
    assert itf and len(itf[0].faces_a) == 1 and len(itf[0].faces_b) == 1
    rot = periodic.detect_rotation(bs)
    assert abs(rot["angle_deg"] - 90) < 1e-9
    bp.write_mesh(tmp_path / "o.vtk", bs)
    m = meshio.read(tmp_path / "o.vtk")
    assert len(m.cells_dict["hexahedron"]) == nh and len(m.cells_dict["quad"]) == nq
    pid = np.asarray(m.cell_data["patch"][1])
    assert np.bincount(pid, minlength=7).tolist()[:7] == [12, 12, 0, 12, 12, 4, 4]
