"""hexdp.datagen: gate and sample.npz on a small two-block box (no dtOO, no OpenFOAM)."""

import numpy as np

from hexdp.datagen import sample_npz
from hexdp.datagen.family import conforming, fine_cells, gate
from hexdp.io.blocks_vtk import from_grids


def two_blocks(nx=3, ny=2, nz=2):
    xs, ys, zs = np.linspace(0, 2, 2 * nx + 1), np.linspace(0, 1, ny + 1), np.linspace(0, 1, nz + 1)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    P = np.c_[X.ravel(), Y.ravel(), Z.ravel()]
    ids = np.arange(len(P)).reshape(X.shape)
    return from_grids(P, [ids[:nx + 1], ids[nx:]])


def test_gate_passes_on_a_box():
    bs = two_blocks()
    g = gate(bs, 0.05)
    assert g["pass_mesh"] and g["watertight"] and g["conforming"] and g["inverted"] == 0
    assert abs(g["min_sj"] - 1.0) < 1e-12


def test_unwelded_interface_is_not_conforming():
    bs = two_blocks()
    H, b, _ = fine_cells(bs)
    n = len(bs.fine_points)
    m = H[b == 0]
    u, inv = np.unique(m, return_inverse=True)
    bs.fine_points = np.vstack([bs.fine_points, bs.fine_points[u]])
    H2 = H.copy()
    H2[b == 0] = n + inv.reshape(m.shape)
    assert not conforming(bs, H2)["ok"]


def test_sample_npz_layout():
    bs = two_blocks()
    d = sample_npz.build(bs, params={"a": 1}, topology="t", strategy="s")
    assert d["vertices"].shape == (12, 3) and d["blocks"].shape == (2, 8)
    assert d["quad_faces"].shape == (10, 4)                      # 12 block faces, 2 interior (one shared pair)
    assert len(d["edges"]) == 2 * 20 and len(d["edge_polyline_offset"]) == len(d["edges"]) + 1
    e = d["edges"]
    assert (e[0::2] == e[1::2][:, ::-1]).all()                    # both directions
    assert abs(sample_npz.signed_volume(d) - 2.0) < 1e-12          # closed, outward
    assert set(d["dir_class_count"].tolist()) == {2, 3, 6} or set(d["dir_class_count"].tolist()) <= {2, 3}
    assert str(d["topology"]) == "t" and str(d["strategy"]) == "s"
