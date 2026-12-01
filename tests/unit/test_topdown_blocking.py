"""Top-down blocking ops on plain boxes: split, O-grid (closed, quarter = butterfly), delete -> valid structures."""
import numpy as np
import pytest

from hexdp.core.blockstructure import invalid
from hexdp.topdown.blocking import (Blocking, blocks_containing, delete, edge_along, faces_on_plane, init_box,
                                    ogrid, split)


def _valid(bl):
    bad = invalid(bl.to_blockstructure().check())
    assert not bad, bad
    assert bl.corner_min_jacobian() > 0


def test_split_box_at_fraction_and_point():
    bl = init_box([0, 0, 0], [2, 1, 1])
    split(bl, edge_along(bl, [1, 0, 0], [1, 0, 0]), t=0.25)
    assert bl.n_blocks == 2
    split(bl, edge_along(bl, [0, 0, 0.5], [0, 0, 1]), at=[0, 0, 0.7])
    assert bl.n_blocks == 4
    z = sorted({round(p[2], 9) for p in bl.X})
    assert z == [0.0, 0.7, 1.0]
    _valid(bl)


def test_split_keeps_counts_per_sheet():
    bl = init_box([0, 0, 0], [1, 1, 1])
    for k in bl.edges():
        bl.cells[k] = 10
    split(bl, edge_along(bl, [0.5, 0, 0], [1, 0, 0]), t=0.3)
    xs = [n for k, n in bl.cells.items() if abs(np.subtract(*[bl.X[v] for v in k])[0]) > 1e-9]
    assert sorted(set(xs)) == [3, 7]


def test_quarter_ogrid_is_a_butterfly():
    bl = init_box([0, 0, 0], [1, 1, 1])
    open_ = (faces_on_plane(bl, [0, 0, 0], [1, 0, 0]) + faces_on_plane(bl, [0, 0, 0], [0, 1, 0])
             + faces_on_plane(bl, [0, 0, 0], [0, 0, 1]) + faces_on_plane(bl, [0, 0, 1], [0, 0, 1]))
    new = ogrid(bl, [0], open_faces=open_)
    assert len(new) == 2 and bl.n_blocks == 3
    _valid(bl)
    # the inner vertices on the symmetry plane x = 0 stayed in it
    assert all(abs(p[0]) < 1e-12 or p[0] > 0 for p in bl.X)


def test_closed_ogrid_then_delete_core_makes_a_hole():
    bl = init_box([0, 0, 0], [3, 3, 1])
    split(bl, edge_along(bl, [1.5, 0, 0], [1, 0, 0]), at=[1, 0, 0])
    split(bl, edge_along(bl, [2, 0, 0], [1, 0, 0]), at=[2, 0, 0])
    split(bl, edge_along(bl, [0, 1.5, 0], [0, 1, 0]), at=[0, 1, 0])
    split(bl, edge_along(bl, [0, 2, 0], [0, 1, 0]), at=[0, 2, 0])
    assert bl.n_blocks == 9
    mid = blocks_containing(bl, [1.5, 1.5, 0.5])
    assert len(mid) == 1
    ends = faces_on_plane(bl, [0, 0, 0], [0, 0, 1], blocks=mid) + faces_on_plane(bl, [0, 0, 1], [0, 0, 1], blocks=mid)
    ogrid(bl, mid, open_faces=ends)
    assert bl.n_blocks == 13
    _valid(bl)
    delete(bl, mid)
    assert bl.n_blocks == 12
    _valid(bl)


def test_json_round_trip_and_log():
    bl = init_box([0, 0, 0], [1, 1, 1])
    split(bl, edge_along(bl, [0.5, 0, 0], [1, 0, 0]), t=0.5)
    b2 = Blocking.from_json(bl.to_json())
    assert b2.blocks == bl.blocks and [e["op"] for e in b2.log] == ["init_box", "split"]


def test_open_face_must_be_on_the_selection_boundary():
    bl = init_box([0, 0, 0], [2, 1, 1])
    split(bl, edge_along(bl, [1, 0, 0], [1, 0, 0]), t=0.5)
    inner = [k for k, v in bl.faces().items() if len(v) == 2]
    with pytest.raises(ValueError):
        ogrid(bl, [0, 1], open_faces=inner)
