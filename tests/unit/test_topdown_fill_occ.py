"""Top-down end to end on a plate with a cylindrical hole (needs pythonOCC; skipped without it):
box -> split x, y -> O-grid on the middle column (open at top and bottom) -> delete core -> associate -> fill."""
import numpy as np
import pytest

pytest.importorskip("OCC.Core.BRepPrimAPI")


def test_plate_with_hole(tmp_path):
    from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
    from OCC.Core.BRepTools import breptools
    from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt

    from hexdp.core.blockstructure import invalid
    from hexdp.topdown.blocking import blocks_containing, delete, edge_along, faces_on_plane, init_box, ogrid, split
    from hexdp.topdown.cad import OccCAD
    from hexdp.topdown.fill import associate, fill, relax

    box = BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), 3.0, 3.0, 1.0).Shape()
    cyl = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(1.5, 1.5, -1), gp_Dir(0, 0, 1)), 0.5, 3.0).Shape()
    path = tmp_path / "plate.brep"
    breptools.Write(BRepAlgoAPI_Cut(box, cyl).Shape(), str(path))
    cad = OccCAD(path)
    lo, hi = cad.bbox()
    bl = init_box(lo, hi)
    for x in (0.75, 2.25):
        split(bl, edge_along(bl, [1.5, 0, 0], [1, 0, 0]), at=[x, 0, 0])
    for y in (0.75, 2.25):
        split(bl, edge_along(bl, [0, 1.5, 0], [0, 1, 0]), at=[0, y, 0])
    mid = blocks_containing(bl, [1.5, 1.5, 0.5])
    ogrid(bl, mid, open_faces=faces_on_plane(bl, lo, [0, 0, 1], blocks=mid) + faces_on_plane(bl, hi, [0, 0, 1], blocks=mid))
    delete(bl, mid)
    associate(bl, cad)
    relax(bl, cad)
    bs = fill(bl, cad, h=0.1)
    assert bs.n_blocks == 12 and not invalid(bs.check())
    assert bs.summary()["min_sj_fine"] > 0.5
    r = np.hypot(bs.fine_points[:, 0] - 1.5, bs.fine_points[:, 1] - 1.5)
    assert abs(r.min() - 0.5) < 1e-6
