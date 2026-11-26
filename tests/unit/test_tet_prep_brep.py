"""tet_prep_brep: a closed BREP passage (annular sector with a plate-like blade) -> AlgoHex tet VTK with roles."""
import json

import numpy as np
import pytest

from hexdp.io import tetvtk
from hexdp.strategies.algohex import brep_roles as br

gmsh = pytest.importorskip("gmsh")


@pytest.fixture(scope="module")
def passage(tmp_path_factory):
    d = tmp_path_factory.mktemp("brep")
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    n = 6
    ring = gmsh.model.occ.addCylinder(0, 0, 0, 0, 0, 1, 2.0, angle=2 * np.pi / n)
    core = gmsh.model.occ.addCylinder(0, 0, 0, 0, 0, 1, 1.0, angle=2 * np.pi / n)
    sec, _ = gmsh.model.occ.cut([(3, ring)], [(3, core)])
    c, s = np.cos(np.pi / n), np.sin(np.pi / n)
    plate = gmsh.model.occ.addBox(1.25, -0.05, -0.1, 0.5, 0.1, 1.2)       # spans the height, off the walls
    gmsh.model.occ.rotate([(3, plate)], 0, 0, 0, 0, 0, 1, np.pi / n)
    gmsh.model.occ.cut(sec, [(3, plate)])
    gmsh.model.occ.synchronize()
    gmsh.write(str(d / "p.brep"))
    gmsh.finalize()
    return d / "p.brep"


def test_roles_inferred_from_geometry(passage, tmp_path):
    from hexdp.strategies.algohex import tet_prep_brep as tb
    st = tb.build(passage, tmp_path, h_rel=0.06, verbose=False)
    assert st["roles"]["blade"] == 4 and st["roles"]["periodic_a"] == 1 and st["roles"]["periodic_b"] == 1
    assert st["info"]["nBlades"] == 6 and st["min_tet_volume"] > 0
    m = tetvtk.read(tmp_path / "tet.vtk")
    assert len(m.tets) == st["tets"] and len(m.verts) and len(m.lines)
    labels = dict(l.split(" ", 2)[:2] for l in open(tmp_path / "labels.txt"))
    assert {"blade", "hub", "shroud", "inlet", "outlet", "periodic_a", "periodic_b"} <= set(labels.values())
    # the four vertical corners of the plate-like blade are sharp BREP edges inside one role: kept as feature curves
    assert st["sharp_edges"] > 0 and st["feature_edges"] > st["sharp_edges"]


def test_roles_file_overrides_inference(passage, tmp_path):
    from hexdp.strategies.algohex import tet_prep_brep as tb
    st0 = tb.build(passage, tmp_path / "a", h_rel=0.08, verbose=False)
    n_faces = sum(st0["roles"].values())
    roles = ["blade"] * n_faces
    roles[0:6] = ["hub", "shroud", "inlet", "outlet", "periodic_a", "periodic_b"]
    f = tmp_path / "roles.json"
    json.dump({"face_roles": roles}, open(f, "w"))
    st = tb.build(passage, tmp_path / "b", roles_file=f, h_rel=0.08, verbose=False)
    assert st["info"] == {"roles": "from file"} and st["roles"]["hub"] == 1


def test_flat_radial_face_is_not_revolution():
    P = np.array([[1.0, -0.02, 0], [1.0, 0.02, 0], [1.0, 0.02, 1], [1.0, -0.02, 1]])
    P = P + [0.5, 0.0, 0.0]      # face on x = 1.5, tiny azimuthal extent about z
    T = np.array([[0, 1, 2], [0, 2, 3]])
    assert br.revolution_fraction(P, T, (0, 0, 1)) == 0.0


def test_labels_are_role_based():
    extra = {}
    assert br.label_of("blade", extra) == 7 and br.label_of("hub", extra) == 8
    assert br.label_of("baffle", extra) == 10 and br.label_of("baffle", extra) == 10
