"""Roles files next to a CAD: every format gives one label per face, labels map onto generic roles."""
import json

import pytest

from hexdp.core.geometry import PatchRole
from hexdp.io import roles_file


@pytest.mark.parametrize("content", [
    {"faces": [{"index": 1, "role": "wall", "label": "shroud"}, {"index": 0, "role": "wall", "label": "hub"},
               {"index": 2, "role": "inlet"}]},
    {"face_roles": ["hub", "shroud", "inlet"], "flow_roles": ["hub", "shroud", "inlet"]},
    ["hub", "shroud", "inlet"],
    {"hub": [0], "shroud": [1], "inlet": [2]},
])
def test_every_format_gives_labels_in_face_order(tmp_path, content):
    f = tmp_path / "roles.json"
    f.write_text(json.dumps(content))
    assert roles_file.face_labels(f, 3) == ["hub", "shroud", "inlet"]


def test_face_count_mismatch_and_unknown_format(tmp_path):
    f = tmp_path / "roles.json"
    f.write_text(json.dumps(["hub", "inlet"]))
    with pytest.raises(ValueError, match="2 faces, the geometry has 3"):
        roles_file.face_labels(f, 3)
    f.write_text(json.dumps({"something": 1}))
    with pytest.raises(ValueError, match="unknown format"):
        roles_file.face_labels(f)


def test_generic_roles_of_labels():
    assert roles_file.patch_role("periodic_b") is PatchRole.PERIODIC
    assert roles_file.patch_role("inlet") is PatchRole.INLET
    assert roles_file.patch_role("far_field") is PatchRole.UNKNOWN      # an open boundary, not a wall
    for wall in ("hub", "shroud", "blade", "duct", "ring"):
        assert roles_file.patch_role(wall) is PatchRole.WALL


def test_resolve_default_and_empty_path_parameter(tmp_path):
    geo = tmp_path / "passage.step"
    geo.write_text("")
    assert roles_file.resolve(geo, "") is None
    (tmp_path / "roles.json").write_text("[]")
    assert roles_file.resolve(geo, ".") == tmp_path / "roles.json"     # an empty path parameter becomes '.'
    with pytest.raises(FileNotFoundError):
        roles_file.resolve(geo, tmp_path / "nope.json")
