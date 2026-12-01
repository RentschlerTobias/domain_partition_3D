"""phi_sweep finds the wall-face STEP next to a closed fluid domain (parameter wall_cad, else automatic)."""
import json

import pytest

from hexdp.strategies.phi_sweep.plugin import wall_input

WALL_ROLES = {"faces": [{"index": 0, "role": "wall", "label": "hub"}], "axis_dir": [0, 0, 1], "sector_deg": [0, 90]}


def _sample(tmp_path, n_wall_dirs=1):
    (tmp_path / "passage.step").write_text("x")
    (tmp_path / "roles.json").write_text(json.dumps({"face_roles": ["hub"]}))      # fluid-domain format
    for k in range(n_wall_dirs):
        d = tmp_path / f"walls{k or ''}"
        d.mkdir()
        (d / "walls.step").write_text("x")
        (d / "roles.json").write_text(json.dumps(WALL_ROLES))
    return tmp_path / "passage.step"


def test_wall_step_found_next_to_the_fluid_domain(tmp_path):
    step, how = wall_input(_sample(tmp_path), {})
    assert step == tmp_path / "walls" / "walls.step" and "wall_cad" in how


def test_the_wall_step_itself_and_the_parameter(tmp_path):
    geo = _sample(tmp_path)
    assert wall_input(tmp_path / "walls" / "walls.step", {}) == (tmp_path / "walls" / "walls.step", "the geometry")
    assert wall_input(geo, {"wall_cad": "/some/where.step"})[1] == "parameter wall_cad"


@pytest.mark.parametrize("n", [0, 2])
def test_none_or_ambiguous(tmp_path, n):
    step, how = wall_input(_sample(tmp_path, n), {})
    assert step is None and (("several" in how) if n == 2 else how == "")
