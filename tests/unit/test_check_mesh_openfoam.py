"""parse_report on a checkMesh geometry block (hand-written from the
OpenFOAM v2606 output format, not captured from a run)."""
from hexdp.quality.check_mesh_openfoam import parse_report

LOG = """\
Checking geometry...
    Overall domain bounding box (0 0 0) (10 5 5.972)
    Mesh has 3 geometric (non-empty/wedge) directions (1 1 1)
    Mesh has 3 solution (non-empty) directions (1 1 1)
    Boundary openness (1e-18 -2e-17 3e-18) OK.
    Max cell openness = 2.1e-16 OK.
    Max aspect ratio = 4.7 OK.
    Minimum face area = 0.0011. Maximum face area = 0.12.  Face area magnitudes OK.
    Min volume = 2.0e-09. Max volume = 0.0132.  Total volume = 298.6.  Cell volumes OK.
    Mesh non-orthogonality Max: 31.2 average: 7.4
    Non-orthogonality check OK.
    Face pyramids OK.
    Max skewness = 0.8 OK.
Mesh OK.
"""


def test_volumes_parsed():
    r = parse_report(LOG)
    assert r["min_volume"] == 2.0e-09
    assert r["max_volume"] == 0.0132
    assert r["total_volume"] == 298.6


def test_total_volume_integer_and_exp():
    r = parse_report("Min volume = 1. Max volume = 2. Total volume = 300. Cell volumes OK.")
    assert (r["min_volume"], r["max_volume"], r["total_volume"]) == (1.0, 2.0, 300.0)
    r = parse_report("Min volume = 1e-9. Max volume = 2e-3. Total volume = 2.5e+02. OK")
    assert r["total_volume"] == 250.0
