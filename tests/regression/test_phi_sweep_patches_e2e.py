"""Opt-in end-to-end regression: phi_sweep -> named patches -> OpenFOAM polyMesh (ring diffuser).

Skipped unless ``HEXDP_RD_DIR`` points at a folder with ``walls/walls.step`` + ``walls/roles.json`` and
pythonOCC is importable.  The workflow ``workflows/axmach_kinetic_like_dt.yaml`` is copied to ``tmp_path``
(workers/cores from ``HEXDP_RD_WORKERS``, default 8) and run in-process, workspace ``tmp_path/runs/<name>``.

Env:
  HEXDP_RD_DIR       input folder (required to run)                 e.g. .../rd/geo
  HEXDP_RD_WORKERS   workers / cores of the run (default 8)
  HEXDP_RD_BASELINE  reference cgrid/sweep_tfi_blocks.vtk: points, hexes and sha256 must match exactly
"""
import hashlib
import importlib.util
import json
import os
import re
from pathlib import Path

import pytest

RD_DIR = os.environ.get("HEXDP_RD_DIR")
BASELINE = os.environ.get("HEXDP_RD_BASELINE")
WORKERS = int(os.environ.get("HEXDP_RD_WORKERS", "8"))
REPO = Path(__file__).resolve().parents[2]

pytestmark = pytest.mark.skipif(
    not RD_DIR or importlib.util.find_spec("OCC") is None,
    reason="opt-in: set HEXDP_RD_DIR (walls/ with walls.step + roles.json) and install pythonOCC",
)

EXPECTED = {"hub", "duct", "shroud", "ring_1", "ring_2", "inlet", "to_guide_vane",
            "farfield_inlet", "farfield_outer", "outlet", "symmetry_a", "symmetry_b"}


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _hexes(path):
    import meshio

    m = meshio.read(path)
    return m.points, next(c.data for c in m.cells if c.type == "hexahedron")


def _boundary(poly):
    """{patch: {type, nFaces, startFace}} of an ascii polyMesh ``poly`` (.../constant/polyMesh)."""
    text = (Path(poly) / "boundary").read_text()
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    out = {}
    for name, body in re.findall(r"(\w+)\s*\{([^{}]*)\}", text):
        d = dict(re.findall(r"(\w+)\s+([^;]*);", body))
        if "nFaces" in d and "startFace" in d:
            out[name] = {"type": d["type"].strip(), "nFaces": int(d["nFaces"]),
                         "startFace": int(d["startFace"])}
    return out


def test_phi_sweep_patches_e2e(tmp_path):
    import yaml

    from hexdp.cli import main

    wf = yaml.safe_load((REPO / "workflows" / "axmach_kinetic_like_dt.yaml").read_text())
    wf["strategy"][0]["params"]["workers"] = WORKERS
    wf["resources"]["cores"] = WORKERS
    yml = tmp_path / "axmach_kinetic_like_dt.yaml"
    yml.write_text(yaml.safe_dump(wf, sort_keys=False))
    rc = main(["run", str(yml), "--set", f"dir={RD_DIR}"])
    assert rc == 0, f"hexdp run exited with {rc}"

    ws = tmp_path / "runs" / "axmach_kinetic_like_dt"
    report = json.loads((ws / "report.json").read_text())
    assert report["state"] == "done" and report.get("accepted", True), report.get("error")

    # 1. meshing unchanged: points and cells of the phi_sweep stage, byte-identical file
    vtk = ws / "cgrid" / "sweep_tfi_blocks.vtk"
    assert vtk.is_file()
    if BASELINE:
        base = Path(BASELINE)
        assert _sha256(vtk) == _sha256(base), "sweep_tfi_blocks.vtk is not byte-identical to the baseline"
        import numpy as np

        points, hexes = _hexes(vtk)
        bpoints, bhexes = _hexes(base)
        assert np.array_equal(points, bpoints) and np.array_equal(hexes, bhexes)

    # 2. polyMesh boundary: every boundary face in exactly one patch; names and types
    poly = ws / "out" / "patch_foam" / "constant" / "polyMesh"
    patches = _boundary(poly)
    assert set(patches) == EXPECTED, sorted(patches)
    assert patches["symmetry_a"]["type"] == "symmetry"
    assert patches["symmetry_b"]["type"] == "symmetry"
    assert patches["hub"]["type"] == "wall"
    assert sum(p["nFaces"] for p in patches.values()) == 38270
    order = sorted(patches.values(), key=lambda p: p["startFace"])
    pm = json.loads((ws / "out" / "patch_foam.json").read_text())
    internal = pm["n_faces"] - 38270            # faces before the boundary block
    assert order[0]["startFace"] == internal
    for a, b in zip(order, order[1:]):          # contiguous, non-overlapping ranges: exactly one patch each
        assert a["startFace"] + a["nFaces"] == b["startFace"]
    assert order[-1]["startFace"] + order[-1]["nFaces"] == pm["n_faces"]

    # 3. the viewer payload carries the patch names, not the old single "boundary"
    web = json.loads((ws / "out" / "surface.web.json").read_text())
    roles = {p["role"] for p in web["patches"]}
    assert EXPECTED <= roles and "boundary" not in roles

    # 4. mesh.json lists the patch_foam outputs
    outputs = json.loads((ws / "mesh.json").read_text())["outputs"]
    assert "patch_foam" in outputs
    assert any(p.endswith("patch_foam.json") for p in outputs["patch_foam"])
    assert all((ws / p).exists() for p in outputs["patch_foam"])

    # 5. checkMesh (only when OpenFOAM was available to the exporter)
    check = pm.get("check") or {}
    if not check.get("checked"):
        pytest.skip(f"checkMesh not run by the exporter: {check.get('note')}")
    # export integrity, not mesh quality: the phi_sweep mesh itself fails the quality gate (skewness ~8,
    # non-orthogonality ~76 deg on main too); the export must not add inverted or wrongly oriented cells/faces
    assert check["negative_volume_cells"] == 0
    assert check["incorrectly_oriented_faces"] == 0
    print("checkMesh quality gate:", check.get("gate"))
