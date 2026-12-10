"""block_opt rebuilds the periodic interface after the optimisation: the new transform must keep the
``axis_point`` of the interface it replaces. The turbo FOAM writer reads it for ``rotationCentre``
(``strategies/turbo/foam.py``); without it a pipeline with ``ops=["block_opt"]`` dies with a KeyError."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from hexdp.core.blockstructure import FaceInfo, Interface  # noqa: E402
from hexdp.core.geometry import PatchRole  # noqa: E402
from hexdp.io.blocks_vtk import from_grids  # noqa: E402
from hexdp.opt import block_opt, periodic  # noqa: E402

AXIS_POINT = [0.0, 0.0, -0.25]


def _sector(perturb=0.0, nt=3, nr=2, nz=2, pitch=90.0):
    """annular sector r 1..2, theta 0..pitch, z 0..1 as two blocks split at pitch/2, tagged like the turbo
    builder: side b = theta 0, side a = theta pitch."""
    th = np.radians(np.linspace(0, pitch, 2 * nt + 1))
    r = np.linspace(1, 2, nr + 1)
    z = np.linspace(0, 1, nz + 1)
    T, Rr, Z = np.meshgrid(th, r, z, indexing="ij")
    if perturb:
        m = (np.arange(2 * nt + 1) == 2 * nt)[:, None, None] & (Rr > 1) & (Rr < 2) & (Z > 0) & (Z < 1)
        Rr = Rr + perturb * m * np.sin(3 * Z)
    P = np.stack([Rr * np.cos(T), Rr * np.sin(T), Z], -1).transpose(1, 0, 2, 3)     # (r, theta, z)
    ids = np.arange(T.size).reshape(P.shape[:3])
    bs = from_grids(P.reshape(-1, 3), [ids[:, :nt + 1], ids[:, nt:]])
    for key, users in bs.faces().items():
        if len(users) != 1:
            continue
        b, ax, sd = users[0]
        if ax == 1 and ((b == 0 and sd == 0) or (b == 1 and sd == 1)):
            bs.face_info[key] = FaceInfo(PatchRole.PERIODIC, 4 if b == 0 else 3)
        else:
            bs.face_info[key] = FaceInfo(PatchRole.WALL, 1 + ax * 10 + sd)
    bs.meta["surface_names"] = {3: "periodic_a", 4: "periodic_b"}
    return bs


def _with_interface(bs, axis_point=AXIS_POINT):
    """the periodic interface as the turbo builder writes it (turbo/build.py, turbo/sector.py)"""
    sides = periodic.periodic_sides(bs)
    transform = {"rotation_axis": [0.0, 0.0, 1.0], "angle_deg": 90.0}
    if axis_point is not None:
        transform["axis_point"] = list(axis_point)
    bs.interfaces.append(Interface("periodic", list(sides[0]), list(sides[1]), transform))
    return bs


def _foam_rotation_centre(bs):
    """exactly the read of strategies/turbo/foam.py:121 (KeyError when the field is missing)"""
    tr = next(i for i in bs.interfaces if i.kind == "periodic").transform
    return " ".join(f"{x:.12g}" for x in tr["axis_point"])


def _run(bs):
    out, res = block_opt.run(bs, {"mode": "global", "time_limit": 20, "iterations": 5},
                             verbose=False, threads=2)
    assert res["coupled"]
    return out, next(i for i in out.interfaces if i.kind == "periodic").transform


def test_block_opt_keeps_axis_point_of_the_periodic_interface():
    bs = _with_interface(_sector(perturb=0.05))
    out, tr = _run(bs)
    assert np.allclose(tr["axis_point"], AXIS_POINT)
    assert _foam_rotation_centre(out) == "0 0 -0.25"


def test_transform_semantics_are_unchanged():
    bs = _with_interface(_sector(perturb=0.05))
    _, tr = _run(bs)
    assert np.allclose(tr["rotation_axis"], [0.0, 0.0, 1.0])
    assert tr["angle_deg"] == pytest.approx(90.0)
    assert tr["conformal"] is True


def test_no_axis_point_is_invented_when_the_start_has_none():
    bs = _sector(perturb=0.05)                      # no interface: the sides come from the periodic tags
    _, tr = _run(bs)
    assert "axis_point" not in tr


def test_no_axis_point_is_invented_when_the_interface_has_none():
    bs = _with_interface(_sector(perturb=0.05), axis_point=None)
    _, tr = _run(bs)
    assert "axis_point" not in tr
