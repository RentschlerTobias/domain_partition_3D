"""turbo_passage c5: the C wraps the leading edge (upstream end, towards role inlet) and the wake cut runs from the
trailing edge to role outlet - on the synthetic passage with both role orientations, and on the axmach guide vane
and runner of the preset kinetic_like (skipped without axmach)."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("gmsh")

from hexdp.strategies.turbo.build import TurboParams, build_passage  # noqa: E402
from hexdp.strategies.turbo.layout2d import Counts  # noqa: E402
from tests.unit.test_turbo_passage import make_passage  # noqa: E402

WAKE = ("wake_lower", "wake_upper")


def block_roles(bs):
    """block name -> set of roles of its boundary faces, and the fine nodes of its blade faces."""
    names, tag_role = bs.meta["block_names"], {t: r for t, r in bs.meta["surface_names"].items()}
    touch = {n: set() for n in names}
    blade_nodes = {n: [] for n in names}
    for key, fi in bs.face_info.items():
        for b, ax, sd in bs.faces()[key]:
            role = tag_role.get(fi.surface)
            touch[names[b]].add(role)
            if role == "blade":
                idx = [slice(None)] * 3
                idx[ax] = -1 if sd else 0
                blade_nodes[names[b]].append(bs.grids[b][tuple(idx)].ravel())
    return touch, {n: np.unique(np.concatenate(v)) for n, v in blade_nodes.items() if v}


def assert_c5_orientation(bs):
    ps = bs._passage
    touch, blade = block_roles(bs)
    assert set(bs.meta["block_names"]) == {"wake_lower", "lower", "le", "upper", "wake_upper"}
    # the LE cap faces the inlet, the wake blocks (both sides of the cut) reach the outlet, nothing else does
    assert "inlet" in touch["le"] and "outlet" not in touch["le"]
    for w in WAKE:
        assert "outlet" in touch[w] and "inlet" not in touch[w] and "blade" not in touch[w]
    for n in ("lower", "upper"):
        assert "blade" in touch[n] and not {"inlet", "outlet"} & touch[n]
    # the wake blocks share the cut face; the cut starts at the TE (a blade node of lower and upper)
    shared = [k for k, u in bs.faces().items() if {bs.meta["block_names"][b] for b, _, _ in u} == set(WAKE)]
    assert shared
    # channel coordinate t (0 at role inlet, 1 at role outlet) of the blade, per span layer: the upstream end is in
    # the LE cap, the downstream end (TE) is where lower and upper meet
    P = np.asarray(bs.fine_points, float)
    t = lambda ids: ps.tst(P[ids])[0]                                           # noqa: E731
    N = len(P) // int(bs.meta["turbo"]["n_layers"])                             # fine nodes per layer
    all_blade = np.unique(np.concatenate(list(blade.values())))
    te_nodes = np.intersect1d(blade["lower"], blade["upper"])
    assert len(te_nodes) == int(bs.meta["turbo"]["n_layers"])
    for te in te_nodes:
        lay = all_blade[all_blade // N == te // N]
        t_lay = t(lay)
        t_le, t_te = t_lay.min(), t_lay.max()
        assert np.isclose(t(np.intersect1d(lay, blade["le"])).min(), t_le)
        assert t(np.array([te]))[0] - t_le > 0.9 * (t_te - t_le)
    assert t(blade["le"]).mean() < min(t(blade["lower"]).mean(), t(blade["upper"]).mean())


PRM = TurboParams(topology="c5", counts=Counts(n_le=8, n_side=10, n_te=6, n_r=6), n_span=4, smooth_iters=200)


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    return make_passage(tmp_path_factory.mktemp("orient") / "passage.brep")


@pytest.mark.parametrize("swap", [False, True])
def test_c5_orientation_follows_roles(synthetic, swap):
    """With inlet/outlet swapped in the roles the C must turn round with them (the LE is the end towards role
    inlet, not towards smaller z)."""
    from hexdp.strategies.turbo.passage import Cad, identify_roles

    with Cad(synthetic) as cad:
        roles, _ = identify_roles(cad)
        zin = cad.face_samples(roles["inlet"][0], 4)[:, 2].mean()
    assert abs(zin) < 1e-9                                 # convention: inlet = smaller z
    if swap:
        roles = {**roles, "inlet": roles["outlet"], "outlet": roles["inlet"]}
    bs, _ = build_passage(synthetic, roles, PRM)
    assert_c5_orientation(bs)
    z_le = np.asarray(bs.fine_points)[block_roles(bs)[1]["le"], 2].mean()
    assert (z_le > 0.5) if swap else (z_le < 0.5)


def _axmach_cases():
    try:
        import axmach
    except ImportError:
        return None
    cands = [Path(axmach.__file__).resolve().parents[1] / "cases"]
    if os.environ.get("HYDROAI_REPOS_DIR"):
        cands.insert(0, Path(os.environ["HYDROAI_REPOS_DIR"]) / "axmach" / "cases")
    return next((c / "kinetic_like.yaml" for c in cands if (c / "kinetic_like.yaml").exists()), None)


@pytest.mark.parametrize("component", ["guide_vane", "runner"])
def test_c5_orientation_axmach(tmp_path, component):
    """kinetic_like (flow +z): LE cap at the inlet, wake cut to the outlet; the camber at the upstream blade end is
    the axmach inflow angle beta_in (guide vane 0, runner 52 deg at mid span), not beta_out (-30 / 70 deg)."""
    case = _axmach_cases()
    if case is None:
        pytest.skip("axmach (preset kinetic_like) not available")
    r = subprocess.run([sys.executable, "-m", "axmach", "build", str(case), "-o", str(tmp_path), "--backend",
                        "numpy", "--component", component], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    comp = tmp_path / "components" / component
    bs, _ = build_passage(comp / "passage.brep", comp / "roles.json", PRM)
    assert_c5_orientation(bs)
    ps = bs._passage
    P = np.asarray(bs.fine_points, float)
    tin, _, _ = ps.tst(P[block_roles(bs)[1]["le"]])
    assert tin.mean() < 0.5
    # camber angle at both ends of the mid-span blade section (conformal mu, theta), against axmach's angles
    from hexdp.strategies.turbo.layer import make_layer
    from hexdp.strategies.turbo.passage import Cad, face_grid, read_roles

    with Cad(comp / "passage.brep") as cad:
        R = read_roles(comp / "roles.json", cad.faces)
        bg = face_grid(cad, ps, R["blade"][0], nu=400)
        pg = face_grid(cad, ps, R["periodic_a"][0], nu=200)
        B = make_layer(cad, ps, bg, pg, 0.5).blade
    i0, i1 = int(np.argmin(B[:, 0])), int(np.argmax(B[:, 0]))
    B = np.roll(B, -i0, 0)
    i1 = (i1 - i0) % len(B)
    lo, up = B[: i1 + 1], B[i1:][::-1]

    def mid(c):
        m = B[0, 0] + c * (B[i1, 0] - B[0, 0])
        return np.array([m, 0.5 * (np.interp(m, lo[:, 0], lo[:, 1]) + np.interp(m, up[:, 0], up[:, 1]))])

    def angle(c0, c1):
        d = mid(c1) - mid(c0)
        return abs(np.degrees(np.arctan2(d[1], d[0])))

    beta_in, beta_out = {"guide_vane": (0.0, 30.0), "runner": (52.0, 70.0)}[component]
    a_up, a_down = angle(0.03, 0.10), angle(0.90, 0.97)
    assert abs(a_up - beta_in) < abs(a_up - beta_out) and abs(a_down - beta_out) < abs(a_down - beta_in)
