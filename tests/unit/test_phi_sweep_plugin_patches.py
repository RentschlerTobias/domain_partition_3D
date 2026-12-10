"""phi_sweep plugin tail: attach_patches sets the patch metadata (or warns and leaves the mesh unchanged)."""

import numpy as np
import pytest

from hexdp.io.blocks_vtk import from_grids
from hexdp.strategies.phi_sweep import patches as pa
from hexdp.strategies.phi_sweep.plugin import attach_patches


class Ctx:
    def __init__(self):
        self.decisions = []

    def decide(self, stage, choice, reasons, alternatives=None):
        self.decisions.append((stage, choice, list(reasons)))


def _two_blocks(n=3):
    """Two n^3 blocks side by side along x, sharing the face x=1 (same shape as test_surface_web)."""
    xs = np.linspace(0, 2, 2 * n + 1)
    ys = zs = np.linspace(0, 1, n + 1)
    X = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), -1)
    ids = np.arange(X[..., 0].size).reshape(X.shape[:3])
    return from_grids(X.reshape(-1, 3), [ids[: n + 1], ids[n:]])


def _fine_boundary_quads(bs):
    out = []
    for key, users in bs.faces().items():
        if len(users) != 1:
            continue
        b, ax, sd = users[0]
        G = bs.grids[b]
        sel = [slice(None)] * 3
        sel[ax] = -1 if sd else 0
        F = G[tuple(sel)]
        out.append(np.stack([F[:-1, :-1], F[1:, :-1], F[1:, 1:], F[:-1, 1:]], -1).reshape(-1, 4))
    return np.vstack(out)


def _labels(bs, names=("inlet", "wall")):
    quads = _fine_boundary_quads(bs)
    idx = np.zeros(len(quads), int) if len(names) == 1 else np.zeros(len(quads), int)
    rep = {"counts": {n: int((idx == i).sum()) for i, n in enumerate(names)}, "cad_faces": {},
           "sector_planes": {}, "thin_walls": [], "flowframe_patches": {}, "max_dist": 0.0, "p99_dist": 0.0}
    return pa.Labels(list(names), ["patch"] * len(names), ["wall"] * len(names), idx,
                     np.zeros(len(quads)), rep, keys=np.sort(quads, axis=1))


@pytest.fixture
def bs():
    return _two_blocks()


@pytest.fixture
def ws(tmp_path):
    (tmp_path / "cgrid").mkdir()
    return tmp_path


def test_reuses_a_matching_sidecar(bs, ws):
    pa.write_sidecar(ws, np.asarray(bs.fine_points, float), _fine_boundary_quads(bs), _labels(bs))
    before = np.asarray(bs.fine_points, float).copy()
    attach_patches(bs, ws, ws / "roles.json", Ctx())
    assert bs.meta["patches"] == str(ws / "cgrid" / "patches.json")
    assert bs.meta["patch_names"] == ["inlet", "wall"]
    assert np.array_equal(np.asarray(bs.fine_points, float), before)      # mesh untouched


def test_labels_and_writes_the_sidecar(bs, ws, monkeypatch):
    lab = _labels(bs)
    seen = {}

    def fake_label(P, quads, w, rp, h=None):
        seen.update(P=P, quads=quads, w=w, rp=rp)
        return lab

    monkeypatch.setattr(pa, "load_sidecar", lambda w, P: None)
    monkeypatch.setattr(pa, "label_boundary", fake_label)
    written = {}
    monkeypatch.setattr(pa, "write_sidecar", lambda w, P, q, l: written.update(w=w, q=q, l=l))
    attach_patches(bs, ws, "roles.json", Ctx())
    assert bs.meta["patch_names"] == ["inlet", "wall"]
    assert written["l"] is lab and written["w"] == ws
    assert np.array_equal(np.unique(np.sort(seen["quads"], 1), 0),
                          np.unique(np.sort(_fine_boundary_quads(bs), 1), 0))   # same quads
    assert seen["rp"] == "roles.json"
    assert not (ws / "cgrid" / "patches.json").exists()                   # write_sidecar was replaced


def test_takes_the_quads_from_boundary_pts_npz(bs, ws, monkeypatch):
    quads = _fine_boundary_quads(bs)[::-1]                                # any order, as the sweep writes them
    np.savez(ws / "cgrid" / "boundary_pts.npz", pts=np.asarray(bs.fine_points, float), quads=quads)
    seen = {}
    monkeypatch.setattr(pa, "load_sidecar", lambda w, P: None)
    monkeypatch.setattr(pa, "label_boundary", lambda P, q, w, r, h=None: seen.update(q=q) or _labels(bs))
    monkeypatch.setattr(pa, "write_sidecar", lambda *a: None)
    attach_patches(bs, ws, "roles.json", Ctx())
    assert np.array_equal(seen["q"], quads)


def test_npz_with_other_points_is_ignored(bs, ws, monkeypatch):
    np.savez(ws / "cgrid" / "boundary_pts.npz", pts=np.asarray(bs.fine_points) + 1.0,
             quads=_fine_boundary_quads(bs)[:5])
    seen = {}
    monkeypatch.setattr(pa, "load_sidecar", lambda w, P: None)
    monkeypatch.setattr(pa, "label_boundary", lambda P, q, w, r, h=None: seen.update(q=q) or _labels(bs))
    monkeypatch.setattr(pa, "write_sidecar", lambda *a: None)
    attach_patches(bs, ws, "roles.json", Ctx())
    assert np.array_equal(np.unique(np.sort(seen["q"], 1), 0),
                          np.unique(np.sort(_fine_boundary_quads(bs), 1), 0))   # fell back to fine hexes


def test_failure_warns_and_leaves_bs_unchanged(bs, ws, monkeypatch):
    before_meta = dict(bs.meta)
    before_pts = np.asarray(bs.fine_points, float).copy()

    def boom(*a, **k):
        raise pa.PatchError("3 boundary quads farther than 0.5*h2d from every domain segment")

    monkeypatch.setattr(pa, "load_sidecar", lambda w, P: None)
    monkeypatch.setattr(pa, "label_boundary", boom)
    ctx = Ctx()
    attach_patches(bs, ws, "roles.json", ctx)
    assert "patches" not in bs.meta and "patch_names" not in bs.meta
    assert np.array_equal(np.asarray(bs.fine_points, float), before_pts)
    assert bs.meta == before_meta or dict(bs.meta) == before_meta
    assert len(ctx.decisions) == 1
    stage, choice, reasons = ctx.decisions[0]
    assert stage == "phi_sweep" and "PatchError" in reasons[0] and "0.5*h2d" in reasons[0]


def test_any_failure_is_a_warning_too(bs, ws, monkeypatch):
    monkeypatch.setattr(pa, "load_sidecar", lambda w, P: (_ for _ in ()).throw(OSError("npz unreadable")))
    ctx = Ctx()
    attach_patches(bs, ws, "roles.json", ctx)
    assert "patches" not in bs.meta and "OSError" in ctx.decisions[0][2][0]
