"""Building block ``band_layout``: structured grid of a cylinder surface band r = R, z0 <= z <= z1 with embedded
footprints (e.g. where blades attach), from layout2d on the unrolled band (x = R phi, periodic).

Inputs (from earlier steps): a dict with r, z0, z1 and ``loops`` = [(points (n, 2) in (R phi, z), pin indices)],
optional ``symmetry`` (the loops are copies under a rotation by 2 pi / symmetry: merges are applied to all copies).

Method: the layout is made on the band sheared by the direction the loops are stretched in (best_shear), the chord
collapse merges symmetric line sets while the fine mesh (in the physical plane, the band ends met at right angles)
keeps min sJ >= guard. With ``core_pairing`` (a later solid fill with a core) every column and the opposite one a core
sheet continues share one cell count. The result is a C x R tensor grid; every embedded loop covers a rectangle of it.
"""

from __future__ import annotations

import numpy as np

from hexdp.contracts import ParamSpec
from hexdp.core.layout2d import Domain2D, LayoutError, Loop, best_shear, collapse, mesh, sheared


class BandError(RuntimeError):
    pass


def core_counts(chosen):
    """Counts rule for a core: a column and the opposite column (same position from the other side of a q0 x q1
    core rectangle) get one count, the geometric mean; the core start and q0 that change the counts least."""
    def paired(ncol, off, q0):
        n, C = list(ncol), len(ncol)
        L = [q0, C // 2 - q0, q0, C // 2 - q0]
        start = np.cumsum([0] + L)
        for sd in (0, 1):
            for j in range(L[sd]):
                a = (off + start[sd] + j) % C
                b = (off + start[sd + 2] + L[sd] - 1 - j) % C
                n[a] = n[b] = max(1, int(round(np.sqrt(ncol[a] * ncol[b]))))
        return n

    def rule(ncol, nrow):
        C = len(ncol)
        if C % 2 or C < 4:
            raise LayoutError(f"{C} grid columns: a core needs an even number >= 4")
        cands = [(float(np.sum(np.abs(np.log(np.array(paired(ncol, o, q0)) / np.array(ncol))))),
                  abs(2 * q0 - C // 2), o, q0)
                 for q0 in sorted({C // 4, (C + 3) // 4}) if 1 <= q0 < C // 2 for o in range(C)]
        _, _, off, q0 = min(cands)
        chosen.update(offset=off, q0=q0)
        return paired(ncol, off, q0), nrow
    return rule


class BandLayout:
    """Structured grid of a cylinder band with embedded footprints (unrolled, periodic layout2d)."""

    name = "band_layout"
    params = {
        "h": ParamSpec(0.04, "fine cell size", unit="m", lower=1e-6),
        "nmin": ParamSpec(2, "minimum cells per block edge", lower=1),
        "guard": ParamSpec(0.1, "min scaled Jacobian a chord collapse must keep", lower=0, upper=1),
        "core_pairing": ParamSpec(True, "equal counts on the columns a core joins (for revolve_fill without bore)"),
        "shear_search": ParamSpec(True, "when the layout on the best shear fails or has min sJ < target, try other "
                                  "shears and keep the best result"),
        "sj_target": ParamSpec(0.05, "min scaled Jacobian that ends the shear search", lower=0, upper=1),
        "embedded": ParamSpec(True, "loops are embedded (both sides are surface) rather than holes"),
    }

    def run(self, inputs, params, ctx=None):
        src = next(v for v in inputs.values() if isinstance(v, dict) and "loops" in v)
        return band_layout(src, h=params["h"], nmin=params["nmin"], guard=params["guard"],
                           core_pairing=params["core_pairing"], embedded=params["embedded"],
                           shear_search=params["shear_search"], sj_target=params["sj_target"])


def _band_layout(src, h=0.04, nmin=2, guard=0.1, core_pairing=True, embedded=True, log=None, shear_search=False,
                sj_target=0.05, shear=None):
    R, Z0, Z1 = float(src["r"]), float(src["z0"]), float(src["z1"])
    NB = int(src.get("symmetry", 1))
    P = 2 * np.pi * R
    loops = [Loop(np.asarray(pts, float), pins=pins, embedded=embedded) for pts, pins in src["loops"]]
    nbd = 200
    bot = Loop(np.c_[np.linspace(0, P, nbd, endpoint=False), np.full(nbd, Z0)], shift=P)
    top = Loop(np.c_[np.linspace(P, 0, nbd, endpoint=False), np.full(nbd, Z1)], shift=-P)
    dom0 = Domain2D([bot, top, *loops], period=P)
    SH = best_shear(dom0) if shear is None else shear
    chosen = {}
    counts = core_counts(chosen) if core_pairing else None
    first = 2
    n_loops = len(loops)

    def images(lay, merge):
        """A merge with its images at the symmetric copies of the loops (loop i <-> i + k n/NB)."""
        ax, a, b = merge
        (la, ea), (lb, eb) = lay.verts[a], lay.verts[b]
        if NB <= 1 or la < first or lb < first:
            return [merge]
        per = n_loops // NB
        vid = {v: i for i, v in enumerate(lay.verts)}
        out = []
        for d in range(NB):
            ia = vid.get((first + (la - first + d * per) % n_loops, ea))
            ib = vid.get((first + (lb - first + d * per) % n_loops, eb))
            if ia is not None and ib is not None:
                out.append((ax, ia, ib))
        return out
    kw = dict(nmin=nmin, shear=SH, slide_free=True, counts=counts)
    try:
        lay, _ = collapse(sheared(dom0, SH), h=h, guard=guard, log=log, expand=images, mesh_dom=dom0, mesh_kw=kw)
        m = mesh(lay, dom0, h, **kw)
    except LayoutError as exc:
        raise BandError(f"band layout: {exc}") from exc
    if m.min_sj <= 0:
        raise BandError(f"band surface mesh has inverted cells (min sJ {m.min_sj:.3f})")
    C = len(lay.X)
    NI, NJ = int(m.oi[-1]), int(m.oj[-1])
    G2 = -np.ones((NI, NJ + 1), int)
    for k, (I, J) in enumerate(m.IJ):
        G2[I, J] = k
    if (G2 < 0).any():
        raise BandError("the band layout is not a full tensor grid")
    xs = m.X[:, 0]
    S3 = np.c_[R * np.cos(xs / R), R * np.sin(xs / R), m.X[:, 1]]
    if src.get("skirt"):
        S3 = lift_to_skirt(S3, m.X, src["skirt"], R, P, NB, len(loops))
    return dict(kind="band", r=R, z0=Z0, z1=Z1, period=P, symmetry=NB, dom0=dom0, shear=SH, lay=lay, mesh=m,
                columns=C, rows=len(lay.Y) - 1, G2=G2, points=S3, core=dict(chosen) if core_pairing else None,
                loops=src["loops"], min_sj=float(m.min_sj))


def band_layout(src, h=0.04, nmin=2, guard=0.1, core_pairing=True, embedded=True, log=None, shear_search=False,
                sj_target=0.05):
    """_band_layout on the best shear; with ``shear_search`` and a failure or min sJ < sj_target also on other shears
    (nearest to the best one first), the first result >= sj_target or else the best one."""
    kw = dict(h=h, nmin=nmin, guard=guard, core_pairing=core_pairing, embedded=embedded, log=log)
    best, err = None, None
    try:
        best = _band_layout(src, **kw)
    except BandError as exc:
        err = exc
    if shear_search and (best is None or best["min_sj"] < sj_target):
        s0 = best["shear"] if best else None
        cand = [round(s, 2) for s in np.arange(-1.0, 2.01, 0.1)]
        if s0 is not None:
            cand.sort(key=lambda s: abs(s - s0))
        for s in cand:
            try:
                r = _band_layout(src, shear=s, **kw)
            except (BandError, LayoutError) as exc:
                err = err or exc
                continue
            if best is None or r["min_sj"] > best["min_sj"]:
                best = r
            if best["min_sj"] >= sj_target:
                break
    if best is None:
        raise err
    return best


def lift_to_skirt(S3, X2, skirt, R, P, NB, n_loops):
    """Band nodes over a fillet skirt (the flat part of a blade fillet, patches from the fillet foot w = 0 to the
    cut row w = 1) moved radially onto it; nodes inside the cut row (under the blade section) onto the cut row's
    radius. The hub surface then runs smoothly up the fillet: no block edge in the near-tangent fillet foot."""
    from matplotlib.path import Path as MP
    from scipy.interpolate import griddata

    from hexdp.blocks.geom import rot_z

    out = np.array(S3, float)
    for k in range(n_loops):
        patches = [rot_z(np.asarray(f, float), 2 * np.pi * k / max(NB, 1)) for f in skirt]
        F = np.concatenate([f[:-1] for f in patches])                     # (columns, nw, 3) around the loop
        ph = np.unwrap(np.unwrap(np.arctan2(F[..., 1], F[..., 0]), axis=0), axis=1)
        x, z, r = R * ph, F[..., 2], np.hypot(F[..., 0], F[..., 1])
        foot, cut = np.c_[x[:, 0], z[:, 0]], np.c_[x[:, -1], z[:, -1]]
        r_cut = float(r[:, -1].mean())
        for shift in (-P, 0.0, P):
            q = np.c_[X2[:, 0] + shift, X2[:, 1]]
            in_foot = MP(foot).contains_points(q, radius=1e-9)
            if not in_foot.any():
                continue
            in_cut = MP(cut).contains_points(q, radius=1e-9)
            ring = in_foot & ~in_cut
            rr = np.full(len(q), R)
            rr[in_cut] = r_cut
            if ring.any():
                v = griddata(np.c_[x.ravel(), z.ravel()], r.ravel(), q[ring], method="linear")
                rr[ring] = np.where(np.isnan(v), R, v)
            sel = in_foot
            scale = rr[sel] / np.hypot(out[sel, 0], out[sel, 1])
            out[sel, 0] *= scale
            out[sel, 1] *= scale
    return out
