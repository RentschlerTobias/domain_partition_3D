"""Analysis of a closed periodic blade passage (CAD solid): roles, rotation, meridional channel, span sections.

A passage of a turbomachine row is bounded by seven role groups:

    hub, shroud          surfaces of revolution (the meridional channel walls, end faces of the blade)
    inlet, outlet        surfaces of revolution (channel ends)
    periodic_a/_b        the two periodic sides, b = a rotated by one pitch about the machine axis
    blade                the blade wall from hub to shroud (a tube around the blade, closed in the passage)

Everything here is derived from the geometry and the roles, nothing from label numbers or one machine:

* roles: given per face (a roles file) or found from the face adjacency graph (``identify_roles``): the blade is
  the face group touching only the two channel walls; hub and shroud touch everything; of the four side faces
  the pair related by a rotation is periodic, the other pair inlet/outlet.
* axis and pitch: the rigid rotation that maps the corners of periodic_a onto the corners of periodic_b
  (Kabsch; corners correspond through the faces they touch). The fit residual is reported.
* meridional channel: the (axial z, radius r) traces of the four boundary curves of periodic_a (its curves with
  hub, shroud, inlet, outlet) bound the channel; the channel coordinates (t, s) in [0, 1]^2 (t: inlet -> outlet,
  s: hub -> shroud) are the transfinite interpolation of these traces. A layer s = const is a surface of
  revolution between hub (s = 0) and shroud (s = 1).
* span sections: the intersection of a face (blade, periodic_a) with the layer s, as a polyline in (t, theta) and
  exact points on the CAD carrier (root finding along the face's spanwise parameter).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

ROLES = ("hub", "shroud", "inlet", "outlet", "periodic_a", "periodic_b", "blade")


# ------------------------------------------------------------------------------------------- gmsh access
class Cad:
    """A CAD model held open in gmsh (OCC kernel). Use as a context manager."""

    def __init__(self, path):
        self.path = str(path)

    def __enter__(self):
        import gmsh

        self.g = gmsh
        self._own = not gmsh.isInitialized()
        if self._own:
            gmsh.initialize(interruptible=False)
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.Verbosity", 1)
        gmsh.clear()
        gmsh.model.occ.importShapes(self.path)
        gmsh.model.occ.synchronize()
        self.faces = [t for _, t in gmsh.model.getEntities(2)]
        self.curves = [t for _, t in gmsh.model.getEntities(1)]
        self.face_curves = {f: [c for _, c in gmsh.model.getBoundary([(2, f)], oriented=False, combined=False)]
                            for f in self.faces}
        self.curve_faces = {c: [f for f in self.faces if c in self.face_curves[f]] for c in self.curves}
        return self

    def __exit__(self, *exc):
        self.g.clear()
        if self._own:
            self.g.finalize()

    # ---- evaluation
    def face_value(self, f, uv):
        uv = np.asarray(uv, float).reshape(-1, 2)
        return np.asarray(self.g.model.getValue(2, int(f), uv.ravel().tolist())).reshape(-1, 3)

    def face_bounds(self, f):
        lo, hi = self.g.model.getParametrizationBounds(2, int(f))
        return np.array(lo), np.array(hi)

    def curve_points(self, c, n=400):
        lo, hi = self.g.model.getParametrizationBounds(1, int(c))
        t = np.linspace(lo[0], hi[0], n)
        return np.asarray(self.g.model.getValue(1, int(c), t.tolist())).reshape(-1, 3)

    def closest(self, f, P):
        P = np.asarray(P, float).reshape(-1, 3)
        xyz, _ = self.g.model.getClosestPoint(2, int(f), P.ravel().tolist())
        return np.asarray(xyz).reshape(-1, 3)

    def closest_curve(self, c, P):
        P = np.asarray(P, float).reshape(-1, 3)
        xyz, _ = self.g.model.getClosestPoint(1, int(c), P.ravel().tolist())
        return np.asarray(xyz).reshape(-1, 3)

    def face_samples(self, f, n=40):
        """Points of a face (carrier evaluated on its parameter box; trimmed faces may give points beyond)."""
        lo, hi = self.face_bounds(f)
        u, v = np.meshgrid(np.linspace(lo[0], hi[0], n), np.linspace(lo[1], hi[1], n), indexing="ij")
        return self.face_value(f, np.c_[u.ravel(), v.ravel()])

    def mesh_faces(self, size):
        """Triangulation of every face: {face: (nodes, tris)} (for distance checks)."""
        g = self.g
        g.option.setNumber("Mesh.MeshSizeMax", size)
        g.option.setNumber("Mesh.MeshSizeMin", size * 0.2)
        # no automatic switch to MeshAdapt when a face fails (it can run for hours on a B-spline face, see
        # hexdp.io.gmsh_model); faces left empty are meshed again with the Delaunay algorithm
        g.option.setNumber("Mesh.AlgorithmSwitchOnFailure", 0)
        g.model.mesh.generate(2)
        empty = [f for f in self.faces if not len(g.model.mesh.getElementsByType(2, f)[0])]
        if empty:
            g.model.mesh.clear()
            g.option.setNumber("Mesh.Algorithm", 5)
            g.model.mesh.generate(2)
        out = {}
        for f in self.faces:
            nt, xyz, _ = g.model.mesh.getNodes(2, f, includeBoundary=True)
            idx = {int(t): i for i, t in enumerate(nt)}
            et, en = g.model.mesh.getElementsByType(2, f)
            tris = np.array([idx[int(t)] for t in en], np.int64).reshape(-1, 3)
            out[f] = (np.asarray(xyz).reshape(-1, 3), tris)
        g.model.mesh.clear()
        return out


# ------------------------------------------------------------------------------------------- roles
def read_roles(path, faces) -> dict[str, list[int]]:
    """Roles from a file: a list of role names in face order, {"faces": [...]}, {"<face tag>": role} or
    {role: [face tags]}."""
    d = json.loads(Path(path).read_text())
    if isinstance(d, dict) and "flow_roles" in d:       # axmach: face roles with interface -> inlet / outlet
        d = d["flow_roles"]
    elif isinstance(d, dict) and ("face_roles" in d or "faces" in d):   # labels in face order (hexdp.io.roles_file)
        from hexdp.io.roles_file import face_labels
        d = face_labels(path)
    out: dict[str, list[int]] = {r: [] for r in ROLES}
    if isinstance(d, list):
        if len(d) != len(faces):
            raise ValueError(f"roles file lists {len(d)} roles for {len(faces)} faces")
        for f, r in zip(faces, d):
            out.setdefault(r, []).append(f)
    elif all(k in ROLES for k in d):
        for r, tags in d.items():
            out[r] = [int(t) for t in np.atleast_1d(tags)]
    else:
        for k, r in d.items():
            out.setdefault(r, []).append(int(k))
    return out


def identify_roles(cad: Cad) -> tuple[dict[str, list[int]], list[str]]:
    """Roles from the face adjacency graph and the periodic rotation (no names, no numbers).

    Hub and shroud are the two faces adjacent to every other face. The four side faces form a cycle among
    themselves (each touches two other sides); the blade faces touch only the walls and each other. Of the two
    opposite side pairs, the pair whose corners (matched by the faces they touch) a rigid rotation maps onto
    each other is periodic (smaller Kabsch residual). Hub vs shroud (smaller mean radius = hub) and inlet vs
    outlet (radial: larger radius = inlet; axial: smaller axial position = inlet) are conventions only: the block
    topology does not depend on them, only the patch names do. A roles file overrides all of this."""
    notes = []
    adj = {f: set() for f in cad.faces}
    for c, fs in cad.curve_faces.items():
        for a in fs:
            for b in fs:
                if a != b:
                    adj[a].add(b)
    walls = sorted(cad.faces, key=lambda f: -len(adj[f]))[:2]
    if not all(adj[w] >= set(cad.faces) - set(walls) for w in walls):
        raise ValueError("passage: no two faces adjacent to all others (hub, shroud) - pass a roles file")
    rest = [f for f in cad.faces if f not in walls]
    blade = blade_candidates(adj, rest)
    sides = [f for f in rest if f not in blade]
    if len(sides) != 4 or not blade:
        raise ValueError(f"passage: expected 4 side faces and a blade, found sides {sides}, blade {blade}")
    pairs = [(a, b) for i, a in enumerate(sides) for b in sides[i + 1:] if b not in adj[a]]
    if len(pairs) != 2:
        raise ValueError("passage: the four side faces do not form two opposite pairs")
    fits = []
    for a, b in pairs:
        nb = [c for c in sides if c not in (a, b)]
        keys = [(w, c) for w in walls for c in nb]
        A = np.array([face_corner(cad, a, w, c) for w, c in keys])
        B = np.array([face_corner(cad, b, w, c) for w, c in keys])
        fits.append(rotation_from_corners(A, B))
    # a periodic pair is related by a rotation (angle != 0, no shift along the axis); a translation (two
    # congruent planar channel ends of an axial machine) does not count
    size = float(np.ptp(np.vstack([cad.face_samples(f, 4) for f in sides]), axis=0).max())

    def score(f):
        shift = abs(float(np.dot(f["t"], f["axis"])))
        bad = abs(f["angle"]) < 1e-6 or shift > 1e-6 * size
        return f["rms"] + (1e30 if bad else 0.0)
    k = int(np.argmin([score(f) for f in fits]))
    if score(fits[k]) >= 1e30:
        raise ValueError("passage: no side pair is related by a rotation about an axis (periodic pair)")
    pa, pb = pairs[k]
    inlet, outlet = pairs[1 - k]
    rot = fits[k]
    notes.append(f"periodic pair by rotation fit of the corners: rms {fits[k]['rms']:.2e} "
                 f"(other pair {fits[1 - k]['rms']:.2e})")
    p0, ax = rot["point"], rot["axis"]

    def mean_r(f):
        P = cad.face_samples(f, 10) - p0
        return float(np.linalg.norm(P - np.outer(P @ ax, ax), axis=1).mean())
    hub, shroud = sorted(walls, key=mean_r)
    ri, ro = mean_r(inlet), mean_r(outlet)
    zi = float(((cad.face_samples(inlet, 6) - p0) @ ax).mean())
    zo = float(((cad.face_samples(outlet, 6) - p0) @ ax).mean())
    if abs(ri - ro) > 0.1 * max(ri, ro):
        if ri < ro:
            inlet, outlet = outlet, inlet
    elif zi > zo:
        inlet, outlet = outlet, inlet
    notes.append("hub/shroud and inlet/outlet named by convention (no roles file): hub = smaller mean radius, "
                 "inlet = larger radius (radial) or smaller axial position (axial)")
    return {"hub": [hub], "shroud": [shroud], "inlet": [inlet], "outlet": [outlet], "periodic_a": [pa],
            "periodic_b": [pb], "blade": blade}, notes


def face_corner(cad, f, g, h):
    """The point where faces f, g and h meet (common end of the curves f|g and f|h)."""
    A = np.vstack([cad.curve_points(c, 2) for c in cad.face_curves[f] if c in cad.face_curves[g]])
    B = np.vstack([cad.curve_points(c, 2) for c in cad.face_curves[f] if c in cad.face_curves[h]])
    d = np.linalg.norm(A[:, None] - B[None], axis=2)
    i, j = np.unravel_index(np.argmin(d), d.shape)
    return 0.5 * (A[i] + B[j])


def blade_candidates(adj, rest):
    """The blade faces among the non-wall faces ``rest``: everything except the 4-cycle of side faces (each side
    touches exactly two other sides, opposite sides do not touch, and no blade face touches a side)."""
    import itertools

    rest = set(rest)
    cyc = sorted(f for f in rest if len(adj[f] & rest) == 2)
    for quad in itertools.combinations(cyc, 4):
        q = set(quad)
        if all(len(adj[f] & q) == 2 for f in q) and all(not (adj[o] & q) for o in rest - q):
            return sorted(rest - q)
    return []


# ------------------------------------------------------------------------------------------- rotation
def _kabsch(P, Q):
    cp, cq = P.mean(0), Q.mean(0)
    H = (P - cp).T @ (Q - cq)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return R, cq - R @ cp


def _axis_of(R, t):
    w, V = np.linalg.eig(R)
    a = np.real(V[:, np.argmin(abs(w - 1))])
    a /= np.linalg.norm(a)
    # angle about a (right hand)
    e1 = np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    ang = float(np.arctan2(np.dot(np.cross(e1, R @ e1), a), np.dot(e1, R @ e1)))
    # point on the axis: (I - R) p = t, least squares in the plane normal to a
    p = np.linalg.lstsq(np.eye(3) - R, t, rcond=None)[0]
    p = p - np.dot(p, a) * a
    return {"point": p, "axis": a, "angle": ang}


def rotation_from_corners(Pa, Pb):
    """Exact rotation from corresponding points (corners of periodic_a -> periodic_b)."""
    R, t = _kabsch(np.asarray(Pa, float), np.asarray(Pb, float))
    rms = float(np.sqrt((((np.asarray(Pa) @ R.T + t) - Pb) ** 2).sum(1).mean()))
    return _axis_of(R, t) | {"rms": rms, "R": R, "t": t}


# ------------------------------------------------------------------------------------------- meridional channel
def _arc_spline(P):
    """Cubic spline through the polyline P (n, d) over normalised arc length."""
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    keep = np.r_[True, np.diff(s) > 1e-12 * max(s[-1], 1e-300)]
    P, s = P[keep], s[keep]
    return CubicSpline(s / s[-1], P, axis=0)


@dataclass
class Meridional:
    """Channel coordinates (t, s) -> (z, r) by transfinite interpolation of the hub, shroud, inlet, outlet traces
    (each a spline over normalised arc length, oriented t: inlet -> outlet, s: hub -> shroud)."""
    hub: CubicSpline
    shroud: CubicSpline
    inlet: CubicSpline
    outlet: CubicSpline

    def __post_init__(self):
        from scipy.interpolate import RectBivariateSpline
        from scipy.spatial import cKDTree

        from hexdp.strategies.turbo.layout2d import grid_quality_open, winslow

        self.c00, self.c10 = self.hub(0.0), self.hub(1.0)
        self.c01, self.c11 = self.shroud(0.0), self.shroud(1.0)
        # elliptic (Winslow) channel grid started from the TFI: a TFI of a strongly bent channel (radial ->
        # axial runner) can fold near a corner; the smoothed grid is used when it is better
        nt, ns = 161, 81
        tg, sg = np.linspace(0, 1, nt), np.linspace(0, 1, ns)
        T, S = np.meshgrid(tg, sg, indexing="ij")
        G0 = self._tfi(T.ravel(), S.ravel()).reshape(nt, ns, 2)
        q0 = grid_quality_open(G0)
        G1, _ = winslow(G0, np.zeros((nt, ns), bool), iters=4000, periodic=False)
        q1 = grid_quality_open(G1)
        self.quality = {"tfi": q0, "elliptic": q1}
        self.smoothed = q1 > q0 and q0 < 0.5
        self._spl = None
        if self.smoothed:
            self._spl = [RectBivariateSpline(tg, sg, G1[..., c], kx=3, ky=3) for c in range(2)]
        n = 201
        self._t, self._s = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n), indexing="ij")
        self._G = self.zr(self._t.ravel(), self._s.ravel()).reshape(n, n, 2)
        self._tree = cKDTree(self._G.reshape(-1, 2))

    def zr(self, t, s):
        if self._spl is None:
            return self._tfi(t, s)
        t, s = np.atleast_1d(np.asarray(t, float)), np.atleast_1d(np.asarray(s, float))
        return np.c_[self._spl[0].ev(t, s), self._spl[1].ev(t, s)]

    def dzr(self, t, s):
        if self._spl is None:
            return self._dtfi(t, s)
        t, s = np.atleast_1d(np.asarray(t, float)), np.atleast_1d(np.asarray(s, float))
        return (np.c_[self._spl[0].ev(t, s, dx=1), self._spl[1].ev(t, s, dx=1)],
                np.c_[self._spl[0].ev(t, s, dy=1), self._spl[1].ev(t, s, dy=1)])

    def _tfi(self, t, s):
        t, s = np.atleast_1d(np.asarray(t, float)), np.atleast_1d(np.asarray(s, float))
        T, S = t[:, None], s[:, None]
        return ((1 - S) * self.hub(t) + S * self.shroud(t) + (1 - T) * self.inlet(s) + T * self.outlet(s)
                - (1 - T) * (1 - S) * self.c00 - T * (1 - S) * self.c10 - (1 - T) * S * self.c01 - T * S * self.c11)

    def _dtfi(self, t, s):
        """(d/dt, d/ds) of the TFI."""
        t, s = np.atleast_1d(np.asarray(t, float)), np.atleast_1d(np.asarray(s, float))
        T, S = t[:, None], s[:, None]
        dt = ((1 - S) * self.hub(t, 1) + S * self.shroud(t, 1) - self.inlet(s) + self.outlet(s)
              + (1 - S) * self.c00 - (1 - S) * self.c10 + S * self.c01 - S * self.c11)
        ds = (-self.hub(t) + self.shroud(t) + (1 - T) * self.inlet(s, 1) + T * self.outlet(s, 1)
              + (1 - T) * self.c00 + T * self.c10 - (1 - T) * self.c01 - T * self.c11)
        return dt, ds

    def ts(self, zr, iters=30):
        """Inverse map (z, r) -> (t, s) by Newton from the nearest node of a 201^2 grid (extrapolates slightly
        outside the channel)."""
        zr = np.asarray(zr, float).reshape(-1, 2)
        i = self._tree.query(zr)[1]
        t, s = self._t.ravel()[i].copy(), self._s.ravel()[i].copy()
        for _ in range(iters):
            F = self.zr(t, s) - zr
            dt, ds = self.dzr(t, s)
            det = dt[:, 0] * ds[:, 1] - dt[:, 1] * ds[:, 0]
            det = np.where(abs(det) < 1e-300, 1e-300, det)
            d_t = (F[:, 0] * ds[:, 1] - F[:, 1] * ds[:, 0]) / det
            d_s = (dt[:, 0] * F[:, 1] - dt[:, 1] * F[:, 0]) / det
            t, s = np.clip(t - d_t, -0.5, 1.5), np.clip(s - d_s, -0.5, 1.5)
            if max(abs(d_t).max(), abs(d_s).max()) < 1e-13:
                break
        return t, s


# ------------------------------------------------------------------------------------------- passage
@dataclass
class Passage:
    path: str
    roles: dict[str, list[int]]
    point: np.ndarray            # a point on the axis
    axis: np.ndarray             # unit axis direction
    e1: np.ndarray
    e2: np.ndarray
    theta0: float                # reference angle (passage middle)
    pitch: float                 # signed angle: periodic_b = rotation of periodic_a by pitch
    rot_rms: float
    merid: Meridional
    edges: dict = field(default_factory=dict)   # (role, role) -> curve tag
    notes: list[str] = field(default_factory=list)
    wall_dev: dict = field(default_factory=dict)  # deviation of hub/shroud/inlet/outlet from revolution

    # ---- coordinates
    def cyl(self, P):
        """(z, r, theta) of points P, theta unwrapped around theta0."""
        d = np.asarray(P, float).reshape(-1, 3) - self.point
        z = d @ self.axis
        x, y = d @ self.e1, d @ self.e2
        th = np.arctan2(y, x)
        th = self.theta0 + np.angle(np.exp(1j * (th - self.theta0)))
        return z, np.hypot(x, y), th

    def xyz(self, z, r, th):
        z, r, th = (np.asarray(a, float) for a in (z, r, th))
        return (self.point + np.multiply.outer(z, self.axis) + np.multiply.outer(r * np.cos(th), self.e1)
                + np.multiply.outer(r * np.sin(th), self.e2))

    def tst(self, P):
        """Channel coordinates (t, s, theta) of points P."""
        z, r, th = self.cyl(P)
        t, s = self.merid.ts(np.c_[z, r])
        return t, s, th

    def point_at(self, t, s, th):
        zr = self.merid.zr(t, s)
        return self.xyz(zr[:, 0], zr[:, 1], th)

    def rotate(self, P, angle=None):
        """Rotate points about the axis by ``angle`` (default: one pitch, periodic_a -> periodic_b)."""
        z, r, th = self.cyl(P)
        return self.xyz(z, r, th + (self.pitch if angle is None else angle))


def _shared(cad, fa, fb):
    out = [c for c in cad.face_curves[fa] if c in cad.face_curves[fb]]
    return out


def _orient(P, start):
    return P if np.linalg.norm(P[0] - start) <= np.linalg.norm(P[-1] - start) else P[::-1]


def analyse(cad: Cad, roles: dict[str, list[int]] | None = None) -> Passage:
    notes = []
    if roles is None:
        roles, n = identify_roles(cad)
        notes += n
    missing = [r for r in ROLES if not roles.get(r) and r != "blade"]    # no blade: a bladeless sector
    if missing:
        raise ValueError(f"passage: roles missing: {missing}")
    for r in ROLES:
        if r != "blade" and len(roles[r]) != 1:
            raise ValueError(f"passage: role {r} must be one face, got {roles[r]} (merge split faces first)")
    f = {r: roles[r][0] for r in ROLES if r != "blade"}
    # boundary curves of periodic_a and _b with the four channel faces
    edges = {}
    for side in ("periodic_a", "periodic_b"):
        for w in ("hub", "shroud", "inlet", "outlet"):
            cs = _shared(cad, f[side], f[w])
            if len(cs) != 1:
                raise ValueError(f"passage: {side} and {w} share {len(cs)} curves, expected 1")
            edges[(side, w)] = cs[0]
    # corners of periodic a / b (curve end points), matched by the faces they touch
    def corner(side, w1, w2):
        A = cad.curve_points(edges[(side, w1)], 3)[[0, -1]]
        B = cad.curve_points(edges[(side, w2)], 3)[[0, -1]]
        d = np.linalg.norm(A[:, None] - B[None], axis=2)
        i, j = np.unravel_index(np.argmin(d), d.shape)
        return 0.5 * (A[i] + B[j])
    keys = [("hub", "inlet"), ("hub", "outlet"), ("shroud", "inlet"), ("shroud", "outlet")]
    Ca = np.array([corner("periodic_a", *k) for k in keys])
    Cb = np.array([corner("periodic_b", *k) for k in keys])
    rot = rotation_from_corners(Ca, Cb)
    a, p = rot["axis"], rot["point"]
    # orient the axis so that z increases from inlet to outlet for an axial channel (convention only)
    e1 = np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(a, e1)
    pitch = rot["angle"]
    cen = cad.face_samples(f["periodic_a"], 8).mean(0) * 0.5 + cad.face_samples(f["periodic_b"], 8).mean(0) * 0.5
    d = cen - p
    theta0 = float(np.arctan2(d @ e2, d @ e1))
    ps = Passage(str(cad.path), roles, p, a, e1, e2, theta0, pitch, rot["rms"], None, edges, notes)
    # meridional traces from periodic_a's curves
    def trace(w, start):
        P = _orient(cad.curve_points(edges[("periodic_a", w)], 400), start)
        z, r, _ = ps.cyl(P)
        return _arc_spline(_decimate(np.c_[z, r], 1.0 / 60))   # smooths CAD edge wiggles (seen: 0.4 % in r)
    ps.merid = Meridional(hub=trace("hub", Ca[0]), shroud=trace("shroud", Ca[2]),
                          inlet=trace("inlet", Ca[0]), outlet=trace("outlet", Ca[1]))
    # how far the channel walls are from surfaces of revolution with these traces
    for w, (tt, ss) in {"hub": (None, 0.0), "shroud": (None, 1.0), "inlet": (0.0, None), "outlet": (1.0, None)}.items():
        P = cad.face_samples(f[w], 25)
        t, s, _ = ps.tst(P)
        dev = np.abs(s - ss) if ss is not None else np.abs(t - tt)
        ps.wall_dev[w] = float(dev.max())
    return ps


def _decimate(P, frac):
    """Drop polyline points closer than frac x length to the last kept one: a periodic curve that runs almost
    circumferentially projects to clustered, noisy meridional points, which a spline would turn into wiggles."""
    L = float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())
    keep = [0]
    for i in range(1, len(P) - 1):
        if np.linalg.norm(P[i] - P[keep[-1]]) >= frac * L:
            keep.append(i)
    if np.linalg.norm(P[-1] - P[keep[-1]]) < 0.5 * frac * L and len(keep) > 1:
        keep.pop()
    keep.append(len(P) - 1)
    return P[keep]


def _resample(P, n):
    sp = _arc_spline(P)
    return sp(np.linspace(0, 1, n))


# ------------------------------------------------------------------------------------------- span sections
@dataclass
class FaceGrid:
    """A face's carrier sampled on its parameter box with channel coordinates; ``span`` = the parameter axis along
    which s (hub -> shroud) varies, ``along`` the other one."""
    face: int
    U: np.ndarray        # (nu,) along parameter values
    V: np.ndarray        # (nv,) span parameter values
    swap: bool           # True: along = gmsh v, span = gmsh u
    S: np.ndarray        # (nu, nv) s values
    periodic: bool


def face_grid(cad: Cad, ps: Passage, face: int, nu=200, nv=40, extend=0.0) -> FaceGrid:
    lo, hi = cad.face_bounds(face)
    ext = extend * (hi - lo)
    lo, hi = lo - ext, hi + ext
    a = np.linspace(lo[0], hi[0], nu)
    b = np.linspace(lo[1], hi[1], nv)
    UU, VV = np.meshgrid(a, b, indexing="ij")
    P = cad.face_value(face, np.c_[UU.ravel(), VV.ravel()])
    _, s, _ = ps.tst(P)
    S = s.reshape(nu, nv)
    gu = np.abs(np.diff(S, axis=0)).sum() / max(nu - 1, 1) * nu
    gv = np.abs(np.diff(S, axis=1)).sum() / max(nv - 1, 1) * nv
    swap = gu > gv
    if swap:                                   # span along gmsh u: resample with along = v
        a2 = np.linspace(lo[1], hi[1], nu)
        b2 = np.linspace(lo[0], hi[0], nv)
        AA, BB = np.meshgrid(a2, b2, indexing="ij")
        P = cad.face_value(face, np.c_[BB.ravel(), AA.ravel()])
        _, s, _ = ps.tst(P)
        S = s.reshape(nu, nv)
        a, b = a2, b2
    Pa = P.reshape(nu, nv, 3)
    periodic = bool(np.linalg.norm(Pa[0] - Pa[-1], axis=1).max() < 1e-6 * np.ptp(P, axis=0).max())
    return FaceGrid(face, a, b, swap, S, periodic)


def _uv(fg: FaceGrid, al, sp):
    return np.c_[sp, al] if fg.swap else np.c_[al, sp]


def section(cad: Cad, ps: Passage, fg: FaceGrid, s_level: float, n_along=None, iters=8, U=None,
            return_residual=False):
    """Points of face fg on the layer s = s_level: one per along-parameter value (fg.U, n_along values or the
    given U), exact on the carrier (secant refinement of the span parameter). Returns (along params, span
    params, xyz)."""
    if U is None:
        U = fg.U if n_along is None else np.linspace(fg.U[0], fg.U[-1], n_along)
    # initial span parameter by linear interpolation of the sampled s per column
    Sg = np.array([np.interp(U, fg.U, fg.S[:, j]) for j in range(fg.S.shape[1])]).T
    V0 = np.empty(len(U))
    for i in range(len(U)):
        col = Sg[i]
        order = np.argsort(col)
        V0[i] = np.interp(s_level, col[order], fg.V[order], left=np.nan, right=np.nan)
        if np.isnan(V0[i]):                      # beyond the sampled range: linear extrapolation from the end
            j = (0, 1) if abs(col[0] - s_level) < abs(col[-1] - s_level) else (-2, -1)
            dc = col[j[1]] - col[j[0]]
            V0[i] = fg.V[j[0]] + (s_level - col[j[0]]) * (fg.V[j[1]] - fg.V[j[0]]) / (dc if abs(dc) > 1e-12 else 1e-12)
            if not np.isfinite(V0[i]):
                V0[i] = fg.V[0] if abs(col[0] - s_level) < abs(col[-1] - s_level) else fg.V[-1]
    v = V0.copy()
    h = 1e-4 * (fg.V[-1] - fg.V[0])
    for _ in range(iters):
        _, s0, _ = ps.tst(cad.face_value(fg.face, _uv(fg, U, v)))
        _, s1, _ = ps.tst(cad.face_value(fg.face, _uv(fg, U, v + h)))
        ds = (s1 - s0) / h
        step = (s_level - s0) / np.where(abs(ds) < 1e-12, 1e-12, ds)
        step = np.clip(np.nan_to_num(step), -0.25 * (fg.V[-1] - fg.V[0]), 0.25 * (fg.V[-1] - fg.V[0]))
        v = v + step
        if np.abs(s0 - s_level).max() < 1e-12:
            break
    X = cad.face_value(fg.face, _uv(fg, U, v))
    if return_residual:
        _, s_end, _ = ps.tst(X)
        return U, v, X, np.abs(s_end - s_level)
    return U, v, X
