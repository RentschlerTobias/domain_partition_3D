"""Top-down blocking: start with one block around the geometry and edit it (split, O-grid, delete), as in an
interactive blocking tool. Every edit is a small, general operation on a conforming hex block structure; together
with the association to the CAD (``associate``) and the fill (``fill``) they build a block structure for any
geometry, and the operation log replays the same edits on another member of a geometry family.

Terms
    vertex   a block corner (index into ``Blocking.X``)
    block    8 vertex indices in VTK hexahedron order (see hexdp.core.blockstructure)
    edge     frozenset of 2 vertex ids; face: frozenset of 4 vertex ids
    sheet    all block edges linked by being parallel inside some block. A split cuts a whole sheet, so the
             structure stays conforming; the cell count of every edge of a sheet is the same.

This module holds the topology and the vertex positions only; the CAD side is in ``hexdp.topdown.cad``.
"""

from __future__ import annotations

import collections
import json
from dataclasses import dataclass, field

import numpy as np

from hexdp.core.blockstructure import FACE_CORNERS, OFF, PARALLEL, BlockStructure

# the unit cube corners in VTK order: used to find the orientation of a corner relabelling
_UNIT = OFF.astype(float)


def _orient_sign(c8_pos) -> float:
    """sign of the Jacobian at corner 0 of a hex given by its 8 corner positions (VTK order)"""
    P = np.asarray(c8_pos, float)
    return float(np.sign(np.linalg.det(np.array([P[1] - P[0], P[3] - P[0], P[4] - P[0]]))))


@dataclass
class Blocking:
    """A conforming hex block structure under construction (vertex positions, blocks, associations, counts)."""

    X: list = field(default_factory=list)                 # vertex positions [[x, y, z], ...]
    blocks: list = field(default_factory=list)            # [[v0..v7], ...] VTK order
    vassoc: dict = field(default_factory=dict)            # vertex -> ("point"|"curve"|"surface", CAD id)
    vfaces: dict = field(default_factory=dict)            # vertex -> set of CAD faces it was placed on
    eassoc: dict = field(default_factory=dict)            # edge key -> ("curve"|"surface", CAD id)
    fassoc: dict = field(default_factory=dict)            # face key -> CAD surface id
    cells: dict = field(default_factory=dict)             # edge key -> cell count (one value per sheet)
    log: list = field(default_factory=list)               # the operations, in order, with their arguments
    meta: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ topology helpers
    @property
    def n_blocks(self) -> int:
        return len(self.blocks)

    def pos(self, v) -> np.ndarray:
        return np.asarray(self.X[v], float)

    def faces(self) -> dict:
        """face key -> [(block, axis, side)]"""
        out = collections.defaultdict(list)
        for b, c8 in enumerate(self.blocks):
            for (a, s), q in FACE_CORNERS.items():
                out[frozenset(c8[i] for i in q)].append((b, a, s))
        return dict(out)

    def boundary_faces(self) -> list:
        return [k for k, v in self.faces().items() if len(v) == 1]

    def edges(self) -> dict:
        """edge key -> [(block, axis, (i, j))] with the corner pair (i, j) of PARALLEL[axis]"""
        out = collections.defaultdict(list)
        for b, c8 in enumerate(self.blocks):
            for ax, grp in enumerate(PARALLEL):
                for i, j in grp:
                    out[frozenset((c8[i], c8[j]))].append((b, ax, (i, j)))
        return dict(out)

    def sheet(self, edge) -> dict:
        """The sheet through ``edge``, oriented: {edge key: (start, end)} so that inside every block all four
        parallel edges point the same way, and {block: axis}. Raises for a non-orientable sheet."""
        E = self.edges()
        edge = frozenset(edge)
        if edge not in E:
            raise KeyError(f"no block edge {sorted(edge)}")
        a0, b0 = sorted(edge)
        orient = {edge: (a0, b0)}
        members = {}
        todo = [edge]
        while todo:
            e = todo.pop()
            s, _ = orient[e]
            for b, ax, (i, j) in E[e]:
                c8 = self.blocks[b]
                fwd = c8[i] == s                   # True: this block's axis direction follows the edge
                if b in members:
                    continue
                members[b] = ax
                for p, q in PARALLEL[ax]:
                    k = frozenset((c8[p], c8[q]))
                    o = (c8[p], c8[q]) if fwd else (c8[q], c8[p])
                    if k in orient:
                        if orient[k] != o:
                            raise ValueError(f"sheet through {sorted(edge)} is not orientable")
                        continue
                    orient[k] = o
                    todo.append(k)
        return {"edges": orient, "blocks": members}

    def to_blockstructure(self) -> BlockStructure:
        bs = BlockStructure(np.asarray(self.X, float), np.asarray(self.blocks, np.int64))
        bs.edge_cells = dict(self.cells)
        bs.meta = dict(self.meta)
        return bs

    def corner_min_jacobian(self) -> float:
        """min over blocks of the scaled corner Jacobian of the coarse blocks (straight edges); < 0 = inverted"""
        from hexdp.ops.bstruct import hex_sj
        if not self.blocks:
            return float("nan")
        X = np.asarray(self.X, float)
        sj = []
        for c8 in self.blocks:
            G = np.empty((2, 2, 2, 3))
            for n, (i, j, k) in enumerate(OFF):
                G[i, j, k] = X[c8[n]]
            sj.append(float(hex_sj(G).min()))
        return float(min(sj))

    # ------------------------------------------------------------------ bookkeeping
    def _new_vertex(self, p, assoc=None) -> int:
        self.X.append([float(c) for c in p])
        v = len(self.X) - 1
        if assoc:
            self.vassoc[v] = assoc
        return v

    def _record(self, op: str, **args):
        self.log.append({"op": op, **{k: _plain(v) for k, v in args.items()}})

    def compact(self) -> dict:
        """Drop vertices no block uses; returns the old -> new vertex map."""
        used = sorted({v for c8 in self.blocks for v in c8})
        m = {o: n for n, o in enumerate(used)}
        self.X = [self.X[o] for o in used]
        self.blocks = [[m[v] for v in c8] for c8 in self.blocks]
        re = lambda k: frozenset(m[v] for v in k)
        self.vassoc = {m[v]: a for v, a in self.vassoc.items() if v in m}
        self.vfaces = {m[v]: f for v, f in self.vfaces.items() if v in m}
        self.eassoc = {re(k): a for k, a in self.eassoc.items() if k <= m.keys()}
        self.fassoc = {re(k): a for k, a in self.fassoc.items() if k <= m.keys()}
        self.cells = {re(k): n for k, n in self.cells.items() if k <= m.keys()}
        return m

    # ------------------------------------------------------------------ I/O
    def to_json(self) -> dict:
        key = lambda k: sorted(int(v) for v in k)
        return {"X": [list(map(float, p)) for p in self.X], "blocks": [list(map(int, c)) for c in self.blocks],
                "vassoc": {str(v): list(a) for v, a in self.vassoc.items()},
                "vfaces": {str(v): sorted(int(x) for x in f) for v, f in self.vfaces.items()},
                "eassoc": [[key(k), list(a)] for k, a in self.eassoc.items()],
                "fassoc": [[key(k), a] for k, a in self.fassoc.items()],
                "cells": [[key(k), int(n)] for k, n in self.cells.items()],
                "log": self.log, "meta": self.meta}

    @classmethod
    def from_json(cls, d: dict) -> "Blocking":
        fs = lambda k: frozenset(int(v) for v in k)
        return cls(X=[list(p) for p in d["X"]], blocks=[list(c) for c in d["blocks"]],
                   vassoc={int(v): tuple(a) for v, a in d.get("vassoc", {}).items()},
                   vfaces={int(v): set(f) for v, f in d.get("vfaces", {}).items()},
                   eassoc={fs(k): tuple(a) for k, a in d.get("eassoc", [])},
                   fassoc={fs(k): a for k, a in d.get("fassoc", [])},
                   cells={fs(k): int(n) for k, n in d.get("cells", [])},
                   log=list(d.get("log", [])), meta=dict(d.get("meta", {})))

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.to_json(), f)

    @classmethod
    def load(cls, path) -> "Blocking":
        with open(path) as f:
            return cls.from_json(json.load(f))


def _plain(v):
    """JSON-friendly copy of an op argument (numpy arrays, frozensets, tuples)"""
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (frozenset, set)):
        return sorted(_plain(x) for x in v)
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if isinstance(v, np.generic):
        return v.item()
    return v


# ====================================================================== operations
def init_box(lo, hi) -> Blocking:
    """One block = the axis-aligned box [lo, hi]."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    bl = Blocking()
    for o in OFF:
        bl._new_vertex(lo + o * (hi - lo))
    bl.blocks.append(list(range(8)))
    bl._record("init_box", lo=lo, hi=hi)
    return bl


def split(bl: Blocking, edge, t: float | None = None, at=None, coord: int | None = None,
          same_fraction: bool = False) -> list[int]:
    """Cut the sheet through ``edge`` into two: every block of the sheet becomes two blocks.

    Where each edge of the sheet is cut:
      t      the same fraction along every edge, measured from the start of the picked edge (sorted vertex ids)
      at     a point: on every edge, where coordinate ``coord`` (0 = x, 1 = y, 2 = z; default = the coordinate
             that changes most along the picked edge) reaches the value of ``at``. Edges that do not reach it
             are cut at the fraction of the picked edge; same_fraction=True cuts every edge at that fraction.
    Cell counts of the sheet are split in proportion (each half at least 1). New vertices inherit the edge's
    CAD association. Returns the new vertex ids."""
    edge = frozenset(edge)
    sh = bl.sheet(edge)
    s0, e0 = sh["edges"][edge]
    P0, P1 = bl.pos(s0), bl.pos(e0)
    if (t is None) == (at is None):
        raise ValueError("split: give exactly one of t or at")
    if at is not None:
        at = np.asarray(at, float)
        c = int(np.argmax(np.abs(P1 - P0))) if coord is None else int(coord)
        if abs(P1[c] - P0[c]) < 1e-12:
            raise ValueError(f"split: the picked edge does not change coordinate {c}")
        t_pick = float((at[c] - P0[c]) / (P1[c] - P0[c]))
    else:
        t_pick = float(t)
    if not 0.0 < t_pick < 1.0:
        raise ValueError(f"split: the cut lies outside the picked edge (fraction {t_pick:.3f})")

    mid = {}
    for k, (s, e) in sh["edges"].items():
        A, B = bl.pos(s), bl.pos(e)
        tk = t_pick
        if at is not None and not same_fraction and abs(B[c] - A[c]) > 1e-12:
            tc = (at[c] - A[c]) / (B[c] - A[c])
            if 0.0 < tc < 1.0:
                tk = float(tc)
        ea = bl.eassoc.get(k)
        mid[k] = bl._new_vertex(A + tk * (B - A), ea)
        n = bl.cells.pop(k, None)
        if ea:
            bl.eassoc.pop(k)
            bl.eassoc[frozenset((s, mid[k]))] = ea
            bl.eassoc[frozenset((mid[k], e))] = ea
        if n:
            n1 = int(min(max(round(n * tk), 1), n - 1)) if n > 1 else 1
            bl.cells[frozenset((s, mid[k]))] = n1
            bl.cells[frozenset((mid[k], e))] = max(n - n1, 1)

    new_blocks, old = [], set(sh["blocks"])
    for b, c8 in enumerate(bl.blocks):
        if b not in old:
            new_blocks.append(c8)
            continue
        ax = sh["blocks"][b]
        lo, hi = list(c8), list(c8)
        for i, j in PARALLEL[ax]:
            m = mid[frozenset((c8[i], c8[j]))]
            lo[j] = m                                     # the half at the i side of the block axis
            hi[i] = m
        # faces of the old block that the cut splits: their CAD surface goes to both halves and the new edge
        for (a, s_), q in FACE_CORNERS.items():
            if a == ax:
                continue
            fk = frozenset(c8[x] for x in q)
            if fk in bl.fassoc:
                srf = bl.fassoc[fk]
                for half in (lo, hi):
                    bl.fassoc[frozenset(half[x] for x in q)] = srf
                ms = [mid[frozenset((c8[i], c8[j]))] for i, j in PARALLEL[ax] if c8[i] in fk and c8[j] in fk]
                if len(ms) == 2:
                    bl.eassoc.setdefault(frozenset(ms), ("surface", srf))
        new_blocks += [lo, hi]
    for k in list(bl.fassoc):                             # the split faces themselves are gone
        if any(all(v in k for v in (s, e)) for (s, e) in sh["edges"].values()):
            del bl.fassoc[k]
    bl.blocks = new_blocks
    bl._record("split", edge=sorted(edge), t=t, at=at, coord=coord, same_fraction=same_fraction)
    return list(mid.values())


def delete(bl: Blocking, blocks) -> dict:
    """Remove blocks (e.g. the ones inside a solid body). Unused vertices are dropped (ids change); returns the
    old -> new vertex id map."""
    drop = set(int(b) for b in blocks)
    bl.blocks = [c8 for b, c8 in enumerate(bl.blocks) if b not in drop]
    m = bl.compact()
    bl._record("delete", blocks=sorted(drop))
    return m


def ogrid(bl: Blocking, blocks, open_faces=(), offset: float = 0.3) -> list[int]:
    """O-grid (pillow) inside a set of blocks: a layer of new blocks along the boundary of the set, the set
    itself shrinks inward. ``open_faces`` (face keys on the boundary of the set) get no layer: there the
    O-grid stays open, which makes a C-grid or, on symmetry planes, a quarter / half O-grid (butterfly).
    ``offset``: how far the inner vertices move toward the middle of their blocks (fraction). Vertices on
    open faces move only within those faces. Returns the new (layer) block ids."""
    S = sorted(set(int(b) for b in blocks))
    Sset = set(S)
    count = collections.Counter()
    owner = {}
    for b in S:
        c8 = bl.blocks[b]
        for (a, s), q in FACE_CORNERS.items():
            k = frozenset(c8[i] for i in q)
            count[k] += 1
            owner[k] = (b, a, s)
    bnd = [k for k, n in count.items() if n == 1]
    open_set = set(frozenset(f) for f in open_faces)
    bad = open_set - set(bnd)
    if bad:
        raise ValueError(f"ogrid: {len(bad)} open face(s) are not on the boundary of the selected blocks")
    F = [k for k in bnd if k not in open_set]
    if not F:
        raise ValueError("ogrid: every boundary face of the selection is open - nothing to put a layer on")
    V = sorted({v for k in F for v in k})

    # inner positions: toward the mean centre of the selected blocks at the vertex, only within open faces
    cent = {b: np.mean([bl.pos(v) for v in bl.blocks[b]], axis=0) for b in S}
    at_v = collections.defaultdict(list)
    for b in S:
        for v in bl.blocks[b]:
            at_v[v].append(b)
    normals = collections.defaultdict(list)
    for k in open_set:
        b, a, s = owner[k]
        q = [bl.blocks[b][i] for i in FACE_CORNERS[(a, s)]]
        P = np.array([bl.pos(v) for v in q])
        n = np.cross(P[2] - P[0], P[3] - P[1])
        n /= np.linalg.norm(n) + 1e-300
        for v in q:
            normals[v].append(n)
    inner = {}
    for v in V:
        d = offset * (np.mean([cent[b] for b in at_v[v]], axis=0) - bl.pos(v))
        if normals.get(v):
            N = np.array(normals[v])
            # remove the components along the open-face normals (least squares projection onto their null space)
            Q, _ = np.linalg.qr(N.T)
            d = d - Q @ (Q.T @ d)
        va = bl.vassoc.get(v)
        inner[v] = bl._new_vertex(bl.pos(v) + d)
        del va                                            # inner vertices are not on the CAD until associated

    first_new = len(bl.blocks)
    layer = []
    for k in F:
        b, a, s = owner[k]
        c8 = bl.blocks[b]
        q = list(FACE_CORNERS[(a, s)])
        opp = [_opposite(i, a) for i in q]
        sign = _orient_sign(_UNIT[q + opp])               # the relabelling (face, opposite face) of a unit cube
        outer = [c8[i] for i in q]
        if sign < 0:
            outer = outer[::-1]
        layer.append(outer + [inner[v] for v in outer])
    for b in S:                                           # the selection shrinks onto the inner vertices
        bl.blocks[b] = [inner.get(v, v) for v in bl.blocks[b]]
    # faces of the selection on open faces keep their CAD surface on both the shrunk and the layer blocks
    for k in open_set:
        if k in bl.fassoc:
            srf = bl.fassoc.pop(k)
            bl.fassoc[frozenset(inner.get(v, v) for v in k)] = srf
    bl.blocks += layer
    for k in open_set:                                    # the layer blocks' side faces on open faces
        srf = bl.fassoc.get(frozenset(inner.get(v, v) for v in k))
        if srf is None:
            continue
        for c8 in layer:
            for (a, s), q in FACE_CORNERS.items():
                fk = frozenset(c8[i] for i in q)
                if fk <= (k | {inner[v] for v in k if v in inner}) and len(fk & k) == 2:
                    bl.fassoc[fk] = srf
    bl.meta["last_ogrid_inner"] = {int(v): int(w) for v, w in inner.items()}
    bl._record("ogrid", blocks=S, open_faces=[sorted(f) for f in open_set], offset=offset)
    return list(range(first_new, len(bl.blocks)))


def _opposite(i: int, axis: int) -> int:
    """corner index across the block along ``axis``"""
    o = OFF[i].copy()
    o[axis] = 1 - o[axis]
    return int(np.flatnonzero((OFF == o).all(1))[0])


# ====================================================================== selections (what an agent points at)
def blocks_containing(bl: Blocking, p) -> list[int]:
    """blocks whose coarse hex (straight edges) contains point p"""
    from scipy.spatial import Delaunay
    out = []
    for b, c8 in enumerate(bl.blocks):
        P = np.array([bl.pos(v) for v in c8])
        try:
            if Delaunay(P).find_simplex(np.asarray(p, float)[None])[0] >= 0:
                out.append(b)
        except Exception:
            continue
    return out


def faces_on_plane(bl: Blocking, point, normal, tol: float = 1e-6, blocks=None) -> list[frozenset]:
    """boundary faces (of all blocks, or of the given ones) whose 4 corners lie on the plane"""
    point, normal = np.asarray(point, float), np.asarray(normal, float)
    normal = normal / np.linalg.norm(normal)
    scale = float(np.ptp(np.asarray(bl.X, float), axis=0).max()) or 1.0
    sel = set(range(bl.n_blocks)) if blocks is None else set(blocks)
    count = collections.Counter()
    for b in sel:
        c8 = bl.blocks[b]
        for q in FACE_CORNERS.values():
            count[frozenset(c8[i] for i in q)] += 1
    out = []
    for k, n in count.items():
        if n != 1:
            continue
        d = [abs(np.dot(bl.pos(v) - point, normal)) for v in k]
        if max(d) <= tol * scale:
            out.append(k)
    return out


def edge_along(bl: Blocking, p, direction) -> frozenset:
    """the block edge nearest to point p whose direction is closest to ``direction``"""
    p, direction = np.asarray(p, float), np.asarray(direction, float)
    direction = direction / np.linalg.norm(direction)
    best, key = None, None
    for k in bl.edges():
        a, b = sorted(k)
        A, B = bl.pos(a), bl.pos(b)
        u = B - A
        L = np.linalg.norm(u)
        if L < 1e-300:
            continue
        align = abs(np.dot(u / L, direction))
        if align < 0.9:
            continue
        s = np.clip(np.dot(p - A, u) / L ** 2, 0, 1)
        d = np.linalg.norm(A + s * u - p)
        if best is None or d < best:
            best, key = d, k
    if key is None:
        raise ValueError("edge_along: no block edge in that direction")
    return key


def move(bl: Blocking, v: int, p) -> None:
    """Move vertex v to point p (keeps its association; fill / relax project it onto its CAD entity)."""
    bl.X[int(v)] = [float(c) for c in p]
    bl._record("move", v=int(v), p=p)


def move_many(bl: Blocking, targets: dict, faces: dict | None = None) -> None:
    """Move several vertices {v: p} in one logged step. faces {v: set of CAD face ids}: the CAD faces each point
    was taken from (its classification; associate() derives edges and faces from it)."""
    for v, p in targets.items():
        bl.X[int(v)] = [float(c) for c in p]
    for v, f in (faces or {}).items():
        bl.vfaces[int(v)] = set(int(x) for x in f)
    bl._record("move_many", targets={int(v): _plain(p) for v, p in targets.items()},
               faces={int(v): sorted(int(x) for x in f) for v, f in (faces or {}).items()})
