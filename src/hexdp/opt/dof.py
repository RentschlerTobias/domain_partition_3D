"""Degrees of freedom of a filled block structure and its differentiable TFI fill.

``BlockModel(bs)`` takes a BlockStructure with fine grids (any strategy) and describes it by

  vertices  block corners. Inner vertices move freely, vertices on one boundary surface slide on it
            (re-projected), vertices on a feature curve or a corner of the boundary stay;
  edges     every block edge is its start curve R0(s) (the fine polyline, refined by a cubic spline,
            s = arc length) plus a cubic Bernstein displacement:
                C(s) = R0(s) + (1-s) dVa + s dVb + 3(1-s)^2 s d1 + 3(1-s) s^2 d2
            so the end points follow their vertices and d1, d2 (the moves of the inner cubic control points)
            bend it. Inner and surface edges have free d1, d2; surface edges are re-projected onto their
            surface. Feature edges (between boundary faces of different surfaces, sharp creases, non-manifold)
            keep their curve;
  grading   the edge nodes sit at s = g(t0), t0 their start arc-length fractions and g the monotone warp
            (tfi_torch.warp) of the edge's sheet: one (alpha, beta) per sheet (the class of block edges that
            must carry the same cell count), so all parallel edges of a sheet grade together and every cell
            count stays;
  faces     Coons patch of their four edges; boundary faces are re-projected onto their surface;
  blocks    trilinear Gordon-Hall TFI from their six faces (hexdp.fill.tfi.tfi).

Topology and cell counts are fixed; conformity holds by construction (an edge or a face is computed once
and shared). Re-projection: every boundary node gets a frozen offset D onto its surface (``reproject``),
with the gradient restricted to the tangent plane, so the optimiser slides along the surface.

Surfaces are the boundary of the start mesh, per surface tag (``face_info``), refined by cubic splines
inside every boundary block face: generic (no CAD needed); the start mesh's boundary nodes lie on the CAD.
"""

from __future__ import annotations

import collections
import time

import numpy as np
import torch

from hexdp.core.blockstructure import FACE_CORNERS, OFF, PARALLEL, grid_cells
from hexdp.opt import tfi_torch as tt

DT = torch.float64


# ------------------------------------------------------------------ numpy helpers
def _spline_axis(Q, frac, axis):
    """Shape-preserving cubic (PCHIP, no overshoot at kinks) resampling of Q along axis at normalised
    index positions (linear for < 4 nodes)."""
    from scipy.interpolate import PchipInterpolator
    n = Q.shape[axis]
    t = np.linspace(0.0, 1.0, n)
    if n < 4:
        x = np.asarray(frac) * (n - 1)
        i0 = np.clip(np.floor(x).astype(int), 0, n - 2)
        w = (x - i0).reshape([-1 if d == axis else 1 for d in range(Q.ndim)])
        return (1 - w) * np.take(Q, i0, axis=axis) + w * np.take(Q, i0 + 1, axis=axis)
    return PchipInterpolator(t, Q, axis=axis)(np.asarray(frac, float))


def refine_polyline(Q, r=8):
    """Polyline Q (n, 3) -> (dense (r(n-1)+1, 3), arc-length parameter of dense in [0, 1], t0 (n,) = the
    parameter of the nodes of Q). Shape-preserving cubic (PCHIP) in chord length: no overshoot at kinks or
    uneven spacing (linear for < 4 nodes)."""
    d = np.linalg.norm(np.diff(Q, axis=0), axis=1)
    u = np.r_[0, np.cumsum(d)]
    L = max(u[-1], 1e-300)
    u = u / L
    if len(Q) >= 4 and np.all(d > 1e-14 * L):
        from scipy.interpolate import PchipInterpolator
        q = np.unique(np.r_[np.linspace(0, 1, r * (len(Q) - 1) + 1), u])
        D = PchipInterpolator(u, Q, axis=0)(q)
    else:
        q = np.unique(np.r_[np.linspace(0, 1, r * (len(Q) - 1) + 1), u])
        D = np.stack([np.interp(q, u, Q[:, k]) for k in range(3)], 1)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(D, axis=0), axis=1))]
    s = s / max(s[-1], 1e-300)
    t0 = np.interp(u, q, s)
    t0[0], t0[-1] = 0.0, 1.0
    return D, s, t0


def refine_face(F, r=3):
    """Face grid F (p, q, 3) -> refined grid by cubic splines in the index parameter."""
    p, q = F.shape[:2]
    G = _spline_axis(F, np.linspace(0, 1, r * (p - 1) + 1), 0)
    return _spline_axis(G, np.linspace(0, 1, r * (q - 1) + 1), 1)


def grid_tris(F):
    """Triangles (A, B, C) of a structured face grid (p, q, 3)."""
    p00, p10, p11, p01 = F[:-1, :-1], F[1:, :-1], F[1:, 1:], F[:-1, 1:]
    A = np.concatenate([p00.reshape(-1, 3), p00.reshape(-1, 3)])
    B = np.concatenate([p10.reshape(-1, 3), p11.reshape(-1, 3)])
    C = np.concatenate([p11.reshape(-1, 3), p01.reshape(-1, 3)])
    return A, B, C


class Surface:
    """Closest point and normal on a triangulated surface (the refined start boundary of one tag)."""

    def __init__(self, A, B, C):
        from hexdp.core.geometry import TriSurface
        keep = np.linalg.norm(np.cross(B - A, C - A), axis=1) > 1e-300
        self.ts = TriSurface(A[keep], B[keep], C[keep], k=8)
        n = np.cross(B[keep] - A[keep], C[keep] - A[keep])
        self.normal = n / np.linalg.norm(n, axis=1, keepdims=True)

    def project(self, Q):
        R, d, j = self.ts.project(np.asarray(Q, float).reshape(-1, 3), return_index=True)
        return R, self.normal[j], d


def face_grid_ids(G, axis, side):
    sl = [slice(None)] * 3
    sl[axis] = -1 if side else 0
    return G[tuple(sl)]


class _SpMM(torch.autograd.Function):
    """Y = A Z with a scipy CSR matrix A (and A^T, given, for the gradient)."""

    @staticmethod
    def forward(ctx, A, AT, Z):
        ctx.AT = AT
        return torch.as_tensor(A @ Z.detach().numpy())

    @staticmethod
    def backward(ctx, g):
        return None, None, torch.as_tensor(ctx.AT @ g.detach().numpy())


# ------------------------------------------------------------------ the model
class BlockModel:
    """See the module docstring. ``bs`` needs ``grids`` and ``fine_points``."""

    def __init__(self, bs, feature_angle: float = 30.0, refine_edges: int = 8, refine_faces: int = 3,
                 move_surface_vertices: bool = True, bubble: bool = True, surfaces: dict | None = None,
                 max_samples: int = 40000, periodic=None, periodic_init: str = "mean",
                 verbose: bool = False):
        if not bs.grids:
            raise ValueError("block_opt needs a filled block structure (fine grids)")
        t0 = time.time()
        self.bs = bs
        self.max_samples = int(max_samples)
        self.P0 = np.asarray(bs.fine_points, float)
        self.grids = [np.asarray(G) for G in bs.grids]
        self.H = np.vstack([grid_cells(G) for G in self.grids])
        self.cell_block = np.concatenate([np.full(int(np.prod(np.array(G.shape) - 1)), b)
                                          for b, G in enumerate(self.grids)])
        self.scale = float(np.ptp(self.P0, axis=0).max())
        self._faces(bs)
        self._edges(feature_angle, refine_edges)
        self._vertices(move_surface_vertices, feature_angle)
        self._periodic(periodic)
        self._surfaces(refine_faces, surfaces or {})
        self._chains()
        self._sheets(bs)
        self._init_dofs()
        self._edge_batch()
        self._projection_sets()
        self._operator(bubble)
        self._periodic_init(periodic_init)
        self.R = self.N = self.Y_r = None
        self.info = {"blocks": len(self.grids), "fine_nodes": len(self.P0), "cells": len(self.H),
                     "vertices": {k: int(v) for k, v in collections.Counter(self.vkind.values()).items()},
                     "edges": {k: int(v) for k, v in collections.Counter(e["kind"] for e in self.edges).items()},
                     "boundary_faces": int(sum(f["boundary"] for f in self.faces)),
                     "sheets": len(self.sheets), "surfaces": len(self.surf), "periodic": self.per_info,
                     "build_s": round(time.time() - t0, 2)}
        if verbose:
            print("[block_opt] model", self.info, flush=True)

    # ---------------------------------------------------------- topology
    def _faces(self, bs):
        """Unique block faces by their fine node set; boundary faces with their surface tag."""
        bfaces = bs.faces()
        self.faces, fkey = [], {}
        self.block_face = {}
        for b, G in enumerate(self.grids):
            c8 = bs.blocks[b]
            for (ax, sd), corners in FACE_CORNERS.items():
                F = face_grid_ids(G, ax, sd)
                key = frozenset(F.ravel().tolist())
                if key not in fkey:
                    ck = frozenset(int(c8[i]) for i in corners)
                    users = bfaces.get(ck, [])
                    fi = bs.face_info.get(ck)
                    fkey[key] = len(self.faces)
                    self.faces.append({"ids": F, "blocks": [], "corner_key": ck, "boundary": False,
                                       "tag": (fi.surface if fi is not None and fi.surface is not None else 0)})
                f = fkey[key]
                self.faces[f]["blocks"].append((b, ax, sd))
                self.block_face[(b, ax, sd)] = f
        for f in self.faces:
            f["boundary"] = len(f["blocks"]) == 1
        self.bnode = np.zeros(len(self.P0), bool)
        for f in self.faces:
            if f["boundary"]:
                self.bnode[f["ids"].ravel()] = True

    def _edges(self, feature_angle, r):
        """Unique block edges by their fine node sequence, classified inner / surface / feature / fixed."""
        self.edges, ekey = [], {}
        self.block_edge = {}       # (b, ax, which of 4) -> (edge index, reversed)
        cos_f = np.cos(np.radians(feature_angle))
        for b, G in enumerate(self.grids):
            n = np.array(G.shape) - 1
            for ax, pairs in enumerate(PARALLEL):
                for q, (i, j) in enumerate(pairs):
                    o = OFF[i] * n
                    idx = [int(o[0]), int(o[1]), int(o[2])]
                    sl = [slice(idx[0], idx[0] + 1), slice(idx[1], idx[1] + 1), slice(idx[2], idx[2] + 1)]
                    sl[ax] = slice(None)
                    ids = G[tuple(sl)].ravel()
                    rev = ids[0] > ids[-1]
                    can = tuple(ids[::-1].tolist()) if rev else tuple(ids.tolist())
                    if can not in ekey:
                        ekey[can] = len(self.edges)
                        self.edges.append({"ids": np.array(can), "blocks": [], "faces": set()})
                    e = ekey[can]
                    self.edges[e]["blocks"].append((b, ax))
                    self.block_edge[(b, ax, q)] = (e, bool(rev))
        # faces containing each edge: the four border lines of every face
        for fi, f in enumerate(self.faces):
            F = f["ids"]
            for line in (F[0, :], F[-1, :], F[:, 0], F[:, -1]):
                can = tuple(line.tolist()) if line[0] < line[-1] else tuple(line[::-1].tolist())
                if can in ekey:
                    self.edges[ekey[can]]["faces"].add(fi)
        self.ekey = ekey
        for e in self.edges:
            ids = e["ids"]
            bf = [fi for fi in e["faces"] if self.faces[fi]["boundary"]]
            tags = {self.faces[fi]["tag"] for fi in bf}
            e["bfaces"], e["tags"] = bf, tags
            if not bf:
                e["kind"] = "fixed" if self.bnode[ids[1:-1]].any() else "inner"
            elif len(bf) > 2 or len(tags) > 1:
                e["kind"] = "feature"
            elif len(bf) == 2 and self._crease(e, bf) < cos_f:
                e["kind"] = "feature"
            else:
                e["kind"] = "surface"
            e["tag"] = next(iter(tags)) if len(tags) == 1 else None
            Q = self.P0[ids]
            e["dense"], e["s"], e["t0"] = refine_polyline(Q, r)
            e["n"] = len(ids) - 1
            e["L"] = float(np.linalg.norm(np.diff(Q, axis=0), axis=1).sum())

    def _away(self, fi, line_ids):
        """Unit tangents of boundary face fi at the nodes of one of its border lines, pointing into the face,
        orthogonal to the line (one-sided second-order differences, so the surface curvature over a cell
        does not look like a crease)."""
        F = self.faces[fi]["ids"]
        P = self.P0
        for k, line in enumerate((F[0, :], F[-1, :], F[:, 0], F[:, -1])):
            if not (np.array_equal(line, line_ids) or np.array_equal(line[::-1], line_ids)):
                continue
            G = (F, F[::-1], F.T, F.T[::-1])[k]           # rows away from the line
            if not np.array_equal(G[0], line_ids):
                G = G[:, ::-1]
            a = P[G[0]]
            t = (-3 * a + 4 * P[G[1]] - P[G[2]]) / 2 if len(G) >= 3 else P[G[1]] - a
            el = np.gradient(a, axis=0)
            el /= np.maximum(np.linalg.norm(el, axis=1, keepdims=True), 1e-300)
            t = t - el * (t * el).sum(1, keepdims=True)
            return t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-300)
        raise KeyError(fi)

    def _crease(self, e, bf):
        """cos of the largest turning angle between the two boundary faces across the edge (1 = flat)."""
        t1, t2 = self._away(bf[0], e["ids"]), self._away(bf[1], e["ids"])
        return float((-(t1 * t2).sum(1)).min())

    def _edge_tangent(self, k, at_fine):
        """Unit tangent of edge k leaving its end node at_fine (second-order)."""
        ids = self.edges[k]["ids"]
        ids = ids if int(ids[0]) == at_fine else ids[::-1]
        P = self.P0
        t = (-3 * P[ids[0]] + 4 * P[ids[1]] - P[ids[2]]) / 2 if len(ids) >= 3 else P[ids[1]] - P[ids[0]]
        return t / max(np.linalg.norm(t), 1e-300)

    def _vertices(self, move_surface, feature_angle=30.0):
        """Vertex kinds: inner (free) / surface (slides on its tag) / curve (slides along a feature curve:
        exactly two feature edges continuing each other) / fixed (corners of the feature graph)."""
        bs = self.bs
        self.nv = len(bs.points)
        fine_of = np.empty(self.nv, np.int64)
        for b, G in enumerate(self.grids):
            n = np.array(G.shape) - 1
            for c, o in enumerate(OFF):
                fine_of[bs.blocks[b][c]] = G[o[0] * n[0], o[1] * n[1], o[2] * n[2]]
        self.vfine = fine_of
        v_edges = collections.defaultdict(list)
        for k, e in enumerate(self.edges):
            v_edges[int(e["ids"][0])].append(k)
            v_edges[int(e["ids"][-1])].append(k)
        self.v_edges = v_edges
        cos_f = np.cos(np.radians(feature_angle))
        self.vkind, self.vtag = {}, {}
        for v in range(self.nv):
            fid = int(fine_of[v])
            es = [self.edges[k] for k in v_edges[fid]]
            if not self.bnode[fid]:
                self.vkind[v] = "inner"
                continue
            kinds = [e["kind"] for e in es]
            tags = set()
            for e in es:
                tags |= e["tags"]
            feat = [k for k in v_edges[fid] if self.edges[k]["kind"] == "feature"]
            if not move_surface or "fixed" in kinds:
                self.vkind[v] = "fixed"
            elif not feat and len(tags) == 1:
                self.vkind[v] = "surface"
                self.vtag[v] = next(iter(tags))
            elif (len(feat) == 2 and self.edges[feat[0]]["tags"] == self.edges[feat[1]]["tags"]
                  and -(self._edge_tangent(feat[0], fid) @ self._edge_tangent(feat[1], fid)) > cos_f):
                self.vkind[v] = "curve"
            else:
                self.vkind[v] = "fixed"

    # ---------------------------------------------------------- periodic coupling
    def _periodic(self, cfg):
        """Couple a periodic face pair: every fine node of side a (slave) is R times its partner on side b
        (master), R the rotation of ``cfg`` = {'R': 3x3, 'pairs': (b ids, a ids)} (``hexdp.opt.periodic``).
        Slave vertices and edges have no dofs; their sheets are merged with the master sheets (one grading);
        the fill writes R Z[master] into the slave rows at every level (vertex / edge nodes, face offsets),
        so the slave face is the rotated master face exactly (up to rounding, then overwritten bitwise)."""
        self.per = None
        self.per_info = None
        if not cfg:
            return
        nb_, na_ = (np.asarray(x, np.int64) for x in cfg["pairs"])
        self.per = {"R": torch.as_tensor(np.asarray(cfg["R"], float), dtype=DT)}
        self.per["Rt"] = self.per["R"].T.contiguous()
        self.per["nb"], self.per["na"] = torch.as_tensor(nb_), torch.as_tensor(na_)
        a2b = -np.ones(len(self.P0), np.int64)
        a2b[na_] = nb_
        self.a2b = a2b
        b2a = -np.ones(len(self.P0), np.int64)
        b2a[nb_] = na_
        self.b2a = b2a
        vid = {int(f): v for v, f in enumerate(self.vfine)}
        self.slave_v = {}
        for v in range(self.nv):
            f = int(self.vfine[v])
            if a2b[f] >= 0:
                self.slave_v[v] = vid[int(a2b[f])]
                self.vkind[v] = "slave"
        self.slave_e = {}                          # slave edge -> (master edge, reversed orientation)
        for k, e in enumerate(self.edges):
            m = a2b[e["ids"]]
            if (m >= 0).all():
                can = tuple(m.tolist()) if m[0] < m[-1] else tuple(m[::-1].tolist())
                if can not in self.ekey:
                    raise ValueError(f"periodic: slave edge {k} has no master edge")
                self.slave_e[k] = (self.ekey[can], bool(m[0] > m[-1]))
        self.master_v = {m: s for s, m in self.slave_v.items()}
        self.master_e = {m: s for s, (m, _) in self.slave_e.items()}
        P0 = self.P0
        mis = float(np.linalg.norm(P0[nb_] @ np.asarray(cfg["R"]).T - P0[na_], axis=1).max())
        self.per_info = {"nodes": int(len(na_)), "vertices": len(self.slave_v), "edges": len(self.slave_e),
                         "angle_deg": cfg.get("angle_deg"), "axis": cfg.get("axis"),
                         "start_mismatch": mis}

    def _periodic_init(self, mode):
        """Start of a coupled structure whose two sides do not match yet: 'master' keeps side b and
        rotates it onto a; 'mean' first moves every movable master vertex half way to R^T of its slave
        (onto its surface / curve), so both sides share the change."""
        if self.per is None or mode != "mean":
            return
        Rt = self.per["R"].numpy()
        for w, v in self.slave_v.items():
            tgt = 0.5 * (self.P0[self.vfine[v]] + self.P0[self.vfine[w]] @ Rt)
            if self.vkind[v] in ("inner", "surface"):
                i = self.slot_of_free[v]
                self.xv[i] = (torch.as_tensor(tgt) - self.V0[v]) / self.hv[v]
            elif self.vkind[v] == "curve":
                c, s0 = self.vert_chain[v]
                pts, sig = self.chains[c]["pts"], self.chains[c]["sigma"]
                A, B = pts[:-1], pts[1:]
                d = B - A
                t = np.clip(((tgt - A) * d).sum(1) / np.maximum((d * d).sum(1), 1e-300), 0, 1)
                Q = A + d * t[:, None]
                j = int(np.argmin(((Q - tgt) ** 2).sum(1)))
                s1 = sig[j] + t[j] * (sig[j + 1] - sig[j])
                # nearest copy of a closed chain
                i = int(np.flatnonzero(self.curve_v == v)[0])
                self.xs[i] = float(s1 - s0) / float(self.hv[v])

    def _rot_rows(self, Z, rows=None):
        """Z with the slave rows (all, or those of the bool mask over the fine nodes) = R Z[master]."""
        if self.per is None:
            return Z
        na, nb = self.per["na"], self.per["nb"]
        if rows is not None:
            m = torch.as_tensor(rows)[na]
            na, nb = na[m], nb[m]
        if not len(na):
            return Z
        return Z.index_put((na,), Z[nb] @ self.per["Rt"])

    def periodic_mismatch(self, Y):
        """max |R y_b - y_a| over the coupled node pairs (0 without coupling)."""
        if self.per is None:
            return 0.0
        Yn = Y.detach() if torch.is_tensor(Y) else torch.as_tensor(Y)
        return float((Yn[self.per["nb"]] @ self.per["Rt"] - Yn[self.per["na"]]).norm(dim=-1).max())

    def _pclose(self, z):
        """mask / weights over the fine nodes closed under master -> slave."""
        if self.per is None:
            return z
        z = z.copy()
        na, nb = self.per["na"].numpy(), self.per["nb"].numpy()
        z[na] = np.maximum(z[na], z[nb])
        return z

    def _chains(self):
        """Feature curves: feature edges joined through curve vertices. Per chain a dense polyline with
        arc-length parameter sigma (closed chains tiled over [-L, 2L] so a slide across the seam stays
        inside); per curve vertex its chain and sigma; per feature edge its chain and the sigma of its
        canonical first / last node."""
        vid = {int(f): v for v, f in enumerate(self.vfine)}
        feat = [k for k, e in enumerate(self.edges) if e["kind"] == "feature"]
        seen = set()
        self.chains = []
        self.edge_chain = {}
        self.vert_chain = {}
        for k0 in feat:
            if k0 in seen:
                continue
            # walk both directions from edge k0 through curve vertices
            def walk(k, end_fine):
                out = []
                while True:
                    v = vid[end_fine]
                    if self.vkind[v] != "curve":
                        return out, False
                    nxt = [k2 for k2 in self.v_edges[end_fine] if self.edges[k2]["kind"] == "feature" and k2 != k]
                    if not nxt:
                        return out, False
                    k = nxt[0]
                    if k == k0:
                        return out, True
                    if k in seen:
                        return out, False
                    ids = self.edges[k]["ids"]
                    rev = int(ids[-1]) == end_fine
                    out.append((k, rev))
                    seen.add(k)
                    end_fine = int(ids[0]) if rev else int(ids[-1])
            seen.add(k0)
            ids0 = self.edges[k0]["ids"]
            fwd, closed = walk(k0, int(ids0[-1]))
            back = []
            if not closed:
                b_, _ = walk(k0, int(ids0[0]))
                back = [(k, not r) for k, r in reversed(b_)]
            seq = back + [(k0, False)] + fwd
            if len(seq) == 1 and self.vkind[vid[int(ids0[0])]] != "curve" and self.vkind[vid[int(ids0[-1])]] != "curve":
                continue                                    # a lone feature edge between fixed ends: no chain needed
            pts, sig = [], []
            offset = 0.0
            c = len(self.chains)
            for k, rev in seq:
                e = self.edges[k]
                D = e["dense"][::-1] if rev else e["dense"]
                ss = np.r_[0, np.cumsum(np.linalg.norm(np.diff(D, axis=0), axis=1))]
                if pts:
                    D, ss = D[1:], ss[1:]
                pts.append(D)
                sig.append(offset + ss)
                n_ids = e["ids"]
                s_first = offset if not rev else offset + ss[-1]
                s_last = offset + ss[-1] if not rev else offset
                self.edge_chain[k] = (c, s_first, s_last)
                for f_, s_ in ((int(n_ids[0]), s_first), (int(n_ids[-1]), s_last)):
                    v = vid[f_]
                    if self.vkind[v] == "curve":
                        self.vert_chain.setdefault(v, (c, s_))
                offset += ss[-1]
            P_ = np.concatenate(pts)
            S_ = np.concatenate(sig)
            P_ = self._onto_curve(P_, self.edges[k0]["tags"])
            L = float(S_[-1])
            if closed:
                P_ = np.concatenate([P_[:-1], P_, P_[1:]])
                S_ = np.concatenate([S_[:-1] - L, S_, S_[1:] + L])
            self.chains.append({"edges": seq, "closed": closed, "L": L, "pts": P_, "sigma": S_})
        # the wrap of a closed chain is resolved per edge: an edge end is its own stored sigma plus the
        # vertex's slide, never the vertex's representative sigma

    def _onto_curve(self, X, tags, iters=8):
        """Points of a feature curve between the given (exact) surfaces of its tags, by alternating
        projection (the dense curve is a cubic through the start nodes: on a coarse edge of a curved
        surface it leaves the surface by up to ~h^2 / R between the nodes). Needs a given surface for at
        least one of the two tags (the other may be the refined start boundary, exact for a plane);
        unchanged otherwise."""
        tags = sorted(t for t in tags if t is not None)
        if len(tags) != 2 or not any(self.surface_source.get(t) == "given" for t in tags):
            return X
        Y = X.copy()
        for _ in range(iters):
            for t in tags:
                Y = self.surf[t].project(Y)[0]
        Y[0], Y[-1] = X[0], X[-1]
        return Y

    def _surfaces(self, r, given):
        """Per tag the refined triangulated start boundary, or the given reference triangles {tag: (A, B, C)}."""
        tris = collections.defaultdict(list)
        for f in self.faces:
            if f["boundary"] and f["tag"] not in given:
                R = refine_face(self.P0[f["ids"]], r)
                tris[f["tag"]].append(grid_tris(R))
        self.surf = {t: Surface(*(np.concatenate([x[i] for x in v]) for i in range(3))) for t, v in tris.items()}
        for t, (A, B, C) in given.items():
            if any(f["boundary"] and f["tag"] == t for f in self.faces):
                self.surf[t] = Surface(A, B, C)
        self.surface_source = {t: ("given" if t in given else "start boundary") for t in self.surf}

    def _sheets(self, bs):
        """Sheet (cell-count class) and orientation sign of every edge, from the block axes."""
        parent = list(range(len(self.edges)))
        par = [0] * len(self.edges)            # orientation parity relative to the parent

        def find(x):
            p = 0
            while parent[x] != x:
                p ^= par[x]
                x = parent[x]
            return x, p
        bad = set()
        for b, G in enumerate(self.grids):
            for ax in range(3):
                es = [self.block_edge[(b, ax, q)] for q in range(4)]
                e0, r0 = es[0]
                for e1, r1 in es[1:]:
                    (ra, pa), (rb, pb) = find(e0), find(e1)
                    want = int(r0) ^ int(r1)       # relative parity of e1 to e0
                    if ra != rb:
                        parent[rb] = ra
                        par[rb] = pa ^ pb ^ want
                    elif (pa ^ pb) != want:
                        bad.add(ra)
        for ks, (km, rv) in (getattr(self, "slave_e", None) or {}).items():
            (ra, pa), (rb, pb) = find(km), find(ks)
            if ra != rb:
                parent[rb] = ra
                par[rb] = pa ^ pb ^ int(rv)
            elif (pa ^ pb) != int(rv):
                bad.add(ra)
        roots = {}
        self.edge_sheet = np.zeros(len(self.edges), np.int64)
        self.edge_sign = np.ones(len(self.edges))
        for k in range(len(self.edges)):
            r_, p = find(k)
            self.edge_sheet[k] = roots.setdefault(r_, len(roots))
            self.edge_sign[k] = -1.0 if p else 1.0
        self.sheets = [{"edges": np.flatnonzero(self.edge_sheet == s).tolist()} for s in range(len(roots))]
        for r_, s in roots.items():
            self.sheets[s]["orientable"] = find(r_)[0] not in bad
        self.sheet_orientable = np.array([s["orientable"] for s in self.sheets])

    # ---------------------------------------------------------- the linear fill operator
    def _operator(self, bubble):
        """Sparse M with Y = M Z: Z has one row per fine node (vertex and edge nodes: their positions; face
        and block interior nodes: an offset), M composes Coons (faces) and Gordon-Hall (blocks).
        bubble=True: the offsets reproduce the start mesh exactly (TFI of the changes on top of the
        strategy's own fill); False: pure TFI (offsets 0, plus the surface projection)."""
        import scipy.sparse as sp
        n = len(self.P0)
        level = np.full(n, 3, np.int8)                  # 0 vertex, 1 edge interior, 2 face interior, 3 block interior
        for e in self.edges:
            level[e["ids"][1:-1]] = 1
        level[self.vfine] = 0
        for f in self.faces:
            level[f["ids"][1:-1, 1:-1].ravel()] = 2
        self.level = level
        rows, cols, vals = [], [], []
        # faces: Coons weights over the border nodes
        for f in self.faces:
            F = f["ids"]
            p, q = F.shape
            if p < 3 or q < 3:
                continue
            u = np.linspace(0, 1, p)[1:-1, None] * np.ones((1, q - 2))
            v = np.ones((p - 2, 1)) * np.linspace(0, 1, q)[None, 1:-1]
            I, J = np.meshgrid(np.arange(1, p - 1), np.arange(1, q - 1), indexing="ij")
            own = F[I, J]
            terms = [(F[I, 0], 1 - v), (F[I, -1], v), (F[0, J], 1 - u), (F[-1, J], u),
                     (np.full_like(own, F[0, 0]), -(1 - u) * (1 - v)), (np.full_like(own, F[-1, 0]), -u * (1 - v)),
                     (np.full_like(own, F[-1, -1]), -u * v), (np.full_like(own, F[0, -1]), -(1 - u) * v),
                     (own, np.ones_like(u))]
            for c, w in terms:
                rows.append(own.ravel()); cols.append(c.ravel()); vals.append(w.ravel())
        e_rows = np.flatnonzero(level <= 1)
        rows.append(e_rows); cols.append(e_rows); vals.append(np.ones(len(e_rows)))
        M1 = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
        # blocks: Gordon-Hall weights over the block boundary nodes, composed with M1
        rows, cols, vals = [], [], []
        for G in self.grids:
            ni, nj, nk = G.shape
            if min(G.shape) < 3:
                continue
            I, J, K = np.meshgrid(np.arange(1, ni - 1), np.arange(1, nj - 1), np.arange(1, nk - 1), indexing="ij")
            u, v, w = I / (ni - 1), J / (nj - 1), K / (nk - 1)
            own = G[I, J, K]
            bu, bv, bw, iu = (1 - u, u), (1 - v, v), (1 - w, w), (0, -1)
            terms = [(G[0, J, K], 1 - u), (G[-1, J, K], u), (G[I, 0, K], 1 - v), (G[I, -1, K], v),
                     (G[I, J, 0], 1 - w), (G[I, J, -1], w)]
            for a_ in (0, 1):
                for b_ in (0, 1):
                    terms.append((G[iu[a_], iu[b_], K], -bu[a_] * bv[b_]))
                    terms.append((G[iu[a_], J, iu[b_]], -bu[a_] * bw[b_]))
                    terms.append((G[I, iu[a_], iu[b_]], -bv[a_] * bw[b_]))
            for a_ in (0, 1):
                for b_ in (0, 1):
                    for c_ in (0, 1):
                        terms.append((np.full_like(own, G[iu[a_], iu[b_], iu[c_]]), bu[a_] * bv[b_] * bw[c_]))
            for c, wt in terms:
                rows.append(own.ravel()); cols.append(c.ravel()); vals.append(wt.ravel())
        Wb = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
        b_rows = np.flatnonzero(level == 3)
        Ib = sp.csr_matrix((np.ones(len(b_rows)), (b_rows, b_rows)), shape=(n, n))
        M = (M1 + Wb @ M1 + Ib).tocoo()
        M.sum_duplicates()
        self.M_np = M.tocsr()
        self.MT_np = self.M_np.T.tocsr()
        bf = np.flatnonzero(self.pstage == 2)            # boundary face interior nodes (projected)
        self.bf_rows = torch.as_tensor(bf)
        self.Mf_np = M1.tocsr()[bf]
        self.MfT_np = self.Mf_np.T.tocsr()
        # bubbles
        self.Zoff = torch.zeros(n, 3, dtype=DT)
        if bubble:
            Z = self.P0.copy()
            Z[level >= 2] = 0
            Y = self.M_np @ Z
            f = level == 2
            Z[f] = self.P0[f] - Y[f]
            Y = self.M_np @ Z
            b_ = level == 3
            Z[b_] = self.P0[b_] - Y[b_]
            self.Zoff = torch.as_tensor(np.where((level >= 2)[:, None], Z, 0.0), dtype=DT)
        if self.per is not None:
            lv = torch.as_tensor(level >= 2)
            self.Zoff = self._rot_rows(self.Zoff, rows=lv.numpy())

    def _edge_batch(self):
        """All edges padded into one batch (t0 padded with 1)."""
        E = len(self.edges)
        nmax = max(e["n"] for e in self.edges) + 1
        mmax = max(len(e["dense"]) for e in self.edges)
        dense = np.zeros((E, mmax, 3))
        s = np.ones((E, mmax))
        t0 = np.ones((E, nmax))
        ids = np.full((E, nmax), -1, np.int64)
        for k, e in enumerate(self.edges):
            D, sk = e["dense"], e["s"]
            dense[k, :len(D)] = D
            dense[k, len(D):] = D[-1]
            s[k, :len(sk)] = sk
            s[k, len(sk):] = 1.0 + np.arange(1, mmax - len(sk) + 1) * 1e-12
            t0[k, :len(e["t0"])] = e["t0"]
            ids[k, :len(e["ids"])] = e["ids"]
        inner = (ids >= 0) & (np.arange(nmax)[None] > 0)
        for k, e in enumerate(self.edges):
            inner[k, e["n"]] = False
        self.E_dense = torch.as_tensor(dense, dtype=DT)
        self.E_s = torch.as_tensor(s, dtype=DT)
        self.E_t0 = torch.as_tensor(t0, dtype=DT)
        self.E_mask = torch.as_tensor(inner)
        self.E_ids = torch.as_tensor(ids[inner])
        self.E_sheet = torch.as_tensor(self.edge_sheet)
        self.E_sign = torch.as_tensor(self.edge_sign, dtype=DT)
        self.E_a = torch.as_tensor(self.edge_v[:, 0])
        self.E_b = torch.as_tensor(self.edge_v[:, 1])
        self.Ht = torch.as_tensor(self.H)

    def _projection_sets(self):
        """Fine nodes re-projected onto a surface (tag) per stage: 0 surface vertices, 1 surface edge
        nodes, 2 boundary face interior nodes."""
        tag = np.full(len(self.P0), -1, np.int64)
        stage = np.full(len(self.P0), -1, np.int8)
        tags = sorted(self.surf, key=lambda t: (t is None, t))
        self.tag_index = {t: i for i, t in enumerate(tags)}
        for v in self.free_v:
            if self.vkind[v] == "surface":
                tag[self.vfine[v]] = self.tag_index[self.vtag[v]]
                stage[self.vfine[v]] = 0
        for e in self.edges:
            if e["kind"] == "surface":
                tag[e["ids"][1:-1]] = self.tag_index[e["tag"]]
                stage[e["ids"][1:-1]] = 1
        for f in self.faces:
            if f["boundary"]:
                ii = f["ids"][1:-1, 1:-1].ravel()
                tag[ii] = self.tag_index[f["tag"]]
                stage[ii] = 2
        if self.per is not None:
            tag[self.per["na"].numpy()] = -1
            stage[self.per["na"].numpy()] = -1
        self.ptag, self.pstage = tag, stage
        self.tag_list = tags
        # boundary quads (chord error control): node ids and tag index
        q, qt = [], []
        for f in self.faces:
            if f["boundary"]:
                F = f["ids"]
                q.append(np.stack([F[:-1, :-1], F[1:, :-1], F[1:, 1:], F[:-1, 1:]], -1).reshape(-1, 4))
                # segment midpoints too (as degenerate quads a, b, a, b): the sagitta of a long cell edge
                a_, b_ = F[:-1, :].ravel(), F[1:, :].ravel()
                c_, d_ = F[:, :-1].ravel(), F[:, 1:].ravel()
                q.append(np.stack([np.r_[a_, c_], np.r_[b_, d_], np.r_[a_, c_], np.r_[b_, d_]], -1))
                qt.append(np.full(len(q[-2]) + len(q[-1]), self.tag_index[f["tag"]]))
        Q = np.concatenate(q)
        _, keep = np.unique(np.sort(Q, 1), axis=0, return_index=True)     # shared segments once
        keep = np.sort(keep)
        self.bquads = torch.as_tensor(Q[keep])
        self.bquad_tag = np.concatenate(qt)[keep]
        self.Rq = self.Nq = None
        self.proj_rows = torch.as_tensor(np.flatnonzero(stage >= 0))
        # local size per fine node: longest start edge at it (a narrow strip must not freeze its neighbours)
        h = np.zeros(len(self.P0))
        from hexdp.core.blockstructure import HEX_EDGES
        for a, b in HEX_EDGES:
            l_ = np.linalg.norm(self.P0[self.H[:, a]] - self.P0[self.H[:, b]], axis=1)
            np.maximum.at(h, self.H[:, a], l_)
            np.maximum.at(h, self.H[:, b], l_)
        self.h_node = torch.as_tensor(np.maximum(h, 1e-12 * self.scale), dtype=DT)
        self.chord0 = self.chord_error(torch.as_tensor(self.P0), exact=True)
        # surface -> mesh: sample points of every reference surface and the boundary triangles of its tag
        bt, btt = [], []
        for f in self.faces:
            if f["boundary"]:
                F = f["ids"]
                p00, p10, p11, p01 = F[:-1, :-1].ravel(), F[1:, :-1].ravel(), F[1:, 1:].ravel(), F[:-1, 1:].ravel()
                bt.append(np.r_[np.stack([p00, p10, p11], 1), np.stack([p00, p11, p01], 1)])
                btt.append(np.full(len(bt[-1]), self.tag_index[f["tag"]]))
        self.btri, self.btri_tag = np.concatenate(bt), np.concatenate(btt)
        ss, st_ = [], []
        n_all = sum(len(S.ts.A) for S in self.surf.values())
        stride = max(1, n_all // self.max_samples)
        for t, S in self.surf.items():
            X = np.unique(S.ts.A[::stride], axis=0)
            ss.append(X)
            st_.append(np.full(len(X), self.tag_index[t]))
        self.samp, self.samp_tag = np.concatenate(ss), np.concatenate(st_)
        self.samp_t = torch.as_tensor(self.samp, dtype=DT)
        self.samp_ids = self.samp_w = None
        d0 = self.project_samples(self.P0).numpy()
        # trimmed reference: drop samples the start boundary does not cover (e.g. the hub cylinder under the
        # blade root): farther from the mesh than twice the tag's largest start chord error
        ch0 = self.chord0.numpy()
        keep = np.ones(len(d0), bool)
        for ti in np.unique(self.samp_tag):
            m = self.samp_tag == ti
            lim = 2.0 * float(ch0[self.bquad_tag == ti].max()) if (self.bquad_tag == ti).any() else np.inf
            keep[m] = d0[m] <= max(lim, 1e-9 * self.scale)
        self.samp, self.samp_tag = self.samp[keep], self.samp_tag[keep]
        self.samp_t = torch.as_tensor(self.samp, dtype=DT)
        self.samp_trimmed = int((~keep).sum())
        self.samp_d0 = self.project_samples(self.P0)
        # per sample the start maximum of its tag (the per-surface Hausdorff bound)
        self.samp_tagmax0 = torch.zeros(len(self.samp), dtype=DT)
        for ti in np.unique(self.samp_tag):
            m = torch.as_tensor(self.samp_tag == ti)
            self.samp_tagmax0[m] = self.samp_d0[m].max()

    # ---------------------------------------------------------- dofs
    def _init_dofs(self):
        V0 = self.P0[self.vfine]
        self.V0 = torch.as_tensor(V0, dtype=DT)
        self.free_v = np.array([v for v in range(self.nv) if self.vkind[v] in ("inner", "surface")], np.int64)
        self.curve_v = np.array([v for v in range(self.nv) if self.vkind[v] == "curve"], np.int64)
        slave_e = getattr(self, "slave_e", None) or {}
        self.free_e = np.array([k for k, e in enumerate(self.edges) if e["kind"] in ("inner", "surface")
                                and k not in slave_e], np.int64)
        hv = np.full(self.nv, np.inf)
        he = np.full(len(self.edges), np.inf)
        vid = {int(f): v for v, f in enumerate(self.vfine)}
        for k, e in enumerate(self.edges):
            a, b = vid[int(e["ids"][0])], vid[int(e["ids"][-1])]
            h0 = np.linalg.norm(self.P0[e["ids"][1]] - self.P0[e["ids"][0]])
            h1 = np.linalg.norm(self.P0[e["ids"][-1]] - self.P0[e["ids"][-2]])
            hv[a], hv[b] = min(hv[a], h0), min(hv[b], h1)
            he[k] = np.linalg.norm(np.diff(self.P0[e["ids"]], axis=0), axis=1).min()
        self.vid = vid
        self.edge_v = np.array([(vid[int(e["ids"][0])], vid[int(e["ids"][-1])]) for e in self.edges], np.int64)
        self.hv = torch.as_tensor(hv, dtype=DT)
        self.he = torch.as_tensor(he, dtype=DT)
        self.Le = torch.as_tensor([e["L"] for e in self.edges], dtype=DT)
        self.xv = torch.zeros(len(self.free_v), 3, dtype=DT)
        self.xs = torch.zeros(len(self.curve_v), dtype=DT)
        self.xe = torch.zeros(len(self.free_e), 2, 3, dtype=DT)
        self.xg = torch.zeros(len(self.sheets), 2, dtype=DT)
        self.free_v_t = torch.as_tensor(self.free_v)
        self.vfine_t = torch.as_tensor(self.vfine)
        self.sv = np.array([v for v in self.free_v if self.vkind[v] == "surface"], np.int64)
        self.sv_t = torch.as_tensor(self.sv)
        slot = {int(v): i for i, v in enumerate(self.free_v)}
        self.sv_slot = torch.as_tensor([slot[int(v)] for v in self.sv], dtype=torch.long)
        self.slot_of_free = slot
        self.curve_v_t = torch.as_tensor(self.curve_v)
        self.free_e_t = torch.as_tensor(self.free_e)
        # feature curves, padded into one batch
        C = len(self.chains)
        self.n_chain_edges = len(self.edge_chain)
        if C:
            m = max(len(c["pts"]) for c in self.chains)
            pts = np.zeros((C, m, 3))
            sig = np.zeros((C, m))
            for i, c in enumerate(self.chains):
                n_ = len(c["pts"])
                pts[i, :n_], pts[i, n_:] = c["pts"], c["pts"][-1]
                sig[i, :n_] = c["sigma"]
                sig[i, n_:] = c["sigma"][-1] + np.arange(1, m - n_ + 1) * 1e-9
            self.C_pts = torch.as_tensor(pts, dtype=DT)
            self.C_sig = torch.as_tensor(sig, dtype=DT)
        slot = -np.ones(self.nv, np.int64)
        slot[self.curve_v] = np.arange(len(self.curve_v))
        self.curve_slot = slot
        self.cv_chain = torch.as_tensor([self.vert_chain[v][0] for v in self.curve_v], dtype=torch.long)
        self.cv_sigma = torch.as_tensor([self.vert_chain[v][1] for v in self.curve_v], dtype=DT)
        ce = sorted(self.edge_chain)
        self.ce = torch.as_tensor(ce, dtype=torch.long)
        self.ce_chain = torch.as_tensor([self.edge_chain[k][0] for k in ce], dtype=torch.long)
        self.ce_s = torch.as_tensor([[self.edge_chain[k][1], self.edge_chain[k][2]] for k in ce], dtype=DT).reshape(-1, 2)
        self.ce_slot = torch.as_tensor([[slot[self.edge_v[k, 0]], slot[self.edge_v[k, 1]]] for k in ce],
                                       dtype=torch.long).reshape(-1, 2)

    def params(self, which=("vertices", "edges", "grading")):
        out = []
        for w, xs in (("vertices", (self.xv, self.xs)), ("edges", (self.xe,)), ("grading", (self.xg,))):
            for x in xs:
                x.requires_grad_(w in which)
                if w in which and x.numel():
                    out.append(x)
        return out

    def state(self):
        c = lambda t: None if t is None else t.clone()  # noqa: E731
        return ([x.detach().clone() for x in (self.xv, self.xs, self.xe, self.xg)], c(self.R), c(self.N),
                c(getattr(self, "Y_r", None)), c(self.Rq), c(self.Nq), c(self.samp_ids), c(self.samp_w), c(getattr(self, 'samp_n', None)))

    def set_state(self, st):
        xs, R, N, Yr, Rq, Nq, si, sw, sn = st
        with torch.no_grad():
            for x, y in zip((self.xv, self.xs, self.xe, self.xg), xs):
                x.copy_(y)
        self.R, self.N, self.Y_r, self.Rq, self.Nq = R, N, Yr, Rq, Nq
        self.samp_ids, self.samp_w, self.samp_n = si, sw, sn

    # ---------------------------------------------------------- fill
    def _dsigma(self):
        """slide along its chain of every curve vertex (0 padded at index -1 for 'not a curve vertex')."""
        ds = self.xs * self.hv[self.curve_v_t]
        return torch.cat([ds, torch.zeros(1, dtype=DT)])

    def vertices(self):
        dV = torch.zeros_like(self.V0).index_put((self.free_v_t,), self.xv * self.hv[self.free_v_t, None])
        V = self.V0 + dV
        if len(self.curve_v):
            sig = (self.cv_sigma + self._dsigma()[:-1])[:, None]
            Q = tt.sample_at(self.C_pts[self.cv_chain], self.C_sig[self.cv_chain], sig)[:, 0]
            V = V.index_put((self.curve_v_t,), Q)
        return V

    def _slave_vertices(self, V):
        if self.per is None or not self.slave_v:
            return V
        s = torch.as_tensor(list(self.slave_v.keys()), dtype=torch.long)
        m = torch.as_tensor(list(self.slave_v.values()), dtype=torch.long)
        return V.index_put((s,), V[m] @ self.per["Rt"])

    def edge_nodes(self, V):
        """Interior nodes of all edges, in the order of self.E_ids."""
        dV = V - self.V0
        xe = torch.zeros(len(self.edges), 2, 3, dtype=DT).index_put(
            (self.free_e_t,), self.xe * self.he[self.free_e_t, None, None])
        a = self.xg[self.E_sheet, 0] * self.E_sign
        b = self.xg[self.E_sheet, 1]
        t = tt.warp(self.E_t0, a, b)
        R = tt.sample_at(self.E_dense, self.E_s, t)
        B = tt.bernstein3(t)
        X = (R + (1 - t)[..., None] * dV[self.E_a][:, None] + t[..., None] * dV[self.E_b][:, None]
             + B[..., 1:2] * xe[:, 0][:, None] + B[..., 2:3] * xe[:, 1][:, None])
        if self.n_chain_edges:
            ds = self._dsigma()
            s0 = self.ce_s[:, 0] + ds[self.ce_slot[:, 0]]
            s1 = self.ce_s[:, 1] + ds[self.ce_slot[:, 1]]
            sig = s0[:, None] + (s1 - s0)[:, None] * t[self.ce]
            Xc = tt.sample_at(self.C_pts[self.ce_chain], self.C_sig[self.ce_chain], sig)
            X = X.index_put((self.ce,), Xc)
        return X[self.E_mask]

    @staticmethod
    def _onto_plane(x, R, N):
        """x moved onto the tangent plane through R with normal N (rows with N = 0 unchanged)."""
        return x - N * (N * (x - R)).sum(-1, keepdim=True)

    def fill(self):
        """Fine node positions Y [n, 3]: vertices -> edges -> Coons faces -> Gordon-Hall blocks, every
        re-projected boundary node (surface vertices, surface edge nodes, boundary face nodes) held on the
        tangent plane of its surface at its last projection (``reproject``): the linearised projection, so
        the objective and its gradient are consistent between re-projections."""
        V = self.vertices()
        sv = self.sv_t
        if self.R is not None and len(sv):
            fv = self.vfine_t[sv]
            V = V.index_put((sv,), self._onto_plane(V[sv], self.R[fv], self.N[fv]))
        V = self._slave_vertices(V)
        Z = self.Zoff.index_put((self.vfine_t,), V)
        Xe = self.edge_nodes(V)
        if self.R is not None:
            Xe = self._onto_plane(Xe, self.R[self.E_ids], self.N[self.E_ids])
        Z = Z.index_put((self.E_ids,), Xe)
        if self.per is not None:
            Z = self._rot_rows(Z, rows=self.level <= 1)
        if self.R is not None and len(self.bf_rows):
            Yf = _SpMM.apply(self.Mf_np, self.MfT_np, Z)
            r = self.bf_rows
            corr = -self.N[r] * (self.N[r] * (Yf - self.R[r])).sum(-1, keepdim=True)
            Z = Z.index_put((r,), Z[r] + corr)
        if self.per is not None:
            Z = self._rot_rows(Z, rows=self.level == 2)
        Y = _SpMM.apply(self.M_np, self.MT_np, Z)
        return self._rot_rows(Y) if self.per is not None else Y

    def reproject(self, reset_vertices: bool = True, rows=None):
        """Closest points R and normals N on the surfaces for the current dofs, stage by stage (vertices,
        edge nodes, face nodes: a face is the Coons patch of its already projected edges). With
        reset_vertices the surface vertices' dofs are set onto their projection.
        rows (bool mask over the fine nodes, local mode): only these nodes get a new projection, all
        others keep their R, N (their fill stays bit-identical)."""
        n = len(self.P0)
        R = torch.zeros(n, 3, dtype=DT)
        N = torch.zeros(n, 3, dtype=DT)
        keep = None
        if rows is not None and self.R is not None:
            keep = torch.as_tensor(~np.asarray(rows, bool))
            R[keep], N[keep] = self.R[keep], self.N[keep]
        self.R, self.N = R, N                            # N = 0: no constraint while building
        with torch.no_grad():
            for st in (0, 1, 2, 3):
                if st == 3:
                    self.Y_r = self.fill()                 # the re-projected state (drift reference)
                    self.project_quads(self.Y_r)
                    self.project_samples(self.Y_r)
                    continue
                Y = self.fill().numpy()
                sel = np.flatnonzero(self.pstage == st)
                if keep is not None:
                    sel = sel[~keep.numpy()[sel]]
                if not len(sel):
                    continue
                Rn, Nn = R.numpy(), N.numpy()
                for ti in np.unique(self.ptag[sel]):
                    ii = sel[self.ptag[sel] == ti]
                    q, nrm, _ = self.surf[self.tag_list[ti]].project(Y[ii])
                    Rn[ii] = q
                    Nn[ii] = nrm
                if st == 0 and reset_vertices and len(self.sv_t):
                    # vertex dofs onto the surface: V = R exactly
                    sv = self.sv_t
                    if keep is not None:
                        sv = sv[~keep[self.vfine_t[sv]]]
                    fv = self.vfine[sv.numpy()]
                    slot = torch.as_tensor([self.slot_of_free[int(v)] for v in sv.tolist()], dtype=torch.long)
                    if len(fv):
                        self.xv[slot] = (torch.as_tensor(Rn[fv]) - self.V0[sv]) / self.hv[sv, None]
        if self.per is not None:
            R[self.per["na"]] = R[self.per["nb"]] @ self.per["Rt"]
            N[self.per["na"]] = N[self.per["nb"]] @ self.per["Rt"]
        return R

    def freeze_projection(self):
        """Local mode start: every boundary node held exactly where the current fill puts it (R = Y,
        N = 0, so the fill is unchanged bit by bit); ``reproject(rows=...)`` later projects only the
        nodes a local solve moves."""
        n = len(self.P0)
        self.R, self.N = None, None
        with torch.no_grad():
            Y = self.fill()
        self.R, self.N = Y.clone(), torch.zeros(n, 3, dtype=DT)
        self.Y_r = Y.clone()
        self.project_quads(Y)
        self.project_samples(Y)

    # ---------------------------------------------------------- locality (sparse structure of the fill)
    def _pattern(self):
        if getattr(self, "_Mpat", None) is None:
            import scipy.sparse as sp
            P = self.M_np.copy()
            P.data = np.ones_like(P.data)
            self._Mpat = P.tocsr()
            F = self.Mf_np.copy()
            F.data = np.ones_like(F.data)
            self._Mfpat = F.tocsr()
            self._bf_pos = -np.ones(len(self.P0), np.int64)
            self._bf_pos[self.bf_rows.numpy()] = np.arange(len(self.bf_rows))
            ne = -np.ones(len(self.P0), np.int64)
            for k, e in enumerate(self.edges):
                ne[e["ids"][1:-1]] = k
            self._node_edge = ne
            nc = len(self.H)
            self._Hpat = sp.csr_matrix((np.ones(self.H.size), (np.repeat(np.arange(nc), 8), self.H.ravel())),
                                       shape=(nc, len(self.P0)))
            self._sheet_edges = [np.asarray(s["edges"], np.int64) for s in self.sheets]
        return self._Mpat

    def sources_of_cells(self, cells, ring: int = 0):
        """Block vertices and edges whose positions enter the fill of the given fine cells (through the
        sparse operator M: cell nodes -> the vertex / edge nodes of their rows, plus the border of a
        projected boundary face), grown by `ring` rings (edges at the vertices and their far ends).
        Returns (vertices, edges) as sorted arrays (all kinds; filter with ``free_dofs``)."""
        Mp = self._pattern()
        nodes = np.unique(self.H[np.asarray(cells, np.int64)].ravel())
        cols = np.unique(Mp[nodes].indices)
        if self.per is not None:
            cols = np.unique(np.r_[cols, self.a2b[cols][self.a2b[cols] >= 0]])
        bp = self._bf_pos[cols]
        if (bp >= 0).any():
            cols = np.unique(np.r_[cols, self._Mfpat[bp[bp >= 0]].indices])
        if self.per is not None:
            cols = np.unique(np.r_[cols, self.a2b[cols][self.a2b[cols] >= 0]])
        lv = self.level[cols]
        verts = {self.vid[int(c)] for c in cols[lv == 0]}
        edges = set(np.unique(self._node_edge[cols[lv == 1]]).tolist()) - {-1}
        for k in list(edges):
            verts |= {int(self.edge_v[k, 0]), int(self.edge_v[k, 1])}
        for _ in range(int(ring)):
            va = np.fromiter(verts, np.int64)
            inc = np.flatnonzero(np.isin(self.edge_v[:, 0], va) | np.isin(self.edge_v[:, 1], va))
            edges |= set(inc.tolist())
            verts |= set(self.edge_v[inc].ravel().tolist())
        return np.array(sorted(verts), np.int64), np.array(sorted(edges), np.int64)

    def free_dofs(self, verts, edges, which=("vertices", "edges")):
        """The movable subset: (vertices with dofs, edges with free bends, sheets of the edges if grading)."""
        if self.per is not None:
            verts = np.unique(np.r_[np.asarray(verts, np.int64), [self.slave_v[int(x)] for x in verts if int(x) in self.slave_v]]).astype(np.int64)
            edges = np.unique(np.r_[np.asarray(edges, np.int64), [self.slave_e[int(x)][0] for x in edges if int(x) in self.slave_e]]).astype(np.int64)
        v = np.intersect1d(verts, np.r_[self.free_v, self.curve_v]) if "vertices" in which else np.zeros(0, np.int64)
        e = np.intersect1d(edges, self.free_e) if "edges" in which else np.zeros(0, np.int64)
        s = np.unique(self.edge_sheet[edges]) if ("grading" in which and len(edges)) else np.zeros(0, np.int64)
        return v.astype(np.int64), e.astype(np.int64), s.astype(np.int64)

    def affected_nodes(self, verts, edges, sheets=()):
        """Bool mask of the fine nodes whose fill depends on the dofs of the given vertices, edges and
        sheets (structural: the sparsity of M, nothing else changes bit by bit)."""
        Mp = self._pattern()
        n = len(self.P0)
        z = np.zeros(n)
        verts = np.asarray(verts, np.int64)
        z[self.vfine[verts]] = 1
        ek = set(np.asarray(edges, np.int64).tolist())
        if len(verts):
            ek |= set(np.flatnonzero(np.isin(self.edge_v[:, 0], verts) | np.isin(self.edge_v[:, 1], verts)).tolist())
        for s in sheets:
            ek |= set(self._sheet_edges[int(s)].tolist())
        if self.per is not None:
            for v in list(verts):
                if int(v) in self.master_v:
                    w = self.master_v[int(v)]
                    ek |= set(np.flatnonzero((self.edge_v[:, 0] == w) | (self.edge_v[:, 1] == w)).tolist())
        for k in ek:
            z[self.edges[k]["ids"][1:-1]] = 1
        z = self._pclose(z)
        if len(self.bf_rows):
            zf = self._Mfpat @ z
            z[self.bf_rows.numpy()[zf > 0]] = 1
        z = self._pclose(z)
        y = ((Mp @ z > 0) | (z > 0)).astype(float)
        return self._pclose(y) > 0

    def cells_of_nodes(self, mask):
        self._pattern()
        return np.flatnonzero(self._Hpat @ np.asarray(mask, float) > 0)

    def dof_masks(self, params, verts, edges, sheets):
        """Flat indices (into torch.cat of `params`) of the dofs of the given vertices, edges, sheets."""
        out, o = [], 0
        vs, es, ss = set(np.asarray(verts).tolist()), set(np.asarray(edges).tolist()), set(np.asarray(sheets).tolist())
        for x in params:
            if x is self.xv:
                m = np.isin(self.free_v, list(vs))[:, None].repeat(3, 1)
            elif x is self.xs:
                m = np.isin(self.curve_v, list(vs))
            elif x is self.xe:
                m = np.isin(self.free_e, list(es))[:, None, None].repeat(2, 1).repeat(3, 2)
            elif x is self.xg:
                m = np.isin(np.arange(len(self.sheets)), list(ss))[:, None].repeat(2, 1)
            else:
                m = np.zeros(x.shape, bool)
            out.append(o + np.flatnonzero(m.ravel()))
            o += x.numel()
        return np.concatenate(out) if out else np.zeros(0, np.int64)

    def project_quads(self, Y):
        """Closest points and normals of the boundary quad centres (for the chord error term)."""
        C = Y.detach()[self.bquads].mean(1).numpy()
        R, N = np.empty_like(C), np.empty_like(C)
        for ti in np.unique(self.bquad_tag):
            ii = np.flatnonzero(self.bquad_tag == ti)
            R[ii], N[ii], _ = self.surf[self.tag_list[ti]].project(C[ii])
        self.Rq, self.Nq = torch.as_tensor(R), torch.as_tensor(N)

    def project_samples(self, Y):
        """Nearest point on the mesh boundary (triangles of the same tag) of every surface sample: stores
        the triangle's node ids and barycentric weights; returns the distances."""
        from hexdp.core.geometry import TriSurface
        Yn = np.asarray(Y.detach().numpy() if torch.is_tensor(Y) else Y)
        ids = np.zeros((len(self.samp), 3), np.int64)
        w = np.zeros((len(self.samp), 3))
        d = np.zeros(len(self.samp))
        nrm = np.zeros((len(self.samp), 3))
        for ti in np.unique(self.samp_tag):
            si = np.flatnonzero(self.samp_tag == ti)
            tri = self.btri[self.btri_tag == ti]
            if not len(tri):
                continue
            A, B, C = Yn[tri[:, 0]], Yn[tri[:, 1]], Yn[tri[:, 2]]
            ts = TriSurface(A, B, C, k=8)
            R, dd, j = ts.project(self.samp[si], return_index=True)
            # barycentric weights of the closest point
            v0, v1, v2 = B[j] - A[j], C[j] - A[j], R - A[j]
            d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
            d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
            den = np.where(np.abs(d00 * d11 - d01 * d01) > 1e-300, d00 * d11 - d01 * d01, 1e-300)
            b1 = (d11 * d20 - d01 * d21) / den
            b2 = (d00 * d21 - d01 * d20) / den
            ids[si], w[si], d[si] = tri[j], np.stack([1 - b1 - b2, b1, b2], 1), dd
            # direction of the distance (sample - closest point), or the triangle normal on the surface
            dv = self.samp[si] - R
            nt = np.cross(v0, v1)
            nt /= np.maximum(np.linalg.norm(nt, axis=1, keepdims=True), 1e-300)
            ln = np.linalg.norm(dv, axis=1, keepdims=True)
            nrm[si] = np.where(ln > 1e-12 * self.scale, dv / np.maximum(ln, 1e-300), nt)
        self.samp_ids, self.samp_w = torch.as_tensor(ids), torch.as_tensor(w, dtype=DT)
        self.samp_n = torch.as_tensor(nrm, dtype=DT)
        return torch.as_tensor(d, dtype=DT)

    def sample_error(self, Y):
        """Distance of every surface sample from the mesh boundary, linearised about the last projection:
        the component along the frozen distance direction (sliding of the mesh along itself is free)."""
        Q = (self.samp_w[..., None] * Y[self.samp_ids]).sum(1)
        return ((self.samp_t - Q) * self.samp_n).sum(-1).abs()

    def chord_error(self, Y, exact=False):
        """Distance of every boundary quad centre from its surface: exact (projection) or linearised about
        the last ``project_quads`` (differentiable)."""
        if exact:
            C = Y.detach()[self.bquads].mean(1).numpy()
            d = np.empty(len(C))
            for ti in np.unique(self.bquad_tag):
                ii = np.flatnonzero(self.bquad_tag == ti)
                d[ii] = self.surf[self.tag_list[ti]].project(C[ii])[2]
            return torch.as_tensor(d)
        C = Y[self.bquads].mean(1)
        return (self.Nq * (C - self.Rq)).sum(-1).abs()

    def cells(self, Y):
        return Y[self.Ht]

    # ---------------------------------------------------------- output
    def edge_polylines(self, Y):
        Yn = Y.detach().numpy()
        out = {}
        for e in self.edges:
            a, b = self.vid[int(e["ids"][0])], self.vid[int(e["ids"][-1])]
            P = Yn[e["ids"]]
            out[frozenset((a, b))] = P if a < b else P[::-1]
        return out

    def to_structure(self, Y):
        """A copy of the input structure with the new fine nodes, block vertices and edge curves."""
        import copy
        bs = copy.copy(self.bs)
        Yn = Y.detach().numpy().copy()
        bs.fine_points = Yn
        bs.points = Yn[self.vfine].copy()
        bs.grids = [G.copy() for G in self.grids]
        bs.edge_curves = self.edge_polylines(Y)
        bs.meta = dict(self.bs.meta)
        return bs
