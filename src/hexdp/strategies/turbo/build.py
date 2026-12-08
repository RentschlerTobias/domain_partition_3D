"""3D passage block structure: blade-to-blade layer meshes stacked from hub to shroud.

Every layer s_k (hub s = 0 ... shroud s = 1, clustered at both walls for the hub/shroud boundary layers) gets the
same 2D block layout (``layout2d``), so the 3D blocks are the 2D blocks times one block layer in span: the
topology is fixed by the method (o4: 4 blocks, h6: 6 blocks) and does not depend on the sample.

Node positions in 3D: blade nodes exactly on the blade carrier (face parameters along the section), periodic_a
nodes exactly on its carrier, periodic_b nodes = periodic_a nodes rotated by the pitch (conforming periodic faces
by construction), all other nodes through the meridional channel map (hub/shroud/inlet/outlet are surfaces of
revolution; hub and shroud layer nodes are additionally projected onto the CAD faces).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from hexdp.core.blockstructure import BlockStructure, FaceInfo, Interface, grid_cells, hex_corner_jacobians
from hexdp.core.geometry import PatchRole
from hexdp.strategies.turbo.layer import make_layer
from hexdp.strategies.turbo.layout2d import Counts, build_layer_mesh, quality, two_sided
from hexdp.strategies.turbo.passage import ROLES, Cad, analyse, face_grid, read_roles, identify_roles

ROLE_PATCH = {"hub": PatchRole.WALL, "shroud": PatchRole.WALL, "blade": PatchRole.WALL, "inlet": PatchRole.INLET,
              "outlet": PatchRole.OUTLET, "periodic_a": PatchRole.PERIODIC, "periodic_b": PatchRole.PERIODIC}


@dataclass
class TurboParams:
    topology: str = "c5"
    counts: Counts = field(default_factory=Counts)
    n_span: int = 24
    span_first: float = 0.01        # first cell at hub and shroud (fraction of the channel height)
    bl_first: float = 0.01          # first wall-normal cell at the blade (fraction of the j-line length)
    smooth_iters: int = 5000
    w_curv: float = 1.0
    project_walls: bool = True
    warm_start: bool = False        # warm-start each layer's Winslow from the layer below (off: drifts, see REPORT)
    c5: dict = field(default_factory=dict)   # options of the c5 layout (layout2d.build_c5), e.g. {"cut": "periodic"}


def build_passage(path, roles=None, prm: TurboParams | None = None, log=None) -> tuple[BlockStructure, dict]:
    prm = prm or TurboParams()
    t0 = time.time()
    info: dict = {"topology": prm.topology}
    with Cad(path) as cad:
        if isinstance(roles, (str, bytes)) or hasattr(roles, "__fspath__"):
            roles = read_roles(roles, cad.faces)
        notes = []
        if roles is None:
            roles, notes = identify_roles(cad)
        ps = analyse(cad, roles)
        ps.notes += notes
        if len(roles["blade"]) != 1:
            raise ValueError(f"turbo_passage: the blade must be one face (got {roles['blade']})")
        bg = face_grid(cad, ps, roles["blade"][0], nu=400)
        pg = face_grid(cad, ps, roles["periodic_a"][0], nu=200)
        if not bg.periodic:
            raise ValueError("turbo_passage: the blade face is not closed around the blade in its along parameter")
        s_lev = two_sided(prm.n_span, prm.span_first)
        s_lev[0], s_lev[-1] = 0.0, 1.0
        meshes, layers = [], []
        q2d = []
        X_prev = None
        for s in s_lev:
            L = make_layer(cad, ps, bg, pg, float(s))
            m = build_layer_mesh(L, prm.topology, prm.counts, w_curv=prm.w_curv, bl_first=prm.bl_first,
                                 smooth_iters=prm.smooth_iters, X_init=X_prev if prm.warm_start else None,
                                 c5=prm.c5)
            X_prev = m.info.get("X_raw")
            layers.append(L)
            meshes.append(m)
            q2d.append(min(quality(m).values()))
        info["t_layers_s"] = round(time.time() - t0, 2)
        N = len(meshes[0].X)
        if any(len(m.X) != N for m in meshes):
            raise RuntimeError("turbo_passage: layers have different node counts")
        a_is_up = ps.pitch < 0
        P3 = []
        for L, m in zip(layers, meshes):
            P3.append(_layer_points(cad, ps, bg, pg, L, m, a_is_up, prm.project_walls, roles))
        P = np.vstack(P3)
        info["t_points_s"] = round(time.time() - t0, 2)
        # the 2D layer meshes at hub, mid span and shroud (in 3D), for a step-by-step view; not JSON (popped)
        info["_layers"] = {name: (P3[k], meshes[k].blocks, float(s_lev[k]))
                           for name, k in (("hub", 0), ("mid", len(meshes) // 2), ("shroud", len(meshes) - 1))}
        nk = len(s_lev) - 1
        grids, names = [], []
        for name, I in meshes[0].blocks:
            G = I[:, :, None] + N * np.arange(nk + 1)[None, None, :]
            X = P[G[:2, :2, :2]]
            d = np.dot(np.cross(X[1, 0, 0] - X[0, 0, 0], X[0, 1, 0] - X[0, 0, 0]), X[0, 0, 1] - X[0, 0, 0])
            grids.append(G if d > 0 else G[::-1])
            names.append(name)
        from hexdp.io.blocks_vtk import from_grids

        bs = from_grids(P, grids)
        # boundary faces: role from the fine nodes (2D kind of the layer node, layer index)
        m0 = meshes[0]
        flags = _flags(m0, layers[0])
        lay = np.repeat(np.arange(nk + 1), N)
        node2d = np.tile(np.arange(N), nk + 1)
        tags = {r: (roles[r][0] if roles.get(r) else None) for r in ROLES}
        faces_role: dict[str, list] = {r: [] for r in ROLES}
        for key, users in bs.faces().items():
            if len(users) != 1:
                continue
            b, ax, sd = users[0]
            G = bs.grids[b]
            idx = [slice(None)] * 3
            idx[ax] = -1 if sd else 0
            F = G[tuple(idx)].ravel()
            role = _face_role(F, lay, node2d, nk, flags, a_is_up)
            faces_role[role].append(key)
            bs.face_info[key] = FaceInfo(ROLE_PATCH[role], tags[role])
        bs.meta["surface_names"] = {tags[r]: r for r in ROLES if tags[r] is not None}
        bs.meta["block_names"] = names
        bs.interfaces.append(Interface("periodic", faces_role["periodic_a"], faces_role["periodic_b"],
                                       {"rotation_axis": ps.axis.tolist(), "axis_point": ps.point.tolist(),
                                        "angle_deg": float(np.degrees(ps.pitch))}))
        info.update(
            blocks=bs.n_blocks, pitch_deg=float(np.degrees(ps.pitch)), rotation_rms=ps.rot_rms, wall_dev=ps.wall_dev,
            notes=ps.notes, roles={r: roles[r] for r in ROLES}, n_layers=len(s_lev), min_sj_2d=float(min(q2d)),
            min_sj_2d_layer=int(np.argmin(q2d)), cells=int(sum(np.prod(np.array(G.shape) - 1) for G in grids)),
            counts=vars(prm.counts), faces_per_role={r: len(v) for r, v in faces_role.items()},
            periodic_match=_periodic_match(bs, faces_role, ps))
        info["t_total_s"] = round(time.time() - t0, 2)
        bs.meta["turbo"] = info
        bs._passage = ps            # for the evaluation (not serialised)
        bs._roles = roles
        return bs, info


def _flags(m, L):
    X = m.X
    scale = max(np.ptp(X, axis=0).max(), 1e-300)
    tol = 1e-9 * scale
    P = abs(L.pitch)
    a_is_up = L.pitch < 0
    th_up = L.theta_a(X[:, 0]) + (0.0 if a_is_up else L.pitch)
    return {"blade": m.kind == 1,
            "up": np.abs(X[:, 1] - th_up) < tol, "low": np.abs(X[:, 1] - (th_up - P)) < tol,
            "inlet": np.abs(X[:, 0]) < tol, "outlet": np.abs(X[:, 0] - L.mu_out) < tol}


def _face_role(F, lay, node2d, nk, flags, a_is_up):
    ls = lay[F]
    if (ls == 0).all():
        return "hub"
    if (ls == nk).all():
        return "shroud"
    n = node2d[F]
    for key, role in (("blade", "blade"), ("inlet", "inlet"), ("outlet", "outlet")):
        if flags[key][n].all():
            return role
    if flags["up"][n].all():
        return "periodic_a" if a_is_up else "periodic_b"
    if flags["low"][n].all():
        return "periodic_b" if a_is_up else "periodic_a"
    raise RuntimeError("turbo_passage: a boundary face has no role")


def _layer_points(cad, ps, bg, pg, L, m, a_is_up, project, roles):
    from hexdp.strategies.turbo.passage import _uv

    X = m.X
    fl = _flags(m, L)
    mu, th = X[:, 0], X[:, 1]
    out = ps.point_at(L.t(mu), np.full(len(mu), L.s), th)
    # blade: exact on the carrier via the loop's face parameters
    loop = m.info["loop"]
    bi = np.where(fl["blade"])[0]
    _, uv = loop.at(m.blade_a[bi])
    if L.s in (0.0, 1.0) and np.isnan(L.blade_uv[:, 0]).all():   # wall_edge layer: on the CAD edge blade | wall
        w = roles["hub" if L.s == 0.0 else "shroud"][0]
        cs = [c for f in roles["blade"] for c in cad.face_curves[f] if c in cad.face_curves[w]]
        Y = uv[:, 2:5]
        best = None
        for c in cs:
            Z = cad.closest_curve(c, Y)
            best = Z if best is None else np.where((np.linalg.norm(Z - Y, axis=1) <
                                                    np.linalg.norm(best - Y, axis=1))[:, None], Z, best)
        out[bi] = best
    else:
        if bg.periodic:
            u0, per = bg.U[0], bg.U[-1] - bg.U[0]
            uv[:, 0] = u0 + np.mod(uv[:, 0] - u0, per)
        out[bi] = cad.face_value(bg.face, _uv(bg, uv[:, 0], uv[:, 1]))
    # periodic_a exact, periodic_b its rotated image
    a_ids = np.where(fl["up"] if a_is_up else fl["low"])[0]
    b_ids = np.where(fl["low"] if a_is_up else fl["up"])[0]
    u = np.interp(mu[a_ids], L.pa[:, 0], L.pa_uv[:, 0])
    v = np.interp(mu[a_ids], L.pa[:, 0], L.pa_uv[:, 1])
    out[a_ids] = cad.face_value(pg.face, _uv(pg, u, v))
    # partner of each b node: the a node at the same mu
    from scipy.spatial import cKDTree
    d, j = cKDTree(np.c_[mu[a_ids]]).query(np.c_[mu[b_ids]])
    out[b_ids] = ps.rotate(out[a_ids[j]])
    if project and L.s in (0.0, 1.0):
        w = "hub" if L.s == 0.0 else "shroud"
        inner = np.where(~(fl["blade"] | fl["up"] | fl["low"] | fl["inlet"] | fl["outlet"]))[0]
        out[inner] = cad.closest(roles[w][0], out[inner])
    return out


def _periodic_match(bs, faces_role, ps):
    """Max distance between the periodic_a fine nodes rotated by the pitch and the nearest periodic_b node."""
    from scipy.spatial import cKDTree

    def nodes(keys):
        ids = set()
        faces = bs.faces()
        for k in keys:
            b, ax, sd = faces[k][0]
            G = bs.grids[b]
            idx = [slice(None)] * 3
            idx[ax] = -1 if sd else 0
            ids.update(G[tuple(idx)].ravel().tolist())
        return np.array(sorted(ids))
    A, B = nodes(faces_role["periodic_a"]), nodes(faces_role["periodic_b"])
    if not len(A) or not len(B):
        return None
    RA = ps.rotate(bs.fine_points[A])
    d = cKDTree(bs.fine_points[B]).query(RA)[0]
    return {"nodes_a": int(len(A)), "nodes_b": int(len(B)), "max_dist": float(d.max())}


def fine_quality(bs: BlockStructure) -> dict:
    """Min scaled Jacobian and inverted cell count over all fine cells."""
    js, inv, n = [], 0, 0
    for G in bs.grids:
        J = hex_corner_jacobians(bs.fine_points[grid_cells(G)]).min(1)
        js.append(J.min())
        inv += int((J <= 0).sum())
        n += len(J)
    return {"min_sj": float(min(js)), "inverted": inv, "cells": n, "min_sj_per_block": [float(x) for x in js]}


def boundary_nodes_by_role(bs: BlockStructure) -> dict[str, np.ndarray]:
    """Fine node ids on the boundary faces of each role (from face_info + meta surface_names)."""
    names = bs.meta.get("surface_names", {})
    faces = bs.faces()
    out: dict[str, set] = {}
    for key, fi in bs.face_info.items():
        role = names.get(fi.surface, names.get(str(fi.surface)))
        b, ax, sd = faces[key][0]
        G = bs.grids[b]
        idx = [slice(None)] * 3
        idx[ax] = -1 if sd else 0
        out.setdefault(role, set()).update(G[tuple(idx)].ravel().tolist())
    return {r: np.array(sorted(v)) for r, v in out.items()}


def cad_distance(bs: BlockStructure, path, mesh_size_rel=0.01) -> dict:
    """Two-sided distance between the block mesh boundary and the CAD faces, per role, relative to the bounding
    box diagonal: mesh->CAD = exact closest point of every boundary fine node on its role's CAD face(s);
    CAD->mesh = every node of a CAD face triangulation to the nearest boundary fine node of the same role
    (an upper bound of the distance to the mesh surface). ``hausdorff_rel`` is the max of both."""
    from scipy.spatial import cKDTree

    nodes = boundary_nodes_by_role(bs)
    tags = {v: int(k) for k, v in bs.meta["surface_names"].items()}
    P = bs.fine_points
    diag = float(np.linalg.norm(np.ptp(P, axis=0)))
    out = {}
    with Cad(path) as cad:
        tri = cad.mesh_faces(mesh_size_rel * diag)
        for role, ids in nodes.items():
            f = tags[role]
            Q = P[ids]
            d1 = np.linalg.norm(cad.closest(f, Q) - Q, axis=1)
            T = tri[f][0]
            d2 = _dist_to_quads(T, _role_quads(bs, role, bs.meta["surface_names"])) if len(T) else np.zeros(1)
            out[role] = {"mesh_to_cad": float(d1.max() / diag), "cad_to_mesh": float(d2.max() / diag)}
    out["hausdorff_rel"] = max(max(v["mesh_to_cad"], v["cad_to_mesh"]) for v in out.values())
    out["diag"] = diag
    return out


def _role_quads(bs, role, names):
    """(n, 4, 3) corner points of the fine boundary quads of ``role``."""
    faces = bs.faces()
    out = []
    for key, fi in bs.face_info.items():
        if names.get(fi.surface, names.get(str(fi.surface))) != role:
            continue
        b, ax, sd = faces[key][0]
        G = bs.grids[b]
        idx = [slice(None)] * 3
        idx[ax] = -1 if sd else 0
        F = bs.fine_points[G[tuple(idx)]]
        out.append(np.stack([F[:-1, :-1], F[1:, :-1], F[1:, 1:], F[:-1, 1:]], -2).reshape(-1, 4, 3))
    return np.vstack(out)


def _dist_to_quads(T, Q, k=64):
    """Distance of points T to the surface of quads Q (two triangles each), over the k quads with the nearest
    centroids."""
    from scipy.spatial import cKDTree

    from hexdp.core.geometry import closest_on_tris

    _, idx = cKDTree(Q.mean(1)).query(T, k=min(k, len(Q)))
    idx = np.atleast_2d(idx.T).T if idx.ndim == 1 else idx
    best = np.full(len(T), np.inf)
    for a, b, c in ((0, 1, 2), (0, 2, 3)):
        A, B, C = Q[idx, a], Q[idx, b], Q[idx, c]
        R = closest_on_tris(T[:, None, :], A, B, C)
        best = np.minimum(best, np.linalg.norm(R - T[:, None, :], axis=-1).min(1))
    return best
