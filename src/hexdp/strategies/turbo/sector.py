"""A bladeless periodic sector of a channel of revolution (draft tube, diffuser, annular duct): one block.

The domain is a meridional profile (hub, shroud, inlet, outlet) rotated by one pitch about the machine axis;
its faces carry the roles hub, shroud, inlet, outlet, periodic_a and periodic_b (as a blade passage without a
blade). Such a domain is a single hexahedral block, the fewest possible:

    i: inlet -> outlet       (meridional channel coordinate t)
    j: hub -> shroud         (channel coordinate s, graded towards both walls for the boundary layers)
    k: periodic_a -> periodic_b   (theta, uniform)

Node positions come from the same meridional channel map as ``turbo_passage`` (``passage.Meridional``: a
transfinite, elliptically smoothed (t, s) -> (z, r) map of the hub/shroud/inlet/outlet traces); hub and shroud
nodes are projected onto their CAD faces. periodic_b nodes are the rotated periodic_a nodes, so the periodic
faces conform exactly. The result is a ``BlockStructure`` with the same roles, ``surface_names`` and periodic
interface as a ``turbo_passage`` result, so its OpenFOAM export (``turbo.foam``) and evaluation apply unchanged.
"""

from __future__ import annotations

import numpy as np

from hexdp.core.blockstructure import FaceInfo, Interface
from hexdp.core.geometry import PatchRole
from hexdp.strategies.turbo.layout2d import two_sided
from hexdp.strategies.turbo.passage import Cad, analyse, read_roles

ROLES = ("hub", "shroud", "inlet", "outlet", "periodic_a", "periodic_b")
ROLE_PATCH = {"hub": PatchRole.WALL, "shroud": PatchRole.WALL, "inlet": PatchRole.INLET,
              "outlet": PatchRole.OUTLET, "periodic_a": PatchRole.PERIODIC, "periodic_b": PatchRole.PERIODIC}


def build_sector(path, roles, n_t=60, n_span=24, n_theta=24, span_first=0.01):
    """One-block mesh of a bladeless periodic sector. Returns (BlockStructure, info dict)."""
    from hexdp.io.blocks_vtk import from_grids

    with Cad(path) as cad:
        roles = read_roles(roles, cad.faces)
        if roles.get("blade"):
            raise ValueError("turbo_sector: the domain has a blade face; use turbo_passage")
        ps = analyse(cad, roles)
        # 1. the three parameter directions
        t = np.linspace(0.0, 1.0, n_t + 1)
        s = two_sided(n_span, span_first)
        s[0], s[-1] = 0.0, 1.0
        # theta of periodic_a at a point of its face, then the sector runs over one pitch from there
        za, ra, tha = ps.cyl(cad.face_samples(roles["periodic_a"][0], 4))
        th = float(np.median(tha)) + np.linspace(0.0, ps.pitch, n_theta + 1)
        # 2. meridional grid (t, s) -> (z, r), then rotated: node (i, j, k)
        T, S = np.meshgrid(t, s, indexing="ij")
        ZR = ps.merid.zr(T.ravel(), S.ravel()).reshape(n_t + 1, n_span + 1, 2)
        Z = np.repeat(ZR[..., 0][..., None], n_theta + 1, axis=2)
        R = np.repeat(ZR[..., 1][..., None], n_theta + 1, axis=2)
        TH = np.broadcast_to(th, Z.shape)
        X = ps.xyz(Z.ravel(), R.ravel(), TH.ravel()).reshape(n_t + 1, n_span + 1, n_theta + 1, 3)
        # 3. hub and shroud nodes exactly on the CAD faces (the traces are smoothed splines)
        for j, w in ((0, "hub"), (-1, "shroud")):
            Y = X[:, j].reshape(-1, 3)
            X[:, j] = cad.closest(roles[w][0], Y).reshape(X[:, j].shape)
        X[..., -1, :] = ps.rotate(X[..., 0, :].reshape(-1, 3)).reshape(X[..., 0, :].shape)  # periodic_b = periodic_a rotated by the pitch
        P = X.reshape(-1, 3)
        G = np.arange(len(P)).reshape(n_t + 1, n_span + 1, n_theta + 1)
        c = P[G[:2, :2, :2]]
        if np.dot(np.cross(c[1, 0, 0] - c[0, 0, 0], c[0, 1, 0] - c[0, 0, 0]), c[0, 0, 1] - c[0, 0, 0]) < 0:
            G = G[:, :, ::-1]                          # right-handed block
        bs = from_grids(P, [G])
        # 4. boundary faces: the side of the block tells the role
        flip = G[0, 0, 0] != 0
        side_role = {(0, 0): "inlet", (0, 1): "outlet", (1, 0): "hub", (1, 1): "shroud",
                     (2, 0): "periodic_b" if flip else "periodic_a", (2, 1): "periodic_a" if flip else "periodic_b"}
        tags = {r: roles[r][0] for r in ROLES}
        faces_role = {r: [] for r in ROLES}
        for key, users in bs.faces().items():
            b, ax, sd = users[0]
            role = side_role[(ax, int(sd))]
            faces_role[role].append(key)
            bs.face_info[key] = FaceInfo(ROLE_PATCH[role], tags[role])
        bs.meta["surface_names"] = {tags[r]: r for r in ROLES}
        bs.meta["block_names"] = ["sector"]
        bs.interfaces.append(Interface("periodic", faces_role["periodic_a"], faces_role["periodic_b"],
                                       {"rotation_axis": ps.axis.tolist(), "axis_point": ps.point.tolist(),
                                        "angle_deg": float(np.degrees(ps.pitch))}))
        info = {"blocks": 1, "pitch_deg": float(np.degrees(ps.pitch)), "rotation_rms": ps.rot_rms,
                "wall_dev": ps.wall_dev, "roles": {r: roles[r] for r in ROLES}, "notes": ps.notes,
                "cells": int(n_t * n_span * n_theta), "merid_quality": ps.merid.quality}
        bs.meta["turbo"] = info
        bs._passage = ps
        bs._roles = roles
        return bs, info
