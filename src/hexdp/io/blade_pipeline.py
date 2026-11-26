"""Block structures of the blade_pipeline (blade insertion into the AlgoHex core, B1-B7) for block_opt.

The pipeline's fine mesh (``mesh_b5.py --ring`` -> ``mesh.vtk`` / ``blade/mesh_b6.vtk``: hexahedra with a
``block_id`` per cell, boundary quads with ``patch`` = index into ``PATCHES``) carries everything block_opt
needs: the structured grid of every block (recovered by ``read_blocks_vtk``), hence the block corners, the
edge polylines with the pipeline's divisions and grading (BL clustering at hub / shroud / blade) and the
patch of every boundary block face. ``read_mesh`` turns it into a BlockStructure with ``face_info`` (role +
surface tag, ``meta['surface_names']``) and the periodic face pair as an ``Interface`` (kind 'periodic',
transform detected later from the geometry); ``write_mesh`` writes a block structure with fine grids in the
same layout, so the pipeline's export_foam / checkMesh run on it unchanged.

Surface tags follow the dataset label scheme of the README of the blade insertion
(1 inlet, 2 outlet, 3 periodic_a, 4 periodic_b, 7 blade, 8 hub, 9 shroud). Nothing downstream depends on
the numbers: block_opt works on the names / roles.
"""

from __future__ import annotations

import numpy as np

from hexdp.core.blockstructure import FACE_CORNERS, FaceInfo, Interface
from hexdp.core.geometry import PatchRole

# mesh_b5.PATCHES order (the 'patch' cell field of the quads)
PATCHES = ("hub", "shroud", "blade", "inlet", "outlet", "periodic_b", "periodic_a")
FOAM_NAMES = {"hub": "RU_HUB", "shroud": "RU_SHROUD", "blade": "RU_BLADE", "inlet": "RU_INLET",
              "outlet": "RU_OUTLET", "periodic_b": "RU_PERIOPS", "periodic_a": "RU_PERIOSS"}
TAGS = {"inlet": 1, "outlet": 2, "periodic_a": 3, "periodic_b": 4, "blade": 7, "hub": 8, "shroud": 9}
ROLES = {"hub": PatchRole.WALL, "shroud": PatchRole.WALL, "blade": PatchRole.WALL, "inlet": PatchRole.INLET,
         "outlet": PatchRole.OUTLET, "periodic_a": PatchRole.PERIODIC, "periodic_b": PatchRole.PERIODIC}


def read_mesh(path, n_core: int | None = None):
    """mesh.vtk of the pipeline -> BlockStructure with fine grids, face_info and the periodic interface.
    meta: 'surface_names' {tag: name}, 'n_core_blocks' if given."""
    import meshio

    from hexdp.io.blocks_vtk import from_grids, structured_grids

    m = meshio.read(str(path))
    P = np.asarray(m.points, float)
    hi = [i for i, c in enumerate(m.cells) if c.type == "hexahedron"][0]
    qi = [i for i, c in enumerate(m.cells) if c.type == "quad"][0]
    H = m.cells[hi].data.astype(np.int64)
    Q = m.cells[qi].data.astype(np.int64)
    bid = np.asarray(m.cell_data["block_id"][hi]).astype(int)
    pid = np.asarray(m.cell_data["patch"][qi]).astype(int)
    grids, ids = structured_grids(P, H, bid)
    bs = from_grids(P, grids)
    # patch of every boundary block face: by the patch of its fine quads (all must agree)
    qkey = {frozenset(q): int(p) for q, p in zip(Q.tolist(), pid.tolist())}
    faces = bs.faces()
    groups: dict[str, list] = {}
    for key, users in faces.items():
        if len(users) != 1:
            continue
        b, ax, sd = users[0]
        G = bs.grids[b]
        sl = [slice(None)] * 3
        sl[ax] = -1 if sd else 0
        F = G[tuple(sl)]
        pq = {qkey.get(frozenset((int(F[i, j]), int(F[i + 1, j]), int(F[i + 1, j + 1]), int(F[i, j + 1]))), -1)
              for i in range(F.shape[0] - 1) for j in range(F.shape[1] - 1)}
        if len(pq) != 1 or -1 in pq:
            raise ValueError(f"block {b} face {(ax, sd)}: patches {sorted(pq)} (expected exactly one)")
        name = PATCHES[pq.pop()]
        bs.face_info[key] = FaceInfo(ROLES[name], TAGS[name])
        groups.setdefault(name, []).append(key)
    bs.meta["surface_names"] = {TAGS[n]: n for n in groups}
    if "periodic_a" in groups and "periodic_b" in groups:
        bs.interfaces.append(Interface("periodic", groups["periodic_a"], groups["periodic_b"], None))
    bs.meta["source"] = str(path)
    if n_core is not None:
        bs.meta["n_core_blocks"] = int(n_core)
    return bs


def write_mesh(path, bs, points=None):
    """The pipeline layout (hexahedra + patch quads, block_id / patch / sj / inverted), built from the
    grids and face_info of bs (so it also holds after a change of the divisions), node positions of bs
    or ``points``."""
    import meshio

    from hexdp.core.blockstructure import grid_cells, hex_corner_jacobians
    P = np.asarray(bs.fine_points if points is None else points, float)
    names = bs.meta.get("surface_names") or {}
    H, bid, Q, pid = [], [], [], []
    for b, G in enumerate(bs.grids):
        c = grid_cells(G)
        H.append(c)
        bid.append(np.full(len(c), b))
    faces = bs.faces()
    for key, users in faces.items():
        if len(users) != 1 or key not in bs.face_info:
            continue
        b, ax, sd = users[0]
        sl = [slice(None)] * 3
        sl[ax] = -1 if sd else 0
        F = bs.grids[b][tuple(sl)]
        q = np.stack([F[:-1, :-1], F[1:, :-1], F[1:, 1:], F[:-1, 1:]], -1).reshape(-1, 4)
        Q.append(q)
        pid.append(np.full(len(q), PATCHES.index(names[bs.face_info[key].surface])))
    H, bid, Q, pid = np.vstack(H), np.concatenate(bid), np.vstack(Q), np.concatenate(pid)
    sj = hex_corner_jacobians(P[H]).min(1)
    hk = {}
    for ci, h in enumerate(H[:, [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]]
                           .reshape(-1, 4).tolist()):
        hk.setdefault(frozenset(h), ci // 6)
    qc = np.array([hk[frozenset(q)] for q in Q.tolist()])
    inv = (sj <= 0).astype(float)
    meshio.write(str(path), meshio.Mesh(P, [("hexahedron", H), ("quad", Q)],
                                        cell_data={"block_id": [bid, bid[qc]], "sj": [sj, sj[qc]],
                                                   "inverted": [inv, inv[qc]],
                                                   "patch": [np.full(len(H), -1), pid]}))


def face_grid_nodes(bs, key):
    """Fine node ids (p, q) of the boundary block face `key` (its only block's orientation)."""
    b, ax, sd = bs.faces()[key][0]
    sl = [slice(None)] * 3
    sl[ax] = -1 if sd else 0
    return bs.grids[b][tuple(sl)]


__all__ = ["read_mesh", "write_mesh", "PATCHES", "TAGS", "FOAM_NAMES", "FACE_CORNERS"]
