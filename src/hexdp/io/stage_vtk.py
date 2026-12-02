"""Small VTKs of intermediate states, for a step-by-step view of a workflow (ParaView: open the files of a run's
``stages/`` folder in their numbered order).

``write_coarse_vtk``: the blocks as coarse hexes (cell data ``block``) plus their edges as line segments (``block`` =
-1), the edges curved where the structure knows their shape (``edge_curves``, or the fine grid lines along the
edge when the blocks are filled). A few KB to a few hundred KB, independent of the fine resolution.

``write_quads_vtk``: a 2D layout (quads in 3D or 2D coordinates), e.g. the block layout of one section or layer.
"""

from __future__ import annotations

import numpy as np

from hexdp.core.blockstructure import HEX_EDGES, OFF, BlockStructure

# the grid line of block edge (a, b) in the block's fine grid G: index of the corner -> slice along one axis
_CORNER_IDX = {n: tuple(int(x) for x in o) for n, o in enumerate(OFF)}


def _edge_from_grid(G, a, b):
    ia, ib = _CORNER_IDX[a], _CORNER_IDX[b]
    idx = tuple(slice(None) if ia[d] != ib[d] else (0 if ia[d] == 0 else -1) for d in range(3))
    line = G[idx]
    ax = next(d for d in range(3) if ia[d] != ib[d])
    return line if ia[ax] == 0 else line[::-1]


def coarse_edges(bs: BlockStructure) -> list[np.ndarray]:
    """One polyline (k, 3) per block edge: curved where known, else the straight segment."""
    out, seen = [], set()
    for b, c8 in enumerate(bs.blocks):
        for a, e in HEX_EDGES:
            key = frozenset((int(c8[a]), int(c8[e])))
            if key in seen:
                continue
            seen.add(key)
            P = None
            if key in bs.edge_curves:
                P = np.asarray(bs.edge_curves[key], float)
            elif bs.grids and bs.fine_points is not None and b < len(bs.grids):
                P = np.asarray(bs.fine_points)[_edge_from_grid(bs.grids[b], a, e)]
            if P is None or len(P) < 2:
                P = np.asarray(bs.points)[[int(c8[a]), int(c8[e])]]
            out.append(P)
    return out


def _write(path, points, cells, types, data, title):
    with open(path, "w") as f:
        f.write(f"# vtk DataFile Version 2.0\n{title}\nASCII\nDATASET UNSTRUCTURED_GRID\n")
        f.write(f"POINTS {len(points)} double\n")
        np.savetxt(f, np.asarray(points, float).reshape(-1, 3), fmt="%.9g")
        f.write(f"CELLS {len(cells)} {sum(1 + len(c) for c in cells)}\n")
        for c in cells:
            f.write(f"{len(c)} " + " ".join(str(int(v)) for v in c) + "\n")
        f.write(f"CELL_TYPES {len(cells)}\n" + "".join(f"{t}\n" for t in types))
        f.write(f"CELL_DATA {len(cells)}\nSCALARS block int 1\nLOOKUP_TABLE default\n")
        f.write("".join(f"{int(d)}\n" for d in data))


def write_coarse_vtk(bs: BlockStructure, path, title: str = "hexdp coarse blocks") -> None:
    """Coarse hexes (VTK_HEXAHEDRON, cell data block id) + block edges (VTK_LINE segments, block -1)."""
    P = [np.asarray(bs.points, float)]
    n = len(P[0])
    cells = [list(map(int, c)) for c in bs.blocks]
    types = [12] * len(cells)
    data = list(range(len(cells)))
    for E in coarse_edges(bs):                  # each edge as line segments (VTK_LINE: also readable by meshio)
        cells += [[n + i, n + i + 1] for i in range(len(E) - 1)]
        types += [3] * (len(E) - 1)
        data += [-1] * (len(E) - 1)
        P.append(E)
        n += len(E)
    _write(path, np.vstack(P), cells, types, data, title)


def write_quads_vtk(points, quads, path, block=None, title: str = "hexdp 2D layout") -> None:
    """Quads (VTK_QUAD) with cell data block (default: the quad index); 2D points get z = 0."""
    X = np.asarray(points, float)
    if X.shape[1] == 2:
        X = np.c_[X, np.zeros(len(X))]
    Q = [list(map(int, q)) for q in quads]
    _write(path, X, Q, [9] * len(Q), list(range(len(Q))) if block is None else list(block), title)
