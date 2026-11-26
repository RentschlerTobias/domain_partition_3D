"""Optional post-step of a composite blocking: local untangling of the fine mesh of the composed block structure.

Only nodes that are neither on the domain boundary nor block corners may move (the CAD surfaces and the coarse block
vertices stay exactly where they are, so the Hausdorff distance to the surface and the block topology do not change);
the interface and interior nodes around inverted cells are moved by the one-sided barrier smoothing of
``hexdp.core.clean_blocks.untangle`` (rings of vertices around the inverted cells, widened when a sweep stops helping).
"""

from __future__ import annotations

import numpy as np

from hexdp.core.blockstructure import grid_cells


def untangle_structure(bs, rounds: int = 5, rings: int = 1, verbose: bool = False) -> dict:
    """Untangle ``bs`` in place (fine_points). Returns {'inverted': (before, after), 'min_sj': (before, after)}."""
    from hexdp.core.clean_blocks import scaled_jacobians, untangle_until_stuck
    if not bs.grids:
        return {}
    P = np.asarray(bs.fine_points, float).copy()
    H = np.vstack([grid_cells(G) for G in bs.grids])
    sj0 = scaled_jacobians(P, H)
    out = {"inverted": [int((sj0 <= 0).sum()), None], "min_sj": [float(sj0.min()), None]}
    if out["inverted"][0] == 0:
        out["inverted"][1], out["min_sj"][1] = 0, out["min_sj"][0]
        return out
    # face -> hexes: boundary faces (one user) freeze their nodes; block corners are frozen by single-node entries
    f2h = {}
    for i, c in enumerate(H):
        for q in ((0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (3, 2, 6, 7), (0, 3, 7, 4), (1, 2, 6, 5)):
            f2h.setdefault(tuple(sorted(int(c[k]) for k in q)), []).append(i)
    for G in bs.grids:
        for i in (0, -1):
            for j in (0, -1):
                for k in (0, -1):
                    f2h[(int(G[i, j, k]),)] = [0]
    P, _ = untangle_until_stuck(P, H, f2h, None, rounds=rounds, rings=rings, verbose=verbose)
    sj1 = scaled_jacobians(P, H)
    out["inverted"][1], out["min_sj"][1] = int((sj1 <= 0).sum()), float(sj1.min())
    if (out["inverted"][1], -out["min_sj"][1]) <= (out["inverted"][0], -out["min_sj"][0]):   # never accept worse
        bs.fine_points = P
    else:
        out["inverted"][1], out["min_sj"][1] = out["inverted"][0], out["min_sj"][0]
    return out
