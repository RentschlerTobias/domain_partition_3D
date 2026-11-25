"""Reference surfaces for block_opt: what the boundary nodes slide on and the chord error is measured
against. Default (in BlockModel): the start mesh's own boundary, refined per block face. Better, when the
strategy left its exact geometry: triangulations of it per surface name.

``from_rotor_npz``: the sampled dtOO patches written by the ``dtoo_rotor`` building block (rotor.npz:
'fillet', 'blade' patch grids of one blade, 'nb' blades) for the surface named 'blade'; the hub surfaces
of revolution are left to the default (the start mesh resolves a cylinder / plane to rounding).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from hexdp.opt.dof import grid_tris


def _rot(X, a):
    c, s = np.cos(a), np.sin(a)
    return X @ np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]).T


def from_rotor_npz(path, names: dict) -> dict:
    """{surface tag: (A, B, C)} for the tags whose name is 'blade' (fillet + blade patches, all blades)."""
    z = np.load(path)
    nb = int(z["nb"])
    A, B, C = [], [], []
    for key in ("fillet", "blade"):
        if key not in z.files:
            continue
        for P in np.asarray(z[key]):
            for k in range(nb):
                a, b, c = grid_tris(_rot(P, 2 * np.pi * k / nb))
                A.append(a)
                B.append(b)
                C.append(c)
    if not A:
        return {}
    tri = tuple(np.concatenate(x) for x in (A, B, C))
    return {int(t): tri for t, n in names.items() if n == "blade"}


def auto(bs, workspace=None) -> tuple[dict, str]:
    """Reference surfaces found for bs: the dtoo_rotor sampling in the workspace if there is one.
    Returns ({tag: (A, B, C)}, description)."""
    names = bs.meta.get("surface_names") or {}
    for d in [workspace, *(Path(bs.meta[k]).parent for k in ("source",) if bs.meta.get(k))]:
        if d is None:
            continue
        f = Path(d) / "rotor.npz"
        if f.exists() and names:
            tris = from_rotor_npz(f, names)
            if tris:
                return tris, f"dtoo_rotor patches {f} for tags {sorted(tris)}"
    return {}, "start boundary (refined)"
