"""Reference surfaces for block_opt: what the boundary nodes slide on and the chord error is measured
against. Default (in BlockModel): the start mesh's own boundary, refined per block face. Better, when the
strategy left its exact geometry: triangulations of it per surface name.

``from_rotor_npz``: the sampled dtOO patches written by the ``dtoo_rotor`` building block (rotor.npz:
'fillet', 'blade' patch grids of one blade, 'nb' blades) for the surface named 'blade', and the analytic hub ('r_hub', 'z0', 'z1': cylinder
'hub_mantle', discs 'hub_z0' / 'hub_z1').
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from hexdp.opt.dof import grid_tris


def _rot(X, a):
    c, s = np.cos(a), np.sin(a)
    return X @ np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]).T


def from_rotor_npz(path, names: dict) -> dict:
    """{surface tag: (A, B, C)} for the tags named 'blade' (fillet + blade patches, all blades), 'hub_mantle',
    'hub_z0', 'hub_z1'."""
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
    out = {}
    if A:
        tri = tuple(np.concatenate(x) for x in (A, B, C))
        out.update({int(t): tri for t, n in names.items() if n == "blade"})
    # the hub of revolution: cylinder r_hub between z0 and z1, and the two end discs (analytic, fine)
    if all(k in z.files for k in ("r_hub", "z0", "z1")):
        R, z0, z1 = float(z["r_hub"]), float(z["z0"]), float(z["z1"])
        ph = np.linspace(0, 2 * np.pi, 361)                  # chord error R (1 - cos(pi/360)) ~ 4e-5 R
        zz = np.linspace(z0, z1, max(2, int(abs(z1 - z0) / (2 * np.pi * R / 360)) + 1))
        Ph, Zz = np.meshgrid(ph, zz, indexing="ij")
        cyl = np.stack([R * np.cos(Ph), R * np.sin(Ph), Zz], -1)
        rr = np.linspace(0, R, 21)
        Ph2, Rr = np.meshgrid(ph, rr, indexing="ij")
        for name, val in (("hub_mantle", cyl), ("hub_z0", np.stack([Rr * np.cos(Ph2), Rr * np.sin(Ph2), np.full_like(Rr, z0)], -1)),
                          ("hub_z1", np.stack([Rr * np.cos(Ph2), Rr * np.sin(Ph2), np.full_like(Rr, z1)], -1))):
            out.update({int(t): grid_tris(val) for t, n in names.items() if n == name})
    return out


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
