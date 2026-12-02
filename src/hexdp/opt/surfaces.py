"""Reference surfaces for block_opt: what the boundary nodes slide on and the chord error is measured
against. Default (in BlockModel): the start mesh's own boundary, refined per block face. Better, when the
strategy left its exact geometry: triangulations of it per surface name.

Generic interface: a *sampler* per surface name, ``sampler() -> (A, B, C)`` triangles of the exact surface;
``from_samplers`` maps them onto the surface tags of a structure (``meta['surface_names']``), optionally
trimmed to a box around the structure. Adapters:

``blade_pipeline_samplers``: the exact geometry the blade_pipeline used (blade S(u, v) from dtOO,
machine_blade.npz; hub / shroud analytic surfaces of revolution, machine_walls.npz) for 'blade', 'hub',
'shroud'; the other surfaces (inlet / outlet / periodic: planes and the periodic surfaces) stay the refined
start boundary, whose nodes the pipeline put on them.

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


def from_cad_npz(path, names: dict) -> dict:
    """{surface tag: (A, B, C)} from a CAD face triangulation written by ``write_cad_npz`` (keys P_<tag>, T_<tag>)."""
    z = np.load(path)
    out = {}
    for t in names:
        if f"P_{int(t)}" in z.files:
            P, T = z[f"P_{int(t)}"], z[f"T_{int(t)}"]
            out[int(t)] = (P[T[:, 0]], P[T[:, 1]], P[T[:, 2]])
    return out


def write_cad_npz(cad_path, tags, path, size_rel=0.001) -> Path:
    """Triangulate the CAD faces ``tags`` (gmsh, element size size_rel x bounding box diagonal) into ``path``."""
    from hexdp.strategies.turbo.passage import Cad

    with Cad(cad_path) as cad:
        lo, hi = np.min([cad.face_samples(f, 4).min(0) for f in cad.faces], 0), \
            np.max([cad.face_samples(f, 4).max(0) for f in cad.faces], 0)
        tri = cad.mesh_faces(size_rel * float(np.linalg.norm(hi - lo)))
    arrays = {}
    for t in tags:
        if int(t) in tri:
            arrays[f"P_{int(t)}"], arrays[f"T_{int(t)}"] = tri[int(t)]
    np.savez_compressed(path, **arrays)
    return Path(path)


def grid_sampler(S):
    """sampler of a structured surface grid S (nu, nv, 3)."""
    return lambda: grid_tris(np.asarray(S, float))


def from_samplers(names: dict, samplers: dict, box=None, margin: float = 0.05) -> dict:
    """{tag: (A, B, C)} for every tag whose name has a sampler. box = (lo, hi) keeps the triangles with a
    corner inside the box grown by margin x its size (a full revolution of a hub around one passage)."""
    out = {}
    for t, n in names.items():
        if n not in samplers:
            continue
        A, B, C = samplers[n]()
        if box is not None:
            lo, hi = (np.asarray(x, float) for x in box)
            g = margin * float((hi - lo).max())
            inside = lambda X: np.all((X >= lo - g) & (X <= hi + g), axis=1)  # noqa: E731
            k = inside(A) | inside(B) | inside(C)
            A, B, C = A[k], B[k], C[k]
        out[int(t)] = (A, B, C)
    return out


def blade_pipeline_samplers(machine_dir) -> dict:
    """Samplers of the blade_pipeline's exact surfaces in machine_dir (blade/machine_scratch of a run):
    'blade' from machine_blade.npz (S), 'hub' / 'shroud' from machine_walls.npz (hub_S, shroud_S)."""
    d = Path(machine_dir)
    out = {}
    if (d / "machine_blade.npz").exists():
        out["blade"] = grid_sampler(np.load(d / "machine_blade.npz", allow_pickle=True)["S"])
    if (d / "machine_walls.npz").exists():
        W = np.load(d / "machine_walls.npz")
        for k in ("hub", "shroud"):
            if f"{k}_S" in W.files:
                out[k] = grid_sampler(W[f"{k}_S"])
    return out


def auto(bs, workspace=None) -> tuple[dict, str]:
    """Reference surfaces found for bs: the dtoo_rotor sampling in the workspace if there is one.
    Returns ({tag: (A, B, C)}, description)."""
    names = bs.meta.get("surface_names") or {}
    ref = bs.meta.get("reference_surfaces")
    if ref and names and Path(ref).exists():          # the rotor surfaces the strategy built on (composite)
        tris = from_rotor_npz(ref, names)
        if tris:
            return tris, f"rotor surfaces {ref} for tags {sorted(tris)}"
    md = bs.meta.get("machine_dir")
    if md and names:
        P = np.asarray(bs.fine_points if bs.fine_points is not None else bs.points)
        tris = from_samplers(names, blade_pipeline_samplers(md), box=(P.min(0), P.max(0)))
        if tris:
            return tris, f"blade_pipeline exact surfaces {md} for {sorted(names[t] for t in tris)}"
    for d in [workspace, *(Path(bs.meta[k]).parent for k in ("source",) if bs.meta.get(k))]:
        if d is None:
            continue
        f = Path(d) / "cad_surfaces.npz"
        if f.exists() and names:
            tris = from_cad_npz(f, names)
            if tris:
                return tris, f"CAD face triangulation {f} for tags {sorted(tris)}"
        f = Path(d) / "rotor.npz"
        if f.exists() and names:
            tris = from_rotor_npz(f, names)
            if tris:
                return tris, f"dtoo_rotor patches {f} for tags {sorted(tris)}"
    return {}, "start boundary (refined)"
