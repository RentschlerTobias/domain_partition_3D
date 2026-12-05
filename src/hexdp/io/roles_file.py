"""Roles files: which boundary role each face of a CAD geometry has.

A geometry generator (axmach, the dtOO passage stage, a CAD export) often writes the roles of the faces next to
the CAD as ``roles.json``. Every strategy that needs face roles reads it through this module, so all of them
accept the same formats and find the same default file.

Formats (face index = 0-based position in the CAD's face order = gmsh surface tag - 1):

- ``{"faces": [{"index": 0, "role": "wall", "label": "hub"}, ...]}``    (wall-face STEPs, phi_sweep)
- ``{"face_roles": ["hub", "inlet", ...]}``, optionally with ``"flow_roles"`` (generators: one label per face)
- ``["hub", "inlet", ...]``                                              (one label per face)
- ``{"hub": [0], "inlet": [1], ...}``                                    (label -> face indices)

A *label* is the generator's name for a face (hub, shroud, blade, duct, far_field, ...); ``patch_role`` maps it
onto the generic ``PatchRole`` (wall, inlet, outlet, periodic, interface, symmetry).
"""

from __future__ import annotations

import json
from pathlib import Path

from hexdp.core.geometry import PatchRole

DEFAULT_NAME = "roles.json"

_ROLE_OF_LABEL = {
    "inlet": PatchRole.INLET, "outlet": PatchRole.OUTLET,
    "periodic": PatchRole.PERIODIC, "periodic_a": PatchRole.PERIODIC, "periodic_b": PatchRole.PERIODIC,
    "interface": PatchRole.INTERFACE, "symmetry": PatchRole.SYMMETRY, "symmetry_a": PatchRole.SYMMETRY,
    "symmetry_b": PatchRole.SYMMETRY, "wall": PatchRole.WALL,
    # an open far-field boundary is no wall; the generic roles have no own value for it
    "far_field": PatchRole.UNKNOWN, "farfield": PatchRole.UNKNOWN,
}


def default_path(geo_path) -> Path | None:
    """``roles.json`` next to the geometry, or None."""
    if not geo_path:
        return None
    p = Path(geo_path).with_name(DEFAULT_NAME)
    return p if p.is_file() else None


def resolve(geo_path, given="") -> Path | None:
    """The roles file a strategy uses: the given one, else ``roles.json`` next to the geometry, else None.
    An empty value (or '.', what an empty path parameter turns into) counts as not given."""
    if given and str(given) not in ("", "."):
        p = Path(given)
        if not p.is_file():
            raise FileNotFoundError(f"roles file {p} does not exist")
        return p
    return default_path(geo_path)


def face_labels(path, n_faces: int | None = None) -> list[str]:
    """One label per face (face order), from any of the formats above."""
    d = json.loads(Path(path).read_text())
    labels: list[str]
    if isinstance(d, dict) and "faces" in d and isinstance(d["faces"], list):
        rows = d["faces"]
        if rows and isinstance(rows[0], dict):
            n = max(int(r.get("index", i)) for i, r in enumerate(rows)) + 1
            labels = ["unknown"] * n
            for i, r in enumerate(rows):
                labels[int(r.get("index", i))] = str(r.get("label") or r.get("role") or "unknown")
        else:
            labels = [str(x) for x in rows]
    elif isinstance(d, dict) and ("flow_roles" in d or "face_roles" in d):
        flow = d.get("flow_roles")
        labels = [str(x) for x in (flow if isinstance(flow, list) and flow else d.get("face_roles") or [])]
    elif isinstance(d, list):
        labels = [str(x) for x in d]
    elif isinstance(d, dict) and d and all(isinstance(v, list) for v in d.values()):
        n = max((int(i) for v in d.values() for i in v), default=-1) + 1
        labels = ["unknown"] * n
        for lab, idx in d.items():
            for i in idx:
                labels[int(i)] = str(lab)
    else:
        raise ValueError(f"roles file {path}: unknown format (keys {list(d)[:8] if isinstance(d, dict) else type(d)}); "
                         "see hexdp.io.roles_file for the accepted formats")
    if n_faces is not None and len(labels) != n_faces:
        raise ValueError(f"roles file {path} gives {len(labels)} faces, the geometry has {n_faces}")
    return labels


def patch_role(label: str) -> PatchRole:
    """Generic role of a label: inlet/outlet/periodic/interface/symmetry by name, far field unknown, every
    other label (hub, shroud, blade, duct, ring, ...) a wall."""
    return _ROLE_OF_LABEL.get(label.lower(), PatchRole.WALL)


def raw_role_names(path) -> set[str]:
    """The role values as written in a ``{"faces": [...]}`` file (phi_sweep's own vocabulary), else the labels."""
    d = json.loads(Path(path).read_text())
    if isinstance(d, dict) and isinstance(d.get("faces"), list) and d["faces"] and isinstance(d["faces"][0], dict):
        return {str(r.get("role")) for r in d["faces"]}
    return set(face_labels(path))
