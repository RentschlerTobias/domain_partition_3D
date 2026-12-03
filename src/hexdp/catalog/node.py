"""Provenance records: every result (geometry, mesh, case, run, ...) is a node with edges to its inputs.

A node is a small JSON object, stored as ``node.json`` next to the files it describes (or inside an index)::

    {"schema": 1, "id": "mesh:7c1e0a…", "type": "mesh",
     "component": "runner", "kind": "cfd",
     "tool": {"name": "hexdp", "version": "0.1.0", "commit": "50837e8"},
     "config": {"workflow": "axmach_runner_passage", "set": {...}},
     "inputs": [{"id": "geometry:91ab…", "role": "passage"}],
     "outputs": ["out/vtk.vtk"], "status": "accepted",
     "metrics": {"min_sj": 0.14, "cells": 76032, "blocks": 5},
     "retention": "full", "created": "2026-12-03T14:00:00Z", "host": "...", "job": "..."}

Nodes plus input edges form a graph (vocabulary after W3C PROV: a node is an entity, ``inputs`` are "used" by the
activity that generated it). Files are the source of truth; an index, SQLite or a graph database is derived from
them and can be rebuilt at any time.

The id is a hash of what determines the result (``identity``): the same inputs give the same id, so a result that
exists already is found before anything is computed, and identical components are shared between designs.
"""

import datetime as _dt
import hashlib
import json
import math
import os
import socket
import subprocess
from pathlib import Path

SCHEMA = 1
TYPES = ("design", "geometry", "mesh", "case", "run", "result")
RETENTION = ("full", "reduced", "scratch")


def canonical(obj):
    """Stable JSON text of a value (sorted keys, floats rounded to 12 significant digits)."""
    def norm(x):
        if isinstance(x, float):
            return float(f"{x:.12g}") if math.isfinite(x) else str(x)
        if isinstance(x, dict):
            return {str(k): norm(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [norm(v) for v in x]
        return x
    return json.dumps(norm(obj), sort_keys=True, separators=(",", ":"))


def digest(obj, n=16):
    """Short sha256 hex digest of the canonical text of a value."""
    return hashlib.sha256(canonical(obj).encode()).hexdigest()[:n]


def params_hash(params):
    """Hash of a parameter set (name -> value); the order of the names does not matter."""
    return digest(dict(params))


def node_id(type_, identity):
    """Id of a node: '<type>:<hash of identity>'. identity = everything that determines the result."""
    if type_ not in TYPES:
        raise ValueError(f"unknown node type {type_!r} (one of {', '.join(TYPES)})")
    return f"{type_}:{digest({'type': type_, **identity})}"


def tool_info(name="hexdp"):
    """{name, version, commit} of a tool; the commit only when it runs from a git checkout."""
    from importlib import metadata
    try:
        version = metadata.version(name)
    except metadata.PackageNotFoundError:
        version = ""
    info = {"name": name, "version": version}
    try:
        here = Path(__file__).resolve().parent
        out = subprocess.run(["git", "-C", str(here), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5)
        if out.returncode == 0:
            info["commit"] = out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return info


def make_node(type_, identity, *, inputs=(), outputs=(), status="", metrics=None, retention="full", **extra):
    """A node dict. `identity` sets the id; `extra` adds fields (component, kind, tool, config, …)."""
    if retention not in RETENTION:
        raise ValueError(f"retention must be one of {', '.join(RETENTION)}")
    node = {"schema": SCHEMA, "id": node_id(type_, identity), "type": type_}
    node.update(extra)
    node.update({
        "inputs": [dict(i) for i in inputs],
        "outputs": [str(o) for o in outputs],
        "status": status,
        "metrics": dict(metrics or {}),
        "retention": retention,
        "created": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "host": socket.gethostname(),
    })
    job = os.environ.get("SLURM_JOB_ID")
    if job:
        node["job"] = job
    return node


def check_node(node):
    """List of problems of a node dict (empty when it is fine)."""
    out = []
    for key in ("schema", "id", "type", "inputs", "outputs", "status", "metrics"):
        if key not in node:
            out.append(f"missing {key}")
    if node.get("type") not in TYPES:
        out.append(f"unknown type {node.get('type')!r}")
    elif not str(node.get("id", "")).startswith(node["type"] + ":"):
        out.append("id does not start with the type")
    for i, e in enumerate(node.get("inputs") or []):
        if not isinstance(e, dict) or "id" not in e:
            out.append(f"inputs[{i}] needs an id")
    return out


def write_node(folder, node):
    """Write node.json atomically into `folder`; returns its path."""
    problems = check_node(node)
    if problems:
        raise ValueError("bad node: " + "; ".join(problems))
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "node.json"
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(node, indent=1) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def read_node(folder):
    return json.loads((Path(folder) / "node.json").read_text(encoding="utf-8"))
