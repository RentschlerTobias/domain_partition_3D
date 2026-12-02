"""MCP server: the hexdp tools for an agent (stdio transport).

    hexdp mcp            (or: python -m hexdp.mcp.server)

Environment:
    HEXDP_DATA        input data root (datasets, geometries); readable
    HEXDP_MCP_ROOT    job workspaces (default ./hexdp_mcp_runs); readable and writable
    (all optional) HEXDP_MCP_CPUS: a preset CPU list for jobs; without it every computing tool needs the cpus
    argument (the agent asks the user). The server never uses more CPUs than its own affinity: restrict it from
    outside like any program (e.g. `taskset -c 0-47 hexdp mcp`).
    HEXDP_MCP_TIMEOUT time limit per job stage in seconds (default 7200)

Workflow of an agent:
    list_inputs -> open_geometry -> inspect_geometry / render_geometry -> detect_features ->
    list_strategies -> run_strategy (background job) -> wait_job / job_status / job_log -> job_result ->
    evaluate / render_blocks / render_quality -> block_op -> export -> record_decision ->
    save_workflow -> validate_workflow (other samples of the family) -> wait_job -> job_result

Guards: inputs are read only below HEXDP_DATA, HEXDP_MCP_ROOT or the working directory; paths
containing 'charite' are refused (confidential data); jobs run with the configured CPU list and only one
computation (job or block_op) runs at a time; there is no network tool. Large data stay files: tools return ids, paths and small JSON.
"""

from __future__ import annotations

import collections
import functools
import json
import os
import re
import time
import uuid
from pathlib import Path

import numpy as np
import yaml
from mcp.server.mcpserver import Image, MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from hexdp import __version__, registry
from hexdp.contracts import Context, Score, describe, resolve_params
from hexdp.core.blockstructure import invalid
from hexdp.core.geometry import PatchRole, RoleSource

WAIT_CAP_S = 900.0          # wait_job: below the client tool timeout (1800 s in Claude Code)
GEOMETRY_SUFFIXES = {".msh", ".step", ".stp", ".iges", ".igs", ".brep", ".stl", ".vtk"}

INSTRUCTIONS = """hexdp builds hexahedral block structures (domain partitions) for CFD meshes.
Goal for a geometry: a valid block structure (no inverted cells, conforming) with as few blocks as the
geometry allows. Typical order: open_geometry, inspect_geometry, detect_features (detectors
'rotation_axis', 'sweep'), list_strategies (scores with reasons), run_strategy (a background job;
wait_job / job_status), job_result, evaluate, optionally block_op ('block_collapse'), export. Explain every
choice with record_decision. Strategies: 'sweep' (rotational sectors, CAD input), 'cgrid' (sweep with
C-layers at thin walls, needs param wall_cad), 'algohex' (general topology, dtOO .msh input; AlgoHex can
take hours - reuse an existing hex_hex_x.ovm via the 'reuse' argument when one is available).
File parameters (kind 'path', e.g. wall_cad) may be given relative to the data root, as list_inputs shows them.
Only one computation runs at a time: run_strategy and block_op are refused while a job is running.
Wait for a job with wait_job (blocks up to max_s seconds) instead of polling job_status.
Resources and backends: call check_environment first. Before the first computing job (run_strategy,
validate_workflow) use the cpus your task gives; if it gives none, ask the user how many CPUs it may use and say why (jobs run minutes to hours on every CPU they
get; on a shared machine they slow down other work); pass the answer as cpus in every computing call. If a strategy
is not applicable because a backend is missing (e.g. AlgoHex), first check whether available methods suffice (sweep,
polycube, composite building blocks); only then ask the user whether to install it, with the facts from
check_environment (AlgoHex: build 30-60 min; per geometry median ~35 min, up to hours, ~9 % fail). Never install
anything without the user's consent.
For a geometry family (a parametrised geometry, e.g. dataset samples): once a sample works, save_workflow turns
the job and the block_ops applied after it into a workflow file with placeholders (e.g. the sample name);
validate_workflow runs it on other samples; adapt and save again until it is accepted on all of them. The
workflow then runs without an agent: hexdp run workflow.yaml --set sample=..."""


class State:
    def __init__(self):
        self.data = Path(os.environ.get("HEXDP_DATA", os.getcwd())).resolve()
        self.root = Path(os.environ.get("HEXDP_MCP_ROOT", "hexdp_mcp_runs")).resolve()
        self.preset_cpus = os.environ.get("HEXDP_MCP_CPUS") or None       # optional preset, else ask per job
        self.timeout = float(os.environ.get("HEXDP_MCP_TIMEOUT", "7200"))      # whole job, seconds (HEXDP_MCP_TIMEOUT)
        self.root.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("HEXDP_DATA", str(self.data))     # ${HEXDP_DATA} in saved workflows
        self.geos: dict[str, dict] = {}       # geo_id -> {"geo", "path", "features", "detectors"}
        self.blocks: dict[str, dict] = {}     # bs_id -> {"bs", "geo_id", "origin", "job", "ops", "exports"}

    def readable(self, p) -> Path:
        """The path as seen below an allowed root (symlinked data directories are allowed, as the
        administrator put them there); '..' is normalised away before the check."""
        p = Path(os.path.expandvars(str(p))).expanduser()
        p = Path(os.path.normpath(p if p.is_absolute() else self.data / p))
        real = p.resolve()
        if "charite" in str(p).lower() or "charite" in str(real).lower():
            raise PermissionError("Charité data are confidential and not available to agents")
        roots = [self.data, self.root, Path(os.getcwd()).resolve()]
        if not any(q == r or r in q.parents for r in roots for q in (p, real)):
            raise PermissionError(f"{p} is outside the allowed roots {[str(r) for r in roots]}")
        if not p.exists():
            raise FileNotFoundError(str(p))
        return p

    def geo(self, geo_id):
        if geo_id not in self.geos:
            raise KeyError(f"unknown geo_id '{geo_id}'; open_geometry first (known: {sorted(self.geos)})")
        return self.geos[geo_id]

    def bs(self, bs_id):
        if bs_id not in self.blocks:
            raise KeyError(f"unknown bs_id '{bs_id}' (known: {sorted(self.blocks)})")
        return self.blocks[bs_id]

    def running_jobs(self) -> list[str]:
        """Jobs under the root whose process is still alive."""
        from hexdp.pipeline.runner import status

        return [d.name for d in self.root.iterdir()
                if d.is_dir() and (d / "status.json").exists() and status(d).get("state") == "running"]

    def require_idle(self, what: str) -> None:
        """One computation at a time on the job CPU list (the core budget must not depend on the agent)."""
        busy = self.running_jobs()
        if busy:
            raise RuntimeError(f"{what} refused: job {busy[0]} is still running; "
                               "wait for it (wait_job) or stop it (cancel_job) before starting another computation")

    def job_dir(self, job_id) -> Path:
        d = (self.root / job_id).resolve()
        if self.root not in d.parents or not d.is_dir():
            raise KeyError(f"unknown job '{job_id}'")
        return d


S: State | None = None
server = MCPServer(name="hexdp", version=__version__, instructions=INSTRUCTIONS)


def tool(fn):
    """Register fn as an MCP tool; expected errors reach the agent as their message (the SDK hides the
    message of an unexpected exception)."""
    @functools.wraps(fn)
    def wrapped(*a, **kw):
        try:
            return fn(*a, **kw)
        except ToolError:
            raise
        except Exception as exc:  # noqa: BLE001 - the agent needs the reason, not a bare "Error executing tool"
            msg = exc.args[0] if isinstance(exc, KeyError) and exc.args else str(exc)
            if not isinstance(exc, (PermissionError, FileNotFoundError, KeyError, ValueError, FileExistsError,
                                    RuntimeError, LookupError)):
                tb = exc.__traceback__
                while tb is not None and tb.tb_next is not None:
                    tb = tb.tb_next
                where = f"{Path(tb.tb_frame.f_code.co_filename).name}:{tb.tb_lineno}" if tb is not None else "?"
                msg = f"{msg} (unexpected error in {where}; probably a hexdp bug - report it)"
            raise ToolError(f"{type(exc).__name__}: {msg}") from exc
    return server.tool()(wrapped)


def state() -> State:
    global S
    if S is None:
        S = State()
    return S


def _new_id(prefix):
    return f"{prefix}_{uuid.uuid4().hex[:8]}"


def _geo_of(entry: dict):
    """The open geometry of a block-structure entry (for the boundary topology check), or None."""
    g = state().geos.get(entry.get("geo_id")) if entry.get("geo_id") else None
    return g["geo"] if g else None


def _cpus(cpus, what: str, required: bool = True):
    """(cpu_list, cores) for a computation: the given cpus ('4' = the first 4 available CPUs, or '0-3,8'), else the
    server preset; without either a computing tool refuses - ask the user how many CPUs it may use."""
    from hexdp.backends import compact, parse_cpus
    spec = cpus or state().preset_cpus
    if spec is None:
        if not required:
            spec = "1"
        else:
            raise ValueError(f"{what}: give cpus (e.g. cpus='8' or cpus='0-7'). Ask the user first how many CPUs this "
                             "may use: these jobs run for minutes to hours on every CPU they get; on a shared machine "
                             "they slow down other work. check_environment shows the CPUs and the load.")
    lst = parse_cpus(spec)
    return compact(lst), len(lst)


def _paths(plugin, params: dict | None) -> dict:
    """File parameters (ParamSpec kind 'path') through the read guard: relative to HEXDP_DATA, inside the
    allowed roots, never Charite; absolute afterwards, so a stage in another working directory finds them."""
    params = dict(params or {})
    for k, spec in plugin.params.items():
        if spec.kind == "path" and params.get(k):
            params[k] = str(state().readable(params[k]))
    return params


def _jsonable(x, depth=0):
    if isinstance(x, dict):
        return {str(k): _jsonable(v, depth + 1) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        if len(x) > 60:
            return [_jsonable(v, depth + 1) for v in x[:60]] + [f"... {len(x) - 60} more"]
        return [_jsonable(v, depth + 1) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist(), depth)
    return x


# --------------------------------------------------------------------------------------------- inputs
@tool
def list_inputs(subdir: str = "", pattern: str = "*") -> dict:
    """List geometry files, parameter files of parametric designs (params*.json, e.g. dtOO runners: strategy
    'runner') and case YAMLs below HEXDP_DATA/subdir, recursively (max 200). A geometry lists the files next to
    it ('next_to_it'), e.g. roles.json: the face roles that open_geometry reads and the strategies use."""
    s = state()
    base = s.readable(subdir) if subdir else s.data
    import fnmatch

    found = []
    for dirpath, dirnames, filenames in os.walk(base, followlinks=True):   # data dirs are often symlinks
        dirnames[:] = sorted(d for d in dirnames if not d.startswith(".") and d != "runs" and "charite" not in d.lower())
        found += [Path(dirpath) / f for f in sorted(filenames) if fnmatch.fnmatch(f, pattern)]
    out = []
    for p in found:
        if p.is_file() and (p.suffix.lower() in GEOMETRY_SUFFIXES or p.suffix in (".yaml", ".yml")
                            or (p.suffix == ".json" and p.stem.startswith("params"))):   # parametric designs
            if "charite" in str(p).lower():
                continue
            row = {"path": str(p.relative_to(s.data)) if str(p).startswith(str(s.data) + os.sep) else str(p),
                   "size_mb": round(p.stat().st_size / 1e6, 2)}
            if p.suffix.lower() in GEOMETRY_SUFFIXES:
                side = sorted(q.name + ("/" if q.is_dir() else "") for q in p.parent.iterdir()
                              if q != p and not q.name.startswith(".") and q.suffix.lower() not in GEOMETRY_SUFFIXES)
                if side:
                    row["next_to_it"] = side[:12]          # e.g. roles.json (face roles, read by open_geometry)
            out.append(row)
            if len(out) >= 200:
                break
    return {"root": str(base), "files": out}


@tool
def open_geometry(path: str, mesh_size: float | None = None) -> dict:
    """Load a geometry (.msh, .step/.stp/.brep/.iges, .stl) -> geo_id and a summary. A roles.json next to a CAD
    file names the faces (hub, shroud, blade, inlet, ...) and sets their roles (shown under 'roles_file')."""
    from hexdp.io.gmsh_model import load

    from hexdp.io import roles_file

    s = state()
    p = s.readable(path)
    geo = load(p, mesh_size=mesh_size)
    gid = _new_id("geo")
    s.geos[gid] = {"geo": geo, "path": str(p), "features": []}
    out = {"geo_id": gid, "path": str(p)}
    rf = roles_file.default_path(p) if geo.surfaces else None
    if rf is not None:
        try:
            labels = roles_file.face_labels(rf, len(geo.surfaces))
        except ValueError as exc:
            out["roles_file"] = {"path": str(rf), "used": False, "why": str(exc)}
        else:
            for tag, lab in zip(sorted(geo.surfaces), labels):
                srf = geo.surfaces[tag]
                srf.name = srf.name or lab
                srf.role, srf.role_source = roles_file.patch_role(lab), RoleSource.FILE
            by = {}
            for tag, lab in zip(sorted(geo.surfaces), labels):
                by.setdefault(lab, []).append(tag)
            out["roles_file"] = {"path": str(rf), "used": True, "labels": by,
                                 "note": "surface names and roles come from this file; strategies with a 'roles' "
                                         "parameter use it by default"}
    out["summary"] = _jsonable(geo.summary())
    return out


@tool
def inspect_geometry(geo_id: str) -> dict:
    """Surfaces (tag, name, role and its source, area, bbox) and curves by kind."""
    g = state().geo(geo_id)["geo"]
    surfaces = []
    for t, srf in sorted(g.surfaces.items()):
        lo, hi = srf.nodes.min(0), srf.nodes.max(0)
        surfaces.append({"tag": t, "name": srf.name, "role": srf.role.value, "role_source": srf.role_source.value,
                         "area": round(srf.area, 6), "bbox": [np.round(lo, 4).tolist(), np.round(hi, 4).tolist()]})
    kinds = {}
    for c in g.curves.values():
        kinds.setdefault(c.kind.value, []).append(c.tag)
    return {"summary": _jsonable(g.summary()), "surfaces": surfaces, "curves_by_kind": kinds}


@tool
def set_roles(geo_id: str, roles: dict[str, str]) -> dict:
    """Set patch roles by surface tag or name: {"12": "inlet", "RU_BLADE": "wall"}. Roles: wall, inlet,
    outlet, periodic, interface, symmetry, unknown. These generic roles are what detectors and the general
    strategies use; strategies for a special domain (turbo_passage, turbo_sector, phi_sweep) read face labels
    such as hub, shroud, blade, periodic_a from a roles file (default roles.json next to the CAD, see
    open_geometry), not these roles."""
    g = state().geo(geo_id)["geo"]
    done = {}
    for key, role in roles.items():
        tags = [t for t, srf in g.surfaces.items() if str(t) == str(key) or srf.name == key]
        if not tags:
            raise KeyError(f"no surface with tag or name '{key}'")
        g.set_role(tags, PatchRole(role), RoleSource.MANUAL)
        done[key] = tags
    return {"set": done, "roles": _jsonable(g.summary()["roles"])}


@tool
def render_geometry(geo_id: str, elev: float = 25, azim: float = -60) -> Image:
    """PNG of the boundary coloured by patch role, feature curves in black."""
    from hexdp.viz.render import render_geometry as rg

    return Image(data=rg(state().geo(geo_id)["geo"], elev=elev, azim=azim), format="png")


# --------------------------------------------------------------------------------------------- environment
@tool
def check_environment() -> dict:
    """Hardware (CPUs available to the server, load, memory) and the optional compute backends: which are
    installed, what each is needed for, and facts (AlgoHex: build effort, run time, failure rate). Call it at the
    start: ask the user how many CPUs jobs may use; if a needed backend is missing, first check whether available
    methods suffice, and only then ask whether to install it (explain what would not be possible without it)."""
    from hexdp.backends import environment
    return _jsonable(environment())


# --------------------------------------------------------------------------------------------- plugins
@tool
def list_plugins(kind: str | None = None) -> dict:
    """Registered plugins with their doc and parameter schema (kinds: detectors, strategies, ops,
    discretisers, fillers, exporters, interfaces)."""
    kinds = [kind] if kind else list(registry.KINDS)
    return {k: [describe(registry.load(k, n)) for n in registry.names(k)] for k in kinds}


@tool
def detect_features(geo_id: str, detectors: list[str] | None = None, verbose: bool = False) -> dict:
    """Run detectors (default: all registered) and keep their features for list_strategies / run_strategy.
    Long per-section lists in 'data' are shortened unless verbose=True."""
    s = state()
    entry = s.geo(geo_id)
    names = detectors or registry.names("detectors")
    ctx = Context(s.root / "_detect" / geo_id, cores=1)
    feats = []
    for n in names:
        if not entry["geo"].surfaces:        # a parameter file: the strategy builds the geometry
            break
        d = registry.load("detectors", n)
        feats += d.detect(entry["geo"], resolve_params(d.params, {}), ctx)
    entry["features"] = feats
    entry["detectors"] = list(names)
    return {"features": [{"kind": f.kind, "confidence": f.confidence, "reasons": f.reasons,
                          "data": _jsonable({k: (v if verbose or not _long(v) else f"{len(v)} values (verbose=True)")
                                             for k, v in f.data.items() if k not in ("rms_rel_facet",)})}
                         for f in feats]}


def _long(v) -> bool:
    return isinstance(v, (list, tuple)) and len(v) > 4


@tool
def list_strategies(geo_id: str) -> dict:
    """Every registered strategy with its applicability score, reasons and what it is missing, best first
    (uses the features of the last detect_features)."""
    entry = state().geo(geo_id)
    rows = []
    for n in registry.names("strategies"):
        try:
            st = registry.load("strategies", n)
            sc = st.applicable(entry["geo"], entry["features"])
        except Exception as exc:  # noqa: BLE001 - report it in the row, keep the other strategies
            rows.append({"name": n, "score": 0.0, "applicable": False, "missing": [],
                         "reasons": [f"applicability check failed: {type(exc).__name__}: {exc} (a hexdp bug)"]})
            continue
        rows.append({"name": n, "score": sc.value, "applicable": sc.ok, "reasons": sc.reasons, "missing": sc.missing})
    rows.sort(key=lambda r: -r["score"])
    return {"features_used": [f.kind for f in entry["features"]], "strategies": rows}


# --------------------------------------------------------------------------------------------- jobs
@tool
def run_strategy(geo_id: str, strategy: str, params: dict | None = None, ops: list[str] | None = None,
                 discretiser: str | None = None, discretiser_params: dict | None = None,
                 filler: str | None = None, filler_params: dict | None = None, reuse: list[str] | None = None,
                 detectors: list[str] | None = None, name: str | None = None, cpus: str | None = None) -> dict:
    """Start a blocking job in the background: strategy (name), its params, optional ops (e.g.
    ["block_collapse"]), filler (e.g. "tfi"), files to reuse in the workspace (e.g. an existing
    hex_hex_x.ovm). cpus: how many / which CPUs the job may use ('8' or '0-7') - ask the user first (jobs run
    minutes to hours). Returns job_id; wait with wait_job."""
    from hexdp.pipeline.jobs import start

    s = state()
    entry = s.geo(geo_id)
    params = _paths(registry.load("strategies", strategy), params)   # fails early on an unknown name
    if discretiser:
        discretiser_params = _paths(registry.load("discretisers", discretiser), discretiser_params)
    if filler:
        filler_params = _paths(registry.load("fillers", filler), filler_params)
    cpu_list, cores = _cpus(cpus, "run_strategy")
    s.require_idle("run_strategy")
    job = name or _new_id(re.sub(r"\W+", "_", strategy.split(":")[-1]).lower())
    ws = s.root / job
    ws.mkdir(parents=True, exist_ok=False)
    case = {"name": job, "geometry": entry["path"], "strategy": [{"name": strategy, "params": params or {}}],
            "detectors": detectors if detectors is not None else entry.get("detectors", []),
            "ops": ops or [], "exporters": ["vtk"], "workspace": str(ws),
            "reuse": [str(s.readable(r)) for r in reuse or []],
            "resources": {"cores": cores, "cpu_list": cpu_list, "timeout_s": s.timeout}}
    if discretiser:
        case["discretiser"] = {"name": discretiser, "params": discretiser_params or {}}
    if filler:
        case["filler"] = {"name": filler, "params": filler_params or {}}
    roles = {str(t): srf.role.value for t, srf in entry["geo"].surfaces.items() if srf.role_source is RoleSource.MANUAL}
    if roles:
        case["roles"] = roles
    cf = ws / "case.yaml"
    cf.write_text(yaml.safe_dump(case, sort_keys=False))
    start(cf)
    return {"job_id": job, "workspace": str(ws), "case": case}


@tool
def job_status(job_id: str) -> dict:
    """State of a job (running / done / failed / died), elapsed time, last log line of the active stage."""
    from hexdp.pipeline.runner import status

    d = state().job_dir(job_id)
    st = status(d)
    logs = sorted((p for p in d.glob("*.log")), key=lambda p: p.stat().st_mtime)
    last = ""
    if logs:
        lines = [ln for ln in logs[-1].read_text(errors="replace").splitlines() if ln.strip()]
        last = lines[-1][:300] if lines else ""
    if (d / "runs.json").exists():                                  # a validation job: runs finished so far
        runs = json.loads((d / "runs.json").read_text())
        rows = json.loads((d / "rows.json").read_text())["rows"] if (d / "rows.json").exists() else []
        st["runs_done"], st["runs_total"] = len(rows), len(runs)
        st["rows"] = [{"run": i, **{k: r.get(k) for k in ("parameters", "accept", "blocks", "min_sj", "fine_cells",
                                                         "issues", "stages", "time_s", "warnings", "error")}}
                      for i, r in enumerate(rows)]
        st["hint"] = "job_result(job_id, run=k) gives the report and a bs_id of run k (evaluate / render / export)"
        if st.get("state") == "running" and len(rows) < len(runs):
            st["running"] = {"run": len(rows), "parameters": runs[len(rows)]}
            subs = sorted((q for q in d.iterdir() if q.is_dir()), key=lambda q: q.stat().st_mtime)
            if subs:                                                # the active stage log of the running run
                logs = sorted(subs[-1].rglob("*.log"), key=lambda p: p.stat().st_mtime)
                if logs:
                    lines = [ln for ln in logs[-1].read_text(errors="replace").splitlines() if ln.strip()]
                    last = lines[-1][:300] if lines else ""
    st["elapsed_s"] = round((st.get("end") or time.time()) - st["start"], 1) if st.get("start") else None
    return {"job_id": job_id, **_jsonable(st), "active_log": str(logs[-1].relative_to(d)) if logs else None,
            "last_line": last}


@tool
def cancel_job(job_id: str) -> dict:
    """Stop a running job (run_strategy, block_op or validate_workflow) and all its stages, e.g. when it runs far
    longer than expected or its log makes no progress. The state becomes 'cancelled'; its outputs so far stay in
    the workspace. Frees the job slot for the next computation."""
    from hexdp.pipeline.jobs import cancel

    st = cancel(state().job_dir(job_id))
    return {"job_id": job_id, **_jsonable(st)}


@tool
def wait_job(job_id: str, max_s: float = 600) -> dict:
    """Wait until the job is no longer running, or at most max_s seconds (capped at WAIT_CAP_S = 900, below the
    usual MCP client tool timeout); returns job_status. Use this instead of polling job_status in a loop; call it
    again while the state is still running."""
    from hexdp.pipeline.runner import status

    d = state().job_dir(job_id)
    t_end = time.time() + min(max(float(max_s), 0.0), WAIT_CAP_S)
    while status(d).get("state") == "running" and time.time() < t_end:
        time.sleep(min(5.0, max(t_end - time.time(), 0.0)))
    return job_status(job_id)


@tool
def job_log(job_id: str, log: str | None = None, tail: int = 40, run: int | None = None) -> dict:
    """Tail of a job log (default: the most recent stage log, else run.out); lists the available logs (stage logs,
    run.out = the job's stdout/stderr incl. warnings, report.json). For a validate_workflow job,
    run=k (0-based, the order of its runs) reads the logs of that run's own workspace (the strategy's stage logs,
    e.g. beam.log)."""
    d = state().job_dir(job_id)
    if run is not None:
        rows = json.loads((d / "rows.json").read_text())["rows"] if (d / "rows.json").exists() else []
        subs = sorted(q for q in d.iterdir() if q.is_dir())
        ws = next((Path(r["workspace"]) for i, r in enumerate(rows) if i == run and r.get("workspace")), None)
        if ws is None or not ws.is_dir():
            if not 0 <= run < len(subs):
                raise KeyError(f"job {job_id} has no run {run} (runs with a workspace: {len(subs)})")
            ws = subs[run]
        d = ws
    logs = sorted((p for p in d.rglob("*.log")), key=lambda p: p.stat().st_mtime)
    fallback = d / ("report.json" if run is not None else "run.out")      # a run without stage logs: its report
    logs += [p for p in (d / "run.out", d / "report.json") if p.exists() and p not in logs]
    stage = [p for p in logs if p.suffix == ".log"]
    pick = d / log if log else (stage[-1] if stage else fallback)
    text = pick.read_text(errors="replace").splitlines()[-tail:] if pick.exists() else []
    return {"workspace": str(d), "logs": [str(p.relative_to(d)) for p in logs],
            "log": str(pick.relative_to(d)) if pick.is_relative_to(d) else pick.name, "lines": text}


@tool
def job_result(job_id: str, run: int | None = None) -> dict:
    """Report of a finished job and a bs_id of its block structure (for evaluate / render / block_op /
    export). For a validation job: the table of all runs; with run=k the report and a bs_id of run k.
    'next_steps' lists the block ops that apply to the result (e.g. block_collapse, which often removes further
    sheets even when the strategy already collapsed its own layout)."""
    from hexdp.io.blocks_vtk import read_blocks_vtk

    s = state()
    d = s.job_dir(job_id)
    rep_file = d / "report.json"
    if not rep_file.exists():
        return {"job_id": job_id, "state": "running or not started", "hint": "wait_job"}
    rep = json.loads(rep_file.read_text())
    if rep.get("kind") == "batch" and run is not None:
        rows = rep["rows"]
        if not 0 <= int(run) < len(rows):
            raise ValueError(f"run {run}: the validation has runs 0..{len(rows) - 1}")
        ws = rows[int(run)].get("workspace")
        if not ws or not (Path(ws) / "report.json").exists():
            raise ValueError(f"run {run} has no report (state {rows[int(run)].get('state')})")
        rep = json.loads((Path(ws) / "report.json").read_text())
        rep["parameters"] = rows[int(run)].get("parameters")
    elif rep.get("kind") == "batch":
        return {"job_id": job_id, **_jsonable({k: rep.get(k) for k in ("state", "workflow", "runs", "accepted", "time_s")}),
                "rows": [_jsonable({"run": i, **{k: r.get(k) for k in ("parameters", "state", "blocks", "valid", "min_sj",
                                                                     "fine_cells", "issues", "accept", "warnings",
                                                                     "stages", "time_s", "error", "workspace")}})
                         for i, r in enumerate(rep["rows"])],
                "logs": "job_log(job_id, run=k) reads the stage logs of run k"}
    out = {k: rep.get(k) for k in ("state", "strategy", "scores", "timings", "blocks", "outputs", "error", "time_s",
                                   "warnings", "stages", "parameters") if k in rep}
    if rep.get("state") == "done":
        vtk = (rep.get("outputs") or {}).get("vtk", [None])[0]
        bs = read_blocks_vtk(vtk) if vtk else None
        if bs is not None:
            g = str(rep.get("geometry") or "")
            if g.lower().endswith((".step", ".stp", ".brep")):
                bs.meta.setdefault("cad", g)            # block ops classify against it
            bid = _new_id("bs")
            geo_id = next((g for g, e in s.geos.items() if e["path"] == rep.get("geometry")), None)
            s.blocks[bid] = {"bs": bs, "geo_id": geo_id, "origin": job_id, "job": job_id, "ops": [], "exports": []}
            out["bs_id"] = bid
            bad = invalid(bs.check(geo=_geo_of(s.blocks[bid])))
            out["valid"] = not bad
            if bad:
                out["invalid_issues"] = dict(collections.Counter(i.kind for i in bad))
            out["next_steps"] = _next_ops(bs, _geo_of(s.blocks[bid]))
    return {"job_id": job_id, **_jsonable(out)}


def _next_ops(bs, geo) -> list[dict]:
    """Block ops that apply to bs, with their reasons (applicable() of each registered op)."""
    rows = []
    for n in registry.names("ops"):
        try:
            sc = registry.load("ops", n).applicable(bs, geo)
        except Exception as e:                          # an op check must not hide the result
            sc = Score.no(f"applicability check failed: {type(e).__name__}: {e}")
        if sc.ok:
            rows.append({"op": n, "score": sc.value, "reasons": sc.reasons})
    return sorted(rows, key=lambda r: -r["score"])


# --------------------------------------------------------------------------------------------- blocks
@tool
def evaluate(bs_id: str, max_issues: int = 20) -> dict:
    """Validity, block-structure summary (blocks, cells, min scaled Jacobian, sheets) and the first issues.
    Invalid: inverted cells, a face shared by more than two blocks, hanging vertices, sheet count
    mismatches, degenerate blocks, a boundary whose topology differs from the geometry's (a hole or a
    missing block; checked when the geometry boundary is closed). A t_junction (1:n block layout over a conforming fine mesh) is a warning.
    min_sj_fine judges the mesh; min_sj_coarse is the scaled Jacobian of each block taken as one straight-edged hex
    from its 8 corners (only a hint: curved blocks, e.g. a C-grid around a blade, have negative values there while
    their fine cells are valid)."""
    entry = state().bs(bs_id)
    bs, geo = entry["bs"], _geo_of(entry)
    issues = bs.check(geo=geo)
    return {"valid": not invalid(issues), "summary": _jsonable(bs.summary(geo)),
            "issues": [{"kind": i.kind, "message": i.message, "where": list(i.where)} for i in issues[:max_issues]],
            "issues_total": len(issues)}


@tool
def render_blocks(bs_id: str, elev: float = 25, azim: float = -60, highlight: list[int] | None = None) -> Image:
    """PNG of the block edges coloured by block (highlighted blocks in red)."""
    from hexdp.viz.render import render_blocks as rb

    return Image(data=rb(state().bs(bs_id)["bs"], elev=elev, azim=azim, highlight=tuple(highlight or ())),
                 format="png")


@tool
def render_quality(bs_id: str) -> Image:
    """PNG histogram of the fine-cell scaled Jacobian."""
    from hexdp.viz.render import render_quality as rq

    return Image(data=rq(state().bs(bs_id)["bs"]), format="png")


@tool
def block_op(bs_id: str, op: str, params: dict | None = None, cpus: str | None = None) -> dict:
    """Apply an op (e.g. 'block_collapse') to a block structure, synchronously in its own workspace
    (block_collapse on the canada draft tube takes ~1 min). Returns the new bs_id and summary."""
    s = state()
    entry = s.bs(bs_id)
    if entry["geo_id"] is None:
        raise ValueError("this block structure has no open geometry; open_geometry with the job's geometry first")
    geo = s.geo(entry["geo_id"])["geo"]
    plugin = registry.load("ops", op)
    s.require_idle("block_op")
    sc = plugin.applicable(entry["bs"], geo)
    if not sc.ok:
        return {"applied": False, "reasons": sc.reasons, "missing": sc.missing}
    cpu_list, cores = _cpus(cpus, "block_op", required=False)   # light ops: 1 CPU unless told otherwise
    ctx = Context(s.root / _new_id(f"op_{op}"), cores=cores, cpu_list=cpu_list)
    new = plugin.apply(entry["bs"], geo, resolve_params(plugin.params, _paths(plugin, params)), ctx)
    bid = _new_id("bs")
    s.blocks[bid] = {"bs": new, "geo_id": entry["geo_id"], "origin": f"{op}({bs_id})", "job": entry.get("job"),
                     "ops": entry.get("ops", []) + [{"name": op, "params": _paths(plugin, params)}], "exports": []}
    return {"applied": True, "bs_id": bid, "workspace": str(ctx.workspace), "reasons": sc.reasons,
            "before": entry["bs"].n_blocks, "summary": _jsonable(new.summary(geo)),
            "warnings": [w for w in new.meta.get("warnings") or [] if w not in (entry["bs"].meta.get("warnings") or [])]}


@tool
def export(bs_id: str, format: str = "vtk", name: str | None = None, allow_invalid: bool = False) -> dict:
    """Write a block structure with an exporter ('vtk', 'foam'); returns the written paths. An invalid
    structure (see evaluate) is refused unless allow_invalid is set."""
    s = state()
    entry = s.bs(bs_id)
    bs = entry["bs"]
    bad = invalid(bs.check(geo=_geo_of(entry)))
    if bad and not allow_invalid:
        raise ValueError(f"block structure {bs_id} is invalid ({dict(collections.Counter(i.kind for i in bad))}); "
                         "fix it or pass allow_invalid=true")
    ex = registry.load("exporters", format)
    ctx = Context(s.root / "_export", cores=1)
    paths = ex.write(bs, ctx.path(name or bs_id), resolve_params(ex.params, {}), ctx)
    if format not in entry.setdefault("exports", []):
        entry["exports"].append(format)
    return {"written": [str(p) for p in paths]}


@tool
def record_decision(job_or_geo_id: str, text: str) -> dict:
    """Write the reasoning behind a choice into the job's (or geometry's) decision notes."""
    s = state()
    d = s.root / job_or_geo_id if (s.root / job_or_geo_id).is_dir() else s.root / "_notes" / job_or_geo_id
    d.mkdir(parents=True, exist_ok=True)
    f = d / "agent_decisions.md"
    with open(f, "a") as fh:
        fh.write(f"- {time.strftime('%Y-%m-%d %H:%M:%S')}: {text.strip()}\n")
    return {"file": str(f)}


# --------------------------------------------------------------------------------------------- workflows
def _workflow_file(name: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9][\w.-]*", name):
        raise ValueError(f"workflow name {name!r}: letters, digits, '_', '-', '.' only")
    return state().root / "_workflows" / f"{name}.yaml"


@tool
def save_workflow(bs_id: str, name: str, placeholders: dict[str, str] | None = None, accept: dict | None = None,
                  notes: list[str] | None = None, overwrite: bool = False, params: dict | None = None,
                  op_params: dict[str, dict] | None = None) -> dict:
    """Turn the job behind bs_id and the block_ops applied after it into a workflow file for a geometry
    family. placeholders {param: value}: every occurrence of value (e.g. the sample name 'tistos_s1_0131')
    becomes ${param}; choose a value that appears only where samples differ. accept: acceptance of each
    run, e.g. {"valid": true, "blocks": [10, 17], "min_sj": 0.02} (default {"valid": true}). notes: the
    reasoning (the job's record_decision notes are added). params: strategy parameters that replace the job's
    values in the saved workflow (to try a change on the whole family with validate_workflow without a new job on
    the first sample; validated values only count once validate_workflow accepts them). op_params {op: {param:
    value}}: the same for ops: replaces parameters of every op of that name in the chain (job ops and block_ops),
    or appends the op at the end of the chain when it is not in it (e.g. {"gate_block_opt": {"time_limit": 600}}).
    Returns the file and its text; run it on other samples with validate_workflow."""
    from hexdp.pipeline.workflow import build_workflow, dump_workflow

    s = state()
    entry = s.bs(bs_id)
    if not entry.get("job"):
        raise ValueError(f"{bs_id} has no job behind it")
    bad = invalid(entry["bs"].check(geo=_geo_of(entry)))
    if bad:
        raise ValueError(f"{bs_id} is invalid ({dict(collections.Counter(i.kind for i in bad))}); "
                         "a workflow is saved only from a valid block structure")
    f = _workflow_file(name)
    if f.exists() and not overwrite:
        raise FileExistsError(f"workflow {name} exists ({f}); pass overwrite=true to replace it")
    jd = s.job_dir(entry["job"])
    case = yaml.safe_load((jd / "case.yaml").read_text())
    for k, v in (placeholders or {}).items():
        if not re.fullmatch(r"\w+", k):
            raise ValueError(f"placeholder name {k!r}: letters, digits, '_' only")
        if not v or v not in yaml.safe_dump(case) + json.dumps(entry["ops"]):
            raise ValueError(f"placeholder {k}: value {v!r} does not occur in the job's case or ops")
    if params:
        st = case["strategy"][0]
        _paths(registry.load("strategies", st["name"]), params)         # unknown names / bad paths fail here
        known = registry.load("strategies", st["name"]).params
        unknown = [k for k in params if k not in known]
        if unknown:
            raise ValueError(f"{st['name']} has no parameter {', '.join(unknown)} (known: {', '.join(known)})")
        st["params"] = {**(st.get("params") or {}), **_paths(registry.load("strategies", st["name"]), params)}
        notes = [*(notes or []), f"params changed after the job: {json.dumps(params)}"]
    ops = [dict(o) if isinstance(o, dict) else o for o in entry["ops"]]
    for op, prm in (op_params or {}).items():
        plugin = registry.load("ops", op)                                # unknown op names fail here
        unknown = [k for k in (prm or {}) if k not in plugin.params]
        if unknown:
            raise ValueError(f"op {op} has no parameter {', '.join(unknown)} (known: {', '.join(plugin.params)})")
        prm = _paths(plugin, prm or {})
        hit = False
        for chain in (case.get("ops") or [], ops):
            for i, o in enumerate(chain):
                name = o if isinstance(o, str) else o.get("name")
                if name == op:
                    old_p = {} if isinstance(o, str) else (o.get("params") or {})
                    chain[i] = {"name": op, "params": {**old_p, **prm}}
                    hit = True
        if not hit:
            ops.append({"name": op, "params": prm})
        notes = [*(notes or []), f"op {op} {'params changed' if hit else 'appended'} after the job: {json.dumps(prm)}"]
    job_notes = (jd / "agent_decisions.md").read_text().splitlines() if (jd / "agent_decisions.md").exists() else []
    summ = entry["bs"].summary(_geo_of(entry))
    wf = build_workflow(case, name=name, ops=ops, placeholders=placeholders, data_root=s.data, accept=accept,
                        notes=[*job_notes, *(notes or [])], exporters=entry.get("exports", []),
                        origin={"job": entry["job"], "bs_id": bs_id, "geometry": case.get("geometry"),
                                "chain": " -> ".join([f"job {entry['job']} (strategy)",
                                                      *[f"block_op {o.get('name', o) if isinstance(o, dict) else o}"
                                                        for o in ops], f"{bs_id} (saved)"]),
                                "blocks": summ.get("blocks"), "min_sj": summ.get("min_sj_fine")})
    f.parent.mkdir(parents=True, exist_ok=True)
    dump_workflow(wf, f)
    return {"workflow": str(f), "name": name, "text": f.read_text()}


@tool
def validate_workflow(workflow: str, runs: list[dict[str, str]], cpus: str | None = None) -> dict:
    """Run a workflow (a name from save_workflow or a path) for several parameter sets, e.g.
    [{"sample": "tistos_s1_0317"}, {"sample": "tistos_s1_0527"}], in one background job (sequentially);
    wait_job, then job_result lists per run: valid, blocks, min_sj, accept. Reuse files that a sample does
    not have are skipped; each validation job runs in fresh workspaces. cpus replaces the workflow's resources
    (cpu_list and cores) for this job; worker counts of a strategy (e.g. phi_sweep 'workers') are processes inside
    these CPUs. job_status shows the finished rows, the running run and its active stage log."""
    from hexdp.pipeline.case import load_case
    from hexdp.pipeline.jobs import start_batch

    s = state()
    f = _workflow_file(workflow) if not workflow.endswith((".yaml", ".yml")) else s.readable(workflow)
    if not f.exists():
        raise FileNotFoundError(f"no workflow {workflow} ({f})")
    if not runs:
        raise ValueError("runs: give at least one parameter set")
    for values in runs:                             # every input through the guards before anything starts
        c = load_case(f, values)
        s.readable(c.geometry)
        for r in c.reuse:
            s.readable(r)
        for kind, specs in (("strategies", c.strategies), ("ops", c.ops),
                            ("discretisers", [c.discretiser] if c.discretiser else []),
                            ("fillers", [c.filler] if c.filler else [])):
            for sp in specs:
                _paths(registry.load(kind, sp.name), sp.params)
    cpu_list, _cores = _cpus(cpus, "validate_workflow")
    s.require_idle("validate_workflow")
    job = _new_id(f"validate_{f.stem}"[:40])
    start_batch(f, runs, s.root / job, cpu_list=cpu_list)
    return {"job_id": job, "workflow": str(f), "runs": len(runs)}


def main():
    server.run("stdio")


if __name__ == "__main__":
    main()
