"""Plugin contracts: what a detector, strategy, op, discretiser, filler, exporter or interface must provide.

Every plugin is a plain object with a ``name``, a ``params`` schema and the methods of its kind. The
contracts are ``typing.Protocol`` classes, so a plugin needs no base class; ``validate`` checks an
object against its contract and is applied when the registry loads a plugin.

Two things make the plugins usable by an agent and a UI, not only by code:

* ``params`` is a schema (``ParamSpec``: default, unit, description, bounds), so a caller can list and
  explain the knobs without reading the source.
* ``applicable`` returns a ``Score`` with reasons in plain words. The pipeline and the agent write
  those reasons into the decision log (``Context.decide``), which is how a run explains itself.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from hexdp.core.blockstructure import BlockStructure
from hexdp.core.geometry import Geometry


@dataclass(frozen=True)
class ParamSpec:
    default: Any
    description: str
    unit: str | None = None
    lower: float | None = None
    upper: float | None = None
    choices: tuple | None = None
    kind: str | None = None        # "path": a file or directory; must exist, made absolute by resolve_params


@dataclass
class Score:
    """How well a plugin fits. 0 = not applicable; reasons say why, ``missing`` what it would need."""

    value: float
    reasons: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.value > 0

    @classmethod
    def no(cls, *reasons: str, missing: tuple[str, ...] = ()) -> "Score":
        return cls(0.0, list(reasons), list(missing))


@dataclass
class Feature:
    """A detector finding: what (kind), where (entities), how sure (confidence), and why (reasons).
    Kinds used so far: rotation_axis, sweep, thin_wall, blade, periodic_pair."""

    kind: str
    data: dict = field(default_factory=dict)
    entities: tuple[int, ...] = ()
    confidence: float = 1.0
    reasons: list[str] = field(default_factory=list)


@dataclass
class Decision:
    stage: str
    choice: str
    reasons: list[str]
    alternatives: dict[str, float] = field(default_factory=dict)
    time: float = field(default_factory=time.time)


# knowledge cards (knowledge/meshing/*.yaml) that explain the pipeline methods in the UI
_KNOWLEDGE_BY_METHOD = {
    "turbo_passage": "turbo_topology_selection",
    "turbo_sector": "sector_and_sweep_blocking",
    "sweep": "sector_and_sweep_blocking",
    "cgrid": "sector_and_sweep_blocking",
    "phi_sweep": "sector_and_sweep_blocking",
    "block_opt": "block_vertex_optimization",
    "gate_block_opt": "scaled_jacobian_gate",
    "block_collapse": "dual_sheet_collapse",
}


def default_knowledge_for(method: str, label: str = "") -> str | None:
    """Knowledge card id (knowledge/meshing/<id>.yaml) that explains a pipeline step by default;
    steps pass their own ``knowledge`` when a more specific card fits (e.g. wake cut vs. topology)."""
    return _KNOWLEDGE_BY_METHOD.get(method)


def _trace_scan(path: Path) -> int:
    """Highest ``seq`` (or the line count) of an existing trace.jsonl: the next event continues it, so
    an earlier producer of the same run (axmach) and hexdp share one numbering."""
    seq = 0
    try:
        for i, line in enumerate(path.read_text().splitlines(), 1):
            line = line.strip()
            if not line:
                continue
            try:
                seq = max(seq, int(json.loads(line).get("seq", 0)), i)
            except Exception:  # noqa: BLE001 - a foreign line still occupies a sequence slot
                seq = max(seq, i)
    except OSError:
        pass
    return seq


@dataclass
class Context:
    """What a plugin may use while it runs: its own work directory, a core budget, a time limit and
    the decision log. Plugins write files only below ``workspace``."""

    workspace: Path
    cores: int = 1
    timeout_s: float | None = None
    cpu_list: str | None = None        # taskset CPU list for subprocesses, e.g. "0-7"
    save_stages: str = "off"           # "blocks": every step goes to stages/ (blocks JSON + coarse VTK); "off"
    decisions: list[Decision] = field(default_factory=list)
    started: float = field(default_factory=time.monotonic)
    steps: list[dict] = field(default_factory=list)
    run_id: str = ""                          # trace.jsonl run id ("" = the workspace directory name)
    trace_path: Path | None = None            # trace.jsonl target (None = <workspace>/trace.jsonl)
    _trace_seq: int | None = field(default=None, init=False, repr=False)

    def __post_init__(self):
        self.workspace = Path(self.workspace)
        self.workspace.mkdir(parents=True, exist_ok=True)
        if self.trace_path is not None:
            self.trace_path = Path(self.trace_path)

    def stage_timeout(self) -> float | None:
        """Time left for the next stage: timeout_s is the limit of the whole job, not of each stage."""
        if self.timeout_s is None:
            return None
        return max(1.0, float(self.timeout_s) - (time.monotonic() - self.started))

    def path(self, *parts: str) -> Path:
        p = self.workspace.joinpath(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def decide(self, stage: str, choice: str, reasons, alternatives: dict[str, float] | None = None) -> None:
        self.decisions.append(Decision(stage, choice, list(reasons), dict(alternatives or {})))

    def emit_trace(self, event: str, *, title: str = "", stage: str = "mesh", metrics: dict | None = None,
                   view: dict | None = None, detail: dict | None = None, knowledge: str | None = None) -> dict | None:
        """Append one real-time event to `trace.jsonl` (hydroAI trace contract v1).

        The UI tails this file (SSE) while the run computes and replays the very same file later, so
        one line = one event: ``{"v": 1, "seq": seq, "t": time.time(), "run_id": ..., "stage": stage,
        "event": event, "title": ..., "metrics": ..., "view": ..., "detail": ..., "knowledge": ...}``.
        `seq` counts up per file and continues numbering left by an earlier producer (e.g. `axmach`
        wrote events 1..4 to the same trace.jsonl, hexdp continues at 5). `knowledge` names the
        knowledge card (knowledge/meshing/<id>.yaml) that explains the event. Returns the written
        record, or None; a failure here never stops the run (it becomes a decision note)."""
        try:
            path = self.trace_path or (Path(self.workspace) / "trace.jsonl" if self.workspace else None)
            if path is None:
                return None
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            if self._trace_seq is None:
                self._trace_seq = _trace_scan(path)
            self._trace_seq += 1
            rec = {"v": 1, "seq": self._trace_seq, "t": time.time(),
                   "run_id": self.run_id or Path(self.workspace).name, "stage": stage, "event": event,
                   "title": title or event, "metrics": metrics or {}, "view": view, "detail": detail or {},
                   "knowledge": knowledge}
            with open(path, "a") as fh:
                fh.write(json.dumps(rec, default=float) + "\n")
                fh.flush()
            return rec
        except Exception as exc:  # noqa: BLE001 - trace I/O must never break the run
            self.decide("trace", f"event {event} not written", [f"{type(exc).__name__}: {exc}"])
            return None

    def step(self, method: str, label: str, blocks: BlockStructure | None = None, files=(), note: str = "",
             quads: tuple | None = None, *, title: str = "", metrics: dict | None = None,
             sheet_highlight: dict | None = None, knowledge: str | None = None,
             surface: dict | None = None) -> None:
        """Record one step of the workflow (only with save_stages = "blocks"), for the stage view and the trace.

        Writes below ``stages/`` with a running number NN: ``NN_<method>_<label>.json`` (the block structure) and
        ``NN_<method>_<label>.vtk`` (coarse blocks + curved edges) when ``blocks`` is given; ``quads`` =
        (points, quads[, block ids]) a 2D layout as VTK; ``files``: existing files of the method (e.g. its own VTKs
        of a section layout), linked (or copied) as ``NN_<method>_<label>__<name>``. ``stages/index.json`` lists the
        steps in order. Alongside the ParaView stages the browser payload ``NN_<method>_<label>.web.json``
        (hydroai.stage_web/v1: block edges, boundary faces by role, per-block sj, sheet highlights) is
        written and named in ``rec["web"]`` - and in ``rec["files"]`` for educational steps (ones that
        pass ``title`` / ``metrics`` / ``knowledge`` / ``sheet_highlight``), so the legacy file lists of
        plain steps stay unchanged. Every step also emits one real-time ``trace.jsonl`` event
        ``<method>.<label>`` (see `emit_trace`): ``title`` / ``metrics`` / ``knowledge`` enrich it;
        ``sheet_highlight`` marks dual-sheet faces and the dual loop of e.g. a block_collapse candidate.
        ``surface`` (optional) places a 2D layout in 3D, see `hexdp.io.stage_web`.
        A failure here never stops the run (it becomes a decision note)."""
        if self.save_stages in ("off", "", None):
            return
        import shutil

        try:
            d = self.path("stages", "index.json").parent
            n = len(self.steps) + 1
            stem = f"{n:02d}_{method}_{label}".replace("/", "_").replace(" ", "_")
            rec = {"n": n, "method": method, "label": label, "note": note, "files": []}
            if blocks is not None:
                from hexdp.io.stage_vtk import write_coarse_vtk

                blocks.save(d / f"{stem}.json")
                write_coarse_vtk(blocks, d / f"{stem}.vtk", f"{method} {label}")
                rec["files"] += [f"{stem}.json", f"{stem}.vtk"]
                rec["blocks"] = int(blocks.n_blocks)
            if quads is not None:
                from hexdp.io.stage_vtk import write_quads_vtk

                write_quads_vtk(quads[0], quads[1], d / f"{stem}.vtk", quads[2] if len(quads) > 2 else None,
                                f"{method} {label}")
                rec["files"].append(f"{stem}.vtk")
            for src in files:
                src = Path(src)
                if not src.exists():
                    continue
                dst = d / f"{stem}__{src.name}"
                if dst.exists():
                    dst.unlink()
                try:
                    os.link(src, dst)
                except OSError:
                    shutil.copy2(src, dst)
                rec["files"].append(dst.name)
            web = None
            try:
                from hexdp.io.stage_web import write_stage_web

                payload = write_stage_web(d / f"{stem}.web.json", n, method, label, blocks=blocks, quads=quads,
                                          files=files, sheet_highlight=sheet_highlight, surface=surface)
                if payload is not None:
                    web = f"stages/{stem}.web.json"
                    rec["web"] = web
                    if title or metrics or knowledge or sheet_highlight is not None:
                        rec["files"].append(f"{stem}.web.json")
            except Exception as exc:  # noqa: BLE001 - a view must never break the run
                self.decide("stages", f"web payload {method} {label} not saved", [f"{type(exc).__name__}: {exc}"])
            self.steps.append(rec)
            (d / "index.json").write_text(json.dumps(self.steps, indent=1))
            step_metrics = dict(metrics or {})
            if blocks is not None:
                step_metrics.setdefault("blocks", int(blocks.n_blocks))
            self.emit_trace(f"{method}.{label}", title=title or f"{method}: {label}", metrics=step_metrics,
                            view={"stage_web": web, "stage_json": f"stages/{stem}.json" if blocks is not None else None},
                            detail={"method": method, "label": label, "note": note},
                            knowledge=knowledge or default_knowledge_for(method, label))
        except Exception as exc:  # noqa: BLE001 - a view must never break the run
            self.decide("stages", f"step {method} {label} not saved", [f"{type(exc).__name__}: {exc}"])

    def save_decisions(self, name: str = "decisions.json") -> Path:
        p = self.path(name)
        p.write_text(json.dumps([asdict(d) for d in self.decisions], indent=1))
        return p


# ------------------------------------------------------------------------------------------- contracts
@runtime_checkable
class Detector(Protocol):
    name: str
    params: dict[str, ParamSpec]

    def detect(self, geo: Geometry, params: dict, ctx: Context) -> list[Feature]: ...


@runtime_checkable
class Strategy(Protocol):
    """Geometry -> BlockStructure (topology and corner positions; discretisation and fill come later)."""

    name: str
    params: dict[str, ParamSpec]

    def applicable(self, geo: Geometry, features: list[Feature]) -> Score: ...

    def run(self, geo: Geometry, features: list[Feature], params: dict, ctx: Context) -> BlockStructure: ...


@runtime_checkable
class Op(Protocol):
    """BlockStructure -> BlockStructure (collapse, ogrid/pillow, split)."""

    name: str
    params: dict[str, ParamSpec]

    def applicable(self, bs: BlockStructure, geo: Geometry) -> Score: ...

    def apply(self, bs: BlockStructure, geo: Geometry, params: dict, ctx: Context) -> BlockStructure: ...


@runtime_checkable
class Discretiser(Protocol):
    """Sets edge_cells (sheet-consistent) and edge_grading."""

    name: str
    params: dict[str, ParamSpec]

    def apply(self, bs: BlockStructure, geo: Geometry, params: dict, ctx: Context) -> BlockStructure: ...


@runtime_checkable
class Filler(Protocol):
    """Builds the fine grids (``grids``, ``fine_points``) of a discretised structure."""

    name: str
    params: dict[str, ParamSpec]

    def fill(self, bs: BlockStructure, geo: Geometry, params: dict, ctx: Context) -> BlockStructure: ...


@runtime_checkable
class Exporter(Protocol):
    name: str
    params: dict[str, ParamSpec]
    formats: tuple[str, ...]

    def write(self, bs: BlockStructure, path: Path, params: dict, ctx: Context) -> list[Path]: ...


@runtime_checkable
class InterfacePlugin(Protocol):
    """Coupling between two components. Step 1 only asks whether a pairing is possible; patch and
    solver-dict export follow in roadmap step 2."""

    name: str
    params: dict[str, ParamSpec]

    def requirements(self, a: Geometry, b: Geometry, params: dict) -> Score: ...


@runtime_checkable
class BuildingBlock(Protocol):
    """A step of a composite blocking: results of earlier steps -> a result (an input description, a surface
    layout, or a Part of the block structure); see hexdp.blocks."""

    name: str
    params: dict[str, ParamSpec]

    def run(self, inputs: dict, params: dict, ctx: Context) -> Any: ...


CONTRACTS: dict[str, type] = {
    "detectors": Detector,
    "strategies": Strategy,
    "ops": Op,
    "discretisers": Discretiser,
    "fillers": Filler,
    "exporters": Exporter,
    "interfaces": InterfacePlugin,
    "blocks": BuildingBlock,
}


def validate(kind: str, obj: Any) -> list[str]:
    """Contract violations of ``obj`` as plugin kind ``kind`` (empty list: fine)."""
    proto = CONTRACTS[kind]
    problems = []
    if not isinstance(getattr(obj, "name", None), str) or not obj.name:
        problems.append("missing a non-empty 'name'")
    params = getattr(obj, "params", None)
    if not isinstance(params, dict):
        problems.append("missing a 'params' dict of ParamSpec")
    else:
        bad = [k for k, v in params.items() if not isinstance(v, ParamSpec)]
        if bad:
            problems.append(f"params not given as ParamSpec: {bad}")
    for meth in _methods(proto):
        if not callable(getattr(obj, meth, None)):
            problems.append(f"missing method '{meth}'")
    if kind == "exporters" and not isinstance(getattr(obj, "formats", None), tuple):
        problems.append("missing 'formats' tuple")
    return problems


def resolve_params(spec: dict[str, ParamSpec], given: dict | None) -> dict:
    """Defaults filled in, unknown keys and out-of-range values rejected with a clear message."""
    given = dict(given or {})
    unknown = sorted(set(given) - set(spec))
    if unknown:
        raise ValueError(f"unknown parameter(s) {unknown}; known: {sorted(spec)}")
    out = {}
    for k, s in spec.items():
        v = given.get(k, s.default)
        if s.choices is not None and v not in s.choices:
            raise ValueError(f"{k}={v!r} not in {s.choices}")
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            if s.lower is not None and v < s.lower or s.upper is not None and v > s.upper:
                raise ValueError(f"{k}={v} outside [{s.lower}, {s.upper}]")
        if s.kind == "path" and v:
            # stages run in their own working directory: a relative path would point elsewhere there
            v = Path(os.path.expandvars(str(v))).expanduser()
            if not v.exists():
                raise FileNotFoundError(f"{k}: no such file or directory: {v}")
            v = str(v.absolute())
        out[k] = v
    return out


def describe(obj: Any) -> dict:
    """JSON-ready description of a plugin: name, doc, params (for the CLI, the MCP server, a UI)."""
    doc = (getattr(obj, "__doc__", None) or type(obj).__doc__ or "").strip()
    return {
        "name": obj.name,
        "doc": doc.split("\n\n")[0],
        "params": {k: {kk: vv for kk, vv in asdict(v).items() if vv is not None} for k, v in obj.params.items()},
    }


def _methods(proto) -> list[str]:
    return [m for m, v in vars(proto).items() if callable(v) and not m.startswith("_")]
