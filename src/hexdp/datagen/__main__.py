"""CLI of the family dataset generation (see hexdp.datagen.family).

  python -m hexdp.datagen sample WF.yaml --out DIR [--params P.json] [--cores 1]
        one sample (geometry -> blocks -> gate -> recovery -> checkMesh -> sample.npz) into DIR
  python -m hexdp.datagen batch WF.yaml --out DATASET --seed S --pool N [--n-valid K] --cpus 0-31
        [--cpus-per-lane 1] [--timeout 3600]
        parameter pool of N seeded sets in DATASET/params/, one process per sample pinned to its lane's CPUs
        (taskset), stops scheduling when K samples passed (0 = run the whole pool) or when DATASET/STOP exists;
        DATASET/status.txt is rewritten every minute and after every sample, DATASET/index.json at the end.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def _cpus(spec: str) -> list[int]:
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def cmd_sample(a) -> int:
    from hexdp.datagen.family import run_sample
    rep = run_sample(a.workflow, a.out, params_file=a.params, sample_id=a.id, cores=a.cores, cpu_list=a.cpu_list,
                     keep_foam=a.keep_foam)
    print(json.dumps({k: rep.get(k) for k in ("sample", "status", "path", "gate", "time_s", "error")}, default=float))
    return 0 if rep["status"] == "ok" else 1


def _status(ds: Path, rows: dict, running: dict, pool: int, t0: float, note: str = ""):
    by = {}
    for r in rows.values():
        by[r["status"]] = by.get(r["status"], 0) + 1
    lines = [f"updated {time.strftime('%Y-%m-%d %H:%M:%S')}  elapsed {int(time.time() - t0)} s  {note}",
             f"pool {pool}  finished {len(rows)}  running {len(running)}  " +
             "  ".join(f"{k} {v}" for k, v in sorted(by.items())),
             "running: " + " ".join(f"{s}@{c}" for s, (_p, c, _t) in sorted(running.items()))]
    for s in sorted(rows)[-10:]:
        r = rows[s]
        g = r.get("gate") or {}
        lines.append(f"  {s} {r['status']} path={r.get('path')} min_sj={g.get('min_sj')} "
                     f"nonortho={g.get('max_non_orthogonality')} t={r.get('time_s')}")
    tmp = ds / "status.txt.tmp"
    tmp.write_text("\n".join(lines) + "\n")
    os.replace(tmp, ds / "status.txt")


def cmd_batch(a) -> int:
    from hexdp.datagen.family import load_family, sample_params, sampler_box
    wf = Path(a.workflow).resolve()
    fam = load_family(wf)["family"]
    ds = Path(a.out).resolve()
    (ds / "params").mkdir(parents=True, exist_ok=True)
    (ds / "samples").mkdir(exist_ok=True)
    ids = [f"{a.prefix}{i:04d}" for i in range(a.pool)]
    if not (ds / "params" / f"{ids[-1]}.json").exists():
        for sid, p in zip(ids, sample_params(fam, a.pool, a.seed)):
            (ds / "params" / f"{sid}.json").write_text(json.dumps(p, indent=1))
        (ds / "params" / "box.json").write_text(json.dumps(sampler_box(fam), indent=1))
    (ds / "batch.json").write_text(json.dumps({"workflow": str(wf), "seed": a.seed, "pool": a.pool,
                                                "n_valid": a.n_valid, "cpus": a.cpus,
                                                "cpus_per_lane": a.cpus_per_lane, "timeout_s": a.timeout,
                                                "start": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1))
    cpus = _cpus(a.cpus)
    lanes = [cpus[i:i + a.cpus_per_lane] for i in range(0, len(cpus) - a.cpus_per_lane + 1, a.cpus_per_lane)]
    free = [",".join(map(str, ln)) for ln in lanes]
    rows: dict = {}
    for sid in ids:                                          # resume: finished samples are kept
        rj = ds / "samples" / sid / "report.json"
        if rj.exists():
            r = json.loads(rj.read_text())
            if r.get("status") != "running":
                rows[sid] = r
    todo = [s for s in ids if s not in rows]
    running: dict = {}
    t0 = time.time()
    last = 0.0
    py = sys.executable
    note = ""
    while todo or running:
        n_ok = sum(r["status"] == "ok" for r in rows.values())
        stop = (ds / "STOP").exists()
        enough = a.n_valid and n_ok + len(running) >= a.n_valid
        while todo and free and not stop and not enough:
            sid = todo.pop(0)
            lane = free.pop(0)
            sd = ds / "samples" / sid
            sd.mkdir(parents=True, exist_ok=True)
            log = open(sd / "run.log", "w")
            cmd = ["taskset", "-c", lane, py, "-m", "hexdp.datagen", "sample", str(wf), "--out", str(sd),
                   "--params", str(ds / "params" / f"{sid}.json"), "--id", sid,
                   "--cores", str(a.cpus_per_lane), "--cpu-list", lane]
            env = dict(os.environ, OMP_NUM_THREADS=str(a.cpus_per_lane), MKL_NUM_THREADS=str(a.cpus_per_lane))
            p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=env)
            running[sid] = (p, lane, time.time())
            enough = a.n_valid and n_ok + len(running) >= a.n_valid
        if stop and not note:
            note = "STOP file: no new samples"
        for sid, (p, lane, ts) in list(running.items()):
            rc = p.poll()
            if rc is None and time.time() - ts > a.timeout:
                os.killpg(p.pid, 9)
                p.wait()
                rc = "timeout"
            if rc is None:
                continue
            del running[sid]
            free.append(lane)
            rj = ds / "samples" / sid / "report.json"
            r = json.loads(rj.read_text()) if rj.exists() else {}
            if rc == "timeout" or r.get("status") in (None, "running"):
                r = {**r, "sample": sid, "status": "timeout" if rc == "timeout" else "died",
                     "time_s": round(time.time() - ts, 1)}
                rj.write_text(json.dumps(r, indent=1, default=float))
            rows[sid] = r
            _status(ds, rows, running, a.pool, t0, note)
        n_ok = sum(r["status"] == "ok" for r in rows.values())
        if a.n_valid and n_ok >= a.n_valid and not running:
            break
        if stop and not running:
            break
        if time.time() - last > 60:
            _status(ds, rows, running, a.pool, t0, note)
            last = time.time()
        time.sleep(2)
    _status(ds, rows, running, a.pool, t0, (note + " done").strip())
    ok = sorted(s for s, r in rows.items() if r["status"] == "ok")
    (ds / "index.json").write_text(json.dumps({"ok": ok, "rows": {s: {k: r.get(k) for k in
                                               ("status", "path", "gate", "time_s", "error")}
                                               for s, r in sorted(rows.items())}}, indent=1, default=float))
    (ds / "done").write_text(time.strftime("%Y-%m-%d %H:%M:%S\n"))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m hexdp.datagen", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("workflow")
    s.add_argument("--out", required=True)
    s.add_argument("--params", default=None)
    s.add_argument("--id", default=None)
    s.add_argument("--cores", type=int, default=1)
    s.add_argument("--cpu-list", default=None)
    s.add_argument("--keep-foam", action="store_true")
    b = sub.add_parser("batch")
    b.add_argument("workflow")
    b.add_argument("--out", required=True)
    b.add_argument("--seed", type=int, required=True)
    b.add_argument("--pool", type=int, required=True)
    b.add_argument("--n-valid", type=int, default=0)
    b.add_argument("--cpus", required=True)
    b.add_argument("--cpus-per-lane", type=int, default=1)
    b.add_argument("--timeout", type=float, default=3600)
    b.add_argument("--prefix", default="c_")
    a = ap.parse_args(argv)
    return cmd_sample(a) if a.cmd == "sample" else cmd_batch(a)


if __name__ == "__main__":
    sys.exit(main())
