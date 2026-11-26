"""CLI of ``dtoo_passage`` (run with the dtOO python: LD_LIBRARY_PATH=/dtOO-install/lib
PYTHONPATH=/dtOO-install/scripts/python:/dtOO-install/lib /opt/venv-dtoo/bin/python -m hexdp.blocks.dtoo_passage ...).

  --machine canada|radmer --part gv|ru PARAMS.json --out DIR      build one passage ('-' or '{}' = default design)
  sample --machine canada|radmer --n N --seed S --out DIR         write N parameter files (s_00 ...) + box.json
Exit code 0 only when report.json has status ok."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

MACHINES = ("canada", "radmer")
PARTS = ("gv", "ru")


def _build_parser():
    ap = argparse.ArgumentParser(prog="python -m hexdp.blocks.dtoo_passage", description=__doc__.split("\n\n")[0])
    ap.add_argument("params", help="parameter JSON ('-' = default design)")
    ap.add_argument("--machine", required=True, choices=MACHINES)
    ap.add_argument("--part", required=True, choices=PARTS)
    ap.add_argument("--out", required=True)
    return ap


def _sample_parser():
    ap = argparse.ArgumentParser(prog="python -m hexdp.blocks.dtoo_passage sample")
    ap.add_argument("--machine", required=True, choices=MACHINES)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    return ap


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "sample":
        a = _sample_parser().parse_args(argv[1:])
        if a.n < 1:
            print("--n must be >= 1", file=sys.stderr)
            return 2
        from .sampler import sample
        dirs = sample(a.machine, a.n, a.seed, Path(a.out))
        print(f"{len(dirs)} samples in {a.out}")
        return 0
    a = _build_parser().parse_args(argv)
    params = {} if a.params == "-" else json.loads(Path(a.params).read_text())
    from . import adapter, run_passage
    rep = run_passage(adapter(a.machine), a.part, params, Path(a.out))
    print(json.dumps({k: v for k, v in rep.items() if k not in ("cells", "traceback")}))
    return 0 if rep["status"] == "ok" else 1
