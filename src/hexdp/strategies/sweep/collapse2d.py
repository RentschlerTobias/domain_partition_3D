"""2D chord collapse of the swept section layout (greedy, validity-guarded).
A chord = the band of blocks between two neighbouring parallel coordinate lines of the parameter layout.
Collapsing it = merging the two coordinate groups (both get the mean physical coordinate).
Accepted if: parameter polygon valid, arrangement rectangular + T-junction free, block count drops, and the
Winslow re-fit of the sections at the guard phis has 0 inverted quads and min sJ >= GUARD.
With --layer-slits (the C/O-layer meshers, phi_sweep): free slits whose sides each touch only one block get a
straight vertex in their middle (layout2d.abstract slit_mid, stored in layout_final.json) and merges that would make
a free slit degenerate again are rejected (the layer blocks would have identical corners).
usage: python3 collapse2d.py [guard_sJ] [h] [--dir CASE] [--out DIR] [--workers N] [--layer-slits]
       -> layout_final.json (CASE holds sections/; default: the working directory; DIR default CASE)"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time

from hexdp.strategies.sweep.layout2d import *  # noqa: F401,F403

# Module state used by the guard workers (fork): set by setup() before the pool starts.
GUARD = 0.1
H = 0.15
LAYER_SLITS = False
SLIT_MID = []
secs = ml = ab = CHECK = None


def setup(case_dir=".", guard_sj=0.1, h=0.15, layer_slits=False):
    global GUARD, H, secs, ml, ab, CHECK, LAYER_SLITS, SLIT_MID
    GUARD, H, LAYER_SLITS = guard_sj, h, layer_slits
    secs = load_sections(f"{case_dir}/sections/sec_*.json"); ml = mean_loops(secs)
    SLIT_MID = []
    ab = abstract(ml)
    if layer_slits:                               # initial layout: free slits that need a middle vertex
        lay = Layout(ml, ab, [])
        if lay.valid()[0]:
            lay.arrangement()
            SLIT_MID = lay.degenerate_slits()
            if SLIT_MID:
                print(f"slit_mid: free slits {SLIT_MID} touch one block per side -> middle vertex", flush=True)
                ab = abstract(ml, slit_mid=SLIT_MID)
    CHECK = [k for k, (phi, _) in enumerate(secs) if phi in (0.0, 10.0, 20.0, 30.0, 45.0, 60.0, 90.0)]


def evaluate(merges):
    lay = Layout(ml, ab, merges)
    ok, why = lay.valid()
    if not ok:
        return None, why
    try:
        nb = lay.arrangement()
    except RuntimeError as e:
        return None, str(e)
    if lay.tjunctions:
        return None, f"{lay.tjunctions} T-junctions"
    if LAYER_SLITS:
        bad = lay.degenerate_slits()
        if bad:
            return None, f"free slits {bad} touch one block per side (identical layer corners)"
    return lay, nb


def guard(merges):
    lay, nb = evaluate(merges)
    m = Mesh2D(lay, H)
    worst = (1e9, 1.0)
    for k in CHECK:
        X = m.solve(secs[k][1], iters=6000); sj = m.quality(X)
        worst = min(worst, (int((sj <= 0).sum()) * -1, float(sj.min())), key=lambda w: (w[0], w[1]))
        if (sj <= 0).any() or sj.min() < GUARD:
            return merges, nb, False, float(sj.min()), secs[k][0]
    return merges, nb, True, worst[1], None


def candidates(lay):
    out = []
    for ax, gname in ((0, "groups0"), (1, "groups1")):
        g = getattr(lay, gname)
        vals = sorted((lay.U[mem[0], ax], root) for root, mem in g.items())
        for (v0, r0), (v1, r1) in zip(vals[:-1], vals[1:]):
            out.append((abs(v1 - v0), (ax, r0, r1)))
    return [c for _, c in sorted(out)]


def neutral_pass(merges, log):
    # count-neutral pass: merge neighbouring coordinates closer than the mesh size (removes 1-cell slivers
    # from the fine grid without changing the block structure)
    lay, nb = evaluate(merges)
    for c in candidates(lay):
        ax, a, b = c
        if abs(lay.U[a, ax] - lay.U[b, ax]) >= H:
            continue
        l2, n2 = evaluate(merges + [c])
        if l2 is not None and n2 <= nb:
            r = guard(merges + [c])
            print(f"  neutral merge ax {'rz'[ax]} {lay.U[a, ax]:.4f}/{lay.U[b, ax]:.4f}: {'OK' if r[2] else 'REJECT'} min sJ {r[3]:.3f}", flush=True)
            if r[2]:
                merges = merges + [c]; lay, nb = evaluate(merges)
                log.append(dict(step=len(log), blocks=nb, merge=[int(x) for x in c], neutral=True, min_sJ=r[3]))
    return merges


def run(case_dir=".", out=None, guard_sj=0.1, h=0.15, workers=8, layer_slits=False):
    """Greedy chord collapse of the section layout of ``case_dir``; writes layout_final.json to ``out``."""
    setup(case_dir, guard_sj, h, layer_slits)
    merges = []; log = []
    lay, nb = evaluate(merges)
    if lay is None:                                   # evaluate returns (None, reason)
        raise SystemExit(f"collapse2d: the initial section layout is not valid: {nb}")
    print(f"initial: {nb} blocks, {len(lay.rays)} rays", flush=True)
    log.append(dict(step=0, blocks=nb, merges=[]))
    pool = mp.Pool(workers)
    merges = neutral_pass(merges, log)
    while True:
        lay, nb = evaluate(merges)
        tries = []
        for c in candidates(lay):
            l2, n2 = evaluate(merges + [c])
            if l2 is not None and n2 < nb:
                tries.append((n2, c))
        print(f"  {nb} blocks: {len(tries)} count-reducing candidates", flush=True)
        if not tries:
            break
        res = pool.map(guard, [merges + [c] for _, c in tries])
        good = [(r[1], -r[3], r[0]) for r in res if r[2]]
        for r in res:
            ax, a, b = r[0][-1]
            print(f"     merge ax {'rz'[ax]} {lay.U[a, ax]:.3f}/{lay.U[b, ax]:.3f}: blocks {r[1]} "
                  f"{'OK' if r[2] else 'REJECT'} min sJ {r[3]:.3f}" + (f" (phi {r[4]})" if not r[2] else ""), flush=True)
        if not good:
            break
        good.sort()
        n2, negq, mg = good[0]
        c = mg[-1]
        log.append(dict(step=len(log), blocks=n2, merge=[int(c[0]), int(c[1]), int(c[2])],
                        coords=[float(lay.U[c[1], c[0]]), float(lay.U[c[2], c[0]])], min_sJ=-negq))
        merges = mg
        print(f"  accepted: ax {'rz'[c[0]]} {lay.U[c[1], c[0]]:.3f} ~ {lay.U[c[2], c[0]]:.3f} -> {n2} blocks", flush=True)
    merges = neutral_pass(merges, log)
    lay, nb = evaluate(merges)
    json.dump(dict(guard=GUARD, h=H, merges=[[int(x) for x in m_] for m_ in merges], blocks=nb, log=log,
                   slit_mid=[int(x) for x in SLIT_MID]),
              open(f"{out or case_dir}/layout_final.json", "w"), indent=1)
    print("final", nb, "blocks")
    return dict(merges=merges, blocks=nb, log=log)


def main(argv=None):
    ap = argparse.ArgumentParser(description="2D chord collapse of the swept section layout")
    ap.add_argument("guard_sj", type=float, nargs="?", default=0.1)
    ap.add_argument("h", type=float, nargs="?", default=0.15)
    ap.add_argument("--dir", default=os.getcwd())
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--layer-slits", action="store_true", help="free slits get a C/O layer (see module doc)")
    a = ap.parse_args(argv)
    run(a.dir, a.out, a.guard_sj, a.h, a.workers, a.layer_slits)


if __name__ == "__main__":
    main()
