"""Reuse the collapsed 2D layout of a reference sample (family template) on another sample's sections.

The 2D chord collapse (collapse2d) is greedy and guarded by the quality of the sample at hand, so two samples of a
parametrised family can end with different block counts. For a dataset the block count must not change: the
template's merges (pairs of coordinate groups of the rectilinear abstraction) are applied to the new sections when
the abstraction has the same signature (same loops, segments, corner valences). The quality is then measured on the
result (sweep3d_c), not used to change the topology.

usage: python -m hexdp.strategies.phi_sweep.layout_template --dir CASE --template REF/layout_final.json
       -> CASE/layout_final.json (with "template": REF path) or exit 1 with the reason
"""
from __future__ import annotations

import json
import os
import sys

from hexdp.strategies.sweep.layout2d import Layout, abstract, load_sections, mean_loops


def signature(ab):
    """per loop: direction, valence and kind of every parameter edge (the merges refer to these vertex ids)"""
    return [[(float(e["D"]) % 360, int(e["v"]), e["vkind"]) for e in L["edges"]] for L in ab]


def abstraction(case_dir, slit_mid=()):
    secs = load_sections(f"{case_dir}/sections/sec_*.json")
    ml = mean_loops(secs)
    return ml, abstract(ml, slit_mid=slit_mid)


def apply(case_dir, template):
    T = json.load(open(template))
    slit_mid = T.get("slit_mid", [])
    ml, ab = abstraction(case_dir, slit_mid)
    tdir = os.path.dirname(os.path.abspath(template))
    if os.path.isdir(f"{tdir}/sections"):
        sig_t = signature(abstraction(tdir, slit_mid)[1])
        if signature(ab) != sig_t:
            raise RuntimeError("the rectilinear abstraction differs from the template's (corners / valences)")
    merges = [tuple(x) for x in T["merges"]]
    lay = Layout(ml, ab, merges)
    ok, why = lay.valid()
    if not ok:
        raise RuntimeError(f"template merges invalid on this sample: {why}")
    nb = lay.arrangement()
    if lay.tjunctions:
        raise RuntimeError(f"template merges give {lay.tjunctions} T-junctions")
    if T.get("blocks") is not None and nb != T["blocks"]:
        raise RuntimeError(f"template gives {nb} blocks here, {T['blocks']} on the template sample")
    out = dict(guard=T.get("guard"), h=T.get("h"), merges=[list(m) for m in merges], blocks=nb,
               template=str(template), log=[], slit_mid=list(slit_mid))
    json.dump(out, open(f"{case_dir}/layout_final.json", "w"), indent=1)
    return nb


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", required=True)
    ap.add_argument("--template", required=True)
    a = ap.parse_args(argv)
    try:
        nb = apply(a.dir, a.template)
    except (RuntimeError, AssertionError, KeyError, IndexError) as ex:
        print(f"[layout_template] FAILED: {ex}", flush=True)
        return 1
    print(f"[layout_template] {nb} blocks from {a.template}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
