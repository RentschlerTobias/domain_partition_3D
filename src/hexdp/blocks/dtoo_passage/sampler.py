"""Parameter-box sampler for the passage machines (scrambled Sobol, decided 2026-11-21).

canada : every gv / ru / draft-tube constant of the state E1_12685 +-10 % of |value| (+-0.033 where the value is 0),
         clipped to the dtOO slider bounds [min, max] of the XML (a bound is ignored when the state value lies
         outside it); mesh / channel constants and nBlades stay fixed; constraint cV_r_1_dt_hub_* >= cV_r_2_dt_hub_*
         (the pair is sorted).
radmer : every numeric entry of configMeas / configGuideVane / configRunner times one factor U(0.9, 1.1) per
         parameter (applied to all list entries, as ConfigOptimization.varConfig); nBlades gv 21-27, ru 12-18
         (uniform integers). Labels, regChannel, orientation, adjustRadius, spanwiseCuts and configMeridional fixed.
"""

from __future__ import annotations

import glob
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

REL = 0.10
ZERO_ABS = 0.033
NBLADES = {"gv": (21, 27), "ru": (12, 18)}
FIX = {"label", "regChannel", "orientation", "adjustRadius", "nBlades", "spanwiseCuts_mp", "spanwiseCuts_td"}
CANADA_MESH = re.compile(r"nElem|grid|Grading|firstElement|nBoundary|charC?L|lcInt|meshBlock|divide|stepN|mplane|nBlades"
                         r"|_in$|_out$|_le$|_te$|le>te|ruFine|gvFine|Mech")


def _sobol(d: int, n: int, seed: int) -> np.ndarray:
    from scipy.stats import qmc
    return qmc.Sobol(d=d, scramble=True, seed=seed).random(n)


def canada_box(case: str | Path | None = None):
    from .canada import CASE, STATE
    case = Path(case or CASE)
    st = [s for s in ET.parse(case / f"{STATE}.xml").getroot().iter("state") if s.get("label") == STATE][0]
    v = {}
    for c in st.iter():
        try:
            v[c.get("label")] = float(c.get("value"))
        except (TypeError, ValueError):
            pass
    bounds = {}
    for f in glob.glob(str(case / "xml/*.xml")) + [str(case / "machine.xml")]:
        for c in ET.parse(f).getroot().iter("constValue"):
            try:
                bounds[c.get("label")] = (float(c.get("min")), float(c.get("max")))
            except (TypeError, ValueError):
                pass
    labels = sorted(k for k in v if k and (k.startswith(("cV_ru_", "cV_gv_")) or "_dt" in k)
                    and not CANADA_MESH.search(k))
    c = np.array([v[k] for k in labels])
    w = np.where(c == 0, ZERO_ABS, REL * np.abs(c))
    lo, hi = c - w, c + w
    for i, k in enumerate(labels):
        if k in bounds:
            a, b = bounds[k]
            if a <= c[i]:
                lo[i] = max(lo[i], a)
            if c[i] <= b:
                hi[i] = min(hi[i], b)
    return labels, lo, hi, c


def canada_samples(n: int, seed: int, case=None) -> tuple[list, dict]:
    labels, lo, hi, c = canada_box(case)
    rows = lo + _sobol(len(labels), n, seed) * (hi - lo)
    out = []
    for row in rows:
        p = {k: round(float(x), 7) for k, x in zip(labels, row)}
        for k in list(p):                                    # hub constraint r_1 >= r_2
            if "_r_1_dt_hub_" in k:
                k2 = k.replace("_r_1_", "_r_2_")
                if k2 in p and p[k] < p[k2]:
                    p[k], p[k2] = p[k2], p[k]
        out.append(p)
    box = {k: [float(a), float(b), float(x)] for k, a, b, x in zip(labels, lo, hi, c)}
    return out, box


def radmer_defaults() -> dict:
    from .radmer import CONFIG, DEMO, _imports
    _, CO, _ = _imports()
    meas, mer, gv, ru, lay = CO.Config().getConfig()
    return {"configMeas": meas, "configGuideVane": gv, "configRunner": ru}


def radmer_samples(n: int, seed: int, defaults: dict | None = None) -> tuple[list, dict]:
    d = defaults or radmer_defaults()
    names = [(sec, k) for sec in ("configMeas", "configGuideVane", "configRunner") for k, val in d[sec].items()
             if k not in FIX and not isinstance(val, (bool, str))]
    U = _sobol(len(names) + 2, n, seed)
    out = []
    for row in U:
        p = {"configMeas": {}, "configGuideVane": {}, "configRunner": {}}
        for (sec, k), u in zip(names, row[:-2]):
            f = 1 - REL + 2 * REL * u
            val = d[sec][k]
            p[sec][k] = [round(x * f, 6) for x in val] if isinstance(val, list) else round(val * f, 6)
        for sec, part, u in (("configGuideVane", "gv", row[-2]), ("configRunner", "ru", row[-1])):
            a, b = NBLADES[part]
            p[sec]["nBlades"] = int(min(b, a + int(u * (b - a + 1))))
        out.append(p)
    box = {}
    for sec, k in names:
        v = np.asarray(d[sec][k], float)
        box[f"{sec}.{k}"] = [np.minimum((1 - REL) * v, (1 + REL) * v).tolist(),
                             np.maximum((1 - REL) * v, (1 + REL) * v).tolist()]
    box.update({"configGuideVane.nBlades": list(NBLADES["gv"]), "configRunner.nBlades": list(NBLADES["ru"])})
    return out, box


def sample(machine: str, n: int, seed: int, out: Path, **kw) -> list[Path]:
    """Write <out>/s_00 ... params.json + <out>/box.json; returns the sample directories."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows, box = canada_samples(n, seed, kw.get("case")) if machine == "canada" else radmer_samples(n, seed)
    dirs = []
    for i, p in enumerate(rows):
        d = out / f"s_{i:02d}"
        d.mkdir(exist_ok=True)
        (d / "params.json").write_text(json.dumps(p, indent=1))
        dirs.append(d)
    (out / "box.json").write_text(json.dumps({"machine": machine, "seed": seed, "n": n, "box": box}, indent=1))
    return dirs
