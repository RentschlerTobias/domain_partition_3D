"""block_opt: optimise a filled block structure through its differentiable TFI with a TMOP objective.

    model = BlockModel(bs)                         # dofs: vertices, edge curves, sheet gradings (hexdp.opt.dof)
    res = optimise(model, metric="mu2", ...)       # Adam on the dofs, surface re-projection every k steps
    bs_new = model.to_structure(res["Y"])

Objective per corner of every fine hex: mu(A W^-1) (tmop.metric) averaged, plus a hinge on the corner
scaled Jacobian for the weakest cells and a small bending term (G1) for edge pairs that continue each other
through a vertex. Phases:
  1. untangle (only if the start has inverted cells): the barrier function with the regularised determinant
     chi(tau, eps) and the eps continuation of Garanzha et al. 2021;
  2. improve: the plain barrier function; a step that inverts a cell is undone and the step size halved.
The best state (most valid, then highest min scaled Jacobian) is kept, never one worse than the start.

Op plugin ``block_opt`` (hexdp.ops): runs after any strategy that delivers fine grids; writes report.json
(before / after: min / mean sJ, inverted cells, boundary deviation, runtime) into its workspace.
"""

from __future__ import annotations

import json
import time

import numpy as np
import torch

from hexdp.contracts import ParamSpec, Score
from hexdp.core.blockstructure import hex_corner_jacobians
from hexdp.opt import tmop
from hexdp.opt.dof import DT, BlockModel

WALL_ROLES = ("wall", "blade", "hub", "shroud")


# ------------------------------------------------------------------ evaluation
def quality(P, H) -> dict:
    sj = hex_corner_jacobians(np.asarray(P)[H]).min(1)
    return {"min_sj": float(sj.min()), "mean_sj": float(sj.mean()), "p1_sj": float(np.quantile(sj, 0.01)),
            "inverted": int((sj <= 0).sum()), "below_005": int((sj < 0.05).sum())}


def boundary_deviation(model, Y) -> dict:
    """How far the new boundary is from the start boundary: max distance of the new boundary nodes to the
    start surfaces (refined start boundary per tag) and of the start boundary nodes to the new boundary
    (nearest new boundary node, which overestimates by up to half a cell), plus the max node move."""
    from scipy.spatial import cKDTree
    Yn = np.asarray(Y.detach().numpy() if torch.is_tensor(Y) else Y)
    b = np.flatnonzero(model.bnode)
    d_new = 0.0
    for t, S in model.surf.items():
        ii = np.unique(np.concatenate([f["ids"].ravel() for f in model.faces if f["boundary"] and f["tag"] == t]))
        _, _, d = S.project(Yn[ii])
        d_new = max(d_new, float(d.max()))
    d_old, _ = cKDTree(Yn[b]).query(model.P0[b])
    d_old0, _ = cKDTree(model.P0[b]).query(model.P0[b], k=2)
    return {"new_to_start_surface_max": d_new, "start_to_new_nodes_max": float(d_old.max()),
            "node_spacing_ref": float(np.median(d_old0[:, 1])),
            "max_move": float(np.linalg.norm(Yn - model.P0, axis=1).max())}


def hausdorff(model, Y, stride: int = 3) -> dict:
    """Two-sided distance between the mesh boundary and the reference surfaces, per surface tag: max
    distance of the boundary nodes to their surface and of the surface's sample points (model.samp: triangle
    corners, trimmed to the part the start boundary covers) to the mesh boundary triangulation of that tag.
    Returns {"max": .., "per_tag": {..}}."""
    from hexdp.core.geometry import TriSurface
    from hexdp.opt.dof import grid_tris
    Yn = np.asarray(Y.detach().numpy() if torch.is_tensor(Y) else Y)
    out = {}
    for t, S in model.surf.items():
        fs = [f for f in model.faces if f["boundary"] and f["tag"] == t]
        ii = np.unique(np.concatenate([f["ids"].ravel() for f in fs]))
        d1 = float(S.project(Yn[ii])[2].max())
        tris = [grid_tris(Yn[f["ids"]]) for f in fs]
        MS = TriSurface(*(np.concatenate([x[i] for x in tris]) for i in range(3)), k=8)
        _, d2 = MS.project(model.samp[model.samp_tag == model.tag_index[t]])
        out[str(t)] = {"mesh_to_surface": d1, "surface_to_mesh": float(d2.max()),
                       "source": model.surface_source.get(t, "")}
    return {"max": max(max(v["mesh_to_surface"], v["surface_to_mesh"]) for v in out.values()), "per_tag": out}


def wall_axis(model, first_height: float) -> torch.Tensor:
    """Per fine cell the local axis normal to a wall face of its block (-1: none)."""
    out = -np.ones(len(model.H), np.int64)
    if first_height <= 0:
        return torch.as_tensor(out)
    off = 0
    for b, G in enumerate(model.grids):
        n = np.array(G.shape) - 1
        idx = np.indices(n).reshape(3, -1).T
        for ax in range(3):
            for sd in (0, 1):
                f = model.faces[model.block_face[(b, ax, sd)]]
                fi = model.bs.face_info.get(f["corner_key"])
                if not f["boundary"] or fi is None or str(getattr(fi.role, "value", fi.role)) not in WALL_ROLES:
                    continue
                hit = idx[:, ax] == (n[ax] - 1 if sd else 0)
                out[off + np.flatnonzero(hit)] = ax
        off += int(np.prod(n))
    return torch.as_tensor(out)


def bending_pairs(model, max_kink_deg: float = 30.0):
    """Edge pairs continuing each other through a vertex (no common block face, start kink below
    max_kink_deg): [(v_fine, next_a, next_b)] fine node ids of the vertex and the first node along each."""
    v_edges = {}
    for k, e in enumerate(model.edges):
        v_edges.setdefault(int(e["ids"][0]), []).append((k, int(e["ids"][1])))
        v_edges.setdefault(int(e["ids"][-1]), []).append((k, int(e["ids"][-2])))
    P = model.P0
    out = []
    for v, lst in v_edges.items():
        for i in range(len(lst)):
            for j in range(i + 1, len(lst)):
                (ka, na), (kb, nb) = lst[i], lst[j]
                if model.edges[ka]["faces"] & model.edges[kb]["faces"]:
                    continue
                if model.edges[ka]["kind"] not in ("inner", "surface") and model.edges[kb]["kind"] not in ("inner", "surface"):
                    continue
                ta, tb = P[na] - P[v], P[nb] - P[v]
                c = -(ta @ tb) / max(np.linalg.norm(ta) * np.linalg.norm(tb), 1e-300)
                if c > np.cos(np.radians(max_kink_deg)):
                    out.append((v, na, nb))
    return torch.as_tensor(np.array(out, np.int64).reshape(-1, 3))


# ------------------------------------------------------------------ optimiser
DEFAULTS = {
    "metric": "mu2", "w_mode": "init", "first_height": 0.0, "dofs": ("vertices", "edges", "grading"),
    "iterations": 300, "time_limit": 180.0, "reproject_every": 10, "sj_target": 0.3,
    "w_hinge": 10.0, "w_g1": 0.01, "untangle_metric": "mu2", "untangle_iterations": 300, "gamma": 0.5,
    "log_every": 10, "history": 20, "hausdorff_tol": 0.05, "w_hausdorff": 100.0,
    "max_drift": 1.0, "adaptive_target": True, "min_drop": 0.02, "hausdorff_max": 0.10, "w_samples": 0.0,
}


class LBFGS:
    """Limited-memory BFGS on a flat vector with a backtracking (Armijo) line search that rejects points
    where the objective is not finite or not valid (tangled cells for a barrier function)."""

    def __init__(self, m=20):
        self.m, self.S, self.Yh = m, [], []

    def direction(self, g):
        q = -g.clone()
        al = []
        for s_, y_ in reversed(list(zip(self.S, self.Yh))):
            r = 1.0 / float(y_ @ s_)
            a_ = r * float(s_ @ q)
            q -= a_ * y_
            al.append((r, a_))
        if self.S:
            q *= float(self.S[-1] @ self.Yh[-1]) / float(self.Yh[-1] @ self.Yh[-1])
        for (s_, y_), (r, a_) in zip(zip(self.S, self.Yh), reversed(al)):
            b_ = r * float(y_ @ q)
            q += (a_ - b_) * s_
        return q

    def push(self, s_, y_):
        if float(s_ @ y_) > 1e-12 * float(y_ @ y_):
            self.S.append(s_)
            self.Yh.append(y_)
            if len(self.S) > self.m:
                self.S.pop(0)
                self.Yh.pop(0)

    def reset(self):
        self.S, self.Yh = [], []


def optimise(model: BlockModel, verbose: bool = True, **kw) -> dict:
    p = {**DEFAULTS, **{k: v for k, v in kw.items() if v is not None}}
    t_start = time.time()
    H = model.Ht
    model.reproject()
    with torch.no_grad():
        Y0 = model.fill()
        A0 = tmop.corner_jacobians(Y0[H])
    q_input = quality(model.P0, model.H)
    q_start = quality(Y0.numpy(), model.H)
    if p["w_mode"] == "init":
        L = tmop.lengths_init(A0)
    elif p["w_mode"] == "cube":
        L = tmop.lengths_cube(A0)
    elif p["w_mode"] == "bl":
        L = tmop.lengths_bl(A0, wall_axis(model, float(p["first_height"])), float(p["first_height"]))
    else:
        raise ValueError(f"w_mode '{p['w_mode']}': expected init, cube or bl")
    L = torch.where(L > 1e-12, L, L.mean())          # a degenerate start corner gets a sane target size
    Winv = tmop.target_inverse(L)
    pairs = bending_pairs(model) if p["w_g1"] > 0 else torch.zeros(0, 3, dtype=torch.long)
    params = model.params(tuple(p["dofs"]))
    sizes = [x.numel() for x in params]
    # chord error bound: the start's largest boundary-quad deviation from the surface, plus a tolerance
    chord_max = float(model.chord0.max()) * (1 + float(p["hausdorff_tol"]))
    chord_max = max(chord_max, 1e-9 * model.scale)
    # surface -> mesh bound: the start's largest sample distance, plus the tolerance
    samp_max = (model.samp_tagmax0 * (1 + float(p["hausdorff_tol"]))).clamp(min=1e-9 * model.scale)
    log = []

    def get_x():
        return torch.cat([x.detach().reshape(-1) for x in params])

    def set_x(v):
        with torch.no_grad():
            o = 0
            for x, n in zip(params, sizes):
                x.copy_(v[o:o + n].reshape(x.shape))
                o += n

    def objective(eps, name, grad=True):
        for x in params:
            x.grad = None
        with torch.set_grad_enabled(grad):
            Y = model.fill()
            A = tmop.corner_jacobians(Y[H])
            sj = tmop.scaled_jacobian(A)
            T = A @ Winv
            mu = tmop.metric(T, name, eps, gamma=p["gamma"])
            loss = mu.mean() + p["w_hinge"] * (torch.relu(target["t"] - sj) ** 2).sum()
            if p["w_hausdorff"] > 0 and model.Rq is not None:
                ch = model.chord_error(Y)
                loss = loss + p["w_hausdorff"] * ((torch.relu(ch - chord_max) / chord_max) ** 2).sum()
                se = model.sample_error(Y)
                loss = loss + p["w_samples"] * ((torch.relu(se - samp_max) / samp_max) ** 2).sum()
            if len(pairs):
                ta, tb = Y[pairs[:, 1]] - Y[pairs[:, 0]], Y[pairs[:, 2]] - Y[pairs[:, 0]]
                c = -(ta * tb).sum(-1) / (ta.norm(dim=-1) * tb.norm(dim=-1)).clamp(min=1e-300)
                loss = loss + p["w_g1"] * (1 - c).mean()
            if grad and torch.isfinite(loss):
                loss.backward()
        g = torch.cat([x.grad.reshape(-1) if x.grad is not None else torch.zeros(n, dtype=DT)
                       for x, n in zip(params, sizes)]) if grad else None
        smin = sj.detach().min(1).values
        drift = 0.0
        if model.R is not None:
            pr = model.proj_rows
            drift = float(((Y.detach()[pr] - model.Y_r[pr]).norm(dim=-1) / model.h_node[pr]).max()) if len(pr) else 0.0
        info = {"loss": float(loss.detach()), "tau_min": float(tmop.det3(T.detach()).min()), "drift": drift,
                "inverted": int((smin <= 0).sum()), "min_sj": float(smin.min())}
        return info, g

    def key(info):
        return (-info["inverted"], info["min_sj"])

    best = None
    it_total, n_back = 0, 0
    # hinge target: just above the current weakest cells (a fixed target trades the minimum for many
    # moderately weak cells), raised as the minimum rises, capped at sj_target
    target = {"t": float(p["sj_target"])}

    def retarget():
        if p["adaptive_target"] and best is not None and best[0][0] == 0:
            m = best[0][1]
            target["t"] = float(min(p["sj_target"], max(2 * m + 0.02, m + 0.05)))

    def run_phase(name, eps_fn, iters, barrier, stop_untangled=False, tmax=None):
        nonlocal best, it_total, n_back
        opt = LBFGS(p["history"])
        every, drift_max = int(p["reproject_every"]), float(p["max_drift"])
        last_rp = 0
        x = get_x()
        eps = eps_fn(None)
        if best is not None and barrier:
            retarget()
        info, g = objective(eps, name)
        if best is None or key(info) > best[0]:
            best = (key(info), model.state())
        if barrier:
            retarget()
            info, g = objective(eps, name)
        floor = (1 - p["min_drop"]) * info["min_sj"]
        for it in range(int(iters)):
            if time.time() - t_start > (tmax or p["time_limit"]):
                break
            if stop_untangled and info["inverted"] == 0 and info["tau_min"] > 0:
                break
            if it and it - last_rp >= every:
                last_rp = it
                model.reproject()
                x = get_x()
                info, g = objective(eps, name)
                opt.reset()
                # only re-projected states are real (every boundary node on its surface): the best is taken here
                if key(info) > best[0]:
                    best = (key(info), model.state())
                if barrier:
                    t_old = target["t"]
                    retarget()
                    if target["t"] != t_old:
                        info, g = objective(eps, name)
                    floor = (1 - p["min_drop"]) * min(best[0][1], info["min_sj"])
                if barrier and not (np.isfinite(info["loss"]) and info["tau_min"] > 0):
                    # the projection tangled a cell (the tangent planes were too far off): back to the best
                    # state, re-project more often and allow less drift
                    model.set_state(best[1])
                    x = get_x()
                    info, g = objective(eps, name)
                    every, drift_max = max(2, every // 2), max(0.05, drift_max / 2)
            d = opt.direction(g)
            if float(d @ g) >= 0:
                opt.reset()
                d = -g
            # quasi-Newton step 1; without history a move of at most 0.05 local length units
            a_ = 1.0 if opt.S else 0.05 / max(float(d.abs().max()), 1e-30)
            ok = False
            for _ in range(40):
                set_x(x + a_ * d)
                new, g_new = objective(eps, name)
                fin = (np.isfinite(new["loss"]) and (new["tau_min"] > 0 or not barrier)
                       and (new["drift"] <= drift_max or not barrier)
                       and (not barrier or new["min_sj"] >= floor))   # the minimum must not drop
                if fin and new["loss"] <= info["loss"] + 1e-4 * a_ * float(d @ g):
                    ok = True
                    break
                a_ *= 0.5
                n_back += 1
            if not ok:
                set_x(x)
                if opt.S:
                    opt.reset()
                    continue
                break
            opt.push((a_ * d), g_new - g)
            x, g, info = get_x(), g_new, new
            it_total += 1
            if not barrier:
                e_new = eps_fn(info)
                if e_new != eps:                         # the objective changed: re-evaluate, restart the history
                    eps = e_new
                    info, g = objective(eps, name)
                    opt.reset()
            if verbose and it % p["log_every"] == 0:
                print(f"[block_opt] {('untangle' if not barrier else 'improve'):8s} {it:4d} loss {info['loss']:.6g} "
                      f"min sJ {info['min_sj']:.4f} inv {info['inverted']} eps {eps:.2g} step {a_:.2g} "
                      f"best {best[0][1]:.4f} t {time.time() - t_start:.0f}s", flush=True)
                log.append({"phase": "improve" if barrier else "untangle", "it": it, **info})
        model.reproject()
        info, _ = objective(eps, name, grad=False)
        if key(info) > best[0]:
            best = (key(info), model.state())

    # ---------------- phase 1: untangle (regularised barrier, eps continuation)
    if q_start["inverted"] > 0:
        state = {"eps": None}

        def eps_fn(info):
            if info is None:
                with torch.no_grad():
                    tau = tmop.det3(A0 @ Winv)
                state["eps"] = float(max(1e-3, 2 * float((-tau.min()).clamp(min=0))))
            elif info["tau_min"] < 0:
                c_min = float(tmop.chi(torch.tensor(info["tau_min"]), state["eps"]))
                state["eps"] = max(min(state["eps"], tmop.untangle_eps(info["tau_min"], 0.1, state["eps"], c_min)), 1e-8)
            return state["eps"]
        run_phase(p["untangle_metric"], eps_fn, p["untangle_iterations"], barrier=False, stop_untangled=True,
                  tmax=p["time_limit"] / 2)
        model.set_state(best[1])
    # ---------------- phase 2: improve (plain barrier)
    if best is None or best[0][0] == 0:
        run_phase(p["metric"], lambda info: 0.0, p["iterations"], barrier=True)
    model.set_state(best[1])
    with torch.no_grad():
        Y_lin = model.fill()
    model.reproject()
    with torch.no_grad():
        Y = model.fill()
    q_end = quality(Y.numpy(), model.H)
    jump = np.linalg.norm((Y - Y_lin).numpy(), axis=1)
    q_end["reprojection_jump_max"] = float(jump.max())
    if verbose:
        j = int(jump.argmax())
        print(f"[block_opt] final re-projection: max jump {jump.max():.3g} at node {j} (level {model.level[j]}, "
              f"stage {model.pstage[j]}); min sJ before {quality(Y_lin.numpy(), model.H)['min_sj']:.4f} after "
              f"{q_end['min_sj']:.4f}", flush=True)
    ch_end = float(model.chord_error(Y, exact=True).max())
    q_input["chord_max"], q_end["chord_max"] = float(model.chord0.max()), ch_end
    accepted = (q_end["inverted"], -q_end["min_sj"]) < (q_input["inverted"], -q_input["min_sj"])
    if ch_end > float(model.chord0.max()) * 1.1 + 1e-12 * model.scale:
        accepted = False                                  # Hausdorff guard (boundary chord error +10 %)
    return {"Y": Y if accepted else torch.as_tensor(model.P0), "accepted": bool(accepted), "input": q_input,
            "start_fill": q_start, "result": q_end, "iterations": it_total, "backtracks": n_back,
            "time_s": round(time.time() - t_start, 2), "log": log,
            "params": {k: (list(v) if isinstance(v, tuple) else v) for k, v in p.items()}}


def run(bs, params: dict | None = None, verbose: bool = True, threads: int | None = None, workspace=None) -> tuple:
    """Optimise bs; returns (new structure, report dict). params['surfaces']: 'auto' (exact geometry the
    strategy left, else the start boundary) or 'start'."""
    from hexdp.opt import surfaces as surf
    p = dict(params or {})
    if threads:
        torch.set_num_threads(int(threads))
    t0 = time.time()
    tris, src = surf.auto(bs, workspace) if p.pop("surfaces", "auto") == "auto" else ({}, "start boundary (refined)")
    model = BlockModel(bs, bubble=p.pop("fill", "delta") == "delta", verbose=verbose, surfaces=tris,
                       move_surface_vertices="vertices" in tuple(p.get("dofs", DEFAULTS["dofs"])))
    res = optimise(model, verbose=verbose, **p)
    Y = res.pop("Y")
    res["boundary"] = boundary_deviation(model, Y)
    h0, h1 = hausdorff(model, model.P0), hausdorff(model, Y)
    res["hausdorff"] = {"before": h0["max"], "after": h1["max"], "ratio": h1["max"] / max(h0["max"], 1e-300),
                        "per_tag_before": h0["per_tag"], "per_tag_after": h1["per_tag"]}
    res["model"] = model.info
    res["surfaces"] = src
    if res["accepted"] and res["hausdorff"]["ratio"] > 1.0 + float(p.get("hausdorff_max", 0.10)):
        res["accepted"] = False                      # two-sided Hausdorff guard: keep the input
        res["rejected"] = f"Hausdorff {res['hausdorff']['ratio']:.3f} x the input"
    res["total_s"] = round(time.time() - t0, 2)
    if not res["accepted"] and res["result"]["inverted"] == 0 and "rejected" in res:
        # back off along the path start -> best until the Hausdorff guard holds
        best = model.state()
        for f in (0.75, 0.5, 0.3, 0.15):
            st = ([f * x for x in best[0]],) + tuple(best[1:])
            model.set_state(st)
            model.reproject()
            with torch.no_grad():
                Yf = model.fill()
            q = quality(Yf.numpy(), model.H)
            hf = hausdorff(model, Yf)["max"] / max(h0["max"], 1e-300)
            if q["inverted"] == 0 and q["min_sj"] > res["input"]["min_sj"] and hf <= 1.0 + float(p.get("hausdorff_max", 0.10)):
                Y, res["accepted"], res["result"], res["backoff"] = Yf, True, q, f
                res["hausdorff"]["after"], res["hausdorff"]["ratio"] = hf * h0["max"], hf
                break
    out = model.to_structure(Y) if res["accepted"] else bs
    return out, res


class BlockOptOp:
    """Optimise block vertices, edge curves and edge grading through the TFI with a TMOP objective;
    topology and cell counts fixed."""

    name = "block_opt"
    params = {
        "metric": ParamSpec("mu2", "TMOP function (hexdp.opt.tmop.METRICS): mu2 shape, mu10 volume+shape, ...",
                            choices=tuple(tmop.METRICS)),
        "w_mode": ParamSpec("init", "target W: init (start sizes, right angles), cube (ideal cube of the local "
                            "start size), bl (first height at wall faces, cube inside)", choices=("init", "cube", "bl")),
        "first_height": ParamSpec(0.0, "first cell height at walls for w_mode bl", unit="m", lower=0),
        "dofs": ParamSpec("vertices,edges,grading", "degrees of freedom (comma list of vertices, edges, grading)"),
        "fill": ParamSpec("delta", "delta: TFI of the changes on top of the strategy's fill (start = input "
                          "exactly); tfi: pure TFI of the block structure", choices=("delta", "tfi")),
        "iterations": ParamSpec(300, "optimiser iterations", lower=0),
        "time_limit": ParamSpec(180.0, "time limit", unit="s", lower=0),
        "sj_target": ParamSpec(0.3, "scaled Jacobian below which the hinge term acts", lower=0),
        "w_hinge": ParamSpec(10.0, "weight of the worst-cell hinge", lower=0),
        "hausdorff_tol": ParamSpec(0.05, "allowed relative growth of the boundary chord / surface distance inside "
                                   "the objective (per surface)", lower=0),
        "w_samples": ParamSpec(0.0, "weight of the surface->mesh sample term (0 = off; the acceptance guard with "
                               "back-off bounds the Hausdorff distance)", lower=0),
        "hausdorff_max": ParamSpec(0.10, "acceptance: two-sided Hausdorff at most (1 + this) x the input", lower=0),
        "threads": ParamSpec(0, "torch threads (0 = the job's cores)", lower=0),
        "surfaces": ParamSpec("auto", "reference surfaces: auto (exact geometry left by the strategy, e.g. the "
                              "dtoo_rotor sampling, else the start boundary) or start", choices=("auto", "start")),
    }

    def applicable(self, bs, geo):
        if not bs.grids:
            return Score.no("needs the fine block grids (a filled block structure)", missing=("fine grids",))
        return Score(0.5, [f"{bs.n_blocks} blocks with fine grids: vertices, edge curves and grading can be optimised"])

    def apply(self, bs, geo, params, ctx):
        p = dict(params)
        p["dofs"] = tuple(x.strip() for x in str(p["dofs"]).split(",") if x.strip())
        threads = int(p.pop("threads") or getattr(ctx, "cores", 0) or 0) or None
        out, rep = run(bs, p, verbose=True, threads=threads, workspace=ctx.workspace)
        rep.pop("log", None)
        (ctx.workspace / "block_opt_report.json").write_text(json.dumps(rep, indent=1, default=float))
        ctx.decide("block_opt", "accepted" if rep["accepted"] else "kept input",
                   [f"min sJ {rep['input']['min_sj']:.4f} -> {rep['result']['min_sj']:.4f}, inverted "
                    f"{rep['input']['inverted']} -> {rep['result']['inverted']}, {rep['time_s']} s"])
        return out


def main(argv=None):
    import argparse
    import pickle
    ap = argparse.ArgumentParser(description="block_opt on a pickled / json BlockStructure with grids")
    ap.add_argument("bs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--params", default="{}")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--workspace", default=None, help="where the strategy's geometry files are (rotor.npz)")
    a = ap.parse_args(argv)
    with open(a.bs, "rb") as fh:
        bs = pickle.load(fh)
    out, rep = run(bs, json.loads(a.params), threads=a.threads, workspace=a.workspace)
    with open(a.out + ".pkl", "wb") as fh:
        pickle.dump(out, fh)
    with open(a.out + ".json", "w") as fh:
        json.dump(rep, fh, indent=1, default=float)
    print(json.dumps({k: rep[k] for k in ("input", "result", "hausdorff", "time_s", "total_s", "accepted", "surfaces")},
                     indent=1, default=float))


if __name__ == "__main__":
    main()
