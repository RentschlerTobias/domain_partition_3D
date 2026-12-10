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
Optional early stops: stall_iters (no min sJ gain > stall_tol) and stop_sj (target reached).

mode 'local' (``run_local``): worst-k max-min rounds on the few dofs that enter the fill of the worst cells
(found through the sparsity of the TFI operator, ``BlockModel.sources_of_cells``); every other dof is frozen
and the nodes it alone determines stay bit-identical to the input. mode 'local_then_global': local rounds
(half the time limit by default), then the global phases above with the rest.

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
    # mode: global (all dofs, TMOP mean + hinge), local (worst-k max-min on the dofs that influence the
    # worst cells, rest frozen), local_then_global (local first, then global with the remaining time)
    "mode": "global",
    "stall_iters": 0, "stall_tol": 1e-3, "stop_sj": 0.0,          # early stops (0 = off)
    "local_k": 8, "local_threshold": 0.0, "local_max_cells": 64, "local_ring": 0, "local_ring_max": 3,
    "local_dofs": ("vertices", "edges", "grading"), "local_iters": 25, "local_betas": (100.0, 300.0, 1000.0, 3000.0),
    "local_rounds": 200, "local_stall_rounds": 2, "local_tol": 1e-3, "local_floor": 0.0, "local_band": 1.0,
    "w_local_mu": 0.01, "w_guard": 100.0, "local_time": 0.0,
    # tangled rounds (the selected region has inverted cells): select up to local_untangle_cells inverted
    # cells, minimise the hinge sum relu(untangle_target - sJ)^2 over the region instead of the soft-min
    # (the soft-min only lifts the single worst cell and lets valid cells flip), accept on (fewer inverted,
    # then a higher minimum)
    "local_untangle": True, "local_untangle_cells": 256, "untangle_target": 0.05,
    # global untangling on the active cells only (start / last re-projection sJ below this; 0 = all cells):
    # the Jacobians and their backward pass dominate an evaluation, the far, good cells cannot fold within
    # the few steps between two re-projections, where the active set and the best state use every cell
    "untangle_active": 0.0,
    "local_backoff": 4,                                # halvings along start -> solution when a round's end check fails
    "untangled_guard": 0.5,                            # Hausdorff / chord guard (1 + this) x input for an untangled tangled input
    # improve phase: gradient of the TMOP mean + hinge on the cells below this sJ only (re-selected at every
    # re-projection; 0 = all cells); validity, minimum and floor are still checked on every cell (no grad)
    "improve_active": 0.0,
    # local modes on a tangled start: 'local' = max-min rounds first (no valid cell may tangle), 'global' =
    # the global untangling first, then the local rounds on the untangled structure, then the global improve
    "tangled_start": "local", "untangle_share": 0.5, "untangled_local_share": 0.5,
}

MODES = ("global", "local", "local_then_global")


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


def cell_sj(model, Y) -> torch.Tensor:
    """Per fine cell the min corner scaled Jacobian."""
    with torch.no_grad():
        return tmop.scaled_jacobian(tmop.corner_jacobians(Y[model.Ht])).min(1).values


def run_local(model, p, params, sizes, Winv, chord_max, t_start, touched, trace, verbose=True) -> dict:
    """Worst-k max-min rounds. Each round: select the k worst cells (plus all below local_threshold, at
    most local_max_cells), free the dofs that enter their fill (``sources_of_cells``, grown by local_ring
    rings; vertices / curve slides / edge bends, gradings only if local_dofs has 'grading'), freeze the rest,
    and maximise t with sJ >= t on the selected cells: soft-min (log-sum-exp) with beta continuation, L-BFGS
    on the few free dofs, a backtracking line search that rejects tangled cells, a drift beyond max_drift
    and any other affected cell falling below min(its start, max(global min, local_floor)). A small TMOP
    term (w_local_mu) and the chord penalty as in the global mode. After the solve the moved boundary nodes
    are re-projected (only them); the round is kept if the structure stays untangled, the global min does
    not drop and the boundary chord error stays within the bound. No gain > local_tol: the ring grows (up to
    local_ring_max); local_stall_rounds rounds without gain, the target stop_sj, local_rounds or the time
    (local_time, else time_limit) stop. Returns the round log and the best state."""
    H = model.Ht
    tl = float(p["local_time"]) or float(p["time_limit"]) * (0.5 if p["mode"] == "local_then_global" else 1.0)
    which = tuple(w for w in p["local_dofs"] if w in tuple(p["dofs"]))
    with torch.no_grad():
        Y = model.fill()
    sjc = cell_sj(model, Y)
    inv0 = int((sjc <= 0).sum())
    ch_lim = float(model.chord0.max()) * 1.1 + 1e-12 * model.scale
    with torch.no_grad():                              # a start beyond the bound (e.g. after the global untangling)
        ch_cur = float(model.chord_error(model.fill(), exact=True).max())   # must not get worse

    def get_x():
        return torch.cat([x.detach().reshape(-1) for x in params])

    def set_x(v):
        with torch.no_grad():
            o = 0
            for x, n in zip(params, sizes):
                x.copy_(v[o:o + n].reshape(x.shape))
                o += n

    def drift(Yd):
        pr = model.proj_rows
        if model.Y_r is None or not len(pr):
            return 0.0
        return float(((Yd[pr] - model.Y_r[pr]).norm(dim=-1) / model.h_node[pr]).max())

    best = ((-inv0, float(sjc.min())), model.state())
    inv_cur = inv0
    log, freed_all = [], set()
    ring, stall, rounds = int(p["local_ring"]), 0, 0
    reason = "rounds"
    n_dofs = sum(sizes)
    for rnd in range(int(p["local_rounds"])):
        if time.time() - t_start > tl:
            reason = "time limit"
            break
        gmin = float(sjc.min())
        if float(p["stop_sj"]) > 0 and gmin >= float(p["stop_sj"]):
            reason = f"target min sJ {p['stop_sj']} reached"
            break
        order = torch.argsort(sjc).numpy()
        sel = order[:int(p["local_k"])]
        if float(p["local_threshold"]) > 0:
            below = order[sjc.numpy()[order] < float(p["local_threshold"])]
            sel = np.unique(np.r_[sel, below[:int(p["local_max_cells"])]])
        sel = np.asarray(sel[:max(int(p["local_max_cells"]), int(p["local_k"]))], np.int64)
        untangle = bool(p["local_untangle"]) and inv_cur > 0
        if untangle:                                   # every inverted cell (worst first), up to the cap
            sel = np.unique(np.r_[sel, order[:min(inv_cur, int(p["local_untangle_cells"]))]]).astype(np.int64)
        verts, edges = model.sources_of_cells(sel, ring)
        fv, fe, fs = model.free_dofs(verts, edges, which)
        idx = torch.as_tensor(model.dof_masks(params, fv, fe, fs), dtype=torch.long)
        amask = model.affected_nodes(fv, fe, fs)
        aff = model.cells_of_nodes(amask)
        in_aff = np.isin(aff, sel)
        # soft-min set: the selected cells and every affected cell near the minimum (band); the others
        # are guarded: they may not fall below min(start, max(global min + band, local_floor))
        band = float(p["local_band"])
        in_soft = in_aff | (sjc.numpy()[aff] < gmin + band)
        rec = {"round": rnd, "ring": ring, "untangle": untangle, "cells": len(sel), "soft_cells": int(in_soft.sum()), "dofs": int(len(idx)), "affected_cells": int(len(aff)),
               "min_before": gmin}
        if not len(idx) or not in_aff.any():
            rec.update(accepted=False, gain=0.0, note="no free dof influences the worst cells")
            log.append(rec)
            stall += 1
            if ring >= int(p["local_ring_max"]) or stall >= int(p["local_stall_rounds"]):
                reason = "stall (worst cells not movable)"
                break
            ring += 1
            continue
        st0 = model.state()
        model.reproject(rows=amask)                    # tangent planes of the nodes this round moves
        Ha = H[torch.as_tensor(aff)]
        Wa = Winv[torch.as_tensor(aff)]
        sel_pos = torch.as_tensor(np.flatnonzero(in_soft))
        oth_pos = torch.as_tensor(np.flatnonzero(~in_soft))
        with torch.no_grad():
            Y = model.fill()
        sj_a0 = tmop.scaled_jacobian(tmop.corner_jacobians(Y[Ha])).min(1).values
        valid0 = sj_a0 > 0                             # a tangled start: no valid cell may tangle
        t_u = float(p["untangle_target"])
        n_t0 = int((~valid0).sum())
        if untangle and n_t0 == 0:
            untangle = False                           # the freed region holds no inverted cell
        eps_u, tau_u = {"v": 0.0}, {"v": 0.0}
        if untangle:                                   # every affected cell in the objective, no hard guard
            in_soft[:] = True
            sel_pos = torch.as_tensor(np.flatnonzero(in_soft))
            oth_pos = torch.as_tensor(np.zeros(0, np.int64))
            with torch.no_grad():
                tau0 = tmop.det3(tmop.corner_jacobians(Y[Ha]) @ Wa)
            eps_u["v"] = float(max(1e-3, 2 * float((-tau0.min()).clamp(min=0))))
        eps_l = 0.0
        if not bool(valid0.all()):                     # the TMOP term regularised (Garanzha chi) while tangled
            with torch.no_grad():
                tau0 = tmop.det3(tmop.corner_jacobians(Y[Ha]) @ Wa)
            eps_l = float(max(1e-3, 2 * float((-tau0.min()).clamp(min=0))))
        c_oth = torch.minimum(sj_a0[oth_pos], torch.tensor(max(gmin + band, float(p["local_floor"])), dtype=DT))
        c_scale = max(float(c_oth.min()) if len(oth_pos) else gmin, 1e-3)
        gref = {"v": min(gmin, float(sj_a0.min()))}    # a re-projection may lower it a little
        p_drift = {"v": float(p["max_drift"])}
        xfull = get_x()

        def obj(xs, beta, grad=True):
            v = xfull.clone()
            v[idx] = xs
            set_x(v)
            for x in params:
                x.grad = None
            with torch.set_grad_enabled(grad):
                Yv = model.fill()
                A = tmop.corner_jacobians(Yv[Ha])
                sj = tmop.scaled_jacobian(A)
                ss = sj[sel_pos].reshape(-1)
                if untangle:
                    # the untangling function of Garanzha et al. 2021 on the region: regularised barrier
                    # with chi(tau, eps), eps continuation below (valid cells may fold on the way)
                    Tu = A @ Wa
                    mu_u = tmop.metric(Tu, p["untangle_metric"], eps_u["v"], gamma=p["gamma"])
                    loss = mu_u.mean()
                    tau_u["v"] = float(tmop.det3(Tu.detach()).min())
                else:
                    soft = -torch.logsumexp(-beta * ss, 0) / beta
                    loss = -soft
                if len(oth_pos):
                    cm = sj[oth_pos].min(1).values
                    loss = loss + p["w_guard"] * ((torch.relu(c_oth - cm) / c_scale) ** 2).sum()
                if p["w_local_mu"] > 0:
                    mu = tmop.metric(A @ Wa, p["metric"], eps_l, gamma=p["gamma"])
                    loss = loss + p["w_local_mu"] * mu.mean()
                if p["w_hausdorff"] > 0 and model.Rq is not None:
                    ch = model.chord_error(Yv)
                    loss = loss + p["w_hausdorff"] * ((torch.relu(ch - chord_max) / chord_max) ** 2).sum()
                if grad and torch.isfinite(loss):
                    loss.backward()
            g = None
            if grad:
                g = torch.cat([x.grad.reshape(-1) if x.grad is not None else torch.zeros(n, dtype=DT)
                               for x, n in zip(params, sizes)])[idx]
            sjd = sj.detach()
            why = ""
            if not np.isfinite(float(loss.detach())):
                why = "tangled"
            elif not untangle and bool(((sjd.min(1).values <= 0) & valid0).any()):
                why = "tangled"
            elif len(oth_pos) and not bool((sjd[oth_pos].min(1).values >= c_oth - 1e-12).all()):
                why = "guard"
            elif not untangle and float(sjd[sel_pos].min()) < gref["v"] - 1e-12:
                why = "guard"                        # the region's minimum never drops below the global one
            elif drift(Yv.detach()) > p_drift["v"]:
                why = "drift"
            sjd_last["v"] = sjd.min(1).values
            return {"loss": float(loss.detach()), "ok": not why, "why": why,
                    "min_sel": float(sjd[sel_pos].min()), "min_aff": float(sjd.min())}, g

        xs = xfull[idx].clone()
        sjd_last = {"v": None}
        n_it = 0
        cnt = {"eval": 0, "tangled": 0, "guard": 0, "drift": 0, "armijo": 0, "reproject_fail": 0}
        rp_every = int(p["reproject_every"])
        good = None                                    # last re-projected valid state of this round
        for beta in (p["local_betas"][:1] if untangle else p["local_betas"]):
            opt = LBFGS(min(int(p["history"]), 10))
            a_last, drift_seen = 1.0, cnt["drift"]
            info, g = obj(xs, float(beta))
            if not info["ok"]:
                break
            last_rp = 0
            for it in range(int(p["local_iters"])):
                if time.time() - t_start > tl:
                    break
                if it - last_rp >= rp_every or (it and cnt["drift"] > drift_seen):
                    # new tangent planes for the moved boundary nodes (the drift bound is relative to them)
                    last_rp, drift_seen = it, cnt["drift"]
                    v = xfull.clone()
                    v[idx] = xs
                    set_x(v)
                    snap = (model.state(), xs.clone(), info, g)
                    model.reproject(rows=amask)
                    xs = get_x()[idx]
                    new, g_new = obj(xs, float(beta))
                    opt.reset()
                    if not new["ok"] and new["why"] != "guard":
                        # the projection tangled a cell: back, re-project more often, allow less drift
                        cnt["reproject_fail"] += 1
                        model.set_state(snap[0])
                        xs, info, g = snap[1], snap[2], snap[3]
                        rp_every, p_drift["v"] = max(2, rp_every // 2), max(0.05, p_drift["v"] / 2)
                        if cnt["reproject_fail"] > 4:
                            break
                        continue
                    gref["v"] = min(gref["v"], new["min_aff"])
                    info, g = obj(xs, float(beta))
                    good = (model.state(), xs.clone())
                d = opt.direction(g)
                if float(d @ g) >= 0:
                    opt.reset()
                    d = -g
                # start at twice the last accepted step (the soft-min is nonsmooth: unit quasi-Newton
                # steps overshoot by orders of magnitude and every halving costs a fill)
                a_ = min(1.0, 2.0 * a_last) if opt.S else 0.05 / max(float(d.abs().max()), 1e-30)
                done = False
                for _ in range(12):
                    new, g_new = obj(xs + a_ * d, float(beta))
                    cnt["eval"] += 1
                    if new["ok"] and new["loss"] <= info["loss"] + 1e-4 * a_ * float(d @ g):
                        done = True
                        break
                    cnt[new["why"] or "armijo"] += 1
                    a_ *= 0.5
                if not done:
                    break
                opt.push(a_ * d, g_new - g)
                xs, g, info = xs + a_ * d, g_new, new
                a_last = a_ if opt.S else 1.0
                n_it += 1
                if untangle:
                    if tau_u["v"] < 0:
                        c_min = float(tmop.chi(torch.tensor(tau_u["v"]), eps_u["v"]))
                        e_new = max(min(eps_u["v"], tmop.untangle_eps(tau_u["v"], 0.1, eps_u["v"], c_min)), 1e-8)
                    else:
                        e_new = 1e-8
                    if e_new != eps_u["v"]:
                        eps_u["v"] = e_new
                        info, g = obj(xs, float(beta))
                        opt.reset()
                    with torch.no_grad():
                        n_inv_now = int((sjd_last["v"] <= 0).sum()) if sjd_last["v"] is not None else -1
                    if n_inv_now == 0:
                        break                          # the region is untangled: the next round lifts its min
                if verbose and untangle and it % 5 == 0:
                    print(f"[block_opt]   untangle it {it} loss {info['loss']:.5g} min {info['min_aff']:.4f} "
                          f"step {a_:.2g} {cnt} t {time.time() - t_start:.0f}s", flush=True)
        v = xfull.clone()
        v[idx] = xs
        set_x(v)
        min_solve = obj(xs, 1.0, grad=False)[0]["min_aff"] if n_it else None
        model.reproject(rows=amask)
        with torch.no_grad():
            Y = model.fill()
        sjn = cell_sj(model, Y)
        inv, gnew = int((sjn <= 0).sum()), float(sjn.min())
        if ((-inv, gnew) < (-inv_cur, gmin) if untangle else (inv > inv_cur or gnew < gmin)) and good is not None:
            model.set_state(good[0])                   # the final projection tangled: last good state
            with torch.no_grad():
                Y = model.fill()
            sjn = cell_sj(model, Y)
            inv, gnew = int((sjn <= 0).sum()), float(sjn.min())
            cnt["fallback"] = 1
        ch = float(model.chord_error(Y, exact=True).max())
        ch_ok = ch <= max(ch_lim, ch_cur, 1e-9 * model.scale)
        def round_ok(inv, gnew, ch_ok):
            if untangle:                               # fewer inverted cells, else the same and a higher minimum
                return ch_ok and (-inv, gnew) > (-inv_cur, gmin + 1e-12)
            return inv <= inv_cur and gnew >= gmin - 1e-12 and ch_ok
        ok = round_ok(inv, gnew, ch_ok)
        if not ok and n_it and float(p["local_backoff"]) > 0:
            # the exact re-projection broke the bound (chord) or the minimum: back off along start -> solution
            v_sol = v.clone()
            f_ = 1.0
            for _ in range(int(p["local_backoff"])):
                f_ *= 0.5
                model.set_state(st0)
                model.reproject(rows=amask)
                set_x(xfull + f_ * (v_sol - xfull))
                model.reproject(rows=amask)
                with torch.no_grad():
                    Yb = model.fill()
                sjb = cell_sj(model, Yb)
                inv_b, g_b = int((sjb <= 0).sum()), float(sjb.min())
                ch_b = float(model.chord_error(Yb, exact=True).max())
                if round_ok(inv_b, g_b, ch_b <= max(ch_lim, ch_cur, 1e-9 * model.scale)) and g_b > gmin + 1e-12:
                    ok, sjn, inv, gnew, ch = True, sjb, inv_b, g_b, ch_b
                    cnt["backoff"] = f_
                    break
        if untangle:
            gain = (float(inv_cur - inv) + max(gnew - gmin, 0.0)) if ok else 0.0
        else:
            gain = gnew - gmin if ok else 0.0
        rec.update(accepted=ok, gain=gain, min_after=gnew if ok else gmin, iterations=n_it, chord=ch, min_solve=min_solve, **cnt,
                   t=round(time.time() - t_start, 1))
        log.append(rec)
        rounds += 1
        if ok:
            touched |= amask
            sjc = sjn
            inv_cur = inv
            ch_cur = min(ch_cur, max(ch, ch_lim))
            freed_all |= set(idx.tolist())
            if (-inv, gnew) > best[0]:
                best = ((-inv, gnew), model.state())
                trace.append((round(time.time() - t_start, 1), gnew)) if inv == 0 else None
        else:
            model.set_state(st0)
        if verbose:
            print(f"[block_opt] local {rnd:3d}{' U' if untangle else ''} inv {inv_cur} ring {ring} cells {len(sel)}/{int(in_soft.sum())} dofs {len(idx)} affected {len(aff)} "
                  f"min sJ {gmin:.4f} -> {rec['min_after']:.4f} {'ok' if ok else 'rejected'} (solve {min_solve}) it {n_it} {cnt} "
                  f"t {time.time() - t_start:.0f}s", flush=True)
        if gain > float(p["local_tol"]):
            stall, ring = 0, int(p["local_ring"])
        else:
            stall += 1
            ring = min(ring + 1, int(p["local_ring_max"]))
            if stall >= int(p["local_stall_rounds"]):
                reason = f"stall ({stall} rounds without min sJ gain > {p['local_tol']})"
                break
    return {"best": best, "log": log, "rounds": rounds, "stop": reason, "dofs_total": int(n_dofs),
            "dofs_freed_max": int(max([r["dofs"] for r in log], default=0)), "dofs_freed_total": len(freed_all)}


def optimise(model: BlockModel, verbose: bool = True, **kw) -> dict:
    p = {**DEFAULTS, **{k: v for k, v in kw.items() if v is not None}}
    t_start = time.time()
    H = model.Ht
    mode = str(p["mode"])
    if mode not in MODES:
        raise ValueError(f"mode '{mode}': expected one of {MODES}")
    if mode == "global":
        model.reproject()
    else:
        model.freeze_projection()                      # local: nothing moves until a local solve frees it
    touched = np.ones(len(model.P0), bool) if mode == "global" else np.zeros(len(model.P0), bool)
    # periodic coupling that changes the start (the sides did not match, or 'mean' moved the master side):
    # the nodes it moves are re-projected and count as touched; acceptance is against the coupled start
    coupled = model.per is not None
    if coupled and mode != "global":
        mv = np.array(sorted(set(model.master_v) | set(model.slave_v)), np.int64)
        me = np.array(sorted(set(model.master_e) | set(model.slave_e)), np.int64)
        mask = model.affected_nodes(mv, me, ())
        model.reproject(rows=mask)
        touched |= mask
    stop = {"reason": "", "local_s": 0.0, "global_s": 0.0}
    trace = []                                         # (t, min sJ) at every new best valid state
    with torch.no_grad():
        Y0 = model.fill()
        A0 = tmop.corner_jacobians(Y0[H])
    q_input = quality(model.P0, model.H)
    q_start = quality(Y0.numpy(), model.H)
    if q_start["inverted"] == 0:
        trace.append((0.0, q_start["min_sj"]))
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

    act = {"idx": None}                                # active cells of the untangling (None = all)

    def objective(eps, name, grad=True):
        for x in params:
            x.grad = None
        with torch.set_grad_enabled(grad):
            Y = model.fill()
            ai = act["idx"]
            A = tmop.corner_jacobians(Y[H] if ai is None else Y[H[ai]])
            sj = tmop.scaled_jacobian(A)
            T = A @ (Winv if ai is None else Winv[ai])
            mu = tmop.metric(T, name, eps, gamma=p["gamma"])
            # sum / all cells: the full objective's terms of the active cells (same scale, same gradient)
            loss = mu.sum() / (8 * len(H)) + p["w_hinge"] * (torch.relu(target["t"] - sj) ** 2).sum()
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
        tau_min = float(tmop.det3(T.detach()).min())
        if ai is not None and act.get("barrier"):
            # the improve phase: validity and the minimum on every cell (the step must not tangle a far cell)
            with torch.no_grad():
                Af = tmop.corner_jacobians(Y.detach()[H])
                smin = tmop.scaled_jacobian(Af).min(1).values
                tau_min = float(tmop.det3(Af @ Winv).min())
        drift = 0.0
        if model.R is not None:
            pr = model.proj_rows
            drift = float(((Y.detach()[pr] - model.Y_r[pr]).norm(dim=-1) / model.h_node[pr]).max()) if len(pr) else 0.0
        info = {"loss": float(loss.detach()), "tau_min": tau_min, "drift": drift,
                "inverted": int((smin <= 0).sum()), "min_sj": float(smin.min())}
        return info, g

    def full_key(info):
        """(-inverted, min sJ) over every cell (the untangling's info covers the active cells only)."""
        if act["idx"] is None or act.get("barrier"):
            return key(info)
        with torch.no_grad():
            sjc = cell_sj(model, model.fill())
        return (-int((sjc <= 0).sum()), float(sjc.min()))

    def set_active(barrier):
        thr = float(p["improve_active"] if barrier else p["untangle_active"])
        act["idx"], act["barrier"] = None, barrier
        if thr <= 0:
            return
        with torch.no_grad():
            sjc = cell_sj(model, model.fill())
        ii = np.flatnonzero(sjc.numpy() < thr)
        act["idx"] = torch.as_tensor(ii) if len(ii) else None      # nothing below: every cell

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
        set_active(barrier)
        info, g = objective(eps, name)
        kf = full_key(info)
        if best is None or kf > best[0]:
            best = (kf, model.state())
            trace.append((round(time.time() - t_start, 1), best[0][1]) if best[0][0] == 0 else None)
        if barrier:
            retarget()
            info, g = objective(eps, name)
        floor = (1 - p["min_drop"]) * info["min_sj"]
        gain_it, gain_val = 0, best[0][1]
        for it in range(int(iters)):
            if time.time() - t_start > (tmax or p["time_limit"]):
                stop["reason"] = "time limit"
                break
            if barrier and best[0][0] == 0:
                if best[0][1] > gain_val + float(p["stall_tol"]):
                    gain_it, gain_val = it, best[0][1]
                if int(p["stall_iters"]) > 0 and it - gain_it >= int(p["stall_iters"]):
                    stop["reason"] = f"stall ({p['stall_iters']} iterations without min sJ gain > {p['stall_tol']})"
                    break
                if float(p["stop_sj"]) > 0 and best[0][1] >= float(p["stop_sj"]):
                    stop["reason"] = f"target min sJ {p['stop_sj']} reached"
                    break
            if stop_untangled and info["inverted"] == 0 and info["tau_min"] > 0:
                if full_key(info)[0] == 0:
                    break
                set_active(False)                        # untangled on the active set only: widen it
                info, g = objective(eps, name)
                opt.reset()
            if it and it - last_rp >= every:
                last_rp = it
                model.reproject()
                x = get_x()
                set_active(barrier)
                info, g = objective(eps, name)
                opt.reset()
                # only re-projected states are real (every boundary node on its surface): the best is taken here
                kf = full_key(info)
                if kf > best[0]:
                    best = (kf, model.state())
                    trace.append((round(time.time() - t_start, 1), best[0][1]) if best[0][0] == 0 else None)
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
        act["idx"] = None
        info, _ = objective(eps, name, grad=False)
        if key(info) > best[0]:
            best = (key(info), model.state())
            trace.append((round(time.time() - t_start, 1), best[0][1]) if best[0][0] == 0 else None)

    # ---------------- local mode: worst-k max-min on the dofs that influence the worst cells
    local_rep = None
    skip_local = mode != "global" and q_start["inverted"] > 0 and p["tangled_start"] == "global"
    if skip_local:
        mode_eff = "global"
        model.reproject()                                  # the untangling needs every tangent plane
        touched[:] = True
    elif mode != "global":
        # local max-min also on a tangled start (no valid cell may tangle, the worst rise); what stays
        # tangled goes to the global untangling below
        mode_eff = mode
        t_l = time.time()
        local_rep = run_local(model, p, params, sizes, Winv, chord_max, t_start, touched, trace, verbose)
        best = local_rep.pop("best")
        stop["local_s"] = round(time.time() - t_l, 2)
        stop["reason"] = local_rep["stop"]
        model.set_state(best[1])
        if mode == "local_then_global" or best[0][0] < 0:
            model.reproject()                          # the global phase needs every tangent plane
            touched[:] = True
        if best[0][0] < 0:
            mode_eff = "global"
    else:
        mode_eff = "global"
    t_g = time.time()
    # ---------------- phase 1: untangle (regularised barrier, eps continuation)
    if mode_eff == "global" and (best[0][0] < 0 if best is not None else q_start["inverted"] > 0):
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
        el = time.time() - t_start
        sh = float(p["untangle_share"])
        run_phase(p["untangle_metric"], eps_fn, p["untangle_iterations"], barrier=False, stop_untangled=True,
                  tmax=max(p["time_limit"] * sh, el + sh * (p["time_limit"] - el)))
        model.set_state(best[1])
        stop["untangle_s"] = round(time.time() - t_g, 2)
        if (skip_local and best[0][0] == 0 and float(p["untangled_local_share"]) > 0
                and time.time() - t_start < 0.8 * float(p["time_limit"])):
            # untangled: the local max-min rounds (a share of the rest), then the global improve below
            p2 = dict(p, local_time=float(p["untangled_local_share"]) * (float(p["time_limit"]) - (time.time() - t_start)), mode="local",
                      local_untangle=False)
            model.freeze_projection()
            t_l = time.time()
            local_rep = run_local(model, p2, params, sizes, Winv, chord_max, time.time(), touched, trace, verbose)
            if local_rep["best"][0] > best[0]:
                best = local_rep["best"]
            local_rep.pop("best")
            stop["local_s"] = round(time.time() - t_l, 2)
            model.set_state(best[1])
            model.reproject()
        if best[0][0] < 0 and mode != "global" and time.time() - t_start < 0.9 * float(p["time_limit"]):
            # the untangling stalled with a few tangled cells left: max-min rounds on them
            p2 = dict(p, local_time=float(p["time_limit"]) - (time.time() - t_start), mode="local")
            model.freeze_projection()
            lr2 = run_local(model, p2, params, sizes, Winv, chord_max, time.time(), touched, trace, verbose)
            if lr2["best"][0] > best[0]:
                best = lr2["best"]
            model.set_state(best[1])
            model.reproject()
            stop["local_after_untangle"] = {"rounds": lr2["rounds"], "stop": lr2["stop"]}
    # ---------------- phase 2: improve (plain barrier)
    run_global = mode_eff == "global" or mode == "local_then_global"
    if run_global and not (float(p["stop_sj"]) > 0 and best is not None and best[0][0] == 0
                           and best[0][1] >= float(p["stop_sj"])):
        if best is None or best[0][0] == 0:
            run_phase(p["metric"], lambda info: 0.0, p["iterations"], barrier=True)
    if run_global:
        stop["global_s"] = round(time.time() - t_g, 2)
    model.set_state(best[1])
    with torch.no_grad():
        Y_lin = model.fill()
    if touched.all():
        model.reproject()
    elif touched.any():
        model.reproject(rows=touched)
    with torch.no_grad():
        Y = model.fill()
    if not touched.all():
        Y = torch.where(torch.as_tensor(touched)[:, None], Y, torch.as_tensor(model.P0))   # frozen = input exactly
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
    q_ref = q_start if coupled else q_input
    accepted = (q_end["inverted"], -q_end["min_sj"]) < (q_ref["inverted"], -q_ref["min_sj"])
    chord_rejected = None
    # Hausdorff guard (boundary chord error +10 %); a result that untangles a tangled input may use
    # untangled_guard (the tangled input's boundary is no reference worth keeping at 10 %)
    g_ch = 1.0 + (float(p["untangled_guard"]) if (q_ref["inverted"] > 0 and q_end["inverted"] == 0) else 0.1)
    if ch_end > float(model.chord0.max()) * g_ch + 1e-12 * model.scale:
        accepted = False
        chord_rejected = f"boundary chord error {ch_end:.3g} > {g_ch:.2f} x the input {float(model.chord0.max()):.3g}"
    if coupled:
        q_end["periodic_mismatch"] = model.periodic_mismatch(Y)
    return {"Y": Y if accepted else (Y0 if coupled else torch.as_tensor(model.P0)), "accepted": bool(accepted),
            "Y_start": Y0 if coupled else torch.as_tensor(model.P0),
            "coupled": coupled, "input": q_input, **({"rejected": chord_rejected} if chord_rejected else {}),
            "start_fill": q_start, "result": q_end, "iterations": it_total, "backtracks": n_back,
            "time_s": round(time.time() - t_start, 2), "log": log, "mode": mode,
            "stop_reason": stop["reason"] or "iterations", "local_after_untangle": stop.get("local_after_untangle"), "local_s": stop["local_s"], "global_s": stop["global_s"], "untangle_s": stop.get("untangle_s"),
            "touched_nodes": int(touched.sum()), "touched": touched, "trace": [t for t in trace if t],
            "t_reach": {str(th): next((t[0] for t in trace if t and t[1] >= th), None) for th in (0.05, 0.08, 0.1)},
            **({"rounds": local_rep["rounds"], "dofs_freed_max": local_rep["dofs_freed_max"],
                "dofs_freed_total": local_rep["dofs_freed_total"], "dofs_total": local_rep["dofs_total"],
                "local": local_rep["log"]} if local_rep else {"rounds": 0}),
            "params": {k: (list(v) if isinstance(v, tuple) else v) for k, v in p.items()}}


def run(bs, params: dict | None = None, verbose: bool = True, threads: int | None = None, workspace=None) -> tuple:
    """Optimise bs; returns (new structure, report dict). params['surfaces']: 'auto' (exact geometry the
    strategy left, else the start boundary) or 'start'."""
    from hexdp.opt import surfaces as surf
    p = dict(params or {})
    if threads:
        torch.set_num_threads(int(threads))
    t0 = time.time()
    bs, per_cfg, per_rep = periodic_setup(bs, p.pop("periodic", "auto"), verbose=verbose)
    tris, src = surf.auto(bs, workspace) if p.pop("surfaces", "auto") == "auto" else ({}, "start boundary (refined)")
    kw = dict(bubble=p.pop("fill", "delta") == "delta", verbose=verbose, surfaces=tris,
              move_surface_vertices="vertices" in tuple(p.get("dofs", DEFAULTS["dofs"])))
    init = p.pop("periodic_init", "auto")
    if per_cfg is None:
        model = BlockModel(bs, **kw)
    else:
        # coupled start: both sides half way ('mean'), side b rotated onto a, or side a onto b; 'auto' builds
        # all three and keeps the best start (fewest tangled cells, then the highest min sJ)
        swap = {"R": per_cfg["R"].T, "pairs": (per_cfg["pairs"][1], per_cfg["pairs"][0]),
                "angle_deg": -per_cfg["angle_deg"], "axis": per_cfg["axis"]}
        cands = {"mean": (per_cfg, "mean"), "master_b": (per_cfg, "master"), "master_a": (swap, "master")}
        names = list(cands) if init == "auto" else [{"mean": "mean", "master": "master_b"}.get(init, init)]
        best_m, scores = None, {}
        for nm in names:
            c, ini = cands[nm]
            m_ = BlockModel(bs, periodic=c, periodic_init=ini, **kw)
            m_.freeze_projection()
            mv = np.array(sorted(set(m_.master_v) | set(m_.slave_v)), np.int64)
            me = np.array(sorted(set(m_.master_e) | set(m_.slave_e)), np.int64)
            m_.reproject(rows=m_.affected_nodes(mv, me, ()))
            with torch.no_grad():
                q_ = quality(m_.fill().numpy(), m_.H)
            scores[nm] = {"inverted": q_["inverted"], "min_sj": q_["min_sj"]}
            k_ = (-q_["inverted"], q_["min_sj"])
            if best_m is None or k_ > best_m[0]:
                best_m = (k_, nm, c)
            m_.R = m_.N = m_.Y_r = None
            m_.Rq = m_.Nq = None
        per_rep["start_candidates"] = scores
        per_rep["start"] = best_m[1]
        per_cfg = best_m[2]
        if verbose:
            print("[block_opt] periodic start", best_m[1], scores, flush=True)
        model = BlockModel(bs, periodic=per_cfg, periodic_init=cands[best_m[1]][1], **kw)
    res = optimise(model, verbose=verbose, **p)
    Y = res.pop("Y")
    Y_start = res.pop("Y_start")
    touched = res.pop("touched")
    res["boundary"] = boundary_deviation(model, Y)
    h0, h1 = hausdorff(model, model.P0), hausdorff(model, Y)
    res["hausdorff"] = {"before": h0["max"], "after": h1["max"], "ratio": h1["max"] / max(h0["max"], 1e-300),
                        "per_tag_before": h0["per_tag"], "per_tag_after": h1["per_tag"]}
    res["model"] = model.info
    res["surfaces"] = src
    ref = res["start_fill"] if res["coupled"] else res["input"]
    untangled = ref["inverted"] > 0 and res["result"]["inverted"] == 0
    h_max = float(p.get("untangled_guard", DEFAULTS["untangled_guard"])) if untangled else float(p.get("hausdorff_max", 0.10))
    g_ch = 1.0 + (float(p.get("untangled_guard", DEFAULTS["untangled_guard"])) if untangled else 0.1)
    res["guard_factor"] = 1.0 + h_max
    if res["accepted"] and res["hausdorff"]["ratio"] > 1.0 + h_max:
        res["accepted"] = False                      # two-sided Hausdorff guard: keep the input
        res["rejected"] = f"Hausdorff {res['hausdorff']['ratio']:.3f} x the input"
    res["total_s"] = round(time.time() - t0, 2)
    if not res["accepted"] and res["result"]["inverted"] == 0 and "rejected" in res:
        # back off along the path start -> best until the Hausdorff guard holds
        best = model.state()
        for f in (0.75, 0.5, 0.3, 0.15):
            st = ([f * x for x in best[0]],) + tuple(best[1:])
            model.set_state(st)
            if touched.all():
                model.reproject()
            else:
                model.reproject(rows=touched)
            with torch.no_grad():
                Yf = model.fill()
            if not touched.all():
                Yf = torch.where(torch.as_tensor(touched)[:, None], Yf, torch.as_tensor(model.P0))
            q = quality(Yf.numpy(), model.H)
            hf = hausdorff(model, Yf)["max"] / max(h0["max"], 1e-300)
            ch_f = float(model.chord_error(Yf, exact=True).max())
            if (q["inverted"] == 0 and q["min_sj"] > res["input"]["min_sj"] and hf <= 1.0 + h_max
                    and ch_f <= float(model.chord0.max()) * g_ch + 1e-12 * model.scale):
                Y, res["accepted"], res["result"], res["backoff"] = Yf, True, q, f
                res["hausdorff"]["after"], res["hausdorff"]["ratio"] = hf * h0["max"], hf
                break
    if not res["accepted"]:
        # a guard rejected the result (and no back-off passed): the start is kept (the coupled start when the
        # periodic sides are coupled), never the rejected result
        Y = Y_start
    if per_rep is not None:
        per_rep["mismatch_input"] = model.per_info["start_mismatch"] if model.per_info else None
        per_rep["mismatch_after"] = model.periodic_mismatch(Y) if model.per is not None else None
        res["periodic"] = per_rep
    if model.per is not None and res["result"]["inverted"] > res["input"]["inverted"]:
        # the coupling could not be made valid: the input (sides not coupled) stays
        res["accepted"] = False
        res["periodic"]["coupled_result_rejected"] = (f"coupled result has {res['result']['inverted']} tangled cells, "
                                                      f"the input {res['input']['inverted']}")
        res["coupled"] = False
        return bs, res
    out = model.to_structure(Y) if (res["accepted"] or model.per is not None) else bs
    if model.per is not None:
        from hexdp.core.blockstructure import Interface
        # the rebuilt transform keeps the rotation centre of the periodic interface it replaces (turbo's
        # foam writer reads axis_point for rotationCentre); a start without it stays without it
        old = next((i for i in out.interfaces if i.kind == "periodic" and i.transform
                    and "axis_point" in i.transform), None)
        transform = {"rotation_axis": per_cfg["axis"], "angle_deg": per_cfg["angle_deg"], "conformal": True}
        if old is not None:
            transform["axis_point"] = old.transform["axis_point"]
        out.interfaces = [i for i in out.interfaces if i.kind != "periodic"] + [Interface(
            "periodic", *periodic_sides_of(bs), transform)]
    return out, res


def periodic_sides_of(bs):
    from hexdp.opt import periodic as per
    return per.periodic_sides(bs)


def periodic_setup(bs, mode="auto", verbose=True):
    """Periodic coupling for block_opt: (structure, BlockModel periodic config or None, report).
    mode 'off': none; 'auto': detect the rotation and the block-face correspondence of the periodic pair,
    unify the divisions of the coupled sheets when they differ ('auto' does this, 'match' only couples a
    pair that matches already)."""
    if mode == "off":
        return bs, None, None
    from hexdp.opt import periodic as per
    sides = per.periodic_sides(bs)
    if not sides:
        return bs, None, None
    t0 = time.time()
    rot = per.detect_rotation(bs, sides)
    R = per.rotation_matrix(rot["axis"], rot["angle"])
    m = per.match_faces(bs, R, sides)
    rep = {"rotation": rot, "faces": [len(sides[0]), len(sides[1])], "match": m.get("reason") or "ok",
           "corner_dist_max": m.get("corner_dist_max")}
    if not m["ok"] and "vmap" in m and mode == "auto":
        bs, urep = per.unify_divisions(bs, m)
        rep["unified"] = urep
        sides = per.periodic_sides(bs)
        m = per.match_faces(bs, R, sides)
        rep["match_after_unify"] = m.get("reason") or "ok"
    rep["coupled"] = bool(m["ok"])
    rep["setup_s"] = round(time.time() - t0, 2)
    if verbose:
        print("[block_opt] periodic", json.dumps(rep, default=str), flush=True)
    if not m["ok"]:
        return bs, None, rep
    return bs, {"R": R, "pairs": per.node_pairs(bs, m), "angle_deg": rot["angle_deg"], "axis": rot["axis"]}, rep


def emit_baseline(ctx, bs):
    """The pre-optimisation state as an educational stage (``block_opt.baseline``): block count,
    worst-corner scaled Jacobian and inverted cells before any vertex moves
    (knowledge: block_vertex_optimization)."""
    from hexdp.quality.hexq import structure_quality

    q = structure_quality(bs)
    ctx.step("block_opt", "baseline", bs, title="Block optimization baseline",
             metrics={"blocks": int(bs.n_blocks), "min_sj": float(q["min_sj"]), "inverted": int(q["inverted"])},
             note="start: block vertices on CAD curves / surfaces and inside, topology and cell counts fixed",
             knowledge="block_vertex_optimization")


def emit_progress(ctx, rep):
    """``block_opt.progress`` trace events along the optimiser trace: how the worst-corner scaled Jacobian
    improved while vertices / edge curves moved (at most 3 events, before the result stage)."""
    trace = [t for t in (rep.get("trace") or []) if t]
    q_in = rep.get("input") or {}
    r = rep.get("result") or {}
    picks = ([trace[0], trace[len(trace) // 2], trace[-1]] if len(trace) > 3 else trace) or [None]
    for t in picks:
        metrics = {"min_sj": float(t[1]) if t is not None else float(r.get("min_sj", 0.0)),
                   "min_sj_before": float(q_in.get("min_sj", 0.0))}
        if t is not None:
            metrics["time_s"] = round(float(t[0]), 3)
        ctx.emit_trace("block_opt.progress", title="Block optimization progress", metrics=metrics,
                       detail={"mode": rep.get("mode"), "stop_reason": rep.get("stop_reason"),
                               "touched_nodes": rep.get("touched_nodes"), "iterations": rep.get("iterations")},
                       knowledge="block_vertex_optimization")


def emit_result(ctx, bs_in, out, rep, q=None):
    """The ``block_opt.result`` stage with blocks / min_sJ / inverted before -> after (used where the chain
    has no result step for the embedded block_opt run, e.g. inside gate_block_opt). ``q`` selects the
    quality dict of the structure actually used (``result`` when accepted, ``input`` when the start was kept)."""
    q_in = rep.get("input") or {}
    r = q or rep.get("result") or {}
    ctx.step("block_opt", "result", out, title="Block optimization result",
             metrics={"blocks": int(out.n_blocks), "blocks_before": int(bs_in.n_blocks),
                      "min_sj": float(r.get("min_sj", 0.0)), "min_sj_before": float(q_in.get("min_sj", 0.0)),
                      "inverted": int(r.get("inverted", 0))},
             note=f"{bs_in.n_blocks} -> {out.n_blocks} blocks, min sJ {float(q_in.get('min_sj', 0.0)):.4f} -> "
                  f"{float(r.get('min_sj', 0.0)):.4f}",
             knowledge="block_vertex_optimization")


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
        "untangled_guard": ParamSpec(0.5, "acceptance when the input is tangled and the result is not: Hausdorff and "
                                     "boundary chord error at most (1 + this) x the input", lower=0),
        "mode": ParamSpec("global", "global: all dofs, TMOP mean + adaptive sJ hinge; local: worst-k max-min "
                          "rounds on the dofs that influence the worst cells (rest frozen bit-identical); "
                          "local_then_global: local first, then global with the remaining time", choices=MODES),
        "stall_iters": ParamSpec(0, "global: stop after this many iterations without a min sJ gain > stall_tol "
                                 "(0 = run to the time limit)", lower=0),
        "stall_tol": ParamSpec(1e-3, "min sJ gain that counts as progress (global stall)", lower=0),
        "stop_sj": ParamSpec(0.0, "stop as soon as min sJ reaches this (0 = off; local and global)", lower=0),
        "local_k": ParamSpec(8, "local: worst cells selected per round", lower=1),
        "local_threshold": ParamSpec(0.0, "local: also select every cell below this sJ (0 = off)", lower=0),
        "local_max_cells": ParamSpec(64, "local: at most this many selected cells per round", lower=1),
        "local_ring": ParamSpec(0, "local: rings of block entities freed around the influencing dofs", lower=0),
        "local_ring_max": ParamSpec(3, "local: the ring grows up to this while a round gains nothing", lower=0),
        "local_dofs": ParamSpec("vertices,edges,grading", "local: dof kinds freed (the grading of a sheet "
                                "couples all its parallel edges: the affected region grows, but on BL-type worst "
                                "cells it is the decisive dof; drop it for a strictly local solve)"),
        "local_floor": ParamSpec(0.0, "local: cells outside the soft-min band may fall to max(global min + "
                                 "band, this), never below their start", lower=0),
        "local_band": ParamSpec(1.0, "local: affected cells below global min + band enter the soft-min (1 = all "
                                "affected cells: max-min of the region), the rest is guarded", lower=0),
        "local_stall_rounds": ParamSpec(2, "local: stop after this many rounds without a gain > local_tol", lower=1),
        "local_tol": ParamSpec(1e-3, "local: min sJ gain per round that counts as progress", lower=0),
        "local_time": ParamSpec(0.0, "local: time limit of the local part (0 = time_limit; local_then_global: "
                                "half of it)", unit="s", lower=0),
        "local_untangle": ParamSpec(True, "local: rounds whose region holds inverted cells minimise the regularised "
                                    "untangling function (Garanzha) on the region instead of the soft-min"),
        "local_untangle_cells": ParamSpec(256, "local: inverted cells selected per tangled round", lower=1),
        "local_backoff": ParamSpec(4, "local: halvings along start -> solution when the exact re-projection of a "
                                   "round breaks the chord bound or the minimum (0 = reject the round)", lower=0),
        "untangle_active": ParamSpec(0.0, "global untangling on the cells below this sJ only (re-selected at every "
                                     "re-projection; 0 = all cells)", lower=0),
        "improve_active": ParamSpec(0.0, "global improve: gradient on the cells below this sJ only (re-selected at "
                                    "every re-projection; validity checked on all cells; 0 = all cells)", lower=0),
        "tangled_start": ParamSpec("local", "local modes on a tangled start: local (max-min rounds first) or global "
                                   "(the global untangling first, then local rounds, then the global improve)",
                                   choices=("local", "global")),
        "untangle_share": ParamSpec(0.5, "share of the remaining time the global untangling may use", lower=0),
        "untangled_local_share": ParamSpec(0.5, "tangled_start global: share of the time left after the untangling "
                                           "for local max-min rounds before the global improve (0 = none)", lower=0),
        "threads": ParamSpec(0, "torch threads (0 = the job's cores)", lower=0),
        "surfaces": ParamSpec("auto", "reference surfaces: auto (exact geometry left by the strategy, e.g. the "
                              "dtoo_rotor sampling, else the start boundary) or start", choices=("auto", "start")),
        "periodic": ParamSpec("auto", "periodic face pair: auto (couple side a = R side b node by node; detect R and "
                              "the block correspondence; unify the cell counts of coupled sheets if they differ), "
                              "match (couple only an already matching pair), off", choices=("auto", "match", "off")),
        "periodic_init": ParamSpec("auto", "coupled start when the sides differ: mean (both sides move half way), "
                                   "master_b (side b rotated onto a), master_a (a onto b), auto (the best start of the "
                                   "three)", choices=("auto", "mean", "master_b", "master_a")),
    }

    def applicable(self, bs, geo):
        if not bs.grids:
            return Score.no("needs the fine block grids (a filled block structure)", missing=("fine grids",))
        return Score(0.5, [f"{bs.n_blocks} blocks with fine grids: vertices, edge curves and grading can be optimised"])

    def apply(self, bs, geo, params, ctx):
        emit_baseline(ctx, bs)
        p = dict(params)
        for k in ("dofs", "local_dofs"):
            if k in p and isinstance(p[k], str):
                p[k] = tuple(x.strip() for x in str(p[k]).split(",") if x.strip())
        threads = int(p.pop("threads") or getattr(ctx, "cores", 0) or 0) or None
        out, rep = run(bs, p, verbose=True, threads=threads, workspace=ctx.workspace)
        rep.pop("log", None)
        if rep.get("trace") or out is not bs or rep["result"]["min_sj"] > rep["input"]["min_sj"]:
            emit_progress(ctx, rep)          # vertices moved: show how min sJ rose, before the result step
        (ctx.workspace / "block_opt_report.json").write_text(json.dumps(rep, indent=1, default=float))
        ctx.decide("block_opt", "accepted" if rep["accepted"] else "kept input",
                   [f"mode {rep['mode']}: min sJ {rep['input']['min_sj']:.4f} -> {rep['result']['min_sj']:.4f}, inverted "
                    f"{rep['input']['inverted']} -> {rep['result']['inverted']}, {rep['time_s']} s, "
                    f"stop: {rep['stop_reason']}"])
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
