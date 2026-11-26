"""post.optimize: TMOP node optimiser for a FINE hex mesh (after TFI).

Topology and block corners fixed, inner nodes free, boundary nodes slide on the start boundary triangulation
(per physical group), nodes on feature curves slide along the start curve polylines, periodic node pairs are
coupled exactly (x_slave = R x_master + t), the mesh is one node set, so interfaces stay conforming.

    mesh = Mesh.from_msh(path, corners=block_points)      or Mesh(x, hexes, bface_group=...)
    res = optimize(mesh, metric="mu2", ...)               -> OptResult(x, report)
"""
from __future__ import annotations
import time
import numpy as np
import torch
import numba
from scipy.spatial import cKDTree

from . import tmop_nodes as tm

HEX_FACES = np.array([[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]])


# ------------------------------------------------------------------ mesh data
class Mesh:
    def __init__(self, x, hexes, bface_group=None, corner_nodes=None, periodic=None, feature_cos=0.8, fix_corners=True):
        """x (n,3); hexes (nc,8) gmsh order; bface_group: dict {sorted face tuple: group id} (default: one group);
        corner_nodes: node ids that stay fixed; periodic: (master, slave, R(3,3), t(3)) arrays."""
        self.x0 = np.asarray(x, float).copy()
        self.hexes = np.asarray(hexes, np.int64)
        self.fixed_extra = np.zeros(0, int) if (corner_nodes is None or not fix_corners) else np.asarray(corner_nodes, int)
        self.periodic = periodic
        self._boundary(bface_group, feature_cos)

    @staticmethod
    def from_msh(path, corners=None, fix_corners=True):
        import gmsh
        gmsh.initialize(["-v", "0"])
        try:
            gmsh.open(str(path))
            tags, xyz, _ = gmsh.model.mesh.getNodes()
            order = np.argsort(tags)
            tags, xyz = tags[order], xyz.reshape(-1, 3)[order]
            idx = {int(t): i for i, t in enumerate(tags)}
            lut = np.full(int(tags.max()) + 1, -1, np.int64)
            lut[tags] = np.arange(len(tags))
            _, nt = gmsh.model.mesh.getElementsByType(5)
            hexes = lut[np.asarray(nt, int)].reshape(-1, 8)
            grp = {}
            for gdim, gtag in gmsh.model.getPhysicalGroups(2):
                for ent in gmsh.model.getEntitiesForPhysicalGroup(gdim, gtag):
                    _, _, nn = gmsh.model.mesh.getElements(2, ent)
                    for nq in nn:
                        for q in lut[np.asarray(nq, int)].reshape(-1, 4):
                            grp[tuple(sorted(q.tolist()))] = gtag
        finally:
            gmsh.finalize()
        x = xyz
        h = hexes
        if np.linalg.det(np.stack([x[h[:, 1]] - x[h[:, 0]], x[h[:, 3]] - x[h[:, 0]], x[h[:, 4]] - x[h[:, 0]]], 1)).mean() < 0:
            h = h[:, [0, 3, 2, 1, 4, 7, 6, 5]]
        cn = None
        if corners is not None:
            d, i = cKDTree(x).query(np.asarray(corners, float))
            cn = np.unique(i[d < 1e-7 * max(1.0, np.ptp(x))])
        return Mesh(x, h, grp, cn, fix_corners=fix_corners)

    def _boundary(self, bface_group, feature_cos):
        h, x = self.hexes, self.x0
        nn = len(x)
        faces = h[:, HEX_FACES].reshape(-1, 4)
        key = np.sort(faces, 1)
        _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
        inv = inv.reshape(-1)
        bmask = cnt[inv] == 1
        bf = faces[bmask]                                     # boundary quads, outward (hex faces are outward for positive hex per HEX_FACES? fixed below)
        cell_of_face = np.repeat(np.arange(len(h)), 6)[bmask]
        self.bfaces = bf
        self.bface_cell = cell_of_face
        g = np.zeros(len(bf), int)
        if bface_group:
            g = np.array([bface_group.get(tuple(sorted(f.tolist())), -1) for f in bf])
        self.bface_group = g
        # face normals (orientation irrelevant: used only unsigned for dihedral / sign-free tangent plane)
        fn = self._face_normals(x, bf)
        # edges of boundary faces
        e = np.concatenate([bf[:, [0, 1]], bf[:, [1, 2]], bf[:, [2, 3]], bf[:, [3, 0]]])
        ef = np.tile(np.arange(len(bf)), 4)
        ek = np.sort(e, 1)
        uk, ui, ucnt = np.unique(ek, axis=0, return_inverse=True, return_counts=True)
        ui = ui.reshape(-1)
        order = np.argsort(ui, kind="stable")
        feat = np.zeros(len(uk), bool)
        feat[ucnt != 2] = True
        two = np.where(ucnt == 2)[0]
        f0 = ef[order][np.searchsorted(ui[order], two)]
        f1 = ef[order][np.searchsorted(ui[order], two) + 1]
        # consistent orientation of the two normals: faces from outward-oriented hex faces already share orientation
        ang = (fn[f0] * fn[f1]).sum(1)
        feat[two] |= (g[f0] != g[f1]) | (ang < feature_cos)
        self.feat_edges = uk[feat]
        bnodes = np.unique(bf)
        deg = np.bincount(self.feat_edges.ravel(), minlength=nn)
        kind = np.zeros(nn, np.int8)          # 0 interior, 1 surface, 2 curve, 3 fixed
        kind[bnodes] = 1
        kind[(deg == 2) & (kind > 0)] = 2
        kind[(deg != 2) & (deg > 0)] = 3
        kind[self.fixed_extra] = 3
        self.kind = kind
        ng = np.full(nn, -1, int)
        ng[bf.ravel()] = np.repeat(g, 4)
        self.node_group = ng
        # curve components: connected through curve nodes
        import scipy.sparse as sp, scipy.sparse.csgraph as cg
        fe = self.feat_edges
        keep = (kind[fe[:, 0]] != 3) | (kind[fe[:, 1]] != 3)
        A = sp.coo_matrix((np.ones(len(fe)), (fe[:, 0], fe[:, 1])), shape=(nn, nn))
        # a component joins only through curve nodes (fixed nodes terminate curves): cut edges at fixed nodes by node duplication
        # -> label edges: union of edges sharing a curve node
        ce = fe
        lab_n = np.full(nn, -1)
        cn = np.where(kind == 2)[0]
        B = sp.coo_matrix((np.ones(len(ce)), (ce[:, 0], ce[:, 1])), shape=(nn, nn)).tocsr()
        # restrict adjacency to pairs with at least one curve node and connect only via curve nodes
        r, c = ce[:, 0], ce[:, 1]
        both = (kind[r] == 2) & (kind[c] == 2)
        G = sp.coo_matrix((np.ones(both.sum()), (r[both], c[both])), shape=(nn, nn))
        ncomp, lab = cg.connected_components(G, directed=False)
        self.curve_label = np.where(kind == 2, lab, -1)
        # edge -> label: curve label of a curve end node, else unique id
        el = np.where(kind[fe[:, 0]] == 2, lab[fe[:, 0]], lab[fe[:, 1]])
        self.feat_edge_label = el

    @staticmethod
    def _face_normals(x, f):
        n = np.cross(x[f[:, 2]] - x[f[:, 0]], x[f[:, 3]] - x[f[:, 1]])
        return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)

    def node_normals(self, x):
        n = np.zeros_like(x)
        fn = np.cross(x[self.bfaces[:, 2]] - x[self.bfaces[:, 0]], x[self.bfaces[:, 3]] - x[self.bfaces[:, 1]])
        for k in range(4):
            np.add.at(n, self.bfaces[:, k], fn)
        return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)

    def curve_tangents(self, x):
        t = np.zeros_like(x)
        fe = self.feat_edges
        d = x[fe[:, 1]] - x[fe[:, 0]]
        d = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-300)
        # orient consistently per node: accumulate |outer| via sign relative to first incident edge
        first = {}
        for k, (a, b) in enumerate(fe):
            for nd, s in ((a, 1.0), (b, -1.0)):
                if self.kind[nd] == 2:
                    if nd not in first:
                        first[nd] = (s * d[k])
                    v = s * d[k]
                    t[nd] += v if (v @ first[nd]) >= 0 else -v
        nrm = np.linalg.norm(t, axis=1, keepdims=True)
        return t / np.maximum(nrm, 1e-300)


# ------------------------------------------------------------------ projection (numba closest point)
@numba.njit(cache=True)
def _cp_tri(p, a, b, c):
    ab = b - a; ac = c - a; ap = p - a
    d1 = ab @ ap; d2 = ac @ ap
    if d1 <= 0 and d2 <= 0:
        return a
    bp = p - b
    d3 = ab @ bp; d4 = ac @ bp
    if d3 >= 0 and d4 <= d3:
        return b
    vc = d1 * d4 - d3 * d2
    if vc <= 0 and d1 >= 0 and d3 <= 0:
        return a + ab * (d1 / (d1 - d3))
    cp = p - c
    d5 = ab @ cp; d6 = ac @ cp
    if d6 >= 0 and d5 <= d6:
        return c
    vb = d5 * d2 - d1 * d6
    if vb <= 0 and d2 >= 0 and d6 <= 0:
        return a + ac * (d2 / (d2 - d6))
    va = d3 * d6 - d5 * d4
    if va <= 0 and (d4 - d3) >= 0 and (d5 - d6) >= 0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return b + (c - b) * w
    den = 1.0 / (va + vb + vc)
    return a + ab * (vb * den) + ac * (vc * den)


@numba.njit(cache=True)
def _cp_seg(p, a, b):
    ab = b - a
    t = ((p - a) @ ab) / max(ab @ ab, 1e-300)
    t = min(1.0, max(0.0, t))
    return a + ab * t


@numba.njit(parallel=True, cache=True)
def _cp_many(P, cand, V, cells, ncv):
    out = np.empty_like(P)
    for i in numba.prange(P.shape[0]):
        best = 1e300
        bp = P[i].copy()
        for j in range(cand.shape[1]):
            c = cells[cand[i, j]]
            if ncv == 3:
                q = _cp_tri(P[i], V[c[0]], V[c[1]], V[c[2]])
            else:
                q = _cp_seg(P[i], V[c[0]], V[c[1]])
            d = ((q - P[i]) ** 2).sum()
            if d < best:
                best = d
                bp = q
        out[i] = bp
    return out


class _Loc:
    def __init__(self, pts, cells, k):
        self.V = np.ascontiguousarray(pts, float)
        self.cells = np.ascontiguousarray(cells, np.int64)
        self.tree = cKDTree(self.V[self.cells].mean(1))
        self.k = min(k, len(cells))

    def closest(self, P):
        P = np.ascontiguousarray(P, float)
        if len(P) == 0:
            return P
        _, cand = self.tree.query(P, k=self.k)
        cand = np.asarray(cand).reshape(len(P), -1)
        return _cp_many(P, cand, self.V, self.cells, self.cells.shape[1])


def _locator(pts, cells, dim):
    return None, _Loc(pts, cells, 24 if dim == 2 else 8)


class Projector:
    """closest-point projection onto the start boundary (per group) and the start feature polylines (per curve)."""

    def __init__(self, mesh: Mesh):
        x = mesh.x0
        self.surf = {}
        for gi in np.unique(mesh.bface_group):
            f = mesh.bfaces[mesh.bface_group == gi]
            tri = np.concatenate([f[:, [0, 1, 2]], f[:, [0, 2, 3]]])
            self.surf[gi] = _locator(x, tri, 2)
        self.curve = {}
        for lab in np.unique(mesh.feat_edge_label):
            e = mesh.feat_edges[mesh.feat_edge_label == lab]
            self.curve[lab] = _locator(x, e, 1)
        self.mesh = mesh

    @staticmethod
    def _cp(loc, p):
        return loc.closest(p)

    def project(self, x, nodes=None):
        m = self.mesh
        y = x.copy()
        sel = np.where((m.kind == 1) | (m.kind == 2))[0] if nodes is None else nodes
        s = sel[m.kind[sel] == 1]
        for gi in np.unique(m.node_group[s]):
            ii = s[m.node_group[s] == gi]
            y[ii] = self._cp(self.surf[gi][1], x[ii])
        c = sel[m.kind[sel] == 2]
        for lab in np.unique(m.curve_label[c]):
            ii = c[m.curve_label[c] == lab]
            y[ii] = self._cp(self.curve[lab][1], x[ii])
        return y

    def distance_to_start(self, x, nodes):
        """one-sided distance of nodes (new positions) to the start boundary (surface of own group / curve)."""
        m = self.mesh
        y = self.project(x, nodes)
        return np.linalg.norm(y[nodes] - x[nodes], axis=1)


def hausdorff(mesh: Mesh, x_new):
    """symmetric boundary distance new<->start: (max, mean) of new boundary nodes to the start boundary, and of start
    boundary nodes to the new boundary triangulation."""
    bn = np.unique(mesh.bfaces)
    allf = mesh.bfaces
    tri = np.concatenate([allf[:, [0, 1, 2]], allf[:, [0, 2, 3]]])
    _, l0 = _locator(mesh.x0, tri, 2)
    _, l1 = _locator(x_new, tri, 2)
    a = np.linalg.norm(Projector._cp(l0, x_new[bn]) - x_new[bn], axis=1)
    b = np.linalg.norm(Projector._cp(l1, mesh.x0[bn]) - mesh.x0[bn], axis=1)
    return dict(new_to_start_max=float(a.max()), new_to_start_mean=float(a.mean()),
                start_to_new_max=float(b.max()), start_to_new_mean=float(b.mean()),
                hausdorff=float(max(a.max(), b.max())))


# ------------------------------------------------------------------ quality
def quality(x, hexes, thr=0.05):
    xt = torch.as_tensor(x, dtype=torch.float64)
    sj = tm.scaled_jacobian(xt, torch.as_tensor(hexes)).numpy()
    cell = sj.min(1)
    return dict(min_sj=float(cell.min()), mean_sj=float(cell.mean()), n_below=int((cell < thr).sum()),
                n_inverted=int((cell <= 0).sum()), n_cells=int(len(cell)))


# ------------------------------------------------------------------ optimiser
class OptResult:
    def __init__(self, x, report):
        self.x, self.report = x, report


def optimize(mesh: Mesh, metric="mu2", w_mode="start", iters=150, outer=10, time_limit=60.0, untangle=True,
             hist=8, power=1.0, focus=0.0, focus_sj=0.3, guard=False, guard_sj=0.3, trust=0.25, device_threads=None, verbose=False, target_x=None) -> OptResult:
    """TMOP smoothing. iters = total L-BFGS iterations, split in `outer` chunks, each followed by a reprojection onto
    the start boundary / curves. Returns OptResult(x, report)."""
    t0 = time.time()
    if device_threads:
        torch.set_num_threads(device_threads)
    hexes = torch.as_tensor(mesh.hexes)
    x = mesh.x0.copy()
    before = quality(x, mesh.hexes)
    W = tm.target_diag(torch.as_tensor(mesh.x0 if target_x is None else target_x), hexes, w_mode)
    W = W / W.prod(1, keepdim=True) ** (1 / 3) * 1.0 if metric == "mu2" else W   # shape-only: scale free
    proj = Projector(mesh)
    kind = mesh.kind
    mu = tm.METRICS[metric]
    nn = len(x)
    # periodic coupling
    per = mesh.periodic
    free_master = np.ones(nn, bool)
    if per is not None:
        free_master[per[1]] = False

    def energy(xt, barrier=True, eps=0.05):
        A = tm.corner_jacobians(xt, hexes)
        T = A / W[:, None, None, :]
        tau = torch.linalg.det(T)
        if barrier:
            if (tau <= 0).any():
                return None, float(tau.min())
            if floor is not None:
                nrm = A.detach().norm(dim=-2)
                sj = tau.detach() * W.prod(1)[:, None] / nrm.prod(-1)
                if (sj.min(1).values < floor).any():
                    return None, float(tau.min())
            m_ = mu(T, tau)
            if power != 1.0:
                m_ = m_.clamp_min(0) ** power
            if focus > 0:
                m_ = m_ * wcell[:, None]
            return m_.sum() / (8 * len(hexes)), float(tau.min().detach())
        return tm.mu_untangle(T, eps, tau).sum() / (8 * len(hexes)), float(tau.min().detach())

    def expand(xm):
        if per is None:
            return xm
        out = xm.clone() if isinstance(xm, torch.Tensor) else xm.copy()
        R = torch.as_tensor(per[2]) if isinstance(xm, torch.Tensor) else per[2]
        t = torch.as_tensor(per[3]) if isinstance(xm, torch.Tensor) else per[3]
        out[per[1]] = xm[per[0]] @ R.T + t
        return out

    frame = {}
    wcell = torch.ones(len(hexes), dtype=torch.float64)
    floor = None

    def set_frame(xcur):
        frame["n"] = mesh.node_normals(xcur) if (kind == 1).any() else None
        frame["t"] = mesh.curve_tangents(xcur) if (kind == 2).any() else None

    def project_dir(g, xcur):
        """restrict gradient to the constraint tangent space (frames fixed per chunk)."""
        g = g.copy()
        g[kind == 3] = 0
        s = kind == 1
        if s.any():
            nrm = frame["n"]
            g[s] -= (g[s] * nrm[s]).sum(1, keepdims=True) * nrm[s]
        c = kind == 2
        if c.any():
            tg = frame["t"]
            g[c] = (g[c] * tg[c]).sum(1, keepdims=True) * tg[c]
        if per is not None:                               # slave gradient folded into master
            R = per[2]
            g[per[0]] += g[per[1]] @ R
            g[per[1]] = 0
        return g

    def grad(xnp, barrier, eps):
        xt = torch.as_tensor(expand(xnp), dtype=torch.float64).clone().requires_grad_(True)
        e, tmin = energy(xt, barrier, eps)
        if e is None:
            return None, None, tmin
        e.backward()
        return float(e.detach()), xt.grad.numpy(), tmin

    # preconditioner: gamma * local size^2 (nodal), size from adjacent cell volumes
    vol = torch.linalg.det(tm.corner_jacobians(torch.as_tensor(x), hexes)).mean(1).abs().numpy()
    hloc = np.zeros(nn); cnt = np.zeros(nn)
    np.add.at(hloc, mesh.hexes.ravel(), np.repeat(vol ** (1 / 3), 8)); np.add.at(cnt, mesh.hexes.ravel(), 1)
    hloc = hloc / np.maximum(cnt, 1)
    Lmin = tm.axis_lengths(torch.as_tensor(x), hexes).min(1).values.numpy()
    hmin = np.full(nn, 1e300)
    np.minimum.at(hmin, mesh.hexes.ravel(), np.repeat(Lmin, 8))
    pre = (hloc ** 2)[:, None] * (8.0 * len(mesh.hexes) / 20.0)     # inverse diagonal Hessian estimate
    log = []
    nit = 0
    phase = []
    q0 = quality(x, mesh.hexes)
    if untangle and q0["n_inverted"] > 0:
        phase.append(("untangle", False))
    phase.append(("barrier", True))
    per_outer = max(1, iters // outer)
    done = False
    for pname, barrier in phase:
        if done:
            break
        for o in range(outer):
            if time.time() - t0 > time_limit:
                done = True
                break
            set_frame(x)
            if focus > 0:      # reweight cells below focus_sj (iteratively reweighted)
                sjc = tm.scaled_jacobian(torch.as_tensor(expand(x)), hexes).min(1).values.clamp_min(1e-3)
                wcell = 1 + focus * (focus_sj / sjc - 1).clamp_min(0) ** 2
            if guard and floor is None:     # permanent floor from the start mesh: no cell below guard_sj gets worse by > 5 %
                sj0 = tm.scaled_jacobian(torch.as_tensor(expand(x)), hexes).min(1).values
                floor = 0.95 * sj0.clamp_max(guard_sj)
            e, g, tmin = grad(x, barrier, 0.05)
            if e is None:
                break
            S, Y = [], []
            gp = project_dir(g, x)
            xs0 = x.copy()
            step_fail = 0
            for it in range(per_outer):
                if time.time() - t0 > time_limit:
                    done = True
                    break
                # two-loop recursion on projected gradient
                q = gp.copy()
                al = []
                for s_, y_ in reversed(list(zip(S, Y))):
                    a = (s_ * q).sum() / (y_ * s_).sum()
                    q -= a * y_
                    al.append(a)
                if S:
                    gam = (S[-1] * Y[-1]).sum() / (Y[-1] * Y[-1]).sum()
                    q *= gam
                else:
                    q = q * pre
                for (s_, y_), a in zip(zip(S, Y), reversed(al)):
                    b = (y_ * q).sum() / (y_ * s_).sum()
                    q += s_ * (a - b)
                d = -q
                d = project_dir(d, x) if per is None else d
                if (d * gp).sum() >= 0:
                    d = -gp * pre
                # line search with barrier / decrease
                alpha = 1.0
                ok = False
                for _ in range(30):
                    xn = x + alpha * d
                    dd = xn - xs0                                   # trust region for sliding nodes: stay near the tangent plane
                    nd = np.linalg.norm(dd, axis=1)
                    lim = trust * hmin
                    sc = np.where(((kind == 1) | (kind == 2)) & (nd > lim), lim / np.maximum(nd, 1e-300), 1.0)
                    xn = xs0 + dd * sc[:, None]
                    xn[kind == 3] = x[kind == 3]
                    en, gn, tn = grad(xn, barrier, 0.05)
                    if en is not None and en <= e + 1e-4 * alpha * (gp * d).sum():
                        ok = True
                        break
                    alpha *= 0.5
                if not ok:
                    step_fail += 1
                    S, Y = [], []
                    if step_fail > 2:
                        break
                    continue
                gnp = project_dir(gn, xn)
                s_, y_ = xn - x, gnp - gp
                if (s_ * y_).sum() > 1e-14 * np.sqrt((s_ ** 2).sum() * (y_ ** 2).sum()):
                    S.append(s_); Y.append(y_)
                    S, Y = S[-hist:], Y[-hist:]
                x, e, g, gp = xn, en, gn, gnp
                nit += 1
            if verbose:
                qpre = quality(expand(x), mesh.hexes)
                print('   chunk end e=%.5g pre-reproject min_sj=%.4f' % (e, qpre['min_sj']), flush=True)
            # reproject boundary; accept only if the barrier stays valid and min sJ does not collapse
            if (kind == 1).any() or (kind == 2).any():
                xp = proj.project(expand(x))
                xp[kind == 3] = mesh.x0[kind == 3] if False else expand(x)[kind == 3]
                fac = 1.0
                for _ in range(8):
                    xc = expand(x) + fac * (xp - expand(x))
                    qq = quality(xc, mesh.hexes)
                    if qq["n_inverted"] == 0 or not barrier:
                        break
                    fac *= 0.5
                x = xc if per is None else xc
            q = quality(expand(x), mesh.hexes)
            log.append((pname, o, q["min_sj"], q["mean_sj"], time.time() - t0))
            if verbose:
                print(pname, o, q, f"{time.time()-t0:.1f}s", flush=True)
    xf = expand(x)
    after = quality(xf, mesh.hexes)
    rep = dict(before=before, after=after, hausdorff=hausdorff(mesh, xf), iters=nit, seconds=time.time() - t0,
               metric=metric, w_mode=w_mode, log=log)
    return OptResult(xf, rep)
