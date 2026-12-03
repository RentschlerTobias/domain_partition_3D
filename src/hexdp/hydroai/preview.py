"""Web preview of a mesh: the faces a viewer needs, as two files a browser loads directly.

    <name>.json   {"format": "hexdp-preview", "version": 1, "frame": ..., "counts": {...}, "arrays": [...],
                   "scalars": {"block": {"kind": "category"}, "sj": {"kind": "quality", "min": .., "max": ..}},
                   "stats": {...}}
    <name>.bin    the arrays one after another (little endian): pos float32 (n, 3), idx uint32 (triangles),
                  lines uint32 (vertex pairs), scalar.<name> float32 per vertex

What is kept:
  hexahedra  their boundary faces (every face, when there are only a few cells: a block structure), coloured by
             the cell they belong to; edges of those faces; block id and scaled Jacobian (min over the corners)
  quads      every quad (2D layouts of the stages)
  lines      as lines (block edges of the stage files)

Vertices are not shared between faces, so a face shows the colour of its cell. Coordinates stay in the frame of the
mesh (``frame`` says which); the viewer maps them.

    python -m hexdp.hydroai.preview MESH.vtk OUT_DIR [--name mesh] [--frame axmach]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

FORMAT = "hexdp-preview"
VERSION = 1
HEX_FACES = np.array([(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)])
ALL_FACES_BELOW = 200     # hex meshes with fewer cells are block structures: show every block face


def _cells(mesh, kind):
    """(cells of a type, their index into the flat cell list of the mesh)."""
    out, idx, start = [], [], 0
    for block in mesh.cells:
        n = len(block.data)
        if block.type == kind:
            out.append(np.asarray(block.data))
            idx.append(np.arange(start, start + n))
        start += n
    if not out:
        return np.zeros((0, {"hexahedron": 8, "quad": 4, "triangle": 3, "line": 2}[kind]), int), np.zeros(0, int)
    return np.concatenate(out), np.concatenate(idx)


def _cell_values(mesh, name):
    """Flat per-cell array of a cell_data field, or None."""
    if name not in mesh.cell_data:
        return None
    return np.concatenate([np.asarray(a).reshape(len(a), -1)[:, 0] for a in mesh.cell_data[name]]).astype(float)


def scaled_jacobian(P, hexes):
    """Min corner scaled Jacobian per hex (VTK node order)."""
    from hexdp.core.clean_blocks import scaled_jacobians
    if not len(hexes):
        return np.zeros(0)
    return scaled_jacobians(np.asarray(P, float), np.asarray(hexes))


def build(mesh):
    """Preview arrays of a meshio mesh: dict pos, idx, lines, scalars, stats."""
    P = np.asarray(mesh.points, float)[:, :3]
    block = _cell_values(mesh, "block")
    hexes, hidx = _cells(mesh, "hexahedron")
    quads, qidx = _cells(mesh, "quad")
    tris, tidx = _cells(mesh, "triangle")
    lines, _ = _cells(mesh, "line")
    faces, owner, kinds = [], [], []      # face vertex loops (4 or 3), owning flat cell, 'hex' | 'quad' | 'tri'
    sj_cell = {}
    stats = {"points": int(len(P)), "hexahedra": int(len(hexes)), "quads": int(len(quads)), "triangles": int(len(tris)),
             "lines": int(len(lines))}
    if len(hexes):
        sj = scaled_jacobian(P, hexes)
        sj_cell = dict(zip(hidx.tolist(), sj.tolist()))
        stats.update(min_sj=float(sj.min()), mean_sj=float(sj.mean()), nonpositive_sj=int((sj <= 0).sum()))
        F = hexes[:, HEX_FACES].reshape(-1, 4)                 # (6n, 4)
        own = np.repeat(hidx, 6)
        if len(hexes) >= ALL_FACES_BELOW:
            key = np.sort(F, axis=1)
            _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
            keep = cnt[inv.ravel()] == 1
            F, own = F[keep], own[keep]
        faces += list(F); owner += list(own); kinds += ["hex"] * len(F)
        stats["boundary_faces"] = int(len(F))
    faces += list(quads); owner += list(qidx); kinds += ["quad"] * len(quads)
    faces += list(tris); owner += list(tidx); kinds += ["tri"] * len(tris)

    pos, tri_idx, scal_block, scal_sj, edge_map, line_idx = [], [], [], [], {}, []
    for loop, cell in zip(faces, owner):
        base = len(pos)
        pos.extend(P[loop])
        b = block[cell] if block is not None else 0.0
        s = sj_cell.get(int(cell), np.nan)
        scal_block.extend([b] * len(loop))
        scal_sj.extend([s] * len(loop))
        tri_idx.extend([base, base + 1, base + 2])
        if len(loop) == 4:
            tri_idx.extend([base, base + 2, base + 3])
        for k in range(len(loop)):                            # each geometric edge once
            a, c = int(loop[k]), int(loop[(k + 1) % len(loop)])
            e = (a, c) if a < c else (c, a)
            if e not in edge_map:
                edge_map[e] = (base + k, base + (k + 1) % len(loop))
    line_idx = [v for pair in edge_map.values() for v in pair]
    if len(lines):                                            # line cells (block edges): own vertices
        base = len(pos)
        used = np.unique(lines)
        remap = {int(v): base + i for i, v in enumerate(used)}
        pos.extend(P[used])
        lc = _cells(mesh, "line")[1]
        lb = block[lc] if block is not None else np.zeros(len(lines))
        vb = np.zeros(len(used))
        for (a, c), bb in zip(lines, lb):
            vb[np.searchsorted(used, a)] = bb
            vb[np.searchsorted(used, c)] = bb
        scal_block.extend(vb.tolist())
        scal_sj.extend([np.nan] * len(used))
        line_idx += [remap[int(v)] for v in lines.ravel()]
    scalars = {}
    if block is not None:
        scalars["block"] = np.asarray(scal_block, np.float32)
    if len(hexes):
        scalars["sj"] = np.nan_to_num(np.asarray(scal_sj, np.float32), nan=1.0)
    return {
        "pos": np.asarray(pos, np.float32).reshape(-1, 3),
        "idx": np.asarray(tri_idx, np.uint32),
        "lines": np.asarray(line_idx, np.uint32),
        "scalars": scalars,
        "stats": stats,
    }


def write(pv, out_dir, name="mesh", frame="axmach", extra=None):
    """Write <name>.json and <name>.bin; returns the json dict."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    arrays, chunks, offset = [], [], 0

    def add(label, arr, dtype):
        nonlocal offset
        data = np.ascontiguousarray(arr, dtype=dtype).tobytes()
        arrays.append({"name": label, "dtype": {np.float32: "float32", np.uint32: "uint32"}[dtype], "offset": offset,
                       "count": int(np.asarray(arr).size)})
        chunks.append(data)
        offset += len(data)

    add("pos", pv["pos"], np.float32)
    add("idx", pv["idx"], np.uint32)
    add("lines", pv["lines"], np.uint32)
    meta_scalars = {}
    for k, v in pv["scalars"].items():
        add("scalar." + k, v, np.float32)
        meta_scalars[k] = {"kind": "category"} if k == "block" else {"kind": "quality", "min": float(np.min(v)) if len(v) else 0.0,
                                                                    "max": float(np.max(v)) if len(v) else 0.0}
    pos = pv["pos"]
    meta = {
        "format": FORMAT, "version": VERSION, "frame": frame, "bin": name + ".bin",
        "counts": {"vertices": int(len(pos)), "triangles": int(len(pv["idx"]) // 3), "lines": int(len(pv["lines"]) // 2)},
        "bounds": [pos.min(0).tolist(), pos.max(0).tolist()] if len(pos) else None,
        "arrays": arrays, "scalars": meta_scalars, "stats": pv["stats"], **(extra or {}),
    }
    tmp = out_dir / (name + ".bin.tmp")
    tmp.write_bytes(b"".join(chunks))
    tmp.replace(out_dir / (name + ".bin"))
    (out_dir / (name + ".json")).write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    return meta


def convert(path, out_dir, name="mesh", frame="axmach", extra=None):
    """Read a mesh file (any format meshio reads) and write its preview."""
    import meshio
    return write(build(meshio.read(str(path))), out_dir, name, frame, extra)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m hexdp.hydroai.preview", description=__doc__.split("\n\n")[0])
    ap.add_argument("mesh", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--name", default="mesh")
    ap.add_argument("--frame", default="axmach", help="coordinate frame of the mesh (default axmach: z is the axis)")
    a = ap.parse_args(argv)
    meta = convert(a.mesh, a.out, a.name, a.frame)
    print(json.dumps({"counts": meta["counts"], "stats": meta["stats"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
