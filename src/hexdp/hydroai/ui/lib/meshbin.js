// Loader for the hexdp web preview (hexdp/hydroai/preview.py): <name>.json describes the arrays in <name>.bin.
// Positions are mapped from the mesh frame into the HydroAI view frame (y up, the machine axis along -y).
import { projectJSON, projectBytes } from 'hydroai/sdk';

const TYPES = { float32: Float32Array, uint32: Uint32Array };
/** Mesh frame -> view frame: axmach has z along the axis (flow towards +z); the view draws it along -y. */
const FRAMES = {
  axmach: (x, y, z) => [x, -z, y]
};

/** Parse a preview (meta object + ArrayBuffer) into { pos, idx, lines, scalars, meta }. */
export function parsePreview(meta, buf) {
  if (meta.format !== 'hexdp-preview' || meta.version !== 1) throw new Error('not a hexdp preview (v1)');
  const out = { scalars: {}, meta };
  for (const a of meta.arrays) {
    const T = TYPES[a.dtype];
    if (!T) throw new Error('unknown dtype ' + a.dtype);
    const arr = new T(buf.slice(a.offset, a.offset + a.count * 4));
    if (a.name.startsWith('scalar.')) out.scalars[a.name.slice(7)] = arr;
    else out[a.name] = arr;
  }
  const map = FRAMES[meta.frame];
  if (map) {
    const p = out.pos;
    for (let i = 0; i < p.length; i += 3) { const [x, y, z] = map(p[i], p[i + 1], p[i + 2]); p[i] = x; p[i + 1] = y; p[i + 2] = z; }
  }
  return out;
}

/** Load the preview `<dir>/<name>.json|bin` from the project (dir relative to the project, e.g. meshes/library/…). */
export async function loadPreview(dir, name = 'mesh') {
  const meta = await projectJSON(dir + '/' + name + '.json');
  const buf = await projectBytes(dir + '/' + (meta.bin || name + '.bin'));
  return parsePreview(meta, buf);
}
