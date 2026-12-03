// Browser parser of the hexdp web preview (hexdp/catalog/preview.py): <name>.json describes the arrays in <name>.bin.
// A standalone ES module (no imports): fetch the two files however you like and pass them to parsePreview.
// Positions can be mapped from the mesh frame into a viewer frame (y up, the machine axis along -y).

const TYPES = { float32: Float32Array, uint32: Uint32Array };
/** Mesh frame -> view frame: axmach has z along the axis (flow towards +z); the view draws it along -y. */
export const FRAMES = {
  axmach: (x, y, z) => [x, -z, y]
};

/** Parse a preview (meta object + ArrayBuffer) into { pos, idx, lines, scalars, meta }; mapFrame: apply FRAMES[meta.frame]. */
export function parsePreview(meta, buf, { mapFrame = true } = {}) {
  if (meta.format !== 'hexdp-preview' || meta.version !== 1) throw new Error('not a hexdp preview (v1)');
  const out = { scalars: {}, meta };
  for (const a of meta.arrays) {
    const T = TYPES[a.dtype];
    if (!T) throw new Error('unknown dtype ' + a.dtype);
    const arr = new T(buf.slice(a.offset, a.offset + a.count * 4));
    if (a.name.startsWith('scalar.')) out.scalars[a.name.slice(7)] = arr;
    else out[a.name] = arr;
  }
  const map = mapFrame && FRAMES[meta.frame];
  if (map) {
    const p = out.pos;
    for (let i = 0; i < p.length; i += 3) { const [x, y, z] = map(p[i], p[i + 1], p[i + 2]); p[i] = x; p[i + 1] = y; p[i + 2] = z; }
  }
  return out;
}
