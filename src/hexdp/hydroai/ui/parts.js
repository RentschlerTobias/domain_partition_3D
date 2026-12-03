// Part provider of hexdp: the meshes of a design's components in the shared 3D view of HydroAI.
// Today these are reference meshes from the project's mesh library (the nearest accepted sample per component, or
// the one picked in the Meshing assistant); meshes made for the design itself join here once they exist.
import { plabel, projectJSON } from 'hydroai/sdk';
import { library, referenceOf, LIBRARY } from './lib/library.js';
import { loadPreview } from './lib/meshbin.js';

const KIND_LABEL = { cfd: 'CFD mesh', mech: 'FE mesh' };

/** Steps of a mesh preview folder (stages.json written by the library): those with a preview, final mesh last. */
async function stepsOf(dir) {
  const list = await projectJSON(dir + '/stages.json');
  return list.filter(s => s.preview).map(s => {
    const file = s.preview.replace(/\.json$/, ''), cut = file.lastIndexOf('/');
    const sub = cut < 0 ? dir : dir + '/' + file.slice(0, cut), name = file.slice(cut + 1);
    return { label: s.label, method: s.method, note: s.note, load: () => loadPreview(sub, name) };
  });
}

export default {
  label: 'hexdp meshes',
  parts(machine) {
    if (!machine.model || !library()) return [];
    const out = [];
    for (const comp of machine.activeComponents()) {
      for (const kind of ['cfd', 'mech']) {
        const ref = referenceOf(machine, comp, kind);
        if (!ref) continue;
        const n = ref.node;
        out.push({
          id: 'hexdp.' + comp + '.' + kind, group: comp, kind: 'mesh',
          label: plabel(comp).toLowerCase() + ' · ' + KIND_LABEL[kind] + ' (ref ' + n.sample + ')',
          sig: n.id, opacity: 1, rotating: comp === 'runner',
          modes: [['block', 'blocks'], ['sj', 'quality']],
          info: { node: n, distance: ref.d },
          load: () => loadPreview(LIBRARY + '/' + n.preview),
          steps: () => stepsOf(LIBRARY + '/' + n.preview)
        });
      }
    }
    return out;
  }
};
