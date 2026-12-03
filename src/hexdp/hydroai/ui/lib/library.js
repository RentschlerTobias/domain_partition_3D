// The mesh library of the project (meshes/library/index.json, written by `python -m hexdp.hydroai.library`):
// workflows per component, and mesh nodes with the parameters they were made from. A design finds its reference
// meshes here: per component and kind the accepted meshes, nearest first (distance in normalised parameters).
import { projectJSON, partsChanged } from 'hydroai/sdk';

export const LIBRARY = 'meshes/library';
const CHOICE_KEY = 'hexdp.choice.v1';
let state = { index: null, error: null, loading: null };
const listeners = new Set();

/** The library index (null while loading or when there is none; error says why). */
export function library() {
  if (!state.index && !state.loading && !state.error) {
    state.loading = projectJSON(LIBRARY + '/index.json')
      .then(d => { state.index = d; })
      .catch(e => { state.error = /not found/.test(e.message) ? 'no mesh library in this project (meshes/library/index.json)' : e.message; })
      .finally(() => { state.loading = null; changed(); });
  }
  return state.index;
}
export const libraryError = () => state.error;
/** Read the index again (after a job wrote it). */
export function reloadLibrary() { state = { index: null, error: null, loading: null }; library(); }
export function onLibraryChange(fn) { listeners.add(fn); return () => listeners.delete(fn); }
function changed() { partsChanged(); listeners.forEach(fn => fn()); }

/** The dataset components a design's component can use (a draft tube with rings needs the ring topology). */
function datasetFits(machine, comp, dcomp) {
  if (comp !== 'draft_tube') return true;
  const rings = +(machine.values['draft_tube.n_rings'] ?? 0) > 0;
  return dcomp === 'diffuser_rings' ? rings : !rings;
}

/** Normalised distance of a node's parameters to the design (mean over the parameters both have). */
export function distance(machine, params) {
  let sum = 0, n = 0;
  for (const [name, p] of Object.entries(params || {})) {
    if (!(name in machine.values)) continue;
    const v = machine.values[name], meta = machine.meta(name) || {};
    if (typeof p !== 'number' || typeof v !== 'number') { sum += p === v ? 0 : 1; n++; continue; }
    const span = meta.lower != null && meta.upper != null && meta.upper > meta.lower ? meta.upper - meta.lower : Math.max(Math.abs(v), 1e-9);
    const d = (v - p) / span;
    sum += d * d; n++;
  }
  return n ? Math.sqrt(sum / n) : Infinity;
}

/** Workflows of the library for a component (and kind). */
export function workflowsFor(machine, comp, kind) {
  const idx = library();
  return idx ? idx.workflows.filter(w => w.component === comp && (!kind || w.kind === kind) && datasetFits(machine, comp, w.dataset_component)) : [];
}

/** Mesh nodes of a component and kind, nearest first: [{ node, d }]. Only accepted meshes unless all. */
export function candidates(machine, comp, kind, { workflow = null, all = false, withPreview = false } = {}) {
  const idx = library();
  if (!idx) return [];
  return idx.nodes
    .filter(n => n.type === 'mesh' && n.component === comp && n.kind === kind && (all || n.status === 'accepted') && (!workflow || n.workflow === workflow)
      && (!withPreview || n.preview) && datasetFits(machine, comp, n.dataset_component))
    .map(node => ({ node, d: distance(machine, node.params) }))
    .sort((a, b) => a.d - b.d);
}

// ---------------------------------------------------------------- choice per design
// What the user picked per design and component: { [machineId]: { 'runner.cfd': { workflow, node } } }.
// Kept in the browser until the per-design mesh plan (meshes/<design>/plan.yaml) exists.
const readChoices = () => { try { return JSON.parse(localStorage.getItem(CHOICE_KEY) || '{}'); } catch (e) { return {}; } };
export function choiceOf(machine, key) { return (readChoices()[machine.id] || {})[key] || {}; }
export function choose(machine, key, patch) {
  const all = readChoices(), mine = { ...(all[machine.id] || {}) };
  mine[key] = { ...(mine[key] || {}), ...patch };
  Object.keys(mine[key]).forEach(k => mine[key][k] == null && delete mine[key][k]);
  all[machine.id] = mine;
  try { localStorage.setItem(CHOICE_KEY, JSON.stringify(all)); } catch (e) { /* storage blocked */ }
  changed();
}

/** The reference mesh shown for a component: the picked one, else the nearest accepted one with a preview. */
export function referenceOf(machine, comp, kind) {
  const ch = choiceOf(machine, comp + '.' + kind);
  const list = candidates(machine, comp, kind, { workflow: ch.workflow || null, withPreview: true });
  if (ch.node) { const hit = list.find(c => c.node.id === ch.node); if (hit) return hit; }
  return list[0] || null;
}
