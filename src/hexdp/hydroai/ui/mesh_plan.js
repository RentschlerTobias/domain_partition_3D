// Pane "Meshing assistant": per component of the design (and CFD / FE) the mesh workflow, how it did in the
// dataset, and the reference mesh nearest to the design. Picking a workflow or a reference changes what the 3D view
// shows as the component's mesh.
//
// Keys: ↑↓ (j k) row · ←→ (h l) workflow · [ ] reference · Enter details · Space show / hide the mesh in 3D
import { h } from 'hydroai/sdk';
import { library, libraryError, onLibraryChange, workflowsFor, candidates, choiceOf, choose, referenceOf } from './lib/library.js';

const KIND = { cfd: 'CFD', mech: 'FE' };
const STYLE = `
.hx { display: flex; flex-direction: column; font: 12px/1.45 var(--mono, monospace); }
.hx-body { flex: 1; min-height: 0; overflow: auto; padding: 36px 0 12px; }
.hx-row { display: grid; grid-template-columns: 150px minmax(120px, 1fr) 64px 92px 64px 56px 72px; gap: 10px; align-items: center;
  padding: 5px 14px; cursor: pointer; white-space: nowrap; }
.hx-row > * { overflow: hidden; text-overflow: ellipsis; }
.hx-row.th { cursor: default; color: var(--muted); font-size: 10.5px; letter-spacing: 0.06em; text-transform: uppercase; }
.hx-row.cur { background: color-mix(in srgb, var(--acc) 16%, transparent); }
.hx-row.sel .hx-comp { color: var(--acc); }
.hx-row .num { text-align: right; }
.hx-bad { color: var(--warn, #e5484d); }
.hx-muted { color: var(--muted); }
.hx-detail { padding: 4px 14px 10px 30px; color: var(--muted); }
.hx-detail .chain { color: var(--ink); margin-bottom: 6px; }
.hx-cand { display: grid; grid-template-columns: 70px 70px 70px 1fr; gap: 10px; padding: 1px 0; cursor: pointer; }
.hx-cand.on { color: var(--acc); }
.hx-msg { padding: 40px 14px; color: var(--muted); }
`;
let styled = false;
const fmt = (x, d = 3) => (x == null || !isFinite(x) ? '–' : (+x).toFixed(d));
const kcells = x => (x == null ? '–' : x >= 1e6 ? (x / 1e6).toFixed(1) + 'M' : x >= 1e3 ? Math.round(x / 1e3) + 'k' : String(x));

export default {
  create(app, pane) {
    if (!styled) { document.head.append(h('style', { text: STYLE })); styled = true; }
    const body = h('div', { class: 'hx-body' });
    const el = h('div', { class: 'pv hx' }, body);
    let ctx = null, cur = 0, open = null, rows = [];
    const off = onLibraryChange(() => ctx && draw());

    /** One row per component and kind that has workflows in the library. */
    function rowsOf(m) {
      const only = ctx.part && m.activeComponents().includes(ctx.part) ? [ctx.part] : m.activeComponents();
      const out = [];
      for (const comp of only) for (const kind of ['cfd', 'mech']) {
        const wfs = workflowsFor(m, comp, kind);
        if (wfs.length) out.push({ comp, kind, key: comp + '.' + kind, wfs });
      }
      return out;
    }
    const partId = r => 'hexdp.' + r.comp + '.' + r.kind;
    const flagParts = () => app.partViewOf(app.state.panes[pane.id] || pane);
    function workflowOf(m, r) {
      const ch = choiceOf(m, r.key);
      return r.wfs.find(w => w.name === ch.workflow) || r.wfs.slice().sort((a, b) => b.accepted / (b.runs || 1) - a.accepted / (a.runs || 1))[0];
    }
    function setWorkflow(r, dir) {
      const m = ctx.machine, w = workflowOf(m, r), i = r.wfs.indexOf(w);
      const next = r.wfs[(i + dir + r.wfs.length) % r.wfs.length];
      choose(m, r.key, { workflow: next.name, node: null });
    }
    function setReference(r, dir) {
      const m = ctx.machine, w = workflowOf(m, r);
      const list = candidates(m, r.comp, r.kind, { workflow: w.name, withPreview: true });
      if (!list.length) return;
      const ref = referenceOf(m, r.comp, r.kind), i = Math.max(0, list.findIndex(c => ref && c.node.id === ref.node.id));
      choose(m, r.key, { workflow: w.name, node: list[(i + dir + list.length) % list.length].node.id });
    }
    function toggleVisible(r) {
      const set = flagParts()[partId(r)] || {};
      app.setPartView(pane.id, partId(r), { visible: set.visible === false });
    }

    function draw() {
      const m = ctx.machine;
      const idx = library();
      if (!idx) { body.replaceChildren(h('div', { class: 'hx-msg', text: libraryError() || 'Loading the mesh library …' })); rows = []; return; }
      rows = rowsOf(m);
      if (!rows.length) { body.replaceChildren(h('div', { class: 'hx-msg', text: 'No mesh workflows in the library for the active components.' })); return; }
      cur = Math.min(cur, rows.length - 1);
      const vis = flagParts();
      const out = [h('div', { class: 'hx-row th' }, ['Component', 'Workflow', 'Dataset', 'Reference', 'min sJ', 'Blocks', 'Cells'].map((t, i) => h('span', { class: i > 3 ? 'num' : '', text: t })))];
      rows.forEach((r, i) => {
        const w = workflowOf(m, r), ref = referenceOf(m, r.comp, r.kind), n = ref && ref.node, mt = (n && n.metrics) || {};
        const hidden = (vis[partId(r)] || {}).visible === false;
        const row = h('div', { class: 'hx-row' + (i === cur ? ' cur' : '') + (app.state.sel === r.comp ? ' sel' : ''), title: w.strategy.concat(w.ops).join(' → '),
          onClick: () => { cur = i; open = open === r.key ? null : r.key; app.setSel(r.comp); draw(); } },
          h('span', { class: 'hx-comp', text: r.comp.replace(/_/g, ' ') + ' · ' + KIND[r.kind] + (hidden ? ' ◌' : '') }),
          h('span', { text: w.name + (r.wfs.length > 1 ? '  ‹' + (r.wfs.indexOf(w) + 1) + '/' + r.wfs.length + '›' : '') }),
          h('span', { class: w.accepted < w.runs ? 'hx-bad' : '', text: w.accepted + '/' + w.runs }),
          h('span', { text: n ? n.sample + ' · d ' + fmt(ref.d, 2) : '–' }),
          h('span', { class: 'num' + (mt.min_sj != null && mt.min_sj < 0.05 ? ' hx-bad' : ''), text: fmt(mt.min_sj) }),
          h('span', { class: 'num', text: mt.blocks ?? '–' }),
          h('span', { class: 'num', text: kcells(mt.cells) }));
        out.push(row);
        if (open === r.key) out.push(detail(m, r, w, ref));
      });
      body.replaceChildren(...out);
    }
    function detail(m, r, w, ref) {
      const list = candidates(m, r.comp, r.kind, { workflow: w.name }).slice(0, 8);
      return h('div', { class: 'hx-detail' },
        h('div', { class: 'chain', text: [...w.strategy, ...w.ops].join(' → ') + '  ⇒  ' + w.exporters.join(', ') }),
        h('div', { text: 'Nearest accepted samples (distance in normalised parameters):' }),
        ...list.map(c => h('div', { class: 'hx-cand' + (ref && c.node.id === ref.node.id ? ' on' : ''), title: c.node.preview ? 'show in 3D' : 'no preview (python -m hexdp.hydroai.library … --previews ' + c.node.sample + ')',
          onClick: e => { e.stopPropagation(); if (c.node.preview) choose(m, r.key, { workflow: w.name, node: c.node.id }); } },
          h('span', { text: c.node.sample }), h('span', { text: 'd ' + fmt(c.d, 2) }), h('span', { text: 'sJ ' + fmt(c.node.metrics.min_sj) }),
          h('span', { class: 'hx-muted', text: c.node.preview ? '' : 'no preview' }))));
    }

    return {
      el,
      update(c) {
        const sig = c.machine.id + ':' + c.machine.version + ':' + c.part + ':' + app.state.sel + ':' + JSON.stringify(app.partViewOf(c.pane || pane));
        ctx = c;
        if (sig !== this._sig) { this._sig = sig; draw(); }
      },
      menu() {
        if (!ctx || !rows.length) return [];
        const m = ctx.machine, vis = flagParts();
        return rows.map(r => {
          const w = workflowOf(m, r), ref = referenceOf(m, r.comp, r.kind);
          const refs = candidates(m, r.comp, r.kind, { workflow: w.name, withPreview: true }).slice(0, 6);
          return { id: 'hx.' + r.key, label: r.comp.replace(/_/g, ' ') + ' · ' + KIND[r.kind], sub: w.name + (ref ? ' · ref ' + ref.node.sample : ''), controls: [
            { kind: 'choice', label: 'Workflow', options: r.wfs.map(x => [x.name, x.name.replace(/^axmach_/, '')]), value: w.name, set: v => choose(m, r.key, { workflow: v, node: null }) },
            ...(refs.length ? [{ kind: 'choice', label: 'Reference', options: refs.map(c => [c.node.id, c.node.sample]), value: ref && ref.node.id, set: v => choose(m, r.key, { workflow: w.name, node: v }) }] : []),
            { kind: 'toggle', label: 'Show in 3D', value: (vis[partId(r)] || {}).visible !== false, set: v => app.setPartView(pane.id, partId(r), { visible: v }) }] };
        });
      },
      key(e) {
        if (!rows.length) return false;
        const r = rows[cur], k = e.key;
        if (k === 'ArrowDown' || k === 'j') { cur = Math.min(rows.length - 1, cur + 1); app.setSel(rows[cur].comp); draw(); return true; }
        if (k === 'ArrowUp' || k === 'k') { cur = Math.max(0, cur - 1); app.setSel(rows[cur].comp); draw(); return true; }
        if (k === 'ArrowRight' || k === 'l') { setWorkflow(r, 1); return true; }
        if (k === 'ArrowLeft' || k === 'h') { setWorkflow(r, -1); return true; }
        if (k === ']') { setReference(r, 1); return true; }
        if (k === '[') { setReference(r, -1); return true; }
        if (k === 'Enter') { open = open === r.key ? null : r.key; draw(); return true; }
        if (k === ' ') { toggleVisible(r); return true; }
        return false;
      },
      destroy() { off(); }
    };
  }
};
