// Run: node tests/drift.test.mjs
// Opening a design compares it with the current recipe it came from (host/drift.js).
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
const require = createRequire(import.meta.url);
const D = require("../host/drift.js");
const load = (f) => JSON.parse(readFileSync(new URL(`../data/${f}`, import.meta.url)));
const comps = load("components.json");
const cat = { components: Object.fromEntries(comps.map(c => [c.id, c])), containers: load("containers.json") };
const composites = load("composites.json");
let seq = 1;
const defaults = (t) => Object.fromEntries((cat.components[t].params || []).map(p => [p.key, p.default]));
function fromPattern(pid, saved = true) {
  const sp = composites[pid], ref = {};
  const nodes = sp.nodes.map(n => {
    const node = { id: "n" + seq++, type_id: n.type_id, params: { ...defaults(n.type_id), ...(n.params || {}) } };
    const s = cat.containers[n.type_id];
    if (s && s.rl) { node.container = { rl: true, slots: {}, params: {} }; s.children.forEach(ch => { const o = (n.slots || {})[ch.ref]; const t = (o && o.type_id) || ch.type_id; node.container.slots[ch.ref] = t; node.container.params[ch.ref] = { ...defaults(t), ...((o && o.params) || {}) }; }); }
    if (saved) node.saved = { pattern: pid, params: { ...node.params }, slots: Object.fromEntries(Object.entries((node.container || {}).slots || {}).map(([r, t]) => [r, { type_id: t, params: { ...node.container.params[r] } }])) };
    ref[n.ref] = node.id; return node;
  });
  return { nodes, edges: sp.edges.map(e => ({ id: "e" + seq++, source: { node: ref[e.from], port: e.from_port }, target: { node: ref[e.to], port: e.to_port } })) };
}
test("a design just dropped from any recipe or pattern has no differences", () => {
  for (const s of load("scenarios.json")) {
    const d = D.compare(fromPattern(s.pattern), cat, composites);
    assert.ok(d, `${s.id}: no recipe found`);
    assert.equal(d.total, 0, `${s.id}: ${JSON.stringify({ p: d.missingParts, l: d.missingLines, x: d.extraLines, u: d.updates })}`);
  }
});
test("a design with no remembered recipe is matched by its parts", () => {
  const first = load("scenarios.json")[0];
  const d = D.compare(fromPattern(first.pattern, false), cat, composites);
  assert.equal(d.pattern, first.pattern);
});
