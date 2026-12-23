// Run: node --test tests/
// Checks the general catalog, the lessons, the chat markup and the canvas features shared with the RL Builder.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
const require = createRequire(import.meta.url);
const A = require("../host/assistant.js");
globalThis.RLAssistant = A;
const load = (f) => JSON.parse(readFileSync(new URL(`../data/${f}`, import.meta.url)));
const comps = load("components.json");
const cat = {
  components: Object.fromEntries(comps.map(c => [c.id, c])),
  allow: load("compatibility.json").allow, rules: load("must_have_rules.json"),
  frameworks: load("frameworks.json"), stages: load("stages.json"), containers: load("containers.json"),
};
test("the catalog holds only the general AI building blocks", () => {
  assert.equal(comps.length, 214);
  assert.ok(comps.every(c => c.general), "no RL palette parts");
  assert.ok(!comps.some(c => /^RL ·/.test(c.category)));
});
test("every composite edge is allowed by the port rules", () => {
  for (const [id, p] of Object.entries(load("composites.json"))) {
    const types = Object.fromEntries(p.nodes.map(n => [n.ref, n.type_id]));
    for (const e of p.edges || []) {
      const s = cat.components[types[e.from]], t = cat.components[types[e.to]];
      const op = s.ports.find(x => x.name === e.from_port), ip = t.ports.find(x => x.name === e.to_port);
      assert.ok(op && ip, `${id}: ${e.from_port} -> ${e.to_port}`);
      assert.ok((cat.allow[op.port_type] || []).includes(ip.port_type), `${id}: ${op.port_type} -> ${ip.port_type}`);
    }
  }
});
test("every lesson formula renders in KaTeX and every part has a lesson", () => {
  const katex = require("../vendor/katex/katex.min.js");
  const LS = require("../host/lesson.js");
  const lessons = load("lessons.json");
  for (const c of comps) assert.ok(lessons[c.id] && (lessons[c.id].plain || lessons[c.id].tex), `${c.id} has a lesson`);
  for (const [id, l] of Object.entries(lessons)) {
    if (!(l.tex || []).length) continue;
    LS.renderFormula(katex, l).forEach(h => assert.doesNotMatch(h, /katex-error/, id));
  }
});
test("chat: a {{show:...}} link carries the parts and the order to light up", () => {
  const C = require("../host/chat.js");
  const html = C.renderBody("See {{show:the attention path|n2>n4.attn>n3}} here.", cat, { renderToString: x => x }, "icons");
  const sh = JSON.parse(html.match(/data-show="([^"]+)"/)[1].replace(/&quot;/g, '"'));
  assert.deepEqual(sh, { label: "the attention path", chains: [["n2", "n4.attn", "n3"]] });
});
test("every general part has a pipeline stage for the coverage strip", () => {
  const stages = new Set(cat.stages.map(s => s.id));
  for (const c of comps) assert.ok(stages.has(c.stage), `${c.id}: ${c.stage}`);
});
const asGraph = (p) => ({ nodes: p.nodes.map(n => ({ id: n.ref, type_id: n.type_id, params: {} })),
  edges: p.edges.map((e, i) => ({ id: "e" + i, source: { node: e.from, port: e.from_port }, target: { node: e.to, port: e.to_port } })) });
test("every ready-made design is valid and covers the stages its kind needs", () => {
  const comp = load("composites.json"), scenarios = load("scenarios.json");
  assert.ok(scenarios.length >= 12);
  for (const s of scenarios) {
    const g = asGraph(comp[s.pattern]);
    const v = A.validate(g, cat), c = A.coverage(g, cat);
    assert.deepEqual(v.issues.map(i => i.rule_id), [], s.id);
    assert.ok(c.general && c.stages.every(x => x.status !== "missing"), `${s.id}: ${c.family}`);
  }
});
test("the design helper's rules only pick ready-made designs, and every answer gets one", () => {
  const w = load("wizard.json"), ids = new Set(load("scenarios.json").map(s => s.id));
  for (const r of w.rules) [r.pick, ...(r.also || [])].forEach(id => assert.ok(ids.has(id), id));
  const [q1, q2, q3] = w.questions;
  for (const a of q1.options) for (const b of q2.options) for (const c of q3.options) {
    const r = A.recommend({ [q1.id]: a.id, [q2.id]: b.id, [q3.id]: c.id }, w);
    assert.ok(ids.has(r.scenario) && r.why);
  }
  assert.equal(A.recommend({ goal: "app", data: "docs", compute: "one" }, w).scenario, "rag_pipeline");
});
