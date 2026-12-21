// Run: node --test tests/
// Checks the catalog and the assistant against every prefabricated scenario.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
const require = createRequire(import.meta.url);
const A = require("../host/assistant.js");
globalThis.RLAssistant = A;
const R = require("../host/recipe.js");

const load = (f) => JSON.parse(readFileSync(new URL(`../data/${f}`, import.meta.url)));
const comps = load("components.json");
const cat = {
  components: Object.fromEntries(comps.map(c => [c.id, c])),
  allow: load("compatibility.json").allow, rules: load("must_have_rules.json"),
  frameworks: load("frameworks.json"), stages: load("stages.json"),
};
const composites = load("composites.json");
const scenarios = load("scenarios.json");
const paths = load("guided_paths.json");

// Build a design graph the way the editor does when a pattern is dropped.
let seq = 1;
function nodeOf(type_id, params = {}) {
  const ct = cat.components[type_id];
  const p = {}; (ct.params || []).forEach(x => { p[x.key] = x.default; });
  return { id: "n" + seq++, type_id, x: 0, y: 0, params: { ...p, ...params } };
}
function fromPattern(pid) {
  const sp = composites[pid];
  const ref = {}, nodes = [], edges = [];
  sp.nodes.forEach(n => { const nd = nodeOf(n.type_id, n.params || {}); ref[n.ref] = nd.id; nodes.push(nd); });
  sp.edges.forEach(e => edges.push({ id: "e" + seq++, source: { node: ref[e.from], port: e.from_port }, target: { node: ref[e.to], port: e.to_port } }));
  return { name: sp.display_name, nodes, edges };
}
const g = (nodes, edges) => ({ nodes, edges });
const edge = (s, sp, t, tp) => ({ id: "e" + seq++, source: { node: s.id, port: sp }, target: { node: t.id, port: tp } });

test("every pattern edge is allowed by the port rules", () => {
  for (const [pid, sp] of Object.entries(composites)) {
    if (!sp.scenario) continue;
    const types = Object.fromEntries(sp.nodes.map(n => [n.ref, n.type_id]));
    for (const e of sp.edges) {
      const o = cat.components[types[e.from]].ports.find(p => p.name === e.from_port);
      const i = cat.components[types[e.to]].ports.find(p => p.name === e.to_port);
      assert.ok(o && i, `${pid}: missing port ${e.from_port} or ${e.to_port}`);
      assert.ok((cat.allow[o.port_type] || []).includes(i.port_type), `${pid}: ${o.port_type} -> ${i.port_type}`);
    }
  }
});

test("every scenario pattern validates with no errors and no missing inputs", () => {
  for (const s of scenarios) {
    const graph = fromPattern(s.pattern);
    const res = A.validate(graph, cat);
    const errors = res.issues.filter(i => i.severity === "error");
    assert.deepEqual(errors, [], `${s.id} has errors: ${JSON.stringify(errors, null, 1)}`);
    assert.equal(A.missingInputsOf(graph, cat).length, 0, `${s.id} has unwired required inputs`);
  }
});

test("every scenario covers all required pipeline stages", () => {
  for (const s of scenarios) {
    const cov = A.coverage(fromPattern(s.pattern), cat);
    const missing = cov.stages.filter(x => x.status === "missing").map(x => x.id);
    assert.deepEqual(missing, [], `${s.id} misses stages ${missing}`);
  }
});

test("validate is deterministic", () => {
  const graph = fromPattern("pattern_classic_rlhf_ppo");
  assert.deepEqual(A.validate(graph, cat), A.validate(graph, cat));
});

test("GRPO with group size 1 is an error", () => {
  const graph = fromPattern("pattern_grpo_rlvr");
  graph.nodes.find(n => n.type_id === "grpo_trainer").params.num_generations = 1;
  assert.ok(A.validate(graph, cat).issues.some(i => i.rule_id === "group_size" && i.severity === "error"));
});

test("GRPO needs a reference model only when beta > 0", () => {
  const graph = fromPattern("pattern_grpo_rlvr");
  const t = graph.nodes.find(n => n.type_id === "grpo_trainer");
  assert.equal(A.missingInputsOf(graph, cat).length, 0);
  t.params.beta = 0.04;
  const miss = A.missingInputsOf(graph, cat);
  assert.equal(miss.length, 1);
  assert.equal(miss[0].port.name, "in_ref");
});

test("evaluating on training prompts is an error", () => {
  const base = nodeOf("base_model"), demos = nodeOf("sft_dataset"), sft = nodeOf("sft_trainer"), prompts = nodeOf("prompt_dataset"), bench = nodeOf("benchmark_eval");
  const graph = g([base, demos, sft, prompts, bench], [edge(base, "out_model", sft, "in_model"), edge(demos, "out_demos", sft, "in_demos"),
    edge(sft, "out_model", bench, "in_model"), edge(prompts, "out_prompts", bench, "in_prompts")]);
  assert.ok(A.validate(graph, cat).issues.some(i => i.rule_id === "eval_on_train"));
});

test("KTO balance follows the 1:1 to 4:3 rule with real numbers", () => {
  const graph = fromPattern("pattern_kto_thumbs");
  const kto = graph.nodes.find(n => n.type_id === "kto_trainer");
  // 25% good, weight 2.5 -> 0.625 : 0.75 = 0.83, below 1 -> warning suggesting 3
  let w = A.validate(graph, cat).issues.find(i => i.rule_id === "kto_balance");
  assert.ok(w, "expected a balance warning");
  assert.match(w.message, /about 3/);
  kto.params.desirable_weight = 3.0;  // 0.75 : 0.75 = 1.0 -> fine
  assert.ok(!A.validate(graph, cat).issues.some(i => i.rule_id === "kto_balance"));
});

test("DPO straight from a base model on off-policy pairs suggests SFT", () => {
  const base = nodeOf("base_model"), ref = nodeOf("reference_model"), pairs = nodeOf("preference_dataset"), dpo = nodeOf("dpo_trainer");
  const graph = g([base, ref, pairs, dpo], [edge(base, "out_model", ref, "in_model"), edge(base, "out_model", dpo, "in_model"),
    edge(pairs, "out_pairs", dpo, "in_pairs"), edge(ref, "out_ref", dpo, "in_ref")]);
  assert.ok(A.validate(graph, cat).issues.some(i => i.rule_id === "offpolicy_no_sft"));
  assert.ok(A.analyzeMissing(graph, cat).items.some(i => i.ref === "sft_trainer"));
});

test("a framework that lacks the method is an error", () => {
  const graph = fromPattern("pattern_kto_thumbs");
  const kto = graph.nodes.find(n => n.type_id === "kto_trainer");
  const fw = nodeOf("fw_openrlhf");
  graph.nodes.push(fw); graph.edges.push(edge(fw, "out_fw", kto, "in_addons"));
  assert.ok(A.validate(graph, cat).issues.some(i => i.rule_id === "framework_unsupported"));
});

test("missing analysis names the component that fills an empty input", () => {
  const graph = g([nodeOf("ppo_trainer")], []);
  const refs = A.analyzeMissing(graph, cat).items.map(i => i.ref);
  for (const r of ["base_model", "prompt_dataset", "reward_trainer", "reference_model", "value_model"]) assert.ok(refs.includes(r), `expected ${r} in ${refs}`);
});

test("suggestions prefer an existing node that can fill the gap", () => {
  const base = nodeOf("base_model"), grpo = nodeOf("grpo_trainer");
  const s = A.suggestNext(g([base, grpo], []), cat).suggestions;
  assert.equal(s[0].type_id, "base_model");
  assert.match(s[0].reason, /already on the canvas/);
});

test("goal text resolves to the right scenario", () => {
  const cases = { "improve math reasoning with verifiable rewards": "grpo_rlvr", "align a chat model with thumbs up and down logs": "kto_thumbs",
    "classic RLHF with PPO and a reward model": "classic_rlhf_ppo", "best-of-n with a process reward model": "best_of_n_prm", "code generation with unit tests": "rloo_code" };
  for (const [q, id] of Object.entries(cases)) assert.equal((A.resolveGoal(q, paths) || {}).id, id, q);
});

test("the method picker returns a real scenario for every answer combination", () => {
  const wiz = load("wizard.json");
  const ids = new Set(scenarios.map(s => s.id));
  const opts = Object.fromEntries(wiz.questions.map(q => [q.id, q.options.map(o => o.id)]));
  for (const signal of opts.signal) for (const online of opts.online) for (const compute of opts.compute) for (const task of opts.task) {
    const r = A.recommend({ signal, online, compute, task });
    assert.ok(ids.has(r.scenario), `${signal}/${online}/${compute}/${task} -> ${r.scenario}`);
    r.alternatives.forEach(a => assert.ok(ids.has(a), a));
  }
});

test("explain gives a summary and concrete fixes", () => {
  const graph = fromPattern("pattern_sft_then_dpo");
  const ex = A.explain(graph, cat);
  assert.match(ex.summary, /offline preference/);
  assert.ok(ex.strengths.length > 0);
});

test("TRL export uses the documented classes and arguments", () => {
  const grpo = R.trlScript(R.build(fromPattern("pattern_grpo_rlvr"), cat));
  assert.match(grpo, /from trl import GRPOConfig, GRPOTrainer/);
  assert.match(grpo, /num_generations=8/);
  assert.match(grpo, /use_vllm=True/);
  assert.match(grpo, /reward_funcs=\[accuracy_reward, format_reward\]/);
  assert.match(grpo, /reward_weights=\[1, 0.2\]/);
  const dpo = R.trlScript(R.build(fromPattern("pattern_sft_then_dpo"), cat));
  assert.match(dpo, /from trl import SFTConfig, SFTTrainer/);
  assert.match(dpo, /model="stage1-sft"/);
  assert.match(dpo, /loss_type=\["sigmoid", "sft"\]/);
  const ppo = R.trlScript(R.build(fromPattern("pattern_classic_rlhf_ppo"), cat));
  assert.match(ppo, /from trl.experimental.ppo import PPOConfig, PPOTrainer/);
  assert.match(ppo, /reward_model=reward_3/);
});

test("exported scripts carry the trial-run switches and the metrics callback", () => {
  for (const s of scenarios) {
    const script = R.trlScript(R.build(fromPattern(s.pattern), cat));
    assert.match(script, /def rlc_args\(config_class, \*\*kw\):/, s.id);
    const stages = (script.match(/trainer_\d+\.train\(\)/g) || []).length;
    const cbs = (script.match(/callbacks=\[CanvasMetrics\(\d+, "n\d+"\)\]/g) || []).length;
    assert.equal(cbs, stages, `${s.id}: every trainer reports metrics`);
    assert.equal((script.match(/rlc_data\(load_dataset/g) || []).length, stages, `${s.id}: every dataset can be trimmed`);
  }
  // a later stage starts from the earlier stage's folder, not from the trial model override
  const dpo = R.trlScript(R.build(fromPattern("pattern_sft_then_dpo"), cat));
  assert.match(dpo, /SFTTrainer\(model=rlc_model\("Qwen/);
  assert.match(dpo, /DPOTrainer\(model="stage1-sft"/);
});

test("every lesson formula renders in KaTeX and every piece is explained", () => {
  const katex = require("../vendor/katex/katex.min.js");
  const LS = require("../host/lesson.js");
  const lessons = load("lessons.json");
  for (const c of comps.filter(c => !c.general)) assert.ok(lessons[c.id] && lessons[c.id].where, `${c.id} has a lesson`);
  for (const [id, l] of Object.entries(lessons)) {
    const html = LS.renderFormula(katex, l);
    html.forEach(h => assert.doesNotMatch(h, /katex-error/, id));
    for (const pid of l.order) {
      assert.ok(l.parts[pid].what || l.parts[pid].name, `${id}.${pid}`);
      if (l.tex && l.tex.join(" ").includes(`[[${pid}]]`)) assert.ok(html.join("").includes(`fp-${pid}`), `${id}: ${pid} is clickable`);
    }
    if (l.tex) assert.ok(l.plain, `${id} has a plain-English reading`);
  }
});
