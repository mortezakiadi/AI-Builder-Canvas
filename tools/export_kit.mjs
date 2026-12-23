// Writes what "Download all (zip)" in the Infrastructure view gives you, from a design file:
//   node tools/export_kit.mjs examples/<design>.json <output folder>
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { createRequire } from "node:module";
const require = createRequire(import.meta.url);
const root = new URL("..", import.meta.url).pathname;
const A = require(root + "host/assistant.js"); globalThis.RLAssistant = A;
const R = require(root + "host/recipe.js"); globalThis.RLRecipe = R;
const I = require(root + "host/infra.js");
const load = (f) => JSON.parse(readFileSync(join(root, "data", f)));
const comps = load("components.json");
const cat = { components: Object.fromEntries(comps.map(c => [c.id, c])), allow: load("compatibility.json").allow, rules: load("must_have_rules.json"),
  frameworks: load("frameworks.json"), stages: load("stages.json"), containers: load("containers.json") };
const [file, out] = process.argv.slice(2);
const d = JSON.parse(readFileSync(file)); const graph = d.graph || d;
const v = A.validate(graph, cat);
v.issues.forEach(i => console.log(`${i.severity}: ${i.message}`));
const m = I.build(graph, cat);
const recipe = R.build(graph, cat);
const all = { ...m.files, "train_trl.py": R.trlScript(recipe), "recipe.json": JSON.stringify(recipe, null, 2) };
for (const [name, text] of Object.entries(all)) { const p = join(out, name); mkdirSync(dirname(p), { recursive: true }); writeFileSync(p, text); }
console.log(`wrote ${Object.keys(all).length} files to ${out}`); m.warnings.forEach(w => console.log("note: " + w));
