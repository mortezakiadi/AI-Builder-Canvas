"""Build every JSON file the app loads, and fail loudly on any inconsistency.

    python3 tools/build_catalog.py

Inputs:
  tools/base/*.json      general AI building blocks copied from the original
                         AI Builder Canvas (left unchanged except for removing
                         the old placeholder RL items the RL palettes replace)
  tools/rl_catalog.py    RL palettes, ports, hyperparameters, lessons
  tools/rl_scenarios.py  prefabricated scenarios

Outputs (data/): components.json, compatibility.json, composites.json,
containers.json, data_examples.json, guided_paths.json, must_have_rules.json,
palette_groups.json, frameworks.json, stages.json, scenarios.json, wizard.json
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import rl_catalog as rc  # noqa: E402
import rl_scenarios as rs  # noqa: E402
import rl_lessons as rlz  # noqa: E402
import re  # noqa: E402

BASE = os.path.join(HERE, "base")
OUT = os.path.join(ROOT, "data")

# Old placeholder RL items in the general catalog. Their ports were only
# "control" in/out, so they could not express a real pipeline. The RL palettes
# replace them with items that have typed ports.
REMOVED = {"sft", "dpo", "ppo_step", "rlhf", "reward_model", "instruction_tuning", "lora", "qlora", "constitutional_ai"}

GENERAL_COLORS = {
    "Data & Tokenization": "#38bdf8", "Transformer Architecture": "#a78bfa",
    "Alternative Architectures": "#f472b6", "Training": "#34d399",
    "Training Optimization": "#22d3ee", "Quantization": "#fbbf24",
    "Inference Optimization": "#fb923c", "Serving & Runtime": "#60a5fa",
    "Hardware & Compute": "#f87171", "Memory Management": "#c084fc",
    "Networking & Interconnect": "#2dd4bf", "Context Management": "#facc15",
    "Evaluation & Observability": "#4ade80", "Orchestration & Agents": "#e879f9",
    "Multimodal & Vision": "#fb7185", "Safety & Alignment": "#dc2626",
    "AWS SageMaker & Bedrock": "#FF9900",
}

RL_EXAMPLES = {
    "prompt_dataset": {"in": "—", "out": '{"prompt": "What is 17 x 23?", "answer": "391"}', "note": "No answer is shown to the model; the verifier uses it."},
    "sft_dataset": {"in": "—", "out": '{"messages": [{"role":"user","content":"Summarise..."},{"role":"assistant","content":"The text says..."}]}'},
    "preference_dataset": {"in": "—", "out": '{"prompt": "Explain DNS", "chosen": "DNS maps names to IP addresses...", "rejected": "DNS is a website."}'},
    "binary_feedback_dataset": {"in": "—", "out": '{"prompt": "...", "completion": "...", "label": true}'},
    "answer_verifier": {"in": 'completion "... <answer>391</answer>", reference "391"', "out": "reward 1.0", "note": "A wrong or missing answer scores 0.0."},
    "grpo_trainer": {"in": "1 prompt -> G=4 answers with rewards [1, 0, 0, 1]", "out": "advantages [+0.87, -0.87, -0.87, +0.87]",
                     "note": "Mean 0.5, standard deviation 0.577. Each advantage is (reward - 0.5) / 0.577."},
    "rloo_trainer": {"in": "k=4 rewards [1, 0, 0, 1]", "out": "advantages [+0.67, -0.67, -0.67, +0.67]", "note": "Answer 1's baseline is the mean of the other three: (0+0+1)/3 = 0.33, so 1 - 0.33 = 0.67."},
    "dpo_trainer": {"in": "log-ratios: chosen +0.4, rejected -0.6 (vs reference), beta 0.1", "out": "loss = -log sigmoid(0.1 x 1.0) = 0.644"},
    "reward_trainer": {"in": "scores: chosen 1.2, rejected 0.3", "out": "loss = -log sigmoid(0.9) = 0.341"},
    "kto_trainer": {"in": "250 good rows, 750 bad rows", "out": "set desirable_weight 3.0 -> 3.0 x 250 : 1.0 x 750 = 750 : 750 (1:1)"},
    "best_of_n": {"in": "16 answers with PRM scores", "out": "1 answer (highest score)"},
    "curriculum_filter": {"in": "prompt solved 0/8, 3/8, 8/8", "out": "keeps only the 3/8 prompt", "note": "0/8 and 8/8 give identical rewards to every answer, so no advantage."},
}


def load(name):
    with open(os.path.join(BASE, name), encoding="utf-8") as f:
        return json.load(f)


def write(name, obj):
    with open(os.path.join(OUT, name), "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
        f.write("\n")


def fail(msg):
    print("BUILD FAILED:", msg)
    sys.exit(1)


def absorb_into_boxes(sc, ref_type, edges, steps_out, by_id, allow):
    """A reference or critic made from the same model the trainer starts from, and
    a vLLM add-on, already live inside the trainer's box. Remove them as separate
    parts, record the slot settings on the trainer, and turn their guided steps
    into notes that point at the box."""
    src_of = lambda ref, port: next((e["from"] for e in edges if e["to"] == ref and e["to_port"] == port), None)
    absorbed, slots, notes, owner = set(), {}, {}, {}
    for e in list(edges):
        t = e["to"]
        box = rc.TRAINER_BOXES.get(ref_type.get(t))
        if not box:
            continue
        s, stype = e["from"], ref_type[e["from"]]
        slot = box["port_slots"].get(e["to_port"])
        if slot and stype in ("reference_model", "value_model") and src_of(s, "in_model") == src_of(t, "in_model") \
                and all(x["to"] == t for x in edges if x["from"] == s):
            absorbed.add(s); owner[s] = t
            slots.setdefault(t, {})[slot] = {"type_id": stype, "params": next(st for st in sc["steps"] if st.get("ref") == s)["params"]}
            what = "frozen reference copy" if stype == "reference_model" else "critic (value model)"
            notes[s] = (f"The {by_id[ref_type[t]]['display_name']} box already holds its {what}. Click ▸ on the trainer to see it.",
                        "Inside one training job the trainer loads these from the same starting model, so they are not separate parts.")
        if stype == "vllm_colocate" and e["to_port"] == "in_addons" and "rollout" in {c["ref"] for c in box["children"]}:
            absorbed.add(s); owner[s] = t
            st = next(x for x in sc["steps"] if x.get("ref") == s)
            gpu = src_of(s, "in_compute")
            slots.setdefault(t, {})["rollout"] = {"type_id": "rollout_engine", "params": {"engine": "vLLM", "vllm_mode": st["params"].get("mode", "colocate"),
                                                                                           **({"gpu_memory_utilization": st["params"]["gpu_memory_utilization"]} if "gpu_memory_utilization" in st["params"] else {})}}
            notes[s] = (f"Set the {by_id[ref_type[t]]['display_name']} box's rollout engine to vLLM (colocate). Click ▸ on the trainer to see it.",
                        "Generation is most of the time in GRPO; vLLM makes it several times faster.")
            if gpu:  # the GPUs now plug straight into the trainer
                edges.append({"from": gpu, "from_port": "out_compute", "to": t, "to_port": "in_addons"})
                steps_out.append({"action": "connect", "from": gpu, "to": t, "from_port": "out_compute", "to_port": "in_addons",
                                  "instruction": f"Connect {by_id[ref_type[gpu]]['display_name']} to {by_id[ref_type[t]]['display_name']}.",
                                  "explanation": "Plugged into the trainer's add-ons port."})
    if not absorbed:
        return
    edges[:] = [e for e in edges if e["from"] not in absorbed and e["to"] not in absorbed]
    out = []
    for st in steps_out:
        if st.get("action") == "add" and st["ref"] in absorbed:
            continue
        if st.get("action") == "connect" and (st["from"] in absorbed or st["to"] in absorbed):
            continue
        if st.get("action") == "add":
            st["connect_from"] = [c for c in st["connect_from"] if c["ref"] not in absorbed]
        out.append(st)
        if st.get("action") == "add" and st["ref"] in slots:
            st["slots"] = slots[st["ref"]]
            for r in sorted(absorbed):
                if owner[r] == st["ref"]:
                    out.append({"action": "note", "instruction": notes[r][0], "explanation": notes[r][1]})
    steps_out[:] = out
    sc["_absorbed"], sc["_slots"] = absorbed, slots


def build_lessons(by_id, patterns):
    """Resolve each lesson's pieces and add where the part sits in the scenarios."""
    out = {}
    marker = re.compile(r"\[\[(\w+)\]\]|\{\{(\w+):")
    for cid, ls in rlz.L.items():
        if cid not in by_id:
            fail(f"lesson for unknown component {cid}")
        text = " ".join(ls.get("tex", []) + [ls.get("plain", ""), ls.get("example", "")])
        ids = []
        for m in marker.finditer(text):
            pid = m.group(1) or m.group(2)
            if pid not in ids:
                ids.append(pid)
        parts = {}
        for pid in ids:
            base = dict(rlz.PIECES.get(pid, {}))
            base.update(ls.get("parts", {}).get(pid, {}))
            if "tex" not in base or "color" not in base or "name" not in base:
                fail(f"lesson {cid}: piece {pid} needs tex, color and name")
            parts[pid] = base
        out[cid] = {k: ls[k] for k in ("tex", "plain", "example", "role", "note") if k in ls} | {"parts": parts, "order": ids}
    # where each RL part sits: what feeds it and what it feeds, across all scenarios
    feeds, fed_by, used_in = defaultdict(lambda: defaultdict(int)), defaultdict(lambda: defaultdict(int)), defaultdict(set)
    for pid, p in patterns.items():
        types = {n["ref"]: n["type_id"] for n in p["nodes"]}
        for t in types.values():
            used_in[t].add(p["scenario"])
        for e in p["edges"]:
            a, b = types[e["from"]], types[e["to"]]
            feeds[a][(b, e["to_port"])] += 1
            fed_by[b][(a, e["to_port"])] += 1
    inside = defaultdict(list)  # part -> trainers whose box can hold it
    for tid, box in rc.TRAINER_BOXES.items():
        for ch in box["children"]:
            for t in ch["allowed"]:
                inside[t].append(tid)
    for cid in [c["id"] for c in rc.COMPONENTS]:
        lesson = out.setdefault(cid, {"parts": {}, "order": []})
        if cid in rc.TRAINER_BOXES:
            box = rc.TRAINER_BOXES[cid]
            lesson["box"] = [{"ref": ch["ref"], "type_id": ch["type_id"], "role": ch["role"], "why": ch["why"],
                              "allowed": ch["allowed"], "active_when": ch.get("active_when"),
                              "relation": next((r["label"] for r in box["relations"] if r["to"] == ch["ref"]), None)} for ch in box["children"]]
        if inside.get(cid):
            lesson["inside_of"] = sorted(set(inside[cid]))
        lesson["where"] = {
            "group": by_id[cid]["category"],
            "after": [{"id": a, "port": port, "n": n} for (a, port), n in sorted(fed_by[cid].items(), key=lambda kv: -kv[1])],
            "before": [{"id": b, "port": port, "n": n} for (b, port), n in sorted(feeds[cid].items(), key=lambda kv: -kv[1])],
            "scenarios": sorted(used_in[cid]),
        }
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    base_components = [c for c in load("components.json") if c["id"] not in REMOVED]
    for c in base_components:
        c["related"] = [r for r in c.get("related", []) if r not in REMOVED]
        c["general"] = True
    rl_components = rc.COMPONENTS
    ids = [c["id"] for c in base_components + rl_components]
    dup = {i for i in ids if ids.count(i) > 1}
    if dup:
        fail(f"duplicate component ids {dup}")
    components = rl_components + base_components
    by_id = {c["id"]: c for c in components}
    for c in rl_components:
        for r in c["related"]:
            if r not in by_id:
                fail(f"{c['id']} relates to unknown {r}")
        names = [p["name"] for p in c["ports"]]
        if len(names) != len(set(names)):
            fail(f"{c['id']} has duplicate port names")
        for p in c["params"]:
            if p["type"] in ("number", "int") and "min" in p and "max" in p and not (p["min"] <= p["default"] <= p["max"]):
                fail(f"{c['id']}.{p['key']} default outside min/max")
            if p["type"] == "select" and p["default"] not in p["options"]:
                fail(f"{c['id']}.{p['key']} default not in options")

    # compatibility
    compat = load("compatibility.json")
    allow = compat["allow"]
    for t in rc.RL_PORT_TYPES:
        if t not in compat["port_types"]:
            compat["port_types"].append(t)
    for k, v in rc.RL_ALLOW.items():
        allow[k] = v
    for k, extra in rc.RL_ALLOW_EXTRA.items():
        allow[k] = allow.get(k, []) + [e for e in extra if e not in allow.get(k, [])]
    flow = compat["flow"]
    for o, ins in allow.items():
        for i in ins:
            key = f"{o}->{i}"
            if key not in flow:
                flow[key] = "control" if i == "addon" else "data"
    flow.update(rc.RL_FLOW)
    for c in components:
        for p in c["ports"]:
            if p["port_type"] not in compat["port_types"]:
                fail(f"{c['id']} uses unknown port type {p['port_type']}")

    def can(o, i):
        return i in allow.get(o, [])

    # containers / composites / paths from the base, minus removed items
    containers = {k: v for k, v in load("containers.json").items() if k not in REMOVED}
    for tid, box in rc.TRAINER_BOXES.items():
        for ch in box["children"]:
            for t in ch["allowed"]:
                if t not in by_id:
                    fail(f"box {tid}: slot {ch['ref']} allows unknown {t}")
            for k in ch.get("params", {}):
                if k not in {p["key"] for p in by_id[ch["type_id"]]["params"]}:
                    fail(f"box {tid}: {ch['type_id']} has no param {k}")
        for port in box["port_slots"]:
            if port not in {p["name"] for p in by_id[tid]["ports"]}:
                fail(f"box {tid}: no port {port}")
        containers[tid] = {"display_name": by_id[tid]["display_name"], "rl": True,
                           "children": [{**ch, "dx": 0, "dy": i * 40} for i, ch in enumerate(box["children"])],
                           "edges": [], "relations": box["relations"], "port_slots": box["port_slots"],
                           "slots": [{"name": ch["ref"], "allowed_types": ch["allowed"]} for ch in box["children"] if len(ch["allowed"]) > 1]}
    base_composites = {k: v for k, v in load("composites.json").items()
                       if not ({n["type_id"] for n in v["nodes"]} & REMOVED)}
    base_paths = [p for p in load("guided_paths.json") if not ({s.get("type_id") for s in p["steps"]} & REMOVED)]
    examples = {k: v for k, v in load("data_examples.json").items() if k not in REMOVED}
    examples.update(RL_EXAMPLES)

    # scenarios -> patterns + guided paths
    patterns, paths, scenarios_out = {}, [], []
    for sc in rs.SCENARIOS:
        ref_type, used_in = {}, defaultdict(set)   # used_in[ref] = in-port names already wired
        edges, steps_out = [], []

        def resolve(src, dst, explicit=None):
            s_ct, d_ct = by_id[ref_type[src]], by_id[ref_type[dst]]
            outs = [p for p in s_ct["ports"] if p["direction"] == "out"]
            ins = [p for p in d_ct["ports"] if p["direction"] == "in"]
            best = None
            for ip in ins:
                if explicit and ip["name"] != explicit:
                    continue
                for op in outs:
                    if not can(op["port_type"], ip["port_type"]):
                        continue
                    score = (ip["name"] not in used_in[dst]) * 4 + (op["port_type"] == ip["port_type"]) * 2 + bool(ip.get("required"))
                    if best is None or score > best[0]:
                        best = (score, op["name"], ip["name"])
            if not best:
                fail(f"scenario {sc['id']}: {ref_type[src]} cannot connect to {ref_type[dst]}")
            used_in[dst].add(best[2])
            return best[1], best[2]

        for st in sc["steps"]:
            if st.get("note"):
                steps_out.append({"action": "note", "instruction": st["instruction"], "explanation": st.get("why", "")})
                continue
            if st["type_id"] not in by_id:
                fail(f"scenario {sc['id']}: unknown type {st['type_id']}")
            for k in st["params"]:
                if k not in {p["key"] for p in by_id[st["type_id"]]["params"]}:
                    fail(f"scenario {sc['id']}: {st['type_id']} has no param {k}")
            ref_type[st["ref"]] = st["type_id"]
            cf = []
            for src in st["from"]:
                if src not in ref_type:
                    fail(f"scenario {sc['id']}: {st['ref']} connects from unknown {src}")
                op, ip = resolve(src, st["ref"])
                edges.append({"from": src, "from_port": op, "to": st["ref"], "to_port": ip})
                cf.append({"ref": src, "to_port": ip, "from_port": op})
            steps_out.append({"ref": st["ref"], "action": "add", "type_id": st["type_id"], "connect_from": cf,
                              "params": st["params"], "instruction": st["instruction"], "explanation": st["why"]})
        for (src, dst) in sc.get("extra_edges", []):
            op, ip = resolve(src, dst)
            edges.append({"from": src, "from_port": op, "to": dst, "to_port": ip})
            steps_out.append({"action": "connect", "from": src, "to": dst, "from_port": op, "to_port": ip,
                              "instruction": f"Connect {by_id[ref_type[src]]['display_name']} to {by_id[ref_type[dst]]['display_name']}.",
                              "explanation": "Plugged into the trainer's add-ons port."})

        absorb_into_boxes(sc, ref_type, edges, steps_out, by_id, allow)

        # layout: column = longest path depth, rows stacked per column
        depth = {}
        preds = defaultdict(list)
        for e in edges:
            preds[e["to"]].append(e["from"])
        order = [st["ref"] for st in sc["steps"] if not st.get("note") and st["ref"] not in sc.get("_absorbed", set())]
        for r in order:
            depth[r] = 0
        for _ in range(len(order)):
            for r in order:
                for p in preds[r]:
                    depth[r] = max(depth[r], depth[p] + 1)
        rows = defaultdict(int)
        nodes = []
        for st in sc["steps"]:
            if st.get("note") or st["ref"] in sc.get("_absorbed", set()):
                continue
            col = depth[st["ref"]]
            nodes.append({"ref": st["ref"], "type_id": st["type_id"], "dx": col * 230, "dy": rows[col] * 92, "params": st["params"],
                          **({"slots": sc["_slots"][st["ref"]]} if st["ref"] in sc.get("_slots", {}) else {})})
            rows[col] += 1
        pid = "pattern_" + sc["id"]
        patterns[pid] = {"display_name": sc["title"], "scenario": sc["id"], "nodes": nodes, "edges": edges}
        paths.append({"id": sc["id"], "title": sc["title"], "keywords": sc["keywords"], "summary": sc["when"], "scenario": True, "steps": steps_out})
        scenarios_out.append({k: sc[k] for k in ("id", "title", "family", "policy", "signal", "cost", "when", "watch", "ablate", "keywords")}
                             | {"pattern": pid, "size": len(nodes)})

    composites = dict(patterns)
    composites.update(base_composites)

    groups = [{"name": n, "color": col, "blurb": b, "rl": True} for (n, col, b) in rc.RL_GROUPS]
    groups.insert(0, {"name": "Patterns · one-drop pipelines", "color": "#FF9900", "blurb": "Drop a complete, wired pipeline in one move.", "rl": True, "patterns": True})
    seen = set()
    for c in base_components:
        if c["category"] not in seen:
            seen.add(c["category"])
            groups.append({"name": c["category"], "color": GENERAL_COLORS.get(c["category"], "#94a3b8"), "blurb": "", "rl": False})
    groups.append({"name": "Composites", "color": "#94a3b8", "blurb": "General AI composites from the original canvas.", "rl": False, "composites": True})

    for g in rc.RL_GROUPS:
        if not any(c["category"] == g[0] for c in rl_components):
            fail(f"empty palette group {g[0]}")

    write("components.json", components)
    write("compatibility.json", compat)
    write("composites.json", composites)
    write("containers.json", containers)
    write("data_examples.json", examples)
    write("guided_paths.json", paths + base_paths)
    write("must_have_rules.json", load("must_have_rules.json"))
    write("palette_groups.json", groups)
    write("frameworks.json", rc.FRAMEWORKS)
    write("stages.json", rc.STAGES)
    write("scenarios.json", scenarios_out)
    write("wizard.json", rs.WIZARD)
    write("lessons.json", build_lessons(by_id, patterns))
    print(f"OK: {len(rl_components)} RL components, {len(base_components)} general, {len(patterns)} scenarios/patterns, "
          f"{len(base_composites)} general composites, {len(groups)} palette groups")


if __name__ == "__main__":
    main()
