# RL Post-Training Canvas

A drag-and-drop canvas for designing LLM post-training pipelines: SFT, reward modelling, PPO, GRPO, RLOO, REINFORCE++, DPO, IPO, SimPO, ORPO, KTO and Online DPO, plus the data, reward signals, rollouts, evaluation and ablations around them.

It started as a copy of a general "AI Builder Canvas" (a canvas for model architectures). This version puts everything an RL post-training researcher needs into its own palettes and adds the checks a pipeline needs before it is worth running.

![GRPO pipeline built by the demo](docs/img/grpo-pipeline.png)

## What it does

- **RL palettes.** 66 parts in nine groups: Data & Feedback, Models, Reward Signals, Rollout & Sampling, Trainers, Objective & Regularization, Evaluation & Ablation, Frameworks & Infra, Deploy. The general AI building blocks from the original canvas are still there, below, collapsed.
- **Typed connections.** Every port carries a type such as `prompts`, `pref_pairs`, `reward_fn` or `ref_model`. A connection is refused when the output cannot feed the input, and the message says why. After you drop a part, the parts it can connect to turn green, and a panel offers one-click connections.
- **Required inputs.** A trainer that is missing an input it needs (PPO without a critic, DPO without a reference model) is drawn dashed with a red count. Some inputs are required only for certain settings: GRPO needs a reference model only when its KL coefficient `beta` is above 0.
- **Hyperparameters per part**, each labelled with where its default comes from: the TRL documentation (v1.20.0) or a typical starting point from papers and practice. Values outside the usual range are flagged.
- **Checks.** *What's missing*, *Suggest next*, *Validate* and *Explain my design* run in the browser with no model call, so the same design always gets the same answer. They catch, for example: GRPO with a group size of 1; evaluating on training prompts; using the same judge for training reward and evaluation; DPO on off-policy pairs with no SFT stage; KTO weights outside the 1:1 to 4:3 balance the TRL docs ask for; a framework that does not run the chosen trainer; a rough GPU-memory estimate that does not fit.
- **Pipeline coverage strip** above the canvas: which stages (data, models, reward, trainer, rollouts, evaluation, ablation, framework, deploy) the design has, with a score.
- **12 prefabricated scenarios.** Each one can be watched as a narrated demo that builds itself, built step by step, or dropped as a whole wired pipeline in one move (the *Patterns* palette).
- **Which method?** Four questions about your feedback data, online budget, compute and task, and it recommends a scenario with the reason.
- **Export recipe.** A TRL starting script with one block per training stage, a framework-neutral `recipe.json`, and the design file.
- **Lessons.** The *Learn* button on any RL part opens how it works, when to use it, the formula, pitfalls and papers.

| Scenarios | Hyperparameters | Which method? |
|---|---|---|
| ![](docs/img/scenarios.png) | ![](docs/img/hyperparameters.png) | ![](docs/img/method-picker.png) |

## Run it

No build step and no dependencies. Serve the folder over HTTP and open it:

```bash
python3 -m http.server 8765
# open http://127.0.0.1:8765/
```

Designs autosave in the browser. *Save* and *Open* keep named designs in the browser; *Open* also imports a design file.

## Layout

| Path | What it is |
|---|---|
| `index.html`, `host/host.js`, `host/host.css` | The page around the canvas: top bar, coverage strip, scenarios, demo player, method picker, save/open, export. |
| `host/assistant.js` | Suggest, missing, validate, explain, coverage, goal matching and the method picker. Pure functions, also loaded by the tests. |
| `host/recipe.js` | Export to recipe JSON and a TRL script. |
| `editor/` | The canvas editor (vanilla JS + SVG), forked from the original and extended with grouped palettes, parameters, required-input marking, drop qualification and demo playback. |
| `data/` | Generated catalog JSON. Do not edit by hand. |
| `tools/rl_catalog.py` | Source of truth for the RL parts, ports, hyperparameters, lessons and framework support. |
| `tools/rl_scenarios.py` | Source of truth for the scenarios and the method picker. |
| `tools/build_catalog.py` | Builds `data/` and fails on any illegal connection, unknown part or bad default. |
| `tools/build_icons.py` | Draws the RL icons. |
| `tests/assistant.test.mjs` | Every scenario validates clean and covers its stages; each check fires on a crafted bad design; export uses the documented TRL classes. |

## Change the catalog

```bash
python3 tools/build_catalog.py   # rebuild data/
python3 tools/build_icons.py     # redraw RL icons
node --test tests/assistant.test.mjs
```

## Where the facts come from

- TRL trainer classes, imports, argument names and defaults: the TRL documentation, main branch v1.20.0, checked on 2026-12-21. PPO, ORPO, Online DPO and CPO/SimPO are in `trl.experimental`.
- OpenRLHF methods (SFT, reward model, PPO, REINFORCE++, GRPO, RLOO, DPO/IPO/cDPO): its README, checked 2026-12-21.
- veRL methods (SFT, PPO, GRPO, GSPO, ReMax, REINFORCE++, RLOO, PRIME, DAPO, Dr.GRPO): its README, checked 2026-12-21.
- Values marked "typical" are starting points, not library defaults. The memory estimate is a planning figure, not a measurement.

See `docs/PRODUCT_REVIEW.md` for what is missing, what to build next, and how to position it for AI engineers.
