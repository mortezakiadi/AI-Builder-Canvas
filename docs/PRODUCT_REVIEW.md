# Product review: RL Post-Training Canvas

This review answers five questions about the canvas: what is missing, how to make it more useful, whether to rearrange it, how to make it a product AI engineers use, and how to make it unique with prefabricated scenarios.

It describes the state after the first build (2026-12-21). Items marked **Built** are in this repository. Items marked **Next** are proposals, not built.

---

## 1. What is missing in the canvas

### What the original AI Builder Canvas lacked for RL work

The original canvas was built to teach model architecture. Its RL items could not describe a real pipeline:

- **SFT, DPO, PPO, RLHF and the reward model had only a generic `control` input and output.** Any of them could connect to any other, so the canvas could not say "DPO needs preference pairs and a reference model". **Built:** every RL part now has typed ports (`prompts`, `demos`, `pref_pairs`, `labels`, `model`, `ref_model`, `critic`, `reward_fn`, `rollouts`, add-ons).
- **There was no notion of a required input.** A trainer with nothing wired into it looked finished. **Built:** required inputs are marked on the part, counted, and checked. Some depend on a setting: GRPO needs a reference model only when `beta > 0`.
- **There were no hyperparameters.** **Built:** each RL part has its settings, each labelled "TRL default" (checked against the TRL docs) or "typical".
- **Whole method families were absent:** GRPO, RLOO, REINFORCE++, IPO, SimPO, ORPO, KTO, Online DPO, rejection sampling, best-of-N, process reward models, verifiers, format and length rewards, difficulty filtering. **Built**, 66 RL parts in total.
- **Nothing about evaluation integrity:** held-out prompts, an independent final checker, a reward-hacking monitor, seeds and ablation sweeps. **Built**, and the checks now flag evaluating on training prompts and grading with the training judge.
- **The assistant needed the server and an LLM.** "Explain my design" called a model, so answers changed between runs. **Built:** all checks run in the browser with no model, and the same design always gets the same answer.
- **No export.** A finished design could not leave the canvas. **Built:** TRL script, recipe JSON and design file.

### What is still missing (Next)

These matter most to an AI engineer and are not built yet:

1. ~~Undo and redo.~~ **Built** (2026-12-21): every change can be undone and redone.
2. ~~Run it.~~ **Built locally** (2026-12-21): the *Run* button starts the exported script on this machine through the included runner, with a trial mode (few steps, few rows, small model). **Still Next:** submitting to a remote GPU (a Kubernetes job or a managed training job).
3. ~~Results on the canvas.~~ **Built** (2026-12-21): live metrics under each trainer, warnings for common failures, and import of `trainer_state.json` or `metrics.jsonl`. **Still Next:** reading W&B or MLflow runs directly, and showing evaluator scores on the evaluator parts.
4. **Export for OpenRLHF and veRL.** Today those stages export as recipe JSON only.
5. **Better memory and cost estimates.** The current estimate counts bytes per parameter only. It should add activations, KV cache for rollouts, and GPU-hours per 1,000 steps.
6. **Data preview.** Show five real rows of the chosen dataset on the dataset part, and check that the columns match what the trainer needs (`prompt`/`chosen`/`rejected` for DPO, `label` for KTO).
7. **Missing methods:** on-policy distillation (GKD), PRM training, DAPO and GSPO as named variants, multi-turn agent RL with tool environments in more detail.
8. **Sharing and review.** A link to a read-only design, and comments on parts.

---

## 2. How to make it more useful

In order of value per effort:

1. ~~Undo/redo and keyboard shortcuts~~ (built).
2. **"Run the smallest version" on a GPU** (the local trial run is built). Researchers trust a design after they have seen its first 50 steps. Cutting the time from idea to first curve is the main reason to use a canvas instead of a script.
3. **Live curves on parts** from a tracker. A red badge on the GRPO part when the share of zero-variance groups passes 50%, or on PPO when KL jumps, turns the checks from design-time into run-time.
4. **Ablation planner.** The sweep part already lists the variable, values and seeds. Next: generate one config per run, show the run matrix, and count GPU-hours before launch.
5. **Compare two designs side by side**, highlighting the parts and settings that differ. That is how ablations are reviewed.
6. **Reward function editor.** Today the export writes reward-function stubs. Let the user paste a function on the reward part, test it on five sample completions, and see the scores.
7. **Paper-to-pipeline.** Each scenario names its paper. Add more: a "DAPO", "Dr. GRPO" or "Constitutional AI" template that sets the exact hyperparameters the paper used, with the citation on each value.

---

## 3. Do we have to rearrange?

Yes, and part of it is done.

**Built:**
- The palette is ordered by the order a pipeline is built in: Patterns first, then Data & Feedback, Models, Reward Signals, Rollout & Sampling, Trainers, Objective & Regularization, Evaluation & Ablation, Frameworks & Infra, Deploy.
- The general AI building blocks (17 groups, about 200 parts from the original canvas) moved below a divider and start collapsed. They stay available for researchers who want to show the model's insides, but they no longer bury the RL parts.
- The old placeholder RL items with untyped ports were removed, so there is one SFT, one DPO and one PPO, not two of each.
- A coverage strip above the canvas shows the stages at a glance.

**Next:**
- **A "pipeline lane" view.** Lay parts out in fixed columns by stage (data, models, reward, trainer, eval). Auto-layout today orders by data flow, which is correct but can put a 15-part pipeline in long rows.
- **Collapse a whole stage into one box.** A finished SFT stage could fold into a single "SFT checkpoint" part, so a three-stage pipeline reads as three boxes.
- **Make the editor toolbar shorter.** Diagram look, Group ×N and multiplicity come from the architecture-teaching origin and matter less here. Move them into a "More" menu.

---

## 4. How to make it a product AI engineers use

AI engineers adopt a tool when it saves them time on something they already do. They will not adopt a diagramming tool for its own sake. Four things make the difference:

1. **The export must run.** The TRL script follows the documented TRL classes and arguments, and the tests check that. Next, add a CI job that runs each scenario's export for 5 steps on a tiny model (for example 0.5B parameters) so a generated script never breaks silently when TRL changes.
2. **It must catch real mistakes before GPU time is spent.** The checks already cover the common ones: zero-variance GRPO groups, evaluating on training data, the same judge for reward and evaluation, missing reference models, KTO imbalance, unsupported framework/method pairs. Every check that saves one failed overnight run is the product's argument.
3. **It must remember.** Saving the design together with its exported config, its run link and its results turns the canvas into the lab notebook. "Which beta did we use in March and what happened" should be one click.
4. **It must fit their stack.** Export for TRL, OpenRLHF and veRL, and submission to whatever runs their GPUs (Slurm, Kubernetes, a managed training service). Keep the core free of any one cloud.

Who it is for:
- **Researchers** comparing methods: scenarios, ablation planner, side-by-side compare.
- **Engineers** shipping a post-trained model: checks, export, run, results.
- **People learning RL post-training:** lessons, formulas, the method picker, narrated demos.

---

## 5. How to make it unique with prefabricated scenarios and demos

**Built:** 12 scenarios, each defined once and offered three ways (narrated demo, step-by-step build, one-drop pattern):

| Scenario | Feedback it needs | Online? |
|---|---|---|
| SFT baseline | example answers | offline |
| Classic RLHF: SFT, reward model, PPO | preference pairs | online |
| SFT, then DPO | preference pairs | offline |
| GRPO with verifiable rewards | a checker | online |
| KTO from thumbs up/down | single good/bad labels | offline |
| ORPO, one stage | preference pairs | offline |
| RLAIF / Constitutional AI, then DPO | written rules | offline |
| Online DPO with an LLM judge | a judge | online |
| Rejection-sampling fine-tuning | a checker | offline |
| RLOO for code with unit tests | tests | online |
| Inference-time best-of-N, PRM vs ORM | reward models | no training |
| Iterative DPO with a reward model | a reward model | semi-online |

Each demo ends with what curves to watch, what to ablate, and what Validate still flags. The KTO demo leaves one warning on purpose: its weights are 2.5 for 25% good rows, which gives 0.625 : 0.75, below the 1:1 the TRL docs ask for. The demo then tells the viewer to set the weight to 3.0, which gives 0.75 : 0.75. The mistake is part of the lesson.

**What would make it stand out (Next):**

1. **Failure demos.** For each scenario, a "what goes wrong" demo that shows the broken version first: GRPO on prompts the model always solves (every group gets the same reward, so learning stops); PPO with KL 0 (reward climbs, answers get longer, win rate stays flat); DPO without SFT on off-policy pairs. People remember the failure better than the recipe.
2. **Real curves inside each demo.** Run each scenario once on a small open model and ship the logged curves with the demo, so the narration can point at the actual moment the KL rose or the groups stopped carrying signal.
3. **"Bring your data" demo.** The user drops a dataset file; the canvas detects its shape (pairs, labels, prompts with answers), runs the method picker, and plays the matching demo with their own five example rows.
4. **Head-to-head demos.** Two scenarios on the same task and the same budget (DPO vs KTO on the same feedback, GRPO vs RLOO on the same verifier), with the comparison table at the end.
5. **Paper replays.** InstructGPT, DeepSeekMath/R1 GRPO, Constitutional AI and "Let's Verify Step by Step" as scenarios whose settings follow the paper, each value linked to the section it came from.
