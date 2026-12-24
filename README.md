# AI Builder Canvas

A drag-and-drop canvas for designing AI systems out of general building blocks: data and tokenization, transformer and alternative architectures, training and its optimizations, quantization, inference optimization, serving and runtime, hardware, memory, networking, context management, orchestration and agents, multimodal parts, evaluation, safety, and AWS SageMaker and Bedrock.

The RL post-training palettes (PPO, GRPO, DPO, KTO, SPIN, multi-objective RL and the rest) are in a separate product, the **RL Builder**: github.com/mortezakiadi/RL-Builder-Canvas. Both share the same canvas engine and features.

## Recipes and patterns

- **A pattern** solves one technical problem and keeps working when the data or the domain changes, for example "SFT, then DPO". Most ready-made pipelines are patterns.
- **A recipe** combines patterns into one complete solution for a use case. It fixes the real choices (model, data, reward, deployment, the score that counts as done) and links to a public solution that shows it working.
- Both are in the palette (the **Recipes** and **Patterns** sections) and in **Scenarios & demos**. Dropping one puts the whole pipeline on the canvas.
- To open one directly, start the AI Builder and add `?scenario=<id>` to its address, for example `http://127.0.0.1:8767/?scenario=compare_inference_engines`.

Patterns that implement a public design:

| Pattern | id | Implements |
|---|---|---|
| Compare inference engines fairly | `compare_inference_engines` | [Design 40: Comparing inference engines](https://mortezakiadi.github.io/Kubernetes-deep-dives/#design-engine-comparison) |

## Run it

    python3 serve.py --aws-profile <your profile>      # http://127.0.0.1:8765/

`serve.py` uses only the Python standard library, plus boto3 for the chat (Amazon Bedrock). Any static web server can show the canvas, but saving designs as files, the chat and the account checks need `serve.py`.

## What it does

- **Palettes.** 212 building blocks in 17 groups, plus composites (a decoder block, a mixture of experts and others) that drop as wired designs.
- **Typed connections.** A part only connects to parts that can feed it; valid targets light up while you drag, and invalid connections are refused with the reason.
- **Boxes.** Parts that hold other parts (decoder block, MoE, CNN, RNN, Mamba, diffusion, GAN, VAE, GNN, Seq2Seq, RAG retriever, the inference servers, agents) open to show what is inside, with each inner part's role, and their slots can be swapped.
- **Lessons.** *Learn* on any part shows its formula in LaTeX, a plain-English reading, every piece of the formula in its own colour with how to say it, and where the part sits in a design.
- **Coverage strip.** Shows which stages a design has: data, model, training, efficiency, serving, context and agents, evaluation and safety, hardware.
- **Chat tutor.** Talks with you while you build, on Claude in Amazon Bedrock. It can light up an idea on your canvas: the parts glow, the rest fades, and arrows flow along the path. Nothing changes on the canvas until you click a suggestion.
- **Light up from everywhere.** Lessons, prepared answers and Validate issues can light up the parts they talk about.
- **Seed datasets you can look at.** Select a data, evaluation, retrieval or safety part and Properties lists real public datasets that fit it, best fit first for the parts on your canvas: FineWeb-Edu and C4 for a corpus or a tokenizer, MMLU, TruthfulQA, IFEval and HumanEval for an evaluation harness, MT-Bench for an LLM judge, a RAG question set for a retriever, Civil Comments, RealToxicityPrompts and JailbreakBench for safety filters and red-teaming, BBQ and BOLD for bias. 26 datasets are listed with their license, pinned revision and role; 16 of them, the permissively licensed ones, keep up to 200 sample rows in `seed-data/`. *Rows* opens the sample with what each column means and *Ask* opens the tutor on it. `python3 seed-data/download.py <id>` fetches a full dataset; see `seed-data/README.md` for the licenses.
- **Undo and redo, groups, callouts, a light "Diagram look", right-angle lines you can reroute.**
- **Saving.** With `serve.py`, Save writes each design as a file under `~/.ai-builder-canvas/designs` (outside the repository, private to your user), and the last autosave too; the browser keeps a copy.

## Being added

The RL Builder's design-specific features are being rebuilt for general designs: ready-made designs with guided builds and demos, a "Which design?" helper, checks for general designs, concepts for the Ask box, code export and running, and the Infrastructure view with Deploy (account and project settings, the deployment kit) for serving and training general designs on Amazon EKS.

## Files

| Path | What it is |
|---|---|
| `index.html`, `host/` | The page around the canvas: toolbar, coverage strip, lessons, chat, saving. |
| `editor/` | The canvas editor (vanilla JS + SVG). |
| `tools/base/` | The general building blocks, their ports, composites and rules. |
| `tools/general_lessons_a.py`, `tools/general_lessons_b.py`, `tools/pieces.py` | Lessons and the shared formula pieces. |
| `tools/general_boxes.py` | Roles inside the boxes. |
| `tools/general_core.py` | Stages, and the hooks for ready-made designs and concepts. |
| `tools/build_catalog.py` | Builds everything in `data/` and fails on any inconsistency. |
| `serve.py`, `setup_api.py` | The local server: designs as files, the chat, account and project checks. |
| `tests/` | `node --test tests/` and `python3 -m unittest discover tests`. |
