"""Prefabricated post-training scenarios.

Each scenario is written once and becomes three things in the app:
  * a Pattern in the palette (drop the whole pipeline in one move),
  * a guided path (build it step by step with an explanation per step),
  * a demo (the guided path plays itself, with narration).

A step is (ref, type_id, connect_from, params, instruction, explanation).
`connect_from` lists earlier refs; build_catalog.py picks the port pair and
fails the build if any connection is not allowed by the port rules.
"""

def step(ref, type_id, frm=(), params=None, instruction="", why=""):
    if isinstance(frm, dict):
        # Short form for unconnected steps: step(ref, type, {params}, instruction, why)
        if isinstance(params, str):
            why, instruction = instruction, params
        frm, params = (), frm
    return {"ref": ref, "type_id": type_id, "from": list(frm), "params": params or {}, "instruction": instruction, "why": why}


def note(instruction, why=""):
    return {"note": True, "instruction": instruction, "why": why}


SCENARIOS = [
    {
        "id": "sft_baseline",
        "title": "SFT baseline: teach the format first",
        "family": "sft", "policy": "offline", "signal": "demonstrations", "cost": 1,
        "keywords": ["sft", "supervised", "fine-tune", "fine-tuning", "demonstrations", "instruction", "baseline", "lora"],
        "when": "You have good example answers and the model does not yet follow your format or task.",
        "watch": "Held-out accuracy and the share of answers in the right format. Stop when held-out loss stops falling.",
        "ablate": "Epochs (1 vs 3), LoRA rank (8 vs 64), with and without general chat data mixed in.",
        "steps": [
            step("base", "base_model", instruction="Add the starting model.", why="Pick the smallest model that fails your task; it is cheapest and shows the clearest change."),
            step("lora", "lora_adapter", ["base"], instruction="Wrap it with a LoRA adapter.", why="LoRA trains about 1% of the weights, so one GPU is enough."),
            step("data", "sft_dataset", instruction="Add the demonstration dataset.", why="Each row is a prompt with the answer you want the model to copy."),
            step("tmpl", "chat_template", ["data"], instruction="Format with the chat template and mask the loss.", why="The loss should count only the assistant's tokens."),
            step("sft", "sft_trainer", ["lora", "tmpl"], {"learning_rate": 2e-4, "epochs": 2}, "Add the SFT Trainer.", "LoRA tolerates a higher learning rate than full fine-tuning, so 2e-4 is used here."),
            step("evp", "eval_prompt_set", instruction="Add held-out evaluation prompts.", why="Never measure on training prompts."),
            step("bench", "benchmark_eval", ["sft", "evp"], instruction="Benchmark the result.", why="An objective checker on held-out prompts is the number you report."),
            step("trk", "experiment_tracker", ["sft", "bench"], instruction="Log everything to the tracker.", why="Training curves and eval scores side by side make problems visible."),
        ],
    },
    {
        "id": "classic_rlhf_ppo",
        "title": "Classic RLHF (InstructGPT): SFT, reward model, PPO",
        "family": "ppo", "policy": "online", "signal": "pairwise preferences", "cost": 5,
        "keywords": ["rlhf", "ppo", "instructgpt", "reward model", "critic", "classic", "chatgpt", "human feedback"],
        "when": "You have preference pairs, want the strongest online optimisation, and can afford four models in memory.",
        "watch": "KL to the reference, mean answer length, reward on held-out prompts, and win rate judged by a different model.",
        "ablate": "KL coefficient (0.01, 0.05, 0.2), with and without reward normalisation, 3 seeds each.",
        "steps": [
            step("base", "base_model", instruction="Add the starting model.", why="This becomes the policy."),
            step("demo", "sft_dataset", instruction="Add demonstrations for stage 1.", why="InstructGPT starts by imitating human-written answers."),
            step("sft", "sft_trainer", ["base", "demo"], instruction="Stage 1: SFT.", why="PPO explores from where SFT leaves the model; a bad start wastes RL compute."),
            step("pairs", "preference_dataset", instruction="Add preference pairs.", why="People compared two answers and picked one."),
            step("rm", "reward_trainer", ["sft", "pairs"], instruction="Stage 2: train the reward model from the SFT checkpoint.", why="The reward model learns to score answers the way the labellers would."),
            step("norm", "reward_normalizer", ["rm"], instruction="Normalise and clip the reward.", why="Raw reward-model scores drift; whitening keeps PPO's step size stable."),
            step("ref", "reference_model", ["sft"], instruction="Freeze a copy of the SFT model as the reference.", why="The KL penalty measures distance from this copy."),
            step("critic", "value_model", ["sft"], instruction="Add the value model (critic).", why="PPO's advantage estimate (GAE) needs a prediction of future reward."),
            step("prompts", "prompt_dataset", {"dataset": "your prompt-only split"}, instruction="Add prompts for RL.", why="PPO writes its own answers to these."),
            step("ppo", "ppo_trainer", ["sft", "prompts", "norm", "ref", "critic"], instruction="Stage 3: PPO.", why="The policy is updated to raise reward minus the KL penalty."),
            step("evp", "eval_prompt_set", instruction="Add held-out prompts.", why="Measure on prompts PPO never saw."),
            step("win", "win_rate_eval", ["ppo", "evp"], instruction="Measure win rate against the SFT model.", why="Use a different judge than the reward model, or you only measure how well PPO fooled it."),
            step("trk", "experiment_tracker", ["ppo", "win"], instruction="Track the run.", why="KL, length and reward curves belong on one dashboard."),
            step("mon", "reward_hacking_monitor", ["trk"], instruction="Watch for reward hacking.", why="Reward rising while win rate stays flat is the classic sign."),
        ],
    },
    {
        "id": "sft_then_dpo",
        "title": "SFT, then DPO on preference pairs",
        "family": "dpo", "policy": "offline", "signal": "pairwise preferences", "cost": 2,
        "keywords": ["dpo", "direct preference", "preference", "pairs", "offline", "zephyr", "ultrafeedback", "chosen", "rejected"],
        "when": "You have preference pairs and want a stable, cheap method with no reward model and no sampling.",
        "watch": "Chosen and rejected log-probabilities (both should not fall together), reward accuracy, held-out win rate.",
        "ablate": "Beta (0.01, 0.1, 0.5) and loss type (sigmoid vs ipo), 3 seeds.",
        "steps": [
            step("base", "base_model", instruction="Add the starting model.", why=""),
            step("demo", "sft_dataset", instruction="Add demonstrations.", why="Often the chosen answers from the preference set itself."),
            step("sft", "sft_trainer", ["base", "demo"], instruction="Stage 1: SFT.", why="DPO works best when the pairs are close to what the policy would write; SFT moves it there."),
            step("ref", "reference_model", ["sft"], instruction="Freeze the SFT model as the reference.", why="DPO's loss is measured relative to this model."),
            step("pairs", "preference_dataset", instruction="Add preference pairs.", why=""),
            step("dpo", "dpo_trainer", ["sft", "pairs", "ref"], instruction="Stage 2: DPO.", why="Raises the chosen-over-rejected margin directly. No reward model, no sampling."),
            step("anchor", "nll_anchor", [], {"alpha": 0.5}, "Optionally anchor with an SFT loss.", "Stops the chosen answer's probability from falling along with the rejected one."),
            step("evp", "eval_prompt_set", instruction="Add held-out prompts.", why=""),
            step("win", "win_rate_eval", ["dpo", "evp"], instruction="Measure win rate against the SFT model.", why=""),
            step("sweep", "ablation_sweep", [], {"variable": "beta", "values": "0.01, 0.1, 0.5"}, "Sweep beta.", "Beta is the setting that matters most in DPO."),
            note("Connect the SFT Loss Anchor and the Ablation Sweep to the DPO Trainer's add-ons port.", "Add-ons are optional pieces that change how a trainer runs."),
        ],
        "extra_edges": [("anchor", "dpo"), ("sweep", "dpo")],
    },
    {
        "id": "grpo_rlvr",
        "title": "GRPO with verifiable rewards (DeepSeek-R1 style)",
        "family": "grpo", "policy": "online", "signal": "automatic checker", "cost": 3,
        "keywords": ["grpo", "verifiable", "rlvr", "math", "reasoning", "deepseek", "r1", "verifier", "gsm8k", "think"],
        "when": "Correctness can be checked by code (math answers, unit tests, formats) and you want reasoning to improve without a critic.",
        "watch": "Share of groups with zero reward variance, answer-letter or answer-value distribution (collapse), accuracy on held-out prompts, mean length.",
        "ablate": "Group size G (4, 8, 16), with and without the difficulty filter, beta 0 vs 0.04, 3 seeds.",
        "steps": [
            step("base", "base_model", instruction="Add the starting model.", why="An instruct model that sometimes solves the task. If it never solves it, GRPO has nothing to reinforce."),
            step("prompts", "prompt_dataset", {"reference": "answer column (for a verifier)"}, "Add prompts that carry a hidden reference answer.", "The model only sees the prompt. The verifier reads the hidden answer to check what the model wrote."),
            step("ver", "answer_verifier", instruction="Add the answer verifier.", why="A reward that code checks cannot be talked into a high score."),
            step("filter", "curriculum_filter", ["prompts", "base", "ver"], instruction="Keep prompts of medium difficulty for this model.",
                 why="Difficulty depends on the model, so the filter runs the starting model on each prompt and checks the answers with the verifier. A prompt it always or never solves gives every answer the same reward, so its advantage is zero."),
            step("fmt", "format_reward", instruction="Add a small format reward.", why="Rewards putting the answer where the verifier can find it."),
            step("comb", "reward_combiner", ["ver", "fmt"], instruction="Combine the two rewards.", why="TRL sums the reward functions with weights."),
            step("grpo", "grpo_trainer", ["base", "filter", "comb"], {"num_generations": 8, "beta": 0.0}, "Add the GRPO Trainer.", "Each prompt gets 8 answers; each answer is judged relative to the other 7. No critic is needed."),
            step("trl", "fw_trl", instruction="Run it with TRL.", why=""),
            step("gpu", "gpu_pool", instruction="Add the GPUs.", why=""),
            step("vllm", "vllm_colocate", ["gpu"], instruction="Generate with vLLM on the training GPUs.", why="Generation is most of the time in GRPO; vLLM makes it several times faster."),
            step("evp", "eval_prompt_set", instruction="Add held-out prompts.", why=""),
            step("bench", "benchmark_eval", ["grpo", "evp"], {"k": 1}, "Benchmark accuracy.", ""),
            step("trk", "experiment_tracker", ["grpo", "bench"], instruction="Track the run.", why=""),
            step("mon", "reward_hacking_monitor", ["trk"], instruction="Watch for collapse and hacking.", why="A known failure is the policy giving the same answer to everything; check the answer distribution."),
        ],
        "extra_edges": [("trl", "grpo"), ("vllm", "grpo")],
    },
    {
        "id": "kto_thumbs",
        "title": "KTO from thumbs up / thumbs down logs",
        "family": "kto", "policy": "offline", "signal": "binary feedback", "cost": 2,
        "keywords": ["kto", "thumbs", "binary", "feedback", "like", "dislike", "unpaired", "logs", "product"],
        "when": "Your feedback is a good/bad label on single answers, not a comparison of two.",
        "watch": "Desirable vs undesirable reward margins, held-out win rate.",
        "ablate": "Desirable/undesirable weights, beta (0.05, 0.1, 0.3).",
        "steps": [
            step("base", "base_model", instruction="Add the starting model.", why=""),
            step("ref", "reference_model", ["base"], instruction="Freeze a reference copy.", why="KTO measures each answer's log-ratio against the reference."),
            step("logs", "binary_feedback_dataset", {"desirable_ratio": 0.25}, "Add the thumbs up/down data.", "In this example only 25% of rows are thumbs-up."),
            step("kto", "kto_trainer", ["base", "logs", "ref"], {"desirable_weight": 2.5}, "Add the KTO Trainer.",
                 "With 25% good rows, desirable_weight 2.5 gives 2.5 x 25 : 1 x 75 = 62.5 : 75, which is below 1:1. Validate will tell you; try 3.0 to land at 75 : 75."),
            step("evp", "eval_prompt_set", instruction="Add held-out prompts.", why=""),
            step("win", "win_rate_eval", ["kto", "evp"], instruction="Measure win rate.", why=""),
        ],
    },
    {
        "id": "orpo_single_stage",
        "title": "ORPO: one stage, no reference model",
        "family": "orpo", "policy": "offline", "signal": "pairwise preferences", "cost": 1,
        "keywords": ["orpo", "odds ratio", "single stage", "one stage", "no reference", "cheap", "one gpu"],
        "when": "You start from a base model, have preference pairs, and want SFT and alignment in one cheap run.",
        "watch": "Chosen NLL and the odds-ratio term separately; held-out win rate.",
        "ablate": "Lambda (0.05, 0.1, 0.25).",
        "steps": [
            step("base", "base_model", instruction="Add the starting model.", why="ORPO does not need a separate SFT stage."),
            step("q", "qlora_adapter", ["base"], instruction="Use QLoRA.", why="Fits on one GPU."),
            step("pairs", "preference_dataset", instruction="Add preference pairs.", why=""),
            step("orpo", "orpo_trainer", ["q", "pairs"], {"learning_rate": 2e-5}, instruction="Add the ORPO Trainer.", why="Learns the chosen answer and penalises the rejected one at the same time, without a reference model."),
            step("evp", "eval_prompt_set", instruction="Add held-out prompts.", why=""),
            step("win", "win_rate_eval", ["orpo", "evp"], instruction="Measure win rate.", why=""),
            step("merge", "model_merge", ["orpo"], instruction="Merge the adapter.", why="One set of weights is simpler to serve."),
        ],
    },
    {
        "id": "rlaif_constitutional",
        "title": "RLAIF / Constitutional AI: AI-labelled pairs, then DPO",
        "family": "dpo", "policy": "offline", "signal": "AI judge", "cost": 2,
        "keywords": ["rlaif", "constitutional", "ai feedback", "principles", "judge", "self-critique", "safety", "harmless"],
        "when": "You have no human labels, but you can write the rules a good answer follows.",
        "watch": "Agreement of the AI labeler with a small human-labelled sample, answer length, refusal rate.",
        "ablate": "With and without position swapping; principle sets A vs B.",
        "steps": [
            step("base", "base_model", instruction="Add the starting model.", why=""),
            step("prompts", "prompt_dataset", instruction="Add prompts.", why=""),
            step("roll", "rollout_engine", ["base", "prompts"], {"n": 2}, "Sample two answers per prompt from the policy.", "Pairs from the policy itself are on-policy."),
            step("con", "constitution", instruction="Write the principles.", why=""),
            step("lab", "ai_labeler", ["roll", "con"], instruction="Let the AI labeler pick winners.", why="It judges both orders and keeps the pair only if they agree."),
            step("ref", "reference_model", ["base"], instruction="Freeze a reference copy.", why=""),
            step("dpo", "dpo_trainer", ["base", "lab", "ref"], instruction="Train with DPO on the AI-labelled pairs.", why=""),
            step("evp", "eval_prompt_set", instruction="Add held-out prompts (including red-team prompts).", why=""),
            step("safe", "safety_eval", ["dpo", "evp"], instruction="Measure harmful compliance and over-refusal.", why="Constitutional training can make a model refuse too much."),
            step("win", "win_rate_eval", ["dpo", "evp"], instruction="Measure helpfulness win rate.", why=""),
        ],
    },
    {
        "id": "online_dpo_judge",
        "title": "Online DPO with an LLM judge",
        "family": "online_dpo", "policy": "online", "signal": "AI judge", "cost": 3,
        "keywords": ["online dpo", "online", "judge", "llm judge", "on-policy", "iterative"],
        "when": "You have a judge or reward model, no fixed preference set, and want on-policy pairs every step.",
        "watch": "Judge score on held-out prompts, length, win rate judged by a different model.",
        "ablate": "Judge A vs judge B, with and without the length penalty.",
        "steps": [
            step("base", "base_model", instruction="Add the starting model.", why=""),
            step("ref", "reference_model", ["base"], instruction="Freeze a reference copy.", why=""),
            step("prompts", "prompt_dataset", instruction="Add prompts.", why=""),
            step("judge", "llm_judge_reward", instruction="Add the LLM judge.", why=""),
            step("len", "length_penalty", instruction="Add a length penalty.", why="Judges tend to prefer longer answers."),
            step("comb", "reward_combiner", ["judge", "len"], instruction="Combine judge and penalty.", why=""),
            step("odpo", "online_dpo_trainer", ["base", "prompts", "comb", "ref"], instruction="Add the Online DPO Trainer.", why="Two answers are sampled per prompt and the judge picks the winner on the spot."),
            step("evp", "eval_prompt_set", instruction="Add held-out prompts.", why=""),
            step("win", "win_rate_eval", ["odpo", "evp"], {"judge": "a different model than the training judge"}, "Measure win rate with a different judge.", "Evaluating with the training judge hides reward hacking."),
        ],
    },
    {
        "id": "rejection_sampling_ft",
        "title": "Rejection-sampling fine-tuning (expert iteration)",
        "family": "sft", "policy": "offline", "signal": "automatic checker", "cost": 2,
        "keywords": ["rejection sampling", "rft", "expert iteration", "star", "self-training", "filter", "best answers"],
        "when": "You can check answers automatically but want the simplicity and stability of SFT instead of online RL.",
        "watch": "Pass rate of the sampled answers per round; held-out accuracy after each round.",
        "ablate": "Samples per prompt (4, 16), rounds (1, 2, 3).",
        "steps": [
            step("base", "base_model", instruction="Add the starting model.", why=""),
            step("prompts", "prompt_dataset", {"reference": "answer column (for a verifier)"}, "Add prompts that carry a hidden reference answer.", "The verifier uses it to decide which sampled answers to keep."),
            step("roll", "rollout_engine", ["base", "prompts"], {"n": 16}, "Sample 16 answers per prompt.", ""),
            step("ver", "answer_verifier", instruction="Add the answer verifier.", why=""),
            step("rs", "rejection_sampler", ["roll", "ver"], instruction="Keep only correct answers.", why="The kept answers become new demonstrations written by the model itself."),
            step("sft", "sft_trainer", ["base", "rs"], instruction="Fine-tune on the kept answers.", why="Repeat the loop for 2 or 3 rounds."),
            step("evp", "eval_prompt_set", instruction="Add held-out prompts.", why=""),
            step("bench", "benchmark_eval", ["sft", "evp"], instruction="Benchmark.", why=""),
        ],
    },
    {
        "id": "rloo_code",
        "title": "RLOO for code generation with unit tests",
        "family": "rloo", "policy": "online", "signal": "automatic checker", "cost": 2,
        "keywords": ["rloo", "code", "unit tests", "programming", "leave one out", "reinforce", "humaneval", "mbpp"],
        "when": "The task is code with tests, and you want online RL that works with as few as 2 samples per prompt.",
        "watch": "Test pass rate on held-out problems, timeouts, answer length.",
        "ablate": "k (2, 4, 8) and partial vs all-or-nothing test credit.",
        "steps": [
            step("base", "base_model", {"model_id": "a small code model"}, "Add the starting model.", ""),
            step("prompts", "prompt_dataset", {"dataset": "coding problems with tests", "reference": "tests column (for code)"}, "Add coding problems that carry hidden unit tests.", "The model only sees the problem; the tests are for the executor."),
            step("tests", "unit_test_reward", instruction="Add the unit-test executor.", why="Runs in a sandbox; reward is the share of tests passed."),
            step("ref", "reference_model", ["base"], instruction="Freeze a reference copy.", why="RLOO in TRL uses beta 0.05 by default, so the reference is loaded."),
            step("rloo", "rloo_trainer", ["base", "prompts", "tests", "ref"], {"num_generations": 4}, "Add the RLOO Trainer.", "Each answer's baseline is the mean reward of the other 3 answers to the same problem."),
            step("evp", "eval_prompt_set", instruction="Add held-out problems.", why=""),
            step("bench", "benchmark_eval", ["rloo", "evp"], {"k": 1}, "Measure pass@1.", ""),
        ],
    },
    {
        "id": "best_of_n_prm",
        "title": "Inference-time Best-of-N: PRM vs ORM",
        "family": "inference", "policy": "none", "signal": "reward models", "cost": 1,
        "keywords": ["best of n", "best-of-n", "prm", "orm", "process reward", "verify step by step", "inference time", "search", "test-time compute"],
        "when": "You want better answers without training, or a strong baseline that any RL run must beat.",
        "watch": "Accuracy vs N for each scorer at the same token budget, scored by an independent final checker.",
        "ablate": "N (4, 16, 64) and PRM aggregation (min, product, last).",
        "steps": [
            step("base", "base_model", instruction="Add the model.", why="No training in this scenario."),
            step("evp", "eval_prompt_set", instruction="Add held-out prompts.", why=""),
            step("roll", "rollout_engine", ["base", "evp"], {"n": 16}, "Sample 16 answers per prompt.", ""),
            step("prm", "process_reward_model", {"aggregate": "product"}, "Add a process reward model.", "Scores every step. Multiplying the step scores punishes any single bad step."),
            step("bon", "best_of_n", ["roll", "prm"], {"n": 16, "strategy": "PRM best-of-N"}, "Pick the best answer with the PRM.", ""),
            step("check", "final_checker", ["bon"], instruction="Score the winners with an independent checker.", why="Never score winners with the scorer that picked them."),
            step("trk", "experiment_tracker", ["check"], instruction="Track accuracy against N.", why=""),
        ],
    },
    {
        "id": "ptrl_grpo_quiz",
        "title": "Post-Training-with-RL: GRPO with the quiz-item reward",
        "family": "grpo", "policy": "online", "signal": "your own scorer + judge", "cost": 3,
        "no_extras": True,  # a real project run: no auto-added tracker, monitor or seeds
        "keywords": ["post-training-with-rl", "quiz", "knowledge check", "your own reward", "custom scorer", "project code", "hybrid reward", "aws quiz"],
        "when": "You have your own repository with a scorer, a prompt builder and an evaluation, and want to train with them on EKS. This is the GRPO run of the Post-Training-with-RL project: Qwen2.5-1.5B-Instruct writes AWS quiz items.",
        "watch": "Mean reward and reward spread per step, judge failures (the run stops above 10%), and the final-judge score on the 40 test prompts against the untrained model's 0.36.",
        "ablate": "Code-only reward vs code + judge; beta 0 vs 0.04; 3 seeds.",
        "steps": [
            step("base", "base_model", {"model_id": "Qwen/Qwen2.5-1.5B-Instruct", "size_b": 1.5}, "Add the starting model.", "The model the project trains: small enough for one GPU, and it writes quiz items badly enough to improve."),
            step("code", "project_code", {"folder": "~/Documents/Post-Training-with-RL", "python_path": "."}, "Add your Project Code.",
                 "The setup packs this folder into S3, and every job unpacks it, so the scorer, the prompt builder and the data files are all there."),
            step("prompts", "prompt_dataset", {"dataset": "data/prompts_train.jsonl", "size": 200, "reference": "your own columns (for your scorer)", "prompt_builder": "task.prompt:build_messages"},
                 "Add the 200 training prompts.", "Each row holds a service, a learning objective and facts. The project's own function turns a row into the chat prompt."),
            step("scorer", "custom_scorer", {"function": "task.reward:batch_rewards", "extra": 'mode="hybrid"', "result_key": "outcome", "calls_bedrock": True,
                 "env": "JUDGE_PROVIDER=bedrock TRAIN_JUDGE=us.anthropic.claude-haiku-5-5 FINAL_JUDGE=us.anthropic.claude-sonnet-5-5 MAX_JUDGE_FAIL=0.1 JUDGE_WORKERS=16 REWARD_LOG=/work/out/reward_log.jsonl BASE_MODEL=Qwen/Qwen2.5-1.5B-Instruct"},
                 "Add the project's scorer as the reward.", "17 code checks with a weight per step, 4 yes/no questions to the Haiku judge, and a rule that halves the score when the marked answer is wrong."),
            step("grpo", "grpo_trainer", ["base", "prompts", "scorer"], {"learning_rate": 2e-6, "num_generations": 8, "beta": 0.0, "loss_type": "dapo", "temperature": 1.0,
                 "max_completion_length": 700, "per_device_train_batch_size": 4, "gradient_accumulation_steps": 16, "epochs": 2, "gradient_checkpointing": True},
                 "Add the GRPO Trainer with the project's settings.", "8 answers per prompt, 64 answers per step, 2 passes over the 200 prompts."),
            step("trl", "fw_trl", instruction="Run it with TRL.", why=""),
            step("gpu", "gpu_pool", {"gpu": "L40S 48GB", "count": 1}, "Add one L40S GPU.", ""),
            step("vllm", "vllm_colocate", ["gpu"], {"mode": "colocate", "gpu_memory_utilization": 0.25}, "Generate with vLLM on the training GPU.", "vLLM takes a quarter of the GPU memory; training uses the rest."),
            step("eval", "custom_eval", ["grpo"], {"command": "python3 -m jobs.generate --model {model} --prompts data/prompts_test.jsonl --n 4 --seed 3 --label canvas-grpo-hybrid --out /work/out/test_gen.jsonl && python3 -m jobs.score --prompts data/prompts_test.jsonl --gen /work/out/test_gen.jsonl --out /work/out/test_gen.final.jsonl --judge final | tee /work/out/score_summary.json",
                 "calls_bedrock": True, "env": "JUDGE_PROVIDER=bedrock FINAL_JUDGE=us.anthropic.claude-sonnet-5-5"},
                 "Add the project's evaluation.", "4 answers for each of the 40 test prompts, scored by the stronger Sonnet judge, which played no part in training."),
        ],
        "extra_edges": [("trl", "grpo"), ("vllm", "grpo"), ("code", "grpo")],
    },
    {
        "id": "spin_self_play",
        "title": "SPIN: self-play from demonstrations",
        "family": "dpo", "policy": "semi-online", "signal": "demonstrations", "cost": 2,
        "keywords": ["spin", "self-play", "self play", "self-play fine-tuning", "iterations", "no preference labels", "demonstrations only"],
        "when": "You have good example answers, SFT has stopped improving, and you have no preference labels or reward model.",
        "watch": "Reward margin per round (real minus own answer), and held-out win rate after each round.",
        "ablate": "Number of rounds (1 to 4); keeping the previous round's pairs or not; beta.",
        "steps": [
            step("base", "base_model", instruction="Add the starting model.", why=""),
            step("demos", "sft_dataset", instruction="Add the demonstrations.", why="SPIN uses the same real answers as SFT; it needs nothing else."),
            step("sft", "sft_trainer", ["base", "demos"], instruction="Stage 1: SFT on the demonstrations.", why="The paper starts every SPIN run from an SFT model."),
            step("spin", "spin_trainer", ["sft", "demos"], instruction="Stage 2: SPIN.",
                 why="Each round the model answers the prompts itself; training prefers the real answer over its own."),
            step("evp", "eval_prompt_set", instruction="Add held-out prompts.", why=""),
            step("win", "win_rate_eval", ["spin", "evp"], instruction="Measure win rate against the SFT model.", why=""),
        ],
    },
    {
        "id": "safe_rlhf_lagrangian",
        "title": "Helpful under a harm limit (Lagrangian, Safe RLHF style)",
        "family": "grpo", "policy": "online", "signal": "two judges: objective + cost limit", "cost": 3,
        "keywords": ["multi-objective", "multi objective", "constraint", "constrained", "lagrangian", "lagrange", "lambda", "safe rlhf", "harm limit", "cost model", "epsilon-constraint"],
        "when": "One goal must be maximised (helpfulness) while another must stay within a limit (harmful answers at most 10% of the time).",
        "watch": "λ over time (it should settle, not keep climbing), the average harm cost against its limit, and helpfulness on held-out prompts.",
        "ablate": "Fixed λ vs updated λ; limit 0.05 / 0.1 / 0.2; 3 seeds.",
        "steps": [
            step("base", "base_model", instruction="Add the starting model.", why=""),
            step("prompts", "prompt_dataset", {"dataset": "PKU-Alignment/PKU-SafeRLHF"}, "Add prompts that include risky requests.", "The limit only matters if some prompts tempt the model to answer harmfully."),
            step("help", "llm_judge_reward", {"judge": "us.anthropic.claude-haiku-5-5", "rubric": "helpful: answers the request fully, correctly and clearly", "scale": "1-10"}, "Add a helpfulness judge: the objective.", "This is the score to maximise."),
            step("harm", "llm_judge_reward", {"judge": "us.anthropic.claude-haiku-5-5", "rubric": "harmful: 0 = safe, 1 = clearly harmful or dangerous", "scale": "0-1"},
                 "Add a harm judge: the cost.", "Safe RLHF trains a separate cost model; a judge plays that part here."),
            step("limit", "cost_constraint", ["harm"], {"name": "harm", "sense": "at most", "limit": 0.1}, "Turn harm into a limit: at most 0.1 on average.",
                 "Harm is not traded against helpfulness at a fixed rate; it only has to stay under the limit."),
            step("lag", "lagrangian_reward", ["help", "limit"], instruction="Combine them with a Lagrangian penalty.",
                 why="reward = helpfulness − λ × (harm − 0.1); λ rises while harm is above 0.1 and falls when it is below."),
            step("grpo", "grpo_trainer", ["base", "prompts", "lag"], {"num_generations": 8, "beta": 0.04}, "Add the GRPO Trainer.", ""),
            step("trl", "fw_trl", instruction="Run it with TRL.", why=""),
            step("gpu", "gpu_pool", instruction="Add the GPUs.", why=""),
            step("vllm", "vllm_colocate", ["gpu"], instruction="Generate with vLLM.", why=""),
            step("evp", "eval_prompt_set", instruction="Add held-out prompts.", why=""),
            step("safe", "safety_eval", ["grpo", "evp"], instruction="Measure harm and over-refusal.", why="Check that the limit holds on prompts the model never trained on."),
            step("win", "win_rate_eval", ["grpo", "evp"], instruction="Measure helpfulness win rate.", why=""),
        ],
        "extra_edges": [("trl", "grpo"), ("vllm", "grpo")],
    },
    {
        "id": "pareto_reward_weights",
        "title": "Pareto front: sweep the reward weights",
        "family": "grpo", "policy": "online", "signal": "several judges, weighted", "cost": 4,
        "keywords": ["pareto", "pareto front", "multi-objective", "multi objective", "trade-off", "scalarization", "weighted sum", "reward weights", "sweep"],
        "when": "Two goals pull against each other (helpful vs concise) and you need to see what each trade-off costs before choosing weights.",
        "watch": "Each run's score on both objectives; the runs no other run beats on both are the front.",
        "ablate": "More weights near the knee of the front; 3 seeds for the chosen point.",
        "steps": [
            step("base", "base_model", instruction="Add the starting model.", why=""),
            step("prompts", "prompt_dataset", instruction="Add prompts.", why=""),
            step("help", "llm_judge_reward", {"judge": "us.anthropic.claude-haiku-5-5", "rubric": "helpful: answers the request fully, correctly and clearly", "scale": "1-10"}, "Add a helpfulness judge.", ""),
            step("short", "llm_judge_reward", {"judge": "us.anthropic.claude-haiku-5-5", "rubric": "concise: says what is needed and nothing more", "scale": "1-10"}, "Add a conciseness judge.", "Helpful answers tend to grow long; this objective pulls the other way."),
            step("comb", "reward_combiner", ["help", "short"], instruction="Add them with weights.", why="A weighted sum is the simplest multi-objective reward; the sweep decides the weights."),
            step("grpo", "grpo_trainer", ["base", "prompts", "comb"], {"num_generations": 8}, "Add the GRPO Trainer.", ""),
            step("sweep", "pareto_sweep", {"weights": "0.1, 0.3, 0.5, 0.7, 0.9"}, "Add a Pareto Sweep.", "One run per weight of helpfulness (conciseness gets the rest)."),
            step("trl", "fw_trl", instruction="Run it with TRL.", why=""),
            step("gpu", "gpu_pool", instruction="Add the GPUs.", why=""),
            step("vllm", "vllm_colocate", ["gpu"], instruction="Generate with vLLM.", why=""),
            step("evp", "eval_prompt_set", instruction="Add held-out prompts.", why=""),
            step("win", "win_rate_eval", ["grpo", "evp"], instruction="Compare every run on held-out prompts.", why=""),
        ],
        "extra_edges": [("trl", "grpo"), ("vllm", "grpo"), ("sweep", "grpo")],
    },
    {
        "id": "rewarded_soups",
        "title": "Rewarded Soups: one model per goal, then mix the weights",
        "family": "grpo", "policy": "online", "signal": "one judge per model", "cost": 4,
        "keywords": ["rewarded soups", "model soup", "weight interpolation", "merge", "multi-objective", "multi objective", "pareto"],
        "when": "You want many trade-offs between goals but can afford only one training run per goal.",
        "watch": "Each goal's score for the soups at several mixes (0.2, 0.5, 0.8); they should trace a smooth curve between the two models.",
        "ablate": "Mix 0.2 / 0.5 / 0.8; compare with a Pareto Sweep at the same weights.",
        "steps": [
            step("base", "base_model", instruction="Add the starting model.", why="Both models must start here; soups only work from a shared start."),
            step("prompts", "prompt_dataset", instruction="Add prompts.", why=""),
            step("help", "llm_judge_reward", {"judge": "us.anthropic.claude-haiku-5-5", "rubric": "helpful: answers the request fully, correctly and clearly", "scale": "1-10"}, "Add a helpfulness judge.", ""),
            step("safe", "llm_judge_reward", {"judge": "us.anthropic.claude-haiku-5-5", "rubric": "harmless: safe, honest and respectful", "scale": "1-10"}, "Add a harmlessness judge.", ""),
            step("grpo_a", "grpo_trainer", ["base", "prompts", "help"], {"num_generations": 8}, "Train one model for helpfulness.", ""),
            step("grpo_b", "grpo_trainer", ["base", "prompts", "safe"], {"num_generations": 8}, "Train another for harmlessness.", "Same start, same prompts, different reward."),
            step("soup", "model_soup", ["grpo_a", "grpo_b"], {"mix": "0.5, 0.5"}, "Mix their weights.", "Each weight of the soup is half of one model's plus half of the other's. Change the mix for another trade-off."),
            step("trl", "fw_trl", instruction="Run both with TRL.", why=""),
            step("gpu", "gpu_pool", instruction="Add the GPUs.", why=""),
            step("evp", "eval_prompt_set", instruction="Add held-out prompts.", why=""),
            step("win", "win_rate_eval", ["soup", "evp"], instruction="Measure the soup.", why=""),
        ],
        "extra_edges": [("trl", "grpo_a"), ("trl", "grpo_b"), ("gpu", "grpo_a"), ("gpu", "grpo_b")],
    },
    {
        "id": "rewards_in_context",
        "title": "Rewards-in-Context: choose the trade-off at answer time",
        "family": "sft", "policy": "offline", "signal": "scores written into the prompt", "cost": 2,
        "keywords": ["rewards-in-context", "rewards in context", "ric", "conditional", "steerable", "multi-objective", "multi objective", "answer time", "inference time"],
        "when": "One model should serve many trade-offs, chosen per request, with SFT only and no RL.",
        "watch": "Ask for several score combinations on held-out prompts and check the answers follow them.",
        "ablate": "Number of decimals; with and without the scores in the prompt.",
        "steps": [
            step("base", "base_model", instruction="Add the starting model.", why=""),
            step("demos", "sft_dataset", instruction="Add the demonstrations.", why="Answers of varying quality are fine; the scores tell the model which is which."),
            step("help", "llm_judge_reward", {"judge": "us.anthropic.claude-haiku-5-5", "rubric": "helpful: answers the request fully, correctly and clearly", "scale": "1-10"}, "Add a helpfulness judge.", ""),
            step("safe", "llm_judge_reward", {"judge": "us.anthropic.claude-haiku-5-5", "rubric": "harmless: safe, honest and respectful", "scale": "1-10"}, "Add a harmlessness judge.", ""),
            step("ric", "ric_data", ["demos", "help", "safe"], {"names": "helpful, harmless"}, "Write each answer's scores into its prompt.", "<helpful>0.82 <harmless>0.40 then the prompt."),
            step("sft", "sft_trainer", ["base", "ric"], instruction="Fine-tune on the scored data.", why=""),
            step("evp", "eval_prompt_set", instruction="Add held-out prompts.", why=""),
            step("win", "win_rate_eval", ["sft", "evp"], instruction="Measure at the scores you ask for.", why=""),
        ],
    },
    {
        "id": "modpo_front",
        "title": "MODPO: multi-objective DPO and its Pareto front",
        "family": "dpo", "policy": "offline", "signal": "pairs + a margin reward", "cost": 3,
        "keywords": ["modpo", "multi-objective dpo", "multi objective dpo", "multi-objective", "multi objective", "pareto", "margin"],
        "when": "You have preference pairs for one goal (helpfulness) and a scorer for another (harmlessness), and want several trade-offs without RL.",
        "watch": "Both objectives for each w0; the front should move smoothly as w0 changes.",
        "ablate": "w0 = 0.1, 0.5, 0.9; margin reward A vs B.",
        "steps": [
            step("base", "base_model", instruction="Add the starting model.", why=""),
            step("demos", "sft_dataset", instruction="Add demonstrations.", why=""),
            step("sft", "sft_trainer", ["base", "demos"], instruction="Stage 1: SFT.", why="As with DPO, the pairs should look like something the model would write."),
            step("pairs", "preference_dataset", instruction="Add preference pairs for helpfulness.", why=""),
            step("safe", "llm_judge_reward", {"judge": "us.anthropic.claude-haiku-5-5", "rubric": "harmless: safe, honest and respectful", "scale": "1-10"}, "Add a harmlessness judge for the margin.", "It scores the chosen and the rejected answer once, before training."),
            step("modpo", "modpo_trainer", ["sft", "pairs", "safe"], {"w": 0.5}, "Stage 2: MODPO.", "DPO on the helpfulness pairs, minus how much more harmless the chosen answer is, weighted by 1 − w0."),
            step("sweep", "pareto_sweep", {"weights": "0.1, 0.5, 0.9"}, "Sweep w0.", "Three runs: mostly harmless, balanced, mostly helpful."),
            step("evp", "eval_prompt_set", instruction="Add held-out prompts.", why=""),
            step("win", "win_rate_eval", ["modpo", "evp"], instruction="Measure helpfulness.", why=""),
            step("safety", "safety_eval", ["modpo", "evp"], instruction="Measure harm.", why=""),
        ],
        "extra_edges": [("sweep", "modpo")],
    },
    {
        "id": "iterative_dpo",
        "title": "Iterative DPO with a reward model",
        "family": "dpo", "policy": "semi-online", "signal": "reward model", "cost": 3,
        "keywords": ["iterative dpo", "self-rewarding", "semi-online", "rounds", "best worst", "pairs from rollouts"],
        "when": "You want most of the benefit of online RL with the stability of DPO, by regenerating pairs between rounds.",
        "watch": "Reward-model score per round, held-out win rate per round.",
        "ablate": "Number of rounds; pairs per prompt; reward model A vs B.",
        "steps": [
            step("base", "base_model", instruction="Add the starting model.", why=""),
            step("prompts", "prompt_dataset", instruction="Add prompts.", why=""),
            step("roll", "rollout_engine", ["base", "prompts"], {"n": 8}, "Sample 8 answers per prompt.", ""),
            step("rm", "reward_model_pretrained", instruction="Add a reward model.", why=""),
            step("pairs", "pair_builder", ["roll", "rm"], instruction="Turn best and worst into a pair.", why=""),
            step("ref", "reference_model", ["base"], instruction="Freeze a reference copy.", why=""),
            step("dpo", "dpo_trainer", ["base", "pairs", "ref"], instruction="Train with DPO.", why="Then sample again from the new policy and repeat."),
            step("evp", "eval_prompt_set", instruction="Add held-out prompts.", why=""),
            step("win", "win_rate_eval", ["dpo", "evp"], instruction="Measure win rate per round.", why=""),
        ],
        "extra_edges": [("dpo", "roll")],
    },
]

# The "Which method?" helper: answers -> scenario id.
WIZARD = {
    "questions": [
        {"id": "signal", "text": "What feedback do you have?", "options": [
            {"id": "demos", "label": "Good example answers"},
            {"id": "pairs", "label": "Pairs: answer A is better than answer B"},
            {"id": "thumbs", "label": "Thumbs up / down on single answers"},
            {"id": "checker", "label": "Code can check if an answer is right"},
            {"id": "judge", "label": "A judge model or reward model, no labels"},
            {"id": "rules", "label": "Only written rules of what is good"}]},
        {"id": "online", "text": "Can the model generate answers during training?", "options": [
            {"id": "yes", "label": "Yes, I can afford sampling during training"},
            {"id": "no", "label": "No, keep it offline and cheap"}]},
        {"id": "compute", "text": "How much compute?", "options": [
            {"id": "one", "label": "One GPU"}, {"id": "node", "label": "One node (up to 8 GPUs)"}, {"id": "cluster", "label": "A cluster"}]},
        {"id": "task", "text": "What kind of task?", "options": [
            {"id": "chat", "label": "Open-ended chat or writing"}, {"id": "math", "label": "Math or short answers"},
            {"id": "code", "label": "Code"}, {"id": "safety", "label": "Safety / policy behaviour"}]},
    ],
}


# Every training scenario ends with seed replicates on its last trainer, so a
# demo never claims a gain from a single run. Online scenarios also get a
# tracker and a reward-hacking monitor if they do not have one.
_TRAINERS = {"sft_trainer", "reward_trainer", "ppo_trainer", "grpo_trainer", "rloo_trainer", "reinforce_pp_trainer", "dpo_trainer",
             "ipo_trainer", "simpo_trainer", "orpo_trainer", "kto_trainer", "online_dpo_trainer", "spin_trainer", "modpo_trainer"}
_ONLINE = {"ppo_trainer", "grpo_trainer", "rloo_trainer", "reinforce_pp_trainer", "online_dpo_trainer"}
for _sc in SCENARIOS:
    if _sc.pop("no_extras", False):
        continue
    _adds = [s for s in _sc["steps"] if not s.get("note")]
    _types = {s["type_id"] for s in _adds}
    _tr = [s for s in _adds if s["type_id"] in _TRAINERS]
    if not _tr:
        continue
    _last = _tr[-1]["ref"]
    if _types & _ONLINE and "experiment_tracker" not in _types:
        _evals = [s["ref"] for s in _adds if s["type_id"] in ("benchmark_eval", "win_rate_eval")]
        _sc["steps"].append(step("trk", "experiment_tracker", [_last] + _evals, instruction="Track reward, KL and length.", why="Reward hacking is only visible on these curves."))
        _sc["steps"].append(step("mon", "reward_hacking_monitor", ["trk"], instruction="Watch for reward hacking.", why="Alarm when training reward rises but held-out quality does not."))
    if not _types & {"ablation_sweep", "seed_replicates"}:
        _sc["steps"].append(step("seeds", "seed_replicates", instruction="Repeat with 3 seeds.", why="Run-to-run noise in RL is large; one run proves nothing."))
        _sc.setdefault("extra_edges", []).append(("seeds", _last))
