# Can the canvas build the Post-Training-with-RL project?

This report compares two things you own:

- **The canvas.** RL Post-Training Canvas, the drag-and-drop tool that draws a post-training pipeline, checks it, and exports training code plus Kubernetes files for Amazon EKS.
- **The project.** Post-Training-with-RL, the repo that teaches Qwen2.5-1.5B-Instruct to write AWS quiz items in five steps (objective, question, options, answer, feedback) and compares many training methods on Amazon EKS.

The question is: if you drew the project's scenarios on the canvas and pressed export, would you get something that runs in your AWS account and reproduces the project? The short answer is no, not yet. The canvas can draw almost every piece of the project, so the picture is right. The exported code and cluster files are too thin to run the project's real jobs.

Nothing has been built or deployed. This report is the step you asked for first.

---

## 1. What the project actually runs

The project is a chain of jobs. Each job runs as a Kubernetes Job on a GPU node, reads from and writes to one S3 bucket, and the next job uses what the last one wrote.

1. **Build the data.** A script asks Claude Sonnet to write 200 training prompts and 40 test prompts from 30 AWS documentation pages. Training and test prompts come from different AWS services, so the test is fair.
2. **Generate a pool of answers.** The untrained model writes 8 answers for every training prompt and 16 for every test prompt.
3. **Score the pool.** Every answer gets a score from 17 code checks plus 4 yes/no questions asked of a judge model. If the answer marked correct is wrong, the score is cut in half.
4. **Make preference data.** From the scored pool it builds pairs of a better and a worse answer (the score gap must be at least 0.15) for DPO, IPO and ORPO. It also asks the judge "is this usable with small edits?" to label answers for KTO.
5. **Train reward models.** Two small models (Qwen2.5-0.5B) learn to predict the score: one for the whole answer (ORM) and one for each of the five steps (PRM).
6. **Train the policy** with one of three frameworks: TRL (GRPO, DPO, IPO, ORPO, KTO, Online DPO), veRL (GRPO, PPO with the ORM, PPO with the PRM) or OpenRLHF (GRPO, DPO, IPO).
7. **Best-of-N.** Without training, pick the best of several answers using eight different selection rules, from random to "PRM first, then ORM".
8. **Evaluate.** Each trained model writes 4 answers per test prompt, and the stronger judge (Sonnet) scores them.
9. **Serve and load-test.** The best model is served by vLLM and SGLang side by side, and a load test measures speed.

The best result so far is GRPO with the mixed code-and-judge reward: a score of 0.685 and 72% correct answers, against 0.36 for the untrained model.

---

## 2. What the canvas already covers

These parts exist on the canvas palette and connect correctly:

- **Every trainer the project uses.** GRPO, PPO, DPO, IPO, ORPO, KTO and Online DPO all exist as trainer boxes with the right slots (the model being trained, the frozen reference copy, the rollout engine).
- **All three frameworks.** TRL, veRL and OpenRLHF are parts you can pick, and the canvas already knows which features only veRL has.
- **The reward building blocks.** Answer checker, format reward, LLM judge and a reward combiner that adds weighted rewards together.
- **Reward models.** ORM and PRM parts exist, and Best-of-N can use either one.
- **Rollouts with vLLM.** Both the "same GPU" mode the project uses (vLLM takes 25% of the GPU) and a separate vLLM server.
- **The later stages.** Evaluation, serving, and the Infrastructure view that draws the EKS cluster.
- **Settings.** You can type the project's real numbers into the trainer boxes: 8 answers per prompt, 700 tokens per answer, beta 0, the DAPO loss, learning rates of 2e-6 for RL, 5e-7 for DPO, IPO and KTO, and 5e-6 for ORPO.

So all five of the project's scenarios (A to E in its "choosing methods" guide) can be drawn today.

---

## 3. What is missing or wrong

Each item says what the project does, what the canvas does now, and how much work it is to close the gap.

### Reward and judging

1. **The real reward.** The project's reward is 17 code checks with a weight per step, 4 judge questions, and a rule that halves the score when the marked answer is wrong. The canvas exports only three generic stubs: answer match, format check and judge. **Needed:** a "custom checks" reward part that lets you point at your own scoring code, or a ready-made "quiz item reward" part. Medium.
2. **Two judges.** The project uses Claude Haiku during training (cheap and fast) and Claude Sonnet for the final scores (stronger). The canvas has a single judge. **Needed:** a role on the judge for "training" or "final". Small.
3. **The judge safety stop.** The project stops a run when more than 10% of judge calls fail, so a broken judge cannot quietly train a bad model. The canvas has nothing like this. **Needed:** a setting on the judge part that the exported code respects. Small.

### Data jobs

4. **The data jobs before training.** Steps 1 to 4 above (build the data, generate the pool, score it, make pairs and KTO labels) are each a separate job in the project. The canvas treats datasets as files that already exist. **Needed:** "job" parts for generate, score, make pairs and label, each exporting its own Kubernetes Job. Large. This is the biggest gap.

### Reward models and search

5. **Training the reward models.** The project trains its ORM and PRM with its own script. The canvas shows reward models but cannot export a job that trains them. Medium.
6. **Step rewards inside PPO.** For "PPO with the PRM", the project patches veRL so each of the five step scores goes to the right tokens of the answer. The canvas cannot express this. **Needed:** a veRL option that turns the patch on. Medium, and it only works with veRL.
7. **The Best-of-N selection rules.** The project compares eight rules. The canvas Best-of-N has one. **Needed:** a rule setting with the eight choices. Small.

### Evaluation and serving

8. **The project's evaluation.** 4 answers per test prompt, scored by the final judge, reported as the project's numbers. The canvas evaluation is generic. Small to medium.
9. **vLLM and SGLang side by side, plus the load test.** The canvas serves with one engine and has no load test. Medium.

### Infrastructure (what blocks a real deployment)

10. **Three container images.** The project builds three images (one each for TRL, veRL and OpenRLHF) with AWS CodeBuild and stores them in Amazon ECR. The canvas export assumes one image. **Needed:** one image per framework, and the build. Medium.
11. **How jobs get code and keep results.** In the project, each job downloads the code bundle from S3, runs it, and copies its output folder back to S3. Model downloads are cached on the node's disk so 1.5B weights are not fetched again for every job. The canvas export has none of this. Medium.
12. **Permission to call the judge.** The judge needs permission to call Amazon Bedrock. The canvas cluster files give the pods S3 access only, and they lack the secret that holds the judge settings. **Without this, every judge-based scenario fails on its first call.** Small.
13. **How GPU nodes are added.** The canvas uses Karpenter, which adds a GPU node when a job needs one and removes it afterwards. The project uses fixed eksctl node groups. Karpenter is the better choice for cost, so I would keep it. Even so, the canvas setup has never been tested on a real cluster. Medium, mostly testing.
14. **veRL and OpenRLHF jobs.** These frameworks run on Ray, and the canvas exports a RayJob whose start command is still a placeholder. Nothing would train. Medium.
15. **One known trap.** The project found that a Kubernetes service named `vllm` breaks vLLM, so its services have other names. The canvas does not guard against this name. Small.

### Running many scenarios

16. **The whole chain in order.** The project has one script that runs every scenario, and each step waits for the one it needs (for example, DPO waits for the pairs). The canvas exports one pipeline at a time, with no "wait for" between jobs. Medium.
17. **Seeds and repeat runs.** The canvas has no way to run the same setup with different seeds and compare them. Small.
18. **Reading the project's results.** The canvas results view cannot read the project's results files, so the canvas cannot show the project's comparison table. Small.

### Methods the canvas does not have

19. **SPIN (Self-Play fIne-tuNing).** Found by the owner. SPIN (Chen et al., ICML 2024, arXiv 2401.01335) improves a model without any new preference labels. Each round, the model writes its own answer to every training prompt. Training then pushes it toward the real reference answer and away from its own answer, with a DPO-style loss (beta 0.1 in the paper). The trained model becomes the "opponent" and the frozen reference for the next round, and the paper runs four rounds, each round also reusing the previous round's data. I searched the canvas catalog and found no SPIN part. TRL v1.20 has no SPIN trainer in its list either, so the export would use the DPO trainer with the real answer as "chosen" and the model's own answer as "rejected". The official SPIN code does the same steps: generate, convert, fine-tune. **Needed:** a SPIN trainer box (the model being trained, a frozen copy of the last round as reference, a generator that writes the "rejected" answers), a dataset that must carry real reference answers, and a round count that exports one generate job and one training job per round. Medium. The Post-Training-with-RL project does not use SPIN today, so this is new for the canvas and a new scenario for the project.

---

## 4. What I propose

**Step 1. Close the gaps a real run needs: items 1, 2, 3, 10, 11, 12, 13 and 14.** After this step, a GRPO run drawn on the canvas would train for real on EKS with the project's own reward.

**Step 2. Test it in your AWS account with the smallest real run:**

- Use the `admin` profile in us-west-2, on a new cluster made only for this test.
- Run the GRPO scenario with the mixed reward on one GPU node. Use g6e.2xlarge, or g6e.4xlarge or 8xlarge if 2xlarge has no capacity, as happened before. Your quota for these GPU types is 66 vCPUs, which is enough for one node.
- Pass test: the run finishes, its output lands in S3, and its evaluation score beats the untrained model's 0.36.
- Afterwards, delete the cluster, node groups, images and bucket, and check each AWS service one by one to confirm nothing is left running.

**Step 3, only if you want it:** the data jobs and the full scenario chain (items 4 to 9 and 16 to 18), so the canvas can reproduce the whole project and not only one training run.

**Cost (rough, not yet checked against current prices):** a single short GRPO run is a few hours on one GPU node plus the EKS cluster fee, plus judge calls to Haiku and Sonnet. I will check the real hourly prices before starting.

**Decisions for you:**

- Do you approve Step 1 as listed?
- For the first real test, should I use the project's full 200 training prompts, or a small slice first to check that everything connects?
