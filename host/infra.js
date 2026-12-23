/* RL Post-Training Canvas — Kubernetes (Amazon EKS) infrastructure view.
 * Turns a pipeline design into (1) an architecture model the host draws and
 * (2) starter manifests: namespace, S3 storage, Karpenter node pools, one
 * training workload per stage, vLLM servers, sandboxes, evaluation and serving.
 *
 * Names checked against each project's docs on 2026-12-21:
 *   KubeRay RayJob (ray.io/v1), Karpenter NodePool (karpenter.sh/v1),
 *   Mountpoint for Amazon S3 CSI driver (s3.csi.aws.com),
 *   TRL vLLM server mode: `VLLM_SERVER_DEV_MODE=1 vllm serve ... --weight-transfer-config '{"backend": "nccl"}'`
 *   and GRPOConfig(vllm_mode="server", vllm_server_base_url=...).
 * Everything here is a starting point to review, not a tested deployment.
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.RLInfra = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  // GPU choice on the canvas -> EC2 instance family and GPUs per instance (largest size).
  const GPU = {
    "L4 24GB": { family: "g6", max: 8, mem: 24 }, "A10G 24GB": { family: "g5", max: 8, mem: 24 },
    "L40S 48GB": { family: "g6e", max: 8, mem: 48 }, "A100 80GB": { family: "p4de", max: 8, mem: 80 },
    "H100 80GB": { family: "p5", max: 8, mem: 80 }, "H200 141GB": { family: "p5e", max: 8, mem: 141 },
  };
  const NS = "rl-canvas";
  const TRAIN_IMAGE = "YOUR_REGISTRY/rl-canvas-trainer:latest";
  const VLLM_IMAGE = "vllm/vllm-openai:latest";

  const slug = (s) => String(s).toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "").slice(0, 40) || "x";

  function build(graph, cat) {
    const A = (typeof RLAssistant !== "undefined") ? RLAssistant : require("./assistant.js");
    const R = (typeof RLRecipe !== "undefined") ? RLRecipe : require("./recipe.js");
    const v = A._view(graph, cat);
    const P = (n, k) => A._param(n, k, cat);
    const up = (id, port) => v.inEdges(id, port).map(e => v.byId[e.source.node]).filter(Boolean);
    const recipe = R.build(graph, cat);
    const warnings = [], advice = [];
    const nodes = []; // architecture boxes: {id, kind, label, sub, group, stage}
    const links = []; // {from, to, label, kind}
    const files = {};

    // ---- storage and external services
    nodes.push({ id: "s3", kind: "storage", label: "S3 bucket", sub: "datasets, checkpoints, logs", group: "aws" });
    const usesHub = recipe.stages.some(s => s.data.dataset && !/^s3:|^\//.test(s.data.dataset)) || recipe.stages.some(s => !s.model.fromStage);
    if (usesHub) nodes.push({ id: "hub", kind: "external", label: "Hugging Face Hub", sub: "base models and public datasets", group: "external" });

    // ---- one workload per training stage
    const pools = {}; // family -> {gpus per node, max nodes}
    let lastCkpt = null;
    recipe.stages.forEach((s, i) => {
      const t = v.byId[s.node_id];
      const stage = i + 1, name = `stage${stage}-${slug(s.method)}`;
      // GPUs: a GPU Pool on the trainer's add-ons, directly or through DeepSpeed/vLLM add-ons
      const addons = up(t.id, "in_addons");
      let gpuNode = addons.find(n => n.type_id === "gpu_pool");
      if (!gpuNode) addons.forEach(a => { const g = up(a.id, "in_compute").find(n => n.type_id === "gpu_pool"); if (g) gpuNode = g; });
      const gpuType = gpuNode ? P(gpuNode, "gpu") : "L40S 48GB";
      const gpuCount = gpuNode ? Number(P(gpuNode, "count")) || 1 : 1;
      if (!gpuNode) warnings.push(`${s.name}: no GPU Pool on its add-ons, so 1 × L40S (g6e) is assumed.`);
      const g = GPU[gpuType] || GPU["L40S 48GB"];
      const perNode = Math.min(gpuCount, g.max), nodeCount = Math.ceil(gpuCount / g.max);
      pools[g.family] = { family: g.family, gpus: Math.max((pools[g.family] || {}).gpus || 0, perNode), nodes: Math.max((pools[g.family] || {}).nodes || 0, nodeCount), type: gpuType };
      const slots = Object.fromEntries((A.boxSlots(graph, cat, t) || []).map(x => [x.ref, x]));
      const rollout = slots.rollout && slots.rollout.active ? slots.rollout.params : null;
      const vllmServer = rollout && rollout.engine === "vLLM" && rollout.vllm_mode === "server";
      const isRay = s.framework === "veRL" || s.framework === "OpenRLHF";
      // What this one training process holds in GPU memory (TRL runs one Python process per GPU).
      const lora = !!(s.model.lora || s.model.qlora);
      const inside = [{ t: "policy (trainable)" }];
      if (slots.ref && slots.ref.active) {
        if (slots.ref.type_id === "ref_precomputed") inside.push({ t: "reference log-probs, computed once before training", note: "no reference model in memory" });
        else if (lora) inside.push({ t: "reference = base with the adapter off", note: "no second copy (LoRA)" });
        else inside.push({ t: "reference (frozen copy of the weights)", note: "second copy in memory" });
      }
      if (slots.critic && slots.critic.active) inside.push({ t: "critic (trainable)", note: "a third model; Ray frameworks can place it on other GPUs" });
      if (rollout && !vllmServer) inside.push(rollout.engine === "vLLM" ? { t: "vLLM engine, sharing the training GPUs", note: "server mode moves it to its own pod" } : { t: "generation by the policy itself (HF generate)", note: "slow; vLLM is the usual choice" });
      if (s.spin) inside.push({ t: `last round's model writing its own answers, before each of the ${s.spin.rounds} training rounds`, note: "same pod, one after the other" });
      const rw = (s.rewards || []).map(r => r.type_id);
      if (rw.some(x => ["answer_verifier", "format_reward", "length_penalty"].includes(x))) inside.push({ t: "reward functions (plain Python, no model)" });
      if (rw.includes("reward_model_pretrained") || rw.includes("__stage_rm")) inside.push({ t: "reward model (frozen)", note: "can be served as its own pod" });
      const wid = `w${stage}`;
      advice.push(...adviseStage({ stage, s, t, slots, rollout, vllmServer, gpuCount, gpuType, lora, rw, isRay, v, P, cat }));
      nodes.push({ id: wid, kind: isRay ? "rayjob" : (nodeCount > 1 ? "indexedjob" : "job"), label: `Stage ${stage}: ${s.name}`,
        heading: isRay ? "Ray places each model on its own GPU group:" : `One training process${perNode > 1 ? ` per GPU (${perNode})` : ""}. In its GPU memory:`,
        sub: `${isRay ? "RayJob (KubeRay)" : nodeCount > 1 ? `Indexed Job, ${nodeCount} pods` : "Job, 1 pod"} · ${gpuCount} × ${gpuType.split(" ")[0]} (${g.family})`,
        inside, group: "gpu", stage, family: g.family,
        placement: [`nodeSelector: instance-family=${g.family}`, "tolerates taint nvidia.com/gpu", ...(nodeCount > 1 ? [`podAntiAffinity: 1 pod per node (${nodeCount} nodes)`] : [])],
        mounts: ["S3 at /checkpoints", "script at /app", "HF_TOKEN from Secret"] });
      links.push({ from: lastCkpt || (s.model.fromStage ? "s3" : (usesHub ? "hub" : "s3")), to: wid, label: lastCkpt ? `checkpoint of stage ${stage - 1}` : "base model", kind: "data" });
      if (s.data.dataset) links.push({ from: /^s3:|^\//.test(s.data.dataset) || !usesHub ? "s3" : "hub", to: wid, label: "training data", kind: "data" });
      links.push({ from: wid, to: "s3", label: `checkpoint → /checkpoints/${s.output_dir}`, kind: "data" });
      lastCkpt = wid;

      // vLLM server mode: its own Deployment on its own GPUs
      if (vllmServer) {
        const vid = `vllm${stage}`;
        nodes.push({ id: vid, kind: "deployment", label: `vLLM server for stage ${stage}`, sub: `Deployment + Service · ${perNode} × ${gpuType.split(" ")[0]}`, group: "gpu", stage, family: g.family,
          placement: [`nodeSelector: instance-family=${g.family}`, "tolerates taint nvidia.com/gpu", "podAffinity: prefer the trainer's node"], mounts: ["S3 at /checkpoints"] });
        links.push({ from: wid, to: vid, label: "prompts → answers", kind: "data" });
        links.push({ from: wid, to: vid, label: "new weights after each update (NCCL)", kind: "sync" });
        pools[g.family].gpus = Math.min(g.max, pools[g.family].gpus + perNode);
        files[`k8s/${10 + stage}-stage${stage}-1-vllm-server.yaml`] = vllmYaml(stage, s, perNode, g.family, name);
      }
      // code sandbox and judge
      if (rw.includes("unit_test_reward")) {
        if (!nodes.some(n => n.id === "sandbox")) {
          nodes.push({ id: "sandbox", kind: "deployment", label: "Code sandbox", sub: "Deployment · gVisor (runsc) · CPU", group: "cpu",
            placement: ["runtimeClassName: gvisor", "NetworkPolicy: no egress", "no service account token"] });
          files["k8s/06-code-sandbox.yaml"] = sandboxYaml();
        }
        links.push({ from: wid, to: "sandbox", label: "run tests", kind: "data" });
      }
      if (rw.includes("llm_judge_reward")) {
        if (!nodes.some(n => n.id === "judge")) nodes.push({ id: "judge", kind: "external", label: "Judge model endpoint", sub: "Amazon Bedrock or a vLLM Deployment", group: "external" });
        links.push({ from: wid, to: "judge", label: "score answers", kind: "data" });
      }
      files[`k8s/${10 + stage}-stage${stage}-2-train-${slug(s.method)}.yaml`] = isRay ? rayJobYaml(stage, s, name, perNode, nodeCount, g.family)
        : jobYaml(stage, s, name, perNode, nodeCount, g.family, vllmServer);
      if (isRay && s.framework === "OpenRLHF") warnings.push(`${s.name}: the RayJob runs a placeholder entrypoint. Replace it with your OpenRLHF launch command (see recipe.json).`);
      if (isRay && s.framework === "veRL") warnings.push(`${s.name}: the RayJob runs a placeholder entrypoint. Replace it with your veRL launch command and the settings in recipe.json.`);
    });
    if (!recipe.stages.length) warnings.push("There is no trainer on the canvas, so there is no training workload.");

    // ---- tracker, evaluation, serving
    const tracker = v.nodes.find(n => n.type_id === "experiment_tracker");
    if (tracker) {
      const b = P(tracker, "backend");
      if (b === "Weights & Biases") nodes.push({ id: "tracker", kind: "external", label: "Weights & Biases", sub: "hosted; API key in a Secret", group: "external" });
      else { nodes.push({ id: "tracker", kind: "deployment", label: b, sub: "Deployment + Service · CPU", group: "cpu" }); files["k8s/07-tracker.yaml"] = trackerYaml(b); }
      recipe.stages.forEach((s, i) => links.push({ from: `w${i + 1}`, to: "tracker", label: "metrics", kind: "metric" }));
    }
    const evals = v.nodes.filter(n => ["benchmark_eval", "win_rate_eval", "safety_eval", "final_checker"].includes(n.type_id));
    if (evals.length && lastCkpt) {
      nodes.push({ id: "eval", kind: "job", label: "Evaluation", sub: `Job · 1 GPU · ${evals.map(e => v.comp(e).display_name.split(" (")[0]).join(", ")}`, group: "gpu",
        family: (Object.values(pools)[0] || { family: "g6e" }).family, mounts: ["S3 at /checkpoints"] });
      links.push({ from: "s3", to: "eval", label: "final checkpoint + held-out prompts", kind: "data" });
      links.push({ from: "eval", to: "s3", label: "scores", kind: "data" });
      files["k8s/90-evaluation.yaml"] = evalYaml(recipe, Object.values(pools)[0] || { family: "g6e" });
    }
    const serve = v.nodes.find(n => n.type_id === "serve_policy");
    if (serve && lastCkpt) {
      const replicas = Number(P(serve, "replicas")) || 1;
      nodes.push({ id: "serve", kind: "deployment", label: `Serving (${P(serve, "engine")})`, sub: `Deployment + Service · ${replicas} replica${replicas > 1 ? "s" : ""} · 1 GPU each`, group: "gpu",
        family: (Object.values(pools)[0] || { family: "g6e" }).family, placement: ["topologySpread: across zones"], mounts: ["S3 at /checkpoints"] });
      links.push({ from: "s3", to: "serve", label: "final weights", kind: "data" });
      files["k8s/95-serving.yaml"] = serveYaml(recipe, P(serve, "engine"), replicas, Object.values(pools)[0] || { family: "g6e" });
    }
    if (!pools.g6e && (evals.length || serve) && !Object.keys(pools).length) pools.g6e = { family: "g6e", gpus: 1, nodes: 1, type: "L40S 48GB" };

    const totalGpus = Object.values(pools).reduce((a, p) => a + p.gpus * Math.max(1, p.nodes), 0) + (evals.length ? 1 : 0) + (serve ? Number(P(serve, "replicas")) || 1 : 0);
    files["k8s/00-namespace-access.yaml"] = namespaceYaml(totalGpus);
    files["k8s/01-secrets.yaml"] = secretsYaml(!!tracker && P(tracker, "backend") === "Weights & Biases");
    files["k8s/02-storage-s3.yaml"] = storageYaml();
    files["k8s/03-node-pools.yaml"] = nodepoolsYaml(Object.values(pools));
    files["k8s/04-network-policies.yaml"] = netpolYaml(nodes.some(n => n.id === "sandbox"));
    files["k8s/05-training-script.yaml"] = scriptConfigMap(R.trlScript(recipe));
    const objects = diagramObjects(nodes, Object.values(pools), recipe, { usesHub, tracker: tracker && P(tracker, "backend"), ray: recipe.stages.some(s => s.framework === "veRL" || s.framework === "OpenRLHF"), sandbox: nodes.some(n => n.id === "sandbox") });
    files["k8s/Dockerfile"] = dockerfile();
    files["k8s/README.md"] = readme(Object.keys(files).sort(), warnings);
    const ordered = Object.fromEntries(Object.keys(files).sort().map(k => [k, files[k]]));
    return { nodes, links, files: ordered, warnings, advice, pools: Object.values(pools), stages: recipe.stages.length, ...objects };
  }

  // ---------------------------------------------------------------- best-practice review
  // Rules of thumb for how to split a training stage across pods. Each says why, and
  // gives an "apply" change when the canvas can make it by itself. Model sizes come from
  // the Base Model's "Size (billions of parameters)".
  function adviseStage(c) {
    const { stage, s, t, slots, rollout, vllmServer, gpuCount, lora, rw, isRay, v, P } = c;
    const out = [], m = s.method, online = ["grpo", "rloo", "online_dpo", "ppo", "reinforce_pp"].includes(m);
    const trlVllm = ["grpo", "rloo", "online_dpo"].includes(m);  // TRL's vLLM integration covers these trainers only
    let base = null; { let n = v.inEdges(t.id, "in_model")[0], g = 0; while (n && g++ < 20) { const x = v.byId[n.source.node]; if (!x) break; if (x.type_id === "base_model") { base = x; break; } n = v.inEdges(x.id, "in_model")[0]; } }
    const size = base ? Number(P(base, "size_b")) || 1 : null;
    const tag = `Stage ${stage} (${s.name})`;
    if (trlVllm && rollout && rollout.engine !== "vLLM" && !isRay)
      out.push({ stage, level: "change", title: `${tag}: generate with vLLM`, why: "Online RL spends most of its time writing answers. With HF generate the policy writes them itself, one batch at a time; vLLM batches and caches far better. TRL supports vLLM for GRPO, RLOO and Online DPO.",
        action: { kind: "slot", node: t.id, ref: "rollout", params: { engine: "vLLM", vllm_mode: gpuCount >= 4 ? "server" : "colocate" } }, label: gpuCount >= 4 ? "Use vLLM in server mode" : "Use vLLM (colocate)" });
    if (trlVllm && rollout && rollout.engine === "vLLM" && !vllmServer && gpuCount >= 4 && !isRay)
      out.push({ stage, level: "change", title: `${tag}: give generation its own GPUs`, why: `With ${gpuCount} GPUs, run vLLM as a separate server on some of them and train on the rest. TRL's docs: server mode suits dedicated inference GPUs; colocate shares memory with training and can contend for it. The diagram then shows two pods.`,
        action: { kind: "slot", node: t.id, ref: "rollout", params: { vllm_mode: "server" } }, label: "Switch to vLLM server mode" });
    if (trlVllm && rollout && rollout.engine === "vLLM" && !vllmServer && gpuCount < 4)
      out.push({ stage, level: "ok", title: `${tag}: keep generation in the training pod`, why: `With ${gpuCount} GPU${gpuCount > 1 ? "s" : ""} there is no GPU to spare for a separate vLLM server; colocate mode (TRL's default) uses the same GPUs for both. Revisit at 4 or more GPUs.` });
    if (slots.ref && slots.ref.active && !lora && ["dpo", "ipo", "kto"].includes(m) && slots.ref.type_id === "reference_model")
      out.push({ stage, level: "change", title: `${tag}: precompute the reference`, why: "Offline preference methods need the reference model only to score the fixed dataset. Scoring it once before training frees the memory of a whole second model for the run (TRL: precompute_ref_log_probs).",
        action: { kind: "slot", node: t.id, ref: "ref", type_id: "ref_precomputed" }, label: "Use precomputed reference log-probs" });
    if (slots.ref && slots.ref.active && !lora && online && size && size >= 7)
      out.push({ stage, level: "consider", title: `${tag}: avoid a second ${size}B copy`, why: `The KL term keeps a frozen ${size}B reference in memory next to the policy. Training through a LoRA adapter makes the reference free (adapter off). For GRPO, beta 0 (TRL's default) drops it entirely.` });
    if ((rw.includes("reward_model_pretrained") || rw.includes("__stage_rm")) && online)
      out.push({ stage, level: "consider", title: `${tag}: serve the reward model on its own`, why: "A learned reward model only scores answers. Running it as its own inference Deployment (one GPU, more replicas when scoring is slow) keeps training GPUs for the policy, and the same server can be reused for Best-of-N and evaluation. In TRL this needs a reward function that calls the server over HTTP." });
    if (rw.includes("llm_judge_reward"))
      out.push({ stage, level: "ok", title: `${tag}: the judge is already outside the pod`, why: "An LLM judge is an API call (Amazon Bedrock or a vLLM Deployment), so it never uses the training GPUs." });
    if (m === "ppo" && !isRay && !((size && size >= 7) || gpuCount >= 8))
      out.push({ stage, level: "consider", title: `${tag}: generation is the slow part`, why: "TRL's PPO generates with the policy itself; its vLLM integration covers GRPO, RLOO and Online DPO only. For faster PPO rollouts, OpenRLHF and veRL run PPO with vLLM generation on separate GPUs." });
    if (m === "ppo" && !isRay && ((size && size >= 7) || gpuCount >= 8))
      out.push({ stage, level: "consider", title: `${tag}: run PPO on a Ray framework`, why: `PPO holds four models: policy, reference, critic and reward model. ${size ? `At ${size}B` : "At this scale"} that is usually too much for one process; OpenRLHF and veRL place each on its own GPU group (separate Ray worker pods). Change the framework icon on the trainer's add-ons to OpenRLHF or veRL.` });
    if (gpuCount > 8 && !isRay && !v.inEdges(t.id, "in_addons").some(e => v.byId[e.source.node] && v.byId[e.source.node].type_id === "deepspeed_zero"))
      out.push({ stage, level: "consider", title: `${tag}: shard across nodes`, why: `${gpuCount} GPUs means several nodes. Add DeepSpeed ZeRO / FSDP to the trainer so weights, gradients and optimizer state are split instead of copied on every GPU.` });
    if (!out.length) out.push({ stage, level: "ok", title: `${tag}: one pod is the right shape`, why: "Everything this stage needs fits in one training process, and splitting it would only add network hops." });
    return out;
  }
  // ---------------------------------------------------------------- diagram objects
  // Everything the architecture diagram draws besides the workloads: AWS services,
  // cluster add-ons, the namespace's configuration objects, node pools, and how they connect.
  function diagramObjects(nodes, pools, recipe, o) {
    const aws = [{ id: "s3", icon: "aws/Arch_Amazon-Simple-Storage-Service_48.svg", label: "Amazon S3", sub: "YOUR_BUCKET: data, checkpoints" },
      { id: "iam", icon: "aws/Res_AWS-Identity-Access-Management_Role_48.svg", label: "IAM role", sub: "S3 read/write for the pods" },
      { id: "ecr", icon: "aws/Arch_Amazon-Elastic-Container-Registry_48.svg", label: "Amazon ECR", sub: "trainer image" }];
    const external = [];
    if (o.usesHub) external.push({ id: "hub", label: "Hugging Face Hub", sub: "base models, datasets", mono: "HF" });
    if (o.tracker === "Weights & Biases") external.push({ id: "tracker", label: "Weights & Biases", sub: "run metrics", mono: "W&B" });
    if (nodes.some(n => n.id === "judge")) aws.push({ id: "judge", icon: "aws/Arch_Amazon-Bedrock_48.svg", label: "Judge model", sub: "Amazon Bedrock or a vLLM Deployment" });
    const addons = [{ id: "karpenter", label: "Karpenter", sub: "launches and removes nodes", mono: "K" },
      { id: "nvidia", label: "NVIDIA device plugin", sub: "exposes nvidia.com/gpu", mono: "NV" },
      { id: "s3csi", label: "Mountpoint S3 CSI driver", sub: "mounts S3 as a volume", mono: "CSI" },
      { id: "podid", label: "Pod Identity agent", sub: "gives pods the IAM role", mono: "ID" }];
    if (o.ray) addons.push({ id: "kuberay", label: "KubeRay operator", sub: "runs RayJobs", mono: "Ray" });
    if (o.sandbox) addons.push({ id: "gvisor", label: "gVisor (runsc)", sub: "sandboxed container runtime", mono: "gV" });
    const config = [{ id: "sa", icon: "k8s/sa.svg", label: "rl-trainer", sub: "ServiceAccount" },
      { id: "secret", icon: "k8s/secret.svg", label: "rl-canvas-tokens", sub: "Secret: HF_TOKEN" },
      { id: "cm", icon: "k8s/cm.svg", label: "rl-canvas-script", sub: "ConfigMap: train_trl.py" },
      { id: "pvc", icon: "k8s/pvc.svg", label: "rl-canvas-s3", sub: "PersistentVolumeClaim" },
      { id: "pv", icon: "k8s/pv.svg", label: "rl-canvas-s3", sub: "PersistentVolume (S3)" },
      { id: "netpol", icon: "k8s/netpol.svg", label: "network rules", sub: o.sandbox ? "same-namespace only; sandbox no egress" : "same-namespace only" },
      { id: "quota", icon: "k8s/quota.svg", label: "rl-canvas-quota", sub: "ResourceQuota: GPU ceiling" }];
    const poolList = pools.map(p => ({ id: "pool-" + p.family, family: p.family, label: `NodePool gpu-${p.family}`, gpu: true,
      sub: `${p.type} · up to ${p.gpus} GPU per node${p.nodes > 1 ? ` · ${p.nodes} nodes` : ""}`, taint: "taint nvidia.com/gpu: NoSchedule" }));
    if (nodes.some(n => n.group === "cpu")) poolList.push({ id: "pool-cpu", family: "cpu", label: "NodePool cpu", sub: "m / c instances", taint: "no taint" });
    const infraLinks = [
      { from: "sa", to: "iam", label: "Pod Identity: pods act as this role", kind: "security" },
      { from: "iam", to: "s3", label: "allows read/write", kind: "security" },
      { from: "pvc", to: "pv", label: "bound to", kind: "config" },
      { from: "pv", to: "s3", label: "mounted by the S3 CSI driver", kind: "data" },
      { from: "karpenter", to: "pools", label: "launches nodes for waiting pods", kind: "control" },
      { from: "ecr", to: "pools", label: "image pull", kind: "data" },
      { from: "cm", to: "workloads", label: "mounted at /app", kind: "config" },
      { from: "secret", to: "workloads", label: "env HF_TOKEN", kind: "security" },
      { from: "pvc", to: "workloads", label: "mounted at /checkpoints", kind: "data" },
    ];
    return { aws, external, addons, config, poolList, infraLinks };
  }
  // ---------------------------------------------------------------- manifests
  const header = (what) => `# ${what}\n# Generated by RL Post-Training Canvas. A starting point: review before applying.\n`;
  function namespaceYaml(gpus) {
    return header("Namespace, the service account the pods use to reach S3, and a GPU quota") + `apiVersion: v1
kind: Namespace
metadata:
  name: ${NS}
---
# Give this service account S3 access with EKS Pod Identity (or IRSA):
#   aws eks create-pod-identity-association --cluster-name YOUR_CLUSTER \\
#     --namespace ${NS} --service-account rl-trainer --role-arn YOUR_ROLE_ARN
apiVersion: v1
kind: ServiceAccount
metadata:
  name: rl-trainer
  namespace: ${NS}
---
# A ceiling on what this namespace may request, so a mistake cannot start 100 GPUs.
apiVersion: v1
kind: ResourceQuota
metadata:
  name: rl-canvas-quota
  namespace: ${NS}
spec:
  hard:
    requests.nvidia.com/gpu: "${Math.max(1, gpus)}"
    pods: "50"
`;
  }
  function secretsYaml(wandb) {
    return header("Tokens the pods read as environment variables. Fill in, or create with kubectl and do not commit real values.") + `# kubectl -n ${NS} create secret generic rl-canvas-tokens --from-literal=HF_TOKEN=... ${wandb ? "--from-literal=WANDB_API_KEY=..." : ""}
apiVersion: v1
kind: Secret
metadata:
  name: rl-canvas-tokens
  namespace: ${NS}
type: Opaque
stringData:
  HF_TOKEN: "REPLACE_ME"${wandb ? `
  WANDB_API_KEY: "REPLACE_ME"` : ""}
`;
  }
  function netpolYaml(sandbox) {
    let y = header("Network rules: only pods in this namespace may talk to each other") + `apiVersion: networking.k8s.io/v1
kind: NetworkPolicy
metadata:
  name: same-namespace-only
  namespace: ${NS}
spec:
  podSelector: {}
  policyTypes: [Ingress]
  ingress:
    - from:
        - podSelector: {}
`;
    if (sandbox) y += `---
# The code sandbox runs model-written code: it may receive requests but send nothing out.
apiVersion: networking.k8s.io/v1
kind: NetworkPolicy
metadata:
  name: sandbox-no-egress
  namespace: ${NS}
spec:
  podSelector:
    matchLabels: { app: code-sandbox }
  policyTypes: [Egress]
  egress: []
`;
    return y;
  }
  function storageYaml() {
    return header("S3 bucket mounted into pods with the Mountpoint for Amazon S3 CSI driver (EKS add-on aws-mountpoint-s3-csi-driver)") + `apiVersion: v1
kind: PersistentVolume
metadata:
  name: rl-canvas-s3
spec:
  capacity:
    storage: 1200Gi          # ignored by the driver, required by Kubernetes
  accessModes: [ReadWriteMany]
  storageClassName: ""
  claimRef:
    namespace: ${NS}
    name: rl-canvas-s3
  mountOptions:
    - allow-delete
    - region us-west-2       # your bucket's region
  csi:
    driver: s3.csi.aws.com
    volumeHandle: rl-canvas-s3
    volumeAttributes:
      bucketName: YOUR_BUCKET
---
apiVersion: v1
kind: PersistentVolumeClaim
metadata:
  name: rl-canvas-s3
  namespace: ${NS}
spec:
  accessModes: [ReadWriteMany]
  storageClassName: ""
  resources:
    requests:
      storage: 1200Gi
  volumeName: rl-canvas-s3
`;
  }
  function nodepoolsYaml(pools) {
    let y = header("Karpenter: how nodes are launched (EC2NodeClass) and which nodes may be launched (NodePools).\n# GPU nodes appear when a GPU pod is waiting and are removed 5 minutes after they are empty.") + `apiVersion: karpenter.k8s.aws/v1
kind: EC2NodeClass
metadata:
  name: rl-canvas
spec:
  role: "KarpenterNodeRole-YOUR_CLUSTER"
  amiSelectorTerms:
    - alias: al2023@latest        # with an alias Karpenter picks the matching variant, including the NVIDIA one for GPU types
  subnetSelectorTerms:
    - tags:
        karpenter.sh/discovery: "YOUR_CLUSTER"
  securityGroupSelectorTerms:
    - tags:
        karpenter.sh/discovery: "YOUR_CLUSTER"
  blockDeviceMappings:
    - deviceName: /dev/xvda
      ebs: { volumeSize: 200Gi, volumeType: gp3, encrypted: true }   # room for large container images
---
`;
    pools.forEach(p => {
      y += `apiVersion: karpenter.sh/v1
kind: NodePool
metadata:
  name: gpu-${p.family}
spec:
  template:
    spec:
      nodeClassRef:
        group: karpenter.k8s.aws
        kind: EC2NodeClass
        name: rl-canvas
      requirements:
        - key: karpenter.k8s.aws/instance-family
          operator: In
          values: ["${p.family}"]
        - key: karpenter.sh/capacity-type
          operator: In
          values: ["on-demand"]
      taints:
        - key: nvidia.com/gpu
          value: "true"
          effect: NoSchedule
  limits:
    nvidia.com/gpu: ${p.gpus * Math.max(1, p.nodes)}
  disruption:
    consolidationPolicy: WhenEmpty
    consolidateAfter: 5m
---
`;
    });
    return y + `apiVersion: karpenter.sh/v1
kind: NodePool
metadata:
  name: cpu
spec:
  template:
    spec:
      nodeClassRef:
        group: karpenter.k8s.aws
        kind: EC2NodeClass
        name: rl-canvas
      requirements:
        - key: karpenter.k8s.aws/instance-category
          operator: In
          values: ["m", "c"]
  limits:
    cpu: "64"
`;
  }
  function podCommon(perNode, family) {
    return `      serviceAccountName: rl-trainer
      nodeSelector:
        karpenter.k8s.aws/instance-family: ${family}
      tolerations:
        - key: nvidia.com/gpu
          operator: Exists
          effect: NoSchedule
      volumes:
        - name: s3
          persistentVolumeClaim:
            claimName: rl-canvas-s3
        - name: script
          configMap:
            name: rl-canvas-script
        - name: shm
          emptyDir:
            medium: Memory
            sizeLimit: 32Gi`;
  }
  function trainContainer(stage, s, perNode, extraEnv, cmd) {
    return `        - name: trainer
          image: ${TRAIN_IMAGE}
          workingDir: /checkpoints
          command: ["bash", "-c"]
          args:
            - ${cmd}
          securityContext:
            allowPrivilegeEscalation: false
            capabilities: { drop: [ALL] }
          env:
            - name: HF_TOKEN
              valueFrom: { secretKeyRef: { name: rl-canvas-tokens, key: HF_TOKEN, optional: true } }
            - name: WANDB_API_KEY
              valueFrom: { secretKeyRef: { name: rl-canvas-tokens, key: WANDB_API_KEY, optional: true } }
            - name: RLC_STAGE
              value: "${stage}"           # train_trl.py runs only this stage
            - name: HF_HOME
              value: /checkpoints/.hf-cache${extraEnv}
          resources:
            limits:
              nvidia.com/gpu: ${perNode}
          volumeMounts:
            - { name: s3, mountPath: /checkpoints }
            - { name: script, mountPath: /app }
            - { name: shm, mountPath: /dev/shm }`;
  }
  function jobYaml(stage, s, name, perNode, nodeCount, family, vllmServer) {
    const extra = vllmServer ? `
            - name: RLC_VLLM_SERVER
              value: http://vllm-${stage}:8000    # the trainer sets vllm_server_base_url to this` : "";
    if (nodeCount <= 1) {
      return header(`Stage ${stage}: ${s.name} — a Kubernetes Job on ${perNode} GPU(s)`) + `apiVersion: batch/v1
kind: Job
metadata:
  name: ${name}
  namespace: ${NS}
spec:
  backoffLimit: 0
  template:
    spec:
      restartPolicy: Never
${podCommon(perNode, family)}
      containers:
${trainContainer(stage, s, perNode, extra, `accelerate launch --num_processes ${perNode} /app/train_trl.py`)}
`;
    }
    return header(`Stage ${stage}: ${s.name} — ${nodeCount} pods × ${perNode} GPUs with torchrun (Indexed Job + headless Service)`) + `apiVersion: v1
kind: Service
metadata:
  name: ${name}
  namespace: ${NS}
spec:
  clusterIP: None
  selector:
    job-name: ${name}
---
apiVersion: batch/v1
kind: Job
metadata:
  name: ${name}
  namespace: ${NS}
spec:
  completionMode: Indexed
  completions: ${nodeCount}
  parallelism: ${nodeCount}
  backoffLimit: 0
  template:
    spec:
      subdomain: ${name}
      restartPolicy: Never
      affinity:
        podAntiAffinity:          # one training pod per GPU node
          requiredDuringSchedulingIgnoredDuringExecution:
            - labelSelector:
                matchLabels: { job-name: ${name} }
              topologyKey: kubernetes.io/hostname
${podCommon(perNode, family)}
      containers:
${trainContainer(stage, s, perNode, extra, `torchrun --nnodes ${nodeCount} --nproc_per_node ${perNode} --node_rank $JOB_COMPLETION_INDEX --master_addr ${name}-0.${name} --master_port 29500 /app/train_trl.py`)}
`;
  }
  function rayJobYaml(stage, s, name, perNode, nodeCount, family) {
    return header(`Stage ${stage}: ${s.name} on ${s.framework} — a KubeRay RayJob (needs the KubeRay operator)`) + `apiVersion: ray.io/v1
kind: RayJob
metadata:
  name: ${name}
  namespace: ${NS}
spec:
  entrypoint: >-
    echo "Replace with the ${s.framework} launch command for ${s.method}; settings are in recipe.json" && exit 1
  shutdownAfterJobFinishes: true
  ttlSecondsAfterFinished: 600
  rayClusterSpec:
    headGroupSpec:
      rayStartParams: {}
      template:
        spec:
          serviceAccountName: rl-trainer
          containers:
            - name: ray-head
              image: ${TRAIN_IMAGE}
              resources:
                limits: { cpu: "8", memory: 32Gi }
              volumeMounts:
                - { name: s3, mountPath: /checkpoints }
          volumes:
            - name: s3
              persistentVolumeClaim:
                claimName: rl-canvas-s3
    workerGroupSpecs:
      - groupName: gpu
        replicas: ${nodeCount}
        minReplicas: ${nodeCount}
        maxReplicas: ${nodeCount}
        rayStartParams: {}
        template:
          spec:
            serviceAccountName: rl-trainer
            nodeSelector:
              karpenter.k8s.aws/instance-family: ${family}
            tolerations:
              - key: nvidia.com/gpu
                operator: Exists
                effect: NoSchedule
            containers:
              - name: ray-worker
                image: ${TRAIN_IMAGE}
                resources:
                  limits:
                    nvidia.com/gpu: ${perNode}
                volumeMounts:
                  - { name: s3, mountPath: /checkpoints }
            volumes:
              - name: s3
                persistentVolumeClaim:
                  claimName: rl-canvas-s3
`;
  }
  function vllmYaml(stage, s, perNode, family, trainJob) {
    const model = s.model.fromStage ? `/checkpoints/${s.model.id}` : s.model.id;
    return header(`vLLM server for stage ${stage} (TRL vllm_mode="server"). Start it before the stage ${stage} Job.`) + `apiVersion: apps/v1
kind: Deployment
metadata:
  name: vllm-${stage}
  namespace: ${NS}
spec:
  replicas: 1
  selector:
    matchLabels: { app: vllm-${stage} }
  template:
    metadata:
      labels: { app: vllm-${stage} }
    spec:
      affinity:
        podAffinity:              # prefer the trainer's node, so weight updates stay on fast local links
          preferredDuringSchedulingIgnoredDuringExecution:
            - weight: 100
              podAffinityTerm:
                labelSelector:
                  matchLabels: { job-name: ${trainJob} }
                topologyKey: kubernetes.io/hostname
${podCommon(perNode, family)}
      containers:
        - name: vllm
          image: ${VLLM_IMAGE}
          command: ["vllm", "serve", "${model}", "--gpu-memory-utilization", "0.9",
                    "--tensor-parallel-size", "${perNode}",
                    "--weight-transfer-config", '{"backend": "nccl"}',
                    "--logprobs-mode", "processed_logprobs", "--port", "8000"]
          env:
            - { name: VLLM_SERVER_DEV_MODE, value: "1" }
            - { name: HF_HOME, value: /checkpoints/.hf-cache }
          ports: [{ containerPort: 8000 }]
          resources:
            limits:
              nvidia.com/gpu: ${perNode}
          volumeMounts:
            - { name: s3, mountPath: /checkpoints }
            - { name: shm, mountPath: /dev/shm }
---
apiVersion: v1
kind: Service
metadata:
  name: vllm-${stage}
  namespace: ${NS}
spec:
  selector: { app: vllm-${stage} }
  ports: [{ port: 8000, targetPort: 8000 }]
`;
  }
  function sandboxYaml() {
    return header("Isolated code runner for the unit-test reward. Uses gVisor; install it on a node group first (RuntimeClass gvisor).") + `apiVersion: node.k8s.io/v1
kind: RuntimeClass
metadata:
  name: gvisor
handler: runsc
---
apiVersion: apps/v1
kind: Deployment
metadata:
  name: code-sandbox
  namespace: ${NS}
spec:
  replicas: 2
  selector:
    matchLabels: { app: code-sandbox }
  template:
    metadata:
      labels: { app: code-sandbox }
    spec:
      runtimeClassName: gvisor
      automountServiceAccountToken: false
      containers:
        - name: runner
          image: YOUR_REGISTRY/code-sandbox:latest   # a small HTTP service that runs code against tests
          ports: [{ containerPort: 8080 }]
          resources:
            limits: { cpu: "2", memory: 2Gi }
          securityContext:
            runAsNonRoot: true
            allowPrivilegeEscalation: false
            readOnlyRootFilesystem: true
---
apiVersion: v1
kind: Service
metadata:
  name: code-sandbox
  namespace: ${NS}
spec:
  selector: { app: code-sandbox }
  ports: [{ port: 8080 }]
`;
  }
  function trackerYaml(b) {
    const img = b === "MLflow" ? "ghcr.io/mlflow/mlflow:latest" : "tensorflow/tensorflow:latest";
    const cmd = b === "MLflow" ? `["mlflow", "server", "--host", "0.0.0.0", "--port", "5000", "--backend-store-uri", "/checkpoints/mlruns"]`
      : `["tensorboard", "--logdir", "/checkpoints", "--host", "0.0.0.0", "--port", "5000"]`;
    return header(`${b} for run metrics`) + `apiVersion: apps/v1
kind: Deployment
metadata:
  name: tracker
  namespace: ${NS}
spec:
  replicas: 1
  selector:
    matchLabels: { app: tracker }
  template:
    metadata:
      labels: { app: tracker }
    spec:
      serviceAccountName: rl-trainer
      containers:
        - name: tracker
          image: ${img}
          command: ${cmd}
          ports: [{ containerPort: 5000 }]
          volumeMounts:
            - { name: s3, mountPath: /checkpoints }
      volumes:
        - name: s3
          persistentVolumeClaim:
            claimName: rl-canvas-s3
---
apiVersion: v1
kind: Service
metadata:
  name: tracker
  namespace: ${NS}
spec:
  selector: { app: tracker }
  ports: [{ port: 5000 }]
`;
  }
  function evalYaml(recipe, pool) {
    const last = recipe.stages[recipe.stages.length - 1];
    return header("Evaluation of the final checkpoint on held-out prompts") + `apiVersion: batch/v1
kind: Job
metadata:
  name: evaluation
  namespace: ${NS}
spec:
  backoffLimit: 0
  template:
    spec:
      restartPolicy: Never
${podCommon(1, pool.family)}
      containers:
        - name: eval
          image: ${TRAIN_IMAGE}
          command: ["bash", "-c", "echo 'Run your evaluation of /checkpoints/${last ? last.output_dir : "MODEL"} here' && exit 1"]
          resources:
            limits:
              nvidia.com/gpu: 1
          volumeMounts:
            - { name: s3, mountPath: /checkpoints }
`;
  }
  function serveYaml(recipe, engine, replicas, pool) {
    const last = recipe.stages[recipe.stages.length - 1];
    const model = `/checkpoints/${last ? last.output_dir : "MODEL"}`;
    const cmd = engine === "SGLang" ? `["python3", "-m", "sglang.launch_server", "--model-path", "${model}", "--host", "0.0.0.0", "--port", "8000"]`
      : `["vllm", "serve", "${model}", "--port", "8000"]`;
    const img = engine === "SGLang" ? "lmsysorg/sglang:latest" : VLLM_IMAGE;
    return header(`Serve the trained policy with ${engine}`) + `apiVersion: apps/v1
kind: Deployment
metadata:
  name: serve-policy
  namespace: ${NS}
spec:
  replicas: ${replicas}
  selector:
    matchLabels: { app: serve-policy }
  template:
    metadata:
      labels: { app: serve-policy }
    spec:
      topologySpreadConstraints:  # spread replicas across Availability Zones
        - maxSkew: 1
          topologyKey: topology.kubernetes.io/zone
          whenUnsatisfiable: ScheduleAnyway
          labelSelector:
            matchLabels: { app: serve-policy }
${podCommon(1, pool.family)}
      containers:
        - name: server
          image: ${img}
          command: ${cmd}
          ports: [{ containerPort: 8000 }]
          resources:
            limits:
              nvidia.com/gpu: 1
          volumeMounts:
            - { name: s3, mountPath: /checkpoints }
            - { name: shm, mountPath: /dev/shm }
---
apiVersion: v1
kind: Service
metadata:
  name: serve-policy
  namespace: ${NS}
spec:
  selector: { app: serve-policy }
  ports: [{ port: 8000 }]
`;
  }
  function scriptConfigMap(script) {
    const body = script.split("\n").map(l => "    " + l).join("\n");
    return header("The exported TRL script, mounted at /app/train_trl.py") + `apiVersion: v1
kind: ConfigMap
metadata:
  name: rl-canvas-script
  namespace: ${NS}
data:
  train_trl.py: |
${body}
`;
  }
  function dockerfile() {
    return `# Trainer image. vLLM's image already has CUDA, PyTorch and vLLM; add TRL on top.
FROM ${VLLM_IMAGE}
RUN pip install --no-cache-dir "trl[vllm]==1.20.*" peft accelerate datasets math-verify
WORKDIR /app
ENTRYPOINT []
`;
  }
  function readme(names, warnings) {
    return `# Kubernetes (Amazon EKS) starter manifests

Generated by RL Post-Training Canvas from the pipeline on the canvas. Review every file before applying.

## Before you start
- An EKS cluster with Karpenter, an EC2NodeClass named "default", and the NVIDIA device plugin.
- The Mountpoint for Amazon S3 CSI driver add-on, a bucket, and an IAM role for the rl-trainer service account (EKS Pod Identity agent add-on).
- A CNI that enforces NetworkPolicy (the Amazon VPC CNI with network policy enabled, or Calico).
- gVisor (runsc) installed on the CPU nodes, only if the code sandbox is used.
- The KubeRay operator, only if a stage runs on veRL or OpenRLHF.
- Build and push the trainer image from the Dockerfile, then replace YOUR_REGISTRY, YOUR_BUCKET and YOUR_CLUSTER.

## What the numbers mean
The number at the front of each file is its place in the apply order; files sort by name in that order.
- 00–09: shared things every workload needs: namespace and access, secrets, S3 storage, node pools, network rules, the training script, then shared services (code sandbox, tracker).
- 1N: training stage N. 1N-stageN-1 is its vLLM server (only when the trainer uses vLLM server mode), 1N-stageN-2 is the training job itself. Stage 1 is 11, stage 2 is 12, and so on.
- 90: evaluation of the final checkpoint. 95: serving.

## Apply in this order
${names.filter(n => n.endsWith(".yaml")).map(n => "kubectl apply -f " + n).join("\n")}

Training stages run one after another: wait for each stage's Job to finish before applying the next
(kubectl -n ${NS} wait --for=condition=complete job/<name> --timeout=24h).
The exported script holds every stage; each Job sets RLC_STAGE so its pod runs only its own stage.

## Things to check
${warnings.length ? warnings.map(w => "- " + w).join("\n") : "- Nothing flagged."}
- Delete the namespace when you are done so GPU nodes are released: kubectl delete namespace ${NS}
`;
  }

  return { build, GPU };
});
