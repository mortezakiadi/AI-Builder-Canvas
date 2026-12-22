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
    const warnings = [];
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
      const inside = ["policy (trainable)"];
      if (slots.ref && slots.ref.active) inside.push(slots.ref.type_id === "ref_precomputed" ? "reference log-probs (precomputed)" : "reference (frozen)");
      if (slots.critic && slots.critic.active) inside.push("critic (trainable)");
      if (rollout && !vllmServer) inside.push(rollout.engine === "vLLM" ? "vLLM engine (colocated)" : "generation (HF)");
      const rw = (s.rewards || []).map(r => r.type_id);
      if (rw.some(x => ["answer_verifier", "format_reward", "length_penalty"].includes(x))) inside.push("reward functions (Python)");
      if (rw.includes("reward_model_pretrained") || rw.includes("__stage_rm")) inside.push("reward model (frozen)");
      const wid = `w${stage}`;
      nodes.push({ id: wid, kind: isRay ? "rayjob" : (nodeCount > 1 ? "indexedjob" : "job"), label: `Stage ${stage}: ${s.name}`,
        sub: `${isRay ? "RayJob (KubeRay)" : nodeCount > 1 ? `Indexed Job, ${nodeCount} pods` : "Job, 1 pod"} · ${gpuCount} × ${gpuType.split(" ")[0]} (${g.family})`,
        inside, group: "gpu", stage, family: g.family });
      links.push({ from: lastCkpt || (s.model.fromStage ? "s3" : (usesHub ? "hub" : "s3")), to: wid, label: lastCkpt ? `checkpoint of stage ${stage - 1}` : "base model", kind: "data" });
      if (s.data.dataset) links.push({ from: /^s3:|^\//.test(s.data.dataset) || !usesHub ? "s3" : "hub", to: wid, label: "training data", kind: "data" });
      links.push({ from: wid, to: "s3", label: `checkpoint → /checkpoints/${s.output_dir}`, kind: "data" });
      lastCkpt = wid;

      // vLLM server mode: its own Deployment on its own GPUs
      if (vllmServer) {
        const vid = `vllm${stage}`;
        nodes.push({ id: vid, kind: "deployment", label: `vLLM server for stage ${stage}`, sub: `Deployment + Service · ${perNode} × ${gpuType.split(" ")[0]}`, group: "gpu", stage, family: g.family });
        links.push({ from: wid, to: vid, label: "prompts → answers", kind: "data" });
        links.push({ from: wid, to: vid, label: "new weights after each update (NCCL)", kind: "sync" });
        pools[g.family].gpus = Math.min(g.max, pools[g.family].gpus + perNode);
        files[`k8s/${10 + stage}a-vllm-${stage}.yaml`] = vllmYaml(stage, s, perNode, g.family);
      }
      // code sandbox and judge
      if (rw.includes("unit_test_reward")) {
        if (!nodes.some(n => n.id === "sandbox")) {
          nodes.push({ id: "sandbox", kind: "deployment", label: "Code sandbox", sub: "Deployment · gVisor (runsc) · CPU", group: "cpu" });
          files["k8s/03-sandbox.yaml"] = sandboxYaml();
        }
        links.push({ from: wid, to: "sandbox", label: "run tests", kind: "data" });
      }
      if (rw.includes("llm_judge_reward")) {
        if (!nodes.some(n => n.id === "judge")) nodes.push({ id: "judge", kind: "external", label: "Judge model endpoint", sub: "Amazon Bedrock or a vLLM Deployment", group: "external" });
        links.push({ from: wid, to: "judge", label: "score answers", kind: "data" });
      }
      files[`k8s/${10 + stage}b-${name}.yaml`] = isRay ? rayJobYaml(stage, s, name, perNode, nodeCount, g.family)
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
      else { nodes.push({ id: "tracker", kind: "deployment", label: b, sub: "Deployment + Service · CPU", group: "cpu" }); files["k8s/04-tracker.yaml"] = trackerYaml(b); }
      recipe.stages.forEach((s, i) => links.push({ from: `w${i + 1}`, to: "tracker", label: "metrics", kind: "metric" }));
    }
    const evals = v.nodes.filter(n => ["benchmark_eval", "win_rate_eval", "safety_eval", "final_checker"].includes(n.type_id));
    if (evals.length && lastCkpt) {
      nodes.push({ id: "eval", kind: "job", label: "Evaluation", sub: `Job · 1 GPU · ${evals.map(e => v.comp(e).display_name.split(" (")[0]).join(", ")}`, group: "gpu" });
      links.push({ from: "s3", to: "eval", label: "final checkpoint + held-out prompts", kind: "data" });
      links.push({ from: "eval", to: "s3", label: "scores", kind: "data" });
      files["k8s/90-eval.yaml"] = evalYaml(recipe, Object.values(pools)[0] || { family: "g6e" });
    }
    const serve = v.nodes.find(n => n.type_id === "serve_policy");
    if (serve && lastCkpt) {
      const replicas = Number(P(serve, "replicas")) || 1;
      nodes.push({ id: "serve", kind: "deployment", label: `Serving (${P(serve, "engine")})`, sub: `Deployment + Service · ${replicas} replica${replicas > 1 ? "s" : ""} · 1 GPU each`, group: "gpu" });
      links.push({ from: "s3", to: "serve", label: "final weights", kind: "data" });
      files["k8s/95-serve.yaml"] = serveYaml(recipe, P(serve, "engine"), replicas, Object.values(pools)[0] || { family: "g6e" });
    }
    if (!pools.g6e && (evals.length || serve) && !Object.keys(pools).length) pools.g6e = { family: "g6e", gpus: 1, nodes: 1, type: "L40S 48GB" };

    files["k8s/00-namespace.yaml"] = namespaceYaml();
    files["k8s/01-storage.yaml"] = storageYaml();
    files["k8s/02-nodepools.yaml"] = nodepoolsYaml(Object.values(pools));
    files["k8s/05-configmap-script.yaml"] = scriptConfigMap(R.trlScript(recipe));
    files["k8s/Dockerfile"] = dockerfile();
    files["k8s/README.md"] = readme(Object.keys(files).sort(), warnings);
    const ordered = Object.fromEntries(Object.keys(files).sort().map(k => [k, files[k]]));
    return { nodes, links, files: ordered, warnings, pools: Object.values(pools), stages: recipe.stages.length };
  }

  // ---------------------------------------------------------------- manifests
  const header = (what) => `# ${what}\n# Generated by RL Post-Training Canvas. A starting point: review before applying.\n`;
  function namespaceYaml() {
    return header("Namespace and the service account the pods use to read and write S3") + `apiVersion: v1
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
`;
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
    let y = header("Karpenter node pools: GPU nodes appear when a GPU pod is waiting and go away when it is done.\n# Assumes an EC2NodeClass named \"default\" and the NVIDIA device plugin on the cluster.");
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
        name: default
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
        name: default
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
          env:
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
  function vllmYaml(stage, s, perNode, family) {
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
- The Mountpoint for Amazon S3 CSI driver add-on, a bucket, and an IAM role for the rl-trainer service account (EKS Pod Identity).
- The KubeRay operator, only if a stage runs on veRL or OpenRLHF.
- Build and push the trainer image from the Dockerfile, then replace YOUR_REGISTRY, YOUR_BUCKET and YOUR_CLUSTER.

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
