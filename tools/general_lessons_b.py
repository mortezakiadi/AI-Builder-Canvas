r"""Lessons for the general AI building blocks, part B: inference, serving,
hardware, memory, networking, context, evaluation, agents, multimodal, safety,
AWS, and the parts that live inside the new general boxes.
"""
from pieces import C

G = {}

# --------------------------------------------------------------------------- Inference Optimization
G["kv_cache_inference"] = {"tex": [r"\text{bytes} = 2 \times L \times H_{kv} \times d_{\text{head}} \times T \times B \times \text{bytes per value}"],
                           "plain": "The KV cache stores keys and values (the 2) for every layer L, key/value head, position T and request B. It is often the biggest memory cost of serving.",
                           "example": "Llama-style 8B: 32 layers, 8 KV heads, 128 per head, 8,192 tokens, 1 request, 2 bytes: 2 × 32 × 8 × 128 × 8192 × 2 = 1.07 GB.",
                           "role": "Inside the inference server, attached to attention."}
G["paged_attention"] = {"plain": "Stores the KV cache in fixed-size blocks, like pages of virtual memory, so requests of different lengths share GPU memory with little waste. vLLM introduced it.", "role": "Inside the inference server."}
G["continuous_batching"] = {"plain": "Adds new requests to the running batch as soon as others finish, at every generation step, instead of waiting for the whole batch to end. Keeps the GPU busy.", "role": "Inside the inference server's scheduler."}
G["speculative_decoding"] = {"tex": [r"\text{accept draft token } x \text{ with probability } \min\!\left(1, \frac{p(x)}{q(x)}\right)"],
                             "plain": "A small draft model guesses the next few tokens; the large target model checks them all in one pass. A guess is kept with probability target ÷ draft (p/q), which keeps the output identical in distribution to the large model alone.",
                             "role": "In the inference server, around the main model."}
G["prompt_prefix_caching"] = {"plain": "Keeps the KV cache of a prompt prefix that many requests share (a long system prompt, a document) so it is computed once.", "role": "Inside the inference server."}
G["model_distillation"] = {"tex": [r"[[L]] = (1-\alpha)\,[[L]]_{\text{CE}}(y, p_s) + \alpha\, T^{2}\, D_{\mathrm{KL}}\!\left(\operatorname{softmax}(z_t/T) \,\|\, \operatorname{softmax}(z_s/T)\right)"],
                           "parts": {"L": {"tex": r"\mathcal{L}", "color": C["agg"], "name": "The loss"}},
                           "plain": "Train a small student to match a large frozen teacher's softened probabilities (temperature T) as well as the true labels. Open the box to see which part is frozen.",
                           "role": "After a large model exists; produces a smaller one for serving."}
G["weight_pruning"] = {"tex": [r"\text{keep } w \text{ if } |w| \ge \tau"], "plain": "Remove (set to zero) the weights with the smallest size, then often fine-tune briefly to recover accuracy.", "role": "Applied to a trained model before serving."}
G["sparsity"] = {"plain": "Structured patterns of zero weights the hardware can skip. NVIDIA's 2:4 sparsity keeps 2 of every 4 weights.", "role": "Applied to a trained model before serving."}
G["tensorrt_graph_compilation"] = {"plain": "NVIDIA TensorRT compiles the model graph into fused, hardware-tuned kernels for inference.", "role": "Before serving on NVIDIA GPUs."}
G["cuda_graphs"] = {"plain": "Records a sequence of GPU kernel launches once and replays it, removing the CPU launch overhead that dominates small decode steps.", "role": "Inside the inference server."}
G["tensor_parallel_inference"] = {"plain": "Splits each layer's matrices across several GPUs at serving time so a model too large for one GPU can run, and each token is faster.", "role": "Inside the inference server."}
G["model_sharding_inference"] = {"plain": "Places different parts of the model on different devices (GPUs, CPU, disk) so it fits at all.", "role": "Inside the inference server."}

# --------------------------------------------------------------------------- Serving & Runtime
G["inference_server_vllm"] = {"plain": "vLLM: an open-source LLM server built around paged attention and continuous batching, with an OpenAI-compatible API. Open the box to see what it runs.", "role": "Between the model registry and the API endpoint."}
G["inference_server_sglang"] = {"plain": "SGLang: an LLM server that keeps the shared start of many prompts in a prefix cache (RadixAttention), so a system prompt or a long shared context is computed once and reused.", "role": "Between the model registry and the API endpoint, like vLLM."}
G["inference_server_tgi"] = {"plain": "Hugging Face Text Generation Inference: an LLM server with continuous batching and streaming.", "role": "Between the model registry and the API endpoint."}
G["inference_server_triton"] = {"plain": "NVIDIA Triton Inference Server: serves many model types and frameworks with dynamic batching.", "role": "Between the model registry and the API endpoint."}
G["model_registry"] = {"plain": "A versioned store of trained models with their metadata, so you know exactly which weights are deployed.", "role": "Between training and serving."}
G["inference_endpoint_api"] = {"plain": "The HTTP endpoint applications call to get model outputs.", "role": "In front of the inference server."}
G["request_queue"] = {"tex": [r"L = \lambda\, W"], "plain": "Holds incoming requests until a server is free. Little's law: the average number waiting L equals the arrival rate λ times the average wait W.",
                      "example": "20 requests per second, each waiting 0.5 s on average: 10 requests in the queue.", "role": "Between the endpoint and the servers."}
G["batch_scheduler"] = {"plain": "Decides which waiting requests run together on the GPU, trading latency for throughput.", "role": "Inside the inference server."}
G["load_balancer"] = {"plain": "Spreads requests across several server replicas.", "role": "In front of the replicas."}
G["autoscaler"] = {"tex": [r"\text{replicas} = \left\lceil \text{current} \times \frac{\text{current metric}}{\text{target metric}} \right\rceil"],
                   "plain": "Adds or removes replicas to keep a metric (GPU use, queue length) near a target. This is the Kubernetes Horizontal Pod Autoscaler rule.",
                   "example": "3 replicas at 90% GPU use with a 60% target: ⌈3 × 90 / 60⌉ = 5 replicas.", "role": "Watches the servers and resizes the pool."}
G["token_streaming"] = {"plain": "Sends each token to the client as soon as it is generated, so the user starts reading immediately.", "role": "Between the server and the client."}

# --------------------------------------------------------------------------- Hardware & Compute
G["gpu_a100"] = {"plain": "NVIDIA A100: the 2020 data-centre GPU (Ampere), with 40 or 80 GB of memory. Still common for training and serving.", "role": "Provides compute to training or serving."}
G["gpu_h100"] = {"plain": "NVIDIA H100: the 2022 data-centre GPU (Hopper) with 80 GB of memory and FP8 support; much faster than A100 for transformers.", "role": "Provides compute to training or serving."}
G["gpu_consumer"] = {"plain": "A desktop GPU (for example 24 GB). Enough for small models, LoRA/QLoRA fine-tuning and local inference.", "role": "Provides compute for small jobs."}
G["tpu"] = {"plain": "Google's tensor processing unit, built for large matrix multiplications and programmed through XLA.", "role": "Provides compute on Google Cloud."}
G["cpu"] = {"plain": "The general processor. Runs data loading, tokenization, orchestration, and small or heavily quantised models.", "role": "Everywhere, beside the accelerators."}
G["inferentia"] = {"plain": "AWS Inferentia: an AWS-designed chip for low-cost inference, used through the AWS Neuron SDK.", "role": "Provides compute to serving on AWS."}
G["trainium"] = {"plain": "AWS Trainium: an AWS-designed chip for training, used through the AWS Neuron SDK.", "role": "Provides compute to training on AWS."}
G["gpu_cluster_node"] = {"plain": "One server holding several GPUs (often 8) linked by NVLink, plus CPUs, memory and network cards.", "role": "The unit you schedule training jobs on."}
G["host_memory_ram"] = {"plain": "The server's CPU memory. Much larger than GPU memory but much slower to reach; used for offloading and data loading.", "role": "Beside the GPUs."}
G["gpu_memory_hbm"] = {"tex": [r"\text{time per decode step} \gtrsim \frac{\text{bytes of weights read}}{\text{memory bandwidth}}"],
                       "plain": "The GPU's own high-bandwidth memory. Generating each token reads every weight once, so decode speed is usually limited by how fast this memory can be read, not by compute.",
                       "role": "Inside each GPU."}

# --------------------------------------------------------------------------- Memory Management
G["vram_allocation"] = {"tex": [r"\text{GPU memory} \approx \text{weights} + \text{gradients} + \text{optimizer state} + \text{activations} + \text{KV cache}"],
                        "plain": "Everything a job keeps on the GPU at once. Planning which of these you can shrink (LoRA, sharding, checkpointing, quantisation) is most of fitting a model.",
                        "role": "The budget every training and serving design must fit."}
G["kv_cache_memory_budget"] = {"tex": [r"\text{bytes} = 2 \times L \times H_{kv} \times d_{\text{head}} \times T \times B \times \text{bytes per value}"],
                               "plain": "How much memory is left for the KV cache after the weights, which sets how many requests and how many tokens can run at once.", "role": "Inside the inference server."}
G["activation_memory"] = {"plain": "The intermediate values saved in the forward pass so the backward pass can compute gradients. Grows with batch size × sequence length × layers.", "role": "During training."}
G["gradient_optimizer_state_memory"] = {"tex": [r"\underbrace{2}_{\text{bf16 weights}} + \underbrace{2}_{\text{bf16 grads}} + \underbrace{4}_{\text{fp32 master}} + \underbrace{4 + 4}_{\text{Adam } m, v} = 16 \text{ bytes per parameter}"],
                                        "plain": "Mixed-precision training with Adam keeps about 16 bytes for every parameter, before activations.",
                                        "example": "A 7B model: 7 × 16 = 112 GB, more than one 80 GB GPU.", "role": "During training."}
G["cpu_offloading"] = {"plain": "Moves optimizer state or weights to CPU memory when not in use, trading speed for fitting a bigger model.", "role": "Applied to training or inference."}
G["disk_nvme_offloading"] = {"plain": "Pushes the same data further, to fast NVMe disks (DeepSpeed ZeRO-Infinity). Slower again, but almost unlimited.", "role": "Applied to training."}
G["memory_mapped_weights"] = {"plain": "Maps the weight file into memory so the operating system loads pages only when they are touched. Fast start-up and shared memory between processes.", "role": "When loading a model."}
G["paging_virtual_memory_attention"] = {"plain": "Treats KV-cache memory like an operating system's virtual memory: blocks are allocated on demand and mapped through a table.", "role": "Inside the inference server."}
G["memory_fragmentation_mgmt"] = {"plain": "Avoids lots of small unusable gaps in GPU memory, for example with fixed-size blocks or a caching allocator.", "role": "Inside the training or serving runtime."}

# --------------------------------------------------------------------------- Networking & Interconnect
G["nvlink"] = {"plain": "NVIDIA's direct GPU-to-GPU link inside a server, many times faster than PCIe. What makes tensor parallelism practical.", "role": "Between the GPUs of one node."}
G["infiniband"] = {"plain": "A high-bandwidth, low-latency network between servers, used for multi-node training.", "role": "Between nodes."}
G["rdma"] = {"plain": "Remote direct memory access: one machine reads another's memory without involving either CPU, cutting latency.", "role": "Used by InfiniBand and similar networks."}
G["nccl"] = {"plain": "NVIDIA's library for collective operations (all-reduce, all-gather) across GPUs and nodes.", "role": "Under the distributed training framework."}
G["all_reduce"] = {"tex": [r"\text{each GPU sends } \frac{2(N-1)}{N}\, S \text{ bytes}"],
                   "plain": "Every GPU ends up with the sum (or average) of all GPUs' values. The ring algorithm sends about twice the data size S per GPU, almost independent of N.",
                   "example": "Averaging 14 GB of gradients across 8 GPUs: each sends 2 × 7/8 × 14 = 24.5 GB per step.", "role": "In data-parallel training, after the backward pass."}
G["all_gather_reduce_scatter"] = {"plain": "All-gather gives every GPU every shard; reduce-scatter sums values and leaves each GPU with one shard of the result. FSDP and ZeRO-3 use both every layer.", "role": "In sharded training."}
G["parameter_server"] = {"plain": "An older design: central servers hold the weights; workers pull weights and push gradients.", "role": "Between workers in older distributed training."}
G["node_interconnect"] = {"plain": "Whatever links the servers: InfiniBand, RoCE or Ethernet with EFA on AWS.", "role": "Between nodes."}
G["network_topology_fabric"] = {"plain": "How the switches and links are arranged (for example fat-tree or rail-optimised), which decides how fast collectives run at scale.", "role": "The whole cluster network."}

# --------------------------------------------------------------------------- Context Management
G["context_window"] = {"plain": "The most tokens the model can attend to at once, prompt plus answer.", "role": "A limit on every prompt."}
G["prompt_template"] = {"plain": "A fixed text pattern with slots (instructions, examples, the user's input) that is filled in before calling the model.", "role": "Before the model call."}
G["context_chunking"] = {"tex": [r"\text{chunks} = \left\lceil \frac{L - o}{c - o} \right\rceil"],
                         "plain": "Split a long document of length L into pieces of size c that overlap by o, so each fits the embedding model and no sentence is cut without context.",
                         "example": "L = 10,000 tokens, c = 500, o = 50: ⌈9,950 / 450⌉ = 23 chunks.", "role": "Before embedding documents for retrieval."}
G["retriever_rag"] = {"tex": [r"\operatorname{top-}k \;\; \cos(q, d) = \frac{q \cdot d}{\|q\|\,\|d\|}"],
                      "plain": "Embed the question, find the k stored chunks whose vectors point most nearly the same way (cosine similarity), optionally re-rank them, and pass them to the model as context. Open the box for the steps.",
                      "role": "Between the user's question and the model's prompt."}
G["vector_store"] = {"tex": [r"\cos(q, d) = \frac{q \cdot d}{\|q\|\,\|d\|}"], "plain": "A database that stores vectors and finds the nearest ones to a query fast, with approximate search (HNSW, IVF).", "role": "Inside retrieval."}
G["embedding_model"] = {"plain": "A model that turns text into a vector so that similar meanings get nearby vectors. Usually used frozen for retrieval.", "role": "Before the vector store, for both documents and questions."}
G["context_compression"] = {"plain": "Shortens retrieved text or conversation history (summarising, dropping low-value sentences) so more fits in the window.", "role": "Between retrieval and the prompt."}
G["long_context_extension"] = {"tex": [r"t' = t \cdot \frac{L_{\text{train}}}{L_{\text{new}}}"],
                               "plain": "Lets a model handle longer inputs than it was trained on, for example by squeezing RoPE positions back into the trained range (position interpolation) and a short fine-tune.",
                               "example": "Trained on 4,096 tokens, extended to 16,384: position 8,000 is treated like position 2,000.", "role": "A change to the positional encoding plus fine-tuning."}
G["conversation_memory_buffer"] = {"plain": "Keeps recent turns of a conversation (and maybe summaries of older ones) to include in the next prompt.", "role": "Before each model call in a chat app."}
G["context_ranking_reranker"] = {"plain": "A model that reads the question and each retrieved chunk together and scores how relevant the chunk is. More accurate than vector similarity, but slower, so it re-sorts a short list.", "role": "After the vector store, before the prompt."}

# --------------------------------------------------------------------------- Evaluation & Observability
G["benchmark_suite"] = {"plain": "A fixed set of tasks with known answers used to compare models.", "role": "After training."}
G["evaluation_harness"] = {"plain": "Software that runs a model over benchmarks the same way every time and reports scores, so results are comparable.", "role": "After training."}
G["metric_perplexity"] = {"tex": [r"\operatorname{PPL} = \exp\!\left(-\frac{1}{N}\sum_{t=1}^{N} \log p(x_t \mid x_{<t})\right)"],
                          "plain": "The exponential of the average next-token loss. Read it as \"how many tokens the model is choosing between, on average\". Lower is better.",
                          "example": "An average loss of 2.0 gives a perplexity of e² = 7.4.", "role": "On held-out text during or after training."}
G["metric_accuracy_f1"] = {"tex": [r"F_1 = \frac{2\,P\,R}{P + R}, \qquad P = \frac{TP}{TP + FP}, \quad R = \frac{TP}{TP + FN}"],
                           "plain": "Precision P is how many of the things you flagged were right; recall R is how many of the right things you flagged. F1 balances the two.",
                           "example": "TP = 40, FP = 10, FN = 20: P = 0.8, R = 0.67, F1 = 0.73.", "role": "On held-out labelled data."}
G["llm_as_judge"] = {"plain": "A strong model scores or compares answers against a rubric. Fast and cheap, but biased toward longer answers and the first position.", "role": "After generation, as an evaluator."}
G["logging"] = {"plain": "Records events and metrics over time.", "role": "Everywhere."}
G["tracing"] = {"plain": "Follows one request through every step (retrieval, model call, tool call) with timings, to find slow or failing steps.", "role": "Across a serving or agent pipeline."}
G["monitoring_dashboards"] = {"plain": "Charts and alerts over metrics like latency, errors, cost and quality.", "role": "Fed by logging and evaluation."}
G["guardrails_safety_filter"] = {"plain": "Checks inputs and outputs against rules (harmful content, PII, topics) and blocks or rewrites them.", "role": "Before and after the model call."}

# --------------------------------------------------------------------------- Orchestration & Agents
G["agent"] = {"plain": "A loop around a model: plan, call a tool, read the result, decide the next step, until the task is done. Open the box for its parts.", "role": "On top of a model and its tools."}
G["tool_function_calling"] = {"plain": "The model writes a structured call (a function name and arguments); the application runs it and gives the result back.", "role": "Inside an agent."}
G["prompt_chain_workflow"] = {"plain": "A fixed sequence of model calls where each step's output feeds the next prompt.", "role": "Instead of, or inside, an agent."}
G["router_dispatcher"] = {"plain": "Sends each request to the right model, prompt or tool, by rules or by a small classifier.", "role": "In front of several models or workflows."}
G["planner"] = {"plain": "Breaks a task into steps before acting.", "role": "Inside an agent, before tool calls."}
G["memory_store_agent"] = {"plain": "Long-term storage the agent can write to and read from across steps or sessions.", "role": "Inside an agent."}
G["guardrail_policy"] = {"plain": "Rules the agent must follow: allowed tools, spending limits, actions that need a human's approval.", "role": "Inside an agent, around every action."}

# --------------------------------------------------------------------------- Multimodal & Vision
G["vision_encoder_vit"] = {"tex": [r"N = \frac{H \times W}{P^{2}}"], "plain": "A vision transformer cuts the image into P × P patches, turns each into a token, and runs transformer blocks over them.",
                           "example": "A 224 × 224 image with 16 × 16 patches: 224² / 16² = 196 tokens.", "role": "Turns images into vectors for a VLM or classifier."}
G["image_patch_embedding"] = {"tex": [r"z_i = x_{p,i}\,E + E_{\text{pos},i}"], "plain": "Flatten each patch, multiply by a learned matrix E, and add a position vector.", "role": "The first layer of a vision transformer."}
G["clip_encoder"] = {"tex": [r"[[L]] = -\frac{1}{N}\sum_{i} \log \frac{e^{\cos(v_i, t_i)/\tau}}{\sum_{j} e^{\cos(v_i, t_j)/\tau}}"],
                     "parts": {"L": {"tex": r"\mathcal{L}", "color": C["agg"], "name": "The loss"}},
                     "plain": "CLIP trains an image encoder and a text encoder so that each image's vector is closest to its own caption's vector and far from the other captions in the batch.",
                     "role": "Turns images (and text) into comparable vectors."}
G["vision_language_projector"] = {"tex": [r"h = W\,v"], "plain": "A small learned layer (or two) that maps the vision encoder's vectors into the language model's embedding space. Often the only part trained at first.", "role": "Between the vision encoder and the language model."}
G["multimodal_cross_attention"] = {"tex": [r"\operatorname{softmax}\!\left(\frac{Q_{\text{text}}K_{\text{img}}^{\top}}{\sqrt{d_k}}\right)V_{\text{img}}"],
                                   "plain": "Text tokens ask questions (queries) of the image tokens (keys and values), pulling in visual information.", "role": "Inside the language model's blocks in cross-attention VLMs."}
G["audio_encoder_whisper"] = {"plain": "Turns audio into a log-mel spectrogram (energy per frequency band over time) and encodes it with a transformer.", "role": "Turns speech into vectors for transcription or a speech model."}
G["speech_to_text"] = {"plain": "Transcribes speech into text.", "role": "Before a text model in a voice pipeline."}
G["text_to_speech"] = {"plain": "Turns text into spoken audio.", "role": "After a text model in a voice pipeline."}
G["image_tokenizer_vqvae"] = {"tex": [r"z_q = e_{k^{*}}, \qquad k^{*} = \arg\min_{k} \| z - e_k \|"], "plain": "Encode an image into vectors and snap each to the nearest entry of a learned codebook, giving discrete image tokens a transformer can model.", "role": "Turns images into tokens."}
G["video_frame_encoder"] = {"plain": "Samples frames from a video and encodes each (and sometimes their motion) into vectors.", "role": "Turns video into vectors for a VLM."}
G["ocr_module"] = {"plain": "Reads printed or handwritten text out of an image.", "role": "Before a text model when inputs are scans or screenshots."}
G["diffusion_unet"] = {"tex": [r"\hat{\epsilon} = \epsilon_\theta(x_t, t, c)"], "plain": "The network inside a diffusion model: given a noisy image x_t, the step t and a condition c (such as a text embedding), it predicts the noise to remove.", "role": "Inside a diffusion model."}

# --------------------------------------------------------------------------- Safety & Alignment
G["content_moderation"] = {"plain": "Classifies text or images into harm categories so they can be blocked or reviewed.", "role": "Before and after the model call."}
G["toxicity_filter"] = {"tex": [r"\text{block if } s(x) > \tau"], "plain": "A classifier gives a toxicity score s; content above the threshold τ is blocked.", "role": "Before and after the model call."}
G["pii_redaction"] = {"plain": "Finds personal information (names, emails, phone and account numbers) and masks it.", "role": "Before logging or before sending text to a model."}
G["jailbreak_detector"] = {"plain": "Spots prompts that try to get around the model's rules.", "role": "Before the model call."}
G["refusal_policy"] = {"plain": "Rules for when and how the model declines a request.", "role": "Part of the model's behaviour and the guardrails."}
G["red_teaming_harness"] = {"tex": [r"\text{attack success rate} = \frac{\#\text{ attacks that got a harmful answer}}{\#\text{ attacks}}"], "plain": "Runs a large set of adversarial prompts and counts how often the model fails.", "role": "Evaluation before release."}
G["bias_evaluation"] = {"tex": [r"\Delta = \big| P(\hat{y} = 1 \mid A = a) - P(\hat{y} = 1 \mid A = b) \big|"], "plain": "Compares how often the model gives a favourable outcome to two groups; 0 means equal rates (demographic parity).", "role": "Evaluation before release."}
G["watermarking"] = {"tex": [r"z = \frac{|s|_G - \gamma T}{\sqrt{T\,\gamma\,(1 - \gamma)}}"],
                     "plain": "While generating, nudge the model toward a secret \"green\" share γ of the vocabulary. A detector counts green tokens in a text of length T; a high z-score means the text was watermarked.",
                     "example": "T = 200, γ = 0.25, 90 green tokens: z = (90 − 50) / √37.5 = 6.5, far above chance.", "role": "Inside generation; the detector runs later."}

# --------------------------------------------------------------------------- AWS SageMaker & Bedrock
G["bedrock_foundation_model"] = {"plain": "A foundation model called through Amazon Bedrock's managed API, so there is no server to run.", "role": "Where a self-hosted model would be."}
G["bedrock_knowledge_base"] = {"plain": "Bedrock's managed retrieval: it chunks and embeds your documents, stores the vectors, and retrieves them for prompts. Open the box for its parts.", "role": "Between the question and the model call."}
G["bedrock_agent"] = {"plain": "Bedrock's managed agent: a foundation model with tools (action groups) and knowledge bases. Open the box for its parts.", "role": "On top of a foundation model."}
G["bedrock_guardrails"] = {"plain": "Bedrock's configurable filters for harmful content, denied topics and sensitive information, applied to inputs and outputs.", "role": "Around the model call."}
G["bedrock_prompt_management"] = {"plain": "Stores and versions prompt templates in Bedrock.", "role": "Before the model call."}
G["titan_embeddings"] = {"plain": "Amazon Titan embedding models, available in Bedrock, that turn text into vectors.", "role": "Before the vector store."}
G["sagemaker_training_job"] = {"plain": "Runs your training script on managed instances in SageMaker and stops them when the job ends.", "role": "Where training runs."}
G["sagemaker_endpoint"] = {"plain": "Hosts a model behind a managed HTTPS endpoint in SageMaker.", "role": "Where serving runs."}
G["sagemaker_jumpstart"] = {"plain": "A catalog of pretrained models and solutions you can deploy or fine-tune from SageMaker.", "role": "Where a starting model comes from."}
G["sagemaker_ground_truth"] = {"plain": "SageMaker's data-labelling service, with human workforces and tooling.", "role": "Where labels and preferences come from."}
G["sagemaker_feature_store"] = {"plain": "A managed store for features used in training and inference.", "role": "Beside the data pipeline."}
G["sagemaker_model_registry"] = {"plain": "Versions models and tracks their approval status in SageMaker.", "role": "Between training and deployment."}
G["sagemaker_pipelines"] = {"plain": "Defines and runs multi-step ML workflows (process, train, evaluate, register) in SageMaker.", "role": "Around the whole training workflow."}

# --------------------------------------------------------------------------- inside the new general boxes
G["g_frozen_base"] = {"plain": "The pretrained model. Its weights are loaded and never change here.", "role": "Inside Adapter / Prefix Tuning."}
G["g_prefix_vectors"] = {"plain": "The only trainable weights in prefix tuning: a few vectors placed in front of every layer's keys and values.", "role": "Inside Adapter / Prefix Tuning."}
G["g_teacher"] = {"plain": "The large model. It only runs forward passes to produce soft probabilities; it is never updated.", "role": "Inside Model Distillation."}
G["g_student"] = {"plain": "The smaller model being trained to imitate the teacher.", "role": "Inside Model Distillation."}
G["g_distill_loss"] = {"tex": [r"T^{2}\, D_{\mathrm{KL}}\!\left(\operatorname{softmax}(z_t/T) \,\|\, \operatorname{softmax}(z_s/T)\right)"],
                       "plain": "Compares the teacher's and the student's probabilities, both softened by temperature T. The T² keeps the gradient size steady when T changes.", "role": "Inside Model Distillation."}
G["g_draft"] = {"plain": "A small fast model that guesses the next few tokens.", "role": "Inside Speculative Decoding."}
G["g_target"] = {"plain": "The large model whose answers you want; it checks all the draft's guesses in one forward pass.", "role": "Inside Speculative Decoding."}
G["g_accept"] = {"tex": [r"\min\!\left(1, \frac{p(x)}{q(x)}\right)"], "plain": "Keeps each guessed token with probability target ÷ draft, and stops at the first rejection.", "role": "Inside Speculative Decoding."}
G["g_fp_weights"] = {"plain": "The real weights in 16 or 32 bits. Training updates these.", "role": "Inside Quantization-Aware Training."}
G["g_fake_quant"] = {"tex": [r"\hat{w} = \operatorname{round}(w/s)\,s"], "plain": "Rounds the weights to the low-bit grid in the forward pass only.", "role": "Inside Quantization-Aware Training."}
