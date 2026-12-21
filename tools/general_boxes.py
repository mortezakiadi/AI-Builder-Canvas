"""Boxes for the general AI building blocks.

The original canvas already opened 20 general parts into a list of their
insides. Here each inside part gets a role, and four more general parts become
boxes because what is trainable and what is frozen is the point of them.

Roles
  trainable  learned weights that change in training
  frozen     weights that are loaded and never change here
  noweights  a fixed operation with nothing to learn (add, pool, schedule)
  state      stores data or cache, not weights
  service    calls a model, a tool or a managed service
"""

ROLE_OF = {
    # learned layers
    "multi_head_attention": "trainable", "feed_forward_network": "trainable", "rmsnorm": "trainable",
    "layer_normalization": "trainable", "moe_router": "trainable", "conv_layer": "trainable", "dense_layer": "trainable",
    "recurrent_cell": "trainable", "lstm_cell": "trainable", "gru_cell": "trainable", "ssm_block": "trainable",
    "diffusion_unet": "trainable", "generator_net": "trainable", "discriminator_net": "trainable",
    "generic_encoder": "trainable", "generic_decoder": "trainable", "message_passing": "trainable",
    # used as-is inside these boxes
    "embedding_model": "frozen", "titan_embeddings": "frozen", "context_ranking_reranker": "frozen", "bedrock_foundation_model": "frozen",
    # fixed operations
    "residual_connection": "noweights", "activation": "noweights", "pooling_layer": "noweights", "flatten_layer": "noweights",
    "noise_scheduler": "noweights", "latent_space": "noweights", "graph_aggregation": "noweights", "paged_attention": "noweights",
    "continuous_batching": "noweights", "batch_scheduler": "noweights",
    # data and cache
    "vector_store": "state", "kv_cache_inference": "state", "memory_store_agent": "state",
    # services and steps
    "planner": "service", "tool_function_calling": "service", "guardrail_policy": "service", "retriever_rag": "service",
    "bedrock_knowledge_base": "service",
}

ROLE_WHY = {
    "trainable": "Its weights are learned during training.",
    "frozen": "Used as it is; its weights are not changed here.",
    "noweights": "A fixed operation. It has no weights to learn.",
    "state": "Stores data or a cache, not weights.",
    "service": "Calls a model, a tool or a managed service.",
}

TITLES = {
    "inference_server_vllm": "The server runs:", "inference_server_tgi": "The server runs:", "inference_server_triton": "The server runs:",
    "agent": "The agent uses:", "bedrock_agent": "The agent uses:", "retriever_rag": "One retrieval call uses:",
    "bedrock_knowledge_base": "One retrieval call uses:",
}

# Parts that live only inside the new general boxes.
INTERNAL = [
    ("g_frozen_base", "Frozen base model", "Transformer Architecture", "The pretrained model, loaded and never changed.", "frozen"),
    ("g_prefix_vectors", "Trainable prefix vectors", "Training", "A few learned vectors added in front of every layer's keys and values. They are the only weights that change.", "trainable"),
    ("g_teacher", "Teacher model", "Inference Optimization", "The large model whose output probabilities the student learns to copy.", "frozen"),
    ("g_student", "Student model", "Inference Optimization", "The smaller model being trained.", "trainable"),
    ("g_distill_loss", "Distillation loss", "Training", "Compares the student's softened probabilities with the teacher's.", "noweights"),
    ("g_draft", "Draft model", "Inference Optimization", "A small, fast model that guesses the next few tokens.", "frozen"),
    ("g_target", "Target model", "Inference Optimization", "The large model whose answers you want. It checks the draft's guesses in one pass.", "frozen"),
    ("g_accept", "Accept / reject check", "Inference Optimization", "Keeps the longest run of guessed tokens the target model agrees with.", "noweights"),
    ("g_fp_weights", "Full-precision weights", "Quantization", "The real weights, kept in 16 or 32 bits and updated by training.", "trainable"),
    ("g_fake_quant", "Fake quantization", "Quantization", "Rounds the weights to the low-bit grid in the forward pass, so the model learns to cope with rounding.", "noweights"),
]

NEW_BOXES = {
    "adapter_prefix_tuning": {"children": [("base", "g_frozen_base"), ("prefix", "g_prefix_vectors")],
                              "relations": [("prefix", "base", "flow", "added before every layer's keys and values")]},
    "model_distillation": {"children": [("teacher", "g_teacher"), ("student", "g_student"), ("loss", "g_distill_loss")],
                           "relations": [("teacher", "loss", "flow", "soft probabilities"), ("student", "loss", "flow", "student probabilities")]},
    "speculative_decoding": {"children": [("draft", "g_draft"), ("target", "g_target"), ("check", "g_accept")],
                             "relations": [("draft", "target", "flow", "proposes the next k tokens"), ("target", "check", "flow", "keeps the agreed prefix")]},
    "qat": {"children": [("weights", "g_fp_weights"), ("fq", "g_fake_quant")],
            "relations": [("weights", "fq", "flow", "rounded in the forward pass")]},
}

PORT_WORDS = {"hidden_states": "hidden states", "expert_assignment": "expert choice", "kv_cache": "KV cache", "retrieved_context": "retrieved text",
              "embeddings": "embeddings", "logits": "logits", "tokens": "tokens", "text": "text", "control": "control", "metric": "metric"}
