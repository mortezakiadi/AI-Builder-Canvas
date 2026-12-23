"""What the AI Builder Canvas adds on top of the general building blocks:
the pipeline stages the coverage strip shows, which palette group belongs to which stage,
the ready-made scenarios, the "Which design?" helper and the Ask-box concepts.
"""
# Stages of a general AI system, in the order a design usually flows.
STAGES = [
    {"id": "data", "label": "Data", "hint": "The data and how it becomes tokens or features."},
    {"id": "model", "label": "Model", "hint": "The architecture: layers, attention, experts, encoders."},
    {"id": "training", "label": "Training", "hint": "Loss, optimizer and the loop that learns the weights."},
    {"id": "efficiency", "label": "Efficiency", "hint": "Quantization, memory and inference speed-ups."},
    {"id": "serving", "label": "Serving", "hint": "Where it runs and how requests reach it."},
    {"id": "context", "label": "Context & agents", "hint": "Retrieval, memory, tools and orchestration around the model."},
    {"id": "eval", "label": "Evaluation & safety", "hint": "How you measure it and keep it safe."},
    {"id": "infra", "label": "Hardware", "hint": "Accelerators and the links between them."},
]
STAGE_OF_GROUP = {
    "Data & Tokenization": "data", "Transformer Architecture": "model", "Alternative Architectures": "model",
    "Multimodal & Vision": "model", "Training": "training", "Training Optimization": "training",
    "Quantization": "efficiency", "Inference Optimization": "efficiency", "Memory Management": "efficiency",
    "Serving & Runtime": "serving", "AWS SageMaker & Bedrock": "serving", "Context Management": "context",
    "Orchestration & Agents": "context", "Evaluation & Observability": "eval", "Safety & Alignment": "eval",
    "Hardware & Compute": "infra", "Networking & Interconnect": "infra",
}
# Parts whose palette group puts them in the wrong stage.
STAGE_OF_PART = {"model_distillation": "training"}
SCENARIOS = []      # filled by general_scenarios.py
WIZARD = {"questions": []}
CONCEPTS = []       # filled by general_concepts.py
try:
    from general_scenarios import SCENARIOS, WIZARD  # noqa: F401,E402
except ImportError:
    pass
try:
    from general_concepts import CONCEPTS  # noqa: F401,E402
except ImportError:
    pass
