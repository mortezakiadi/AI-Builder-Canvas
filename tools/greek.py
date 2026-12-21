"""Every Greek letter left bare in a lesson formula becomes a clickable piece.

GREEK gives the pronunciation and the meaning a letter usually has. MEANING
overrides that meaning for one lesson, because the same letter means different
things in different formulas (λ is a weight in one, an arrival rate in another).
"""
GREEK = {
    "alpha": ("α", "alpha: \"AL-fuh\"", "a weight or mixing share"), "beta": ("β", "beta: \"BAY-tuh\"", "a coefficient or setting"),
    "gamma": ("γ", "gamma: \"GAM-uh\"", "a coefficient or setting"), "delta": ("δ", "delta: \"DEL-tuh\"", "a small change or difference"),
    "epsilon": ("ε", "epsilon: \"EP-sih-lon\"", "a tiny number added so nothing divides by zero"), "eta": ("η", "eta: \"AY-tuh\"", "the learning rate"),
    "theta": ("θ", "theta: \"THAY-tuh\"", "the model's weights"), "kappa": ("κ", "kappa: \"KAP-uh\"", "a threshold"),
    "lambda": ("λ", "lambda: \"LAM-duh\"", "a weight"), "mu": ("μ", "mu: \"myoo\"", "a mean (average)"),
    "pi": ("π", "pi: \"pie\"", "the number 3.14159…"), "rho": ("ρ", "rho: \"row\"", "a ratio"),
    "sigma": ("σ", "sigma: \"SIG-muh\"", "a spread (standard deviation) or the sigmoid function"), "tau": ("τ", "tau: \"tow\" (rhymes with cow)", "a threshold or a temperature"),
    "phi": ("φ", "phi: \"fye\" (or \"fee\")", "a small learned function"), "psi": ("ψ", "psi: \"sigh\"", "a small learned function"),
    "omega": ("ω", "omega: \"oh-MAY-guh\"", "a weight"), "nabla": ("∇", "nabla: \"NAB-luh\", read as \"the gradient of\"", "the gradient"),
    "Psi": ("Ψ", "capital psi: \"sigh\"", "a count of parameters"), "Delta": ("Δ", "capital delta: \"DEL-tuh\"", "a difference"),
}
MEANING = {
    ("data_cleaning_dedup", "tau"): "the similarity threshold above which two documents count as duplicates",
    ("lr_scheduler", "pi"): "the number 3.14159… Here it makes the cosine go from 1 down to −1 over the run",
    ("optimizer_adam_adamw", "beta"): "β₁ and β₂ set how long the running averages remember: 0.9 remembers about the last 10 steps, 0.999 about the last 1,000",
    ("optimizer_adam_adamw", "lambda"): "the weight decay: how much every weight is shrunk at each step",
    ("loss_contrastive", "tau"): "the temperature. Smaller τ makes the loss focus on the hardest wrong matches",
    ("clip_encoder", "tau"): "the temperature, learned during CLIP training",
    ("request_queue", "lambda"): "the arrival rate: how many requests arrive per second",
    ("noise_scheduler", "beta"): "how much noise is added at step s",
    ("diffusion_model", "alpha"): "ᾱ_t, the share of the original image left after t noising steps",
    ("noise_scheduler", "alpha"): "ᾱ_t, the share of the original signal left after t steps",
    ("diffusion_model", "epsilon"): "ε_θ is the network's guess of the noise; θ are its weights",
    ("model_distillation", "alpha"): "how much the teacher-matching term counts versus the plain label loss",
    ("message_passing", "phi"): "φ (phi) is the small learned network that updates a node from its old vector and the combined messages",
    ("message_passing", "psi"): "ψ (psi) is the small learned network that makes the message from one neighbour",
    ("weight_pruning", "tau"): "the size threshold below which a weight is removed",
    ("toxicity_filter", "tau"): "the score threshold above which content is blocked",
    ("watermarking", "gamma"): "the share of the vocabulary that is secretly \"green\", for example 0.25",
    ("fsdp", "Psi"): "the number of parameters", ("zero_sharding", "Psi"): "the number of parameters",
    ("latent_space", "mu"): "the mean the encoder predicts", ("latent_space", "sigma"): "the spread the encoder predicts",
    ("backprop_autograd", "partial"): "",
    ("vision_encoder_vit", "pi"): "", ("g_distill_loss", "alpha"): "",
}
