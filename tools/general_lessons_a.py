r"""Lessons for the general AI building blocks, part A:
Data & Tokenization, Transformer Architecture, Alternative Architectures,
Training, Training Optimization, Quantization.

Same format in both files. Pieces in GP are shared by both general files.
"""
from pieces import C

GP = {
    "Wm": {"tex": "W", "color": C["policy"], "name": "A weight matrix", "what": "A grid of learned numbers. Multiplying by it mixes the input's features into new ones."},
    "bv": {"tex": "b", "color": C["policy"], "name": "A bias vector", "what": "Learned numbers added after the multiplication, so the output can shift up or down."},
    "xin": {"tex": "x", "color": C["data"], "name": "The input", "what": "The vector (list of numbers) coming into this part."},
    "hv": {"tex": "h", "color": C["adv"], "name": "The hidden state", "what": "The vector this part passes on: the model's working representation at this point."},
    "Qm": {"tex": "Q", "color": C["policy"], "name": "Queries", "what": "For each token, a vector that says what it is looking for."},
    "Km": {"tex": "K", "color": C["ref"], "name": "Keys", "what": "For each token, a vector that says what it offers. A query that points the same way as a key gets a high score."},
    "Vm": {"tex": "V", "color": C["adv"], "name": "Values", "what": "For each token, the information it hands over when it is attended to."},
    "dk": {"tex": "d_k", "color": C["count"], "name": "Key size", "say": "\"d sub k\"", "what": "How many numbers are in each key vector. Dividing by √d_k keeps the scores from growing with the vector size."},
    "smx": {"tex": r"\operatorname{softmax}", "color": C["fn"], "name": "Softmax", "what": "Turns a list of scores into probabilities that are all positive and add up to 1. Bigger scores get a bigger share."},
    "Em": {"tex": "E", "color": C["policy"], "name": "The embedding table", "what": "A learned table with one row of numbers per token in the vocabulary."},
    "eta": {"tex": r"\eta", "color": C["coef"], "name": "Eta: the learning rate", "say": "eta: \"AY-tuh\"", "what": "η (eta) sets how big a step each update takes. Too big and training jumps around; too small and it crawls."},
    "grad": {"tex": r"\nabla_\theta \mathcal{L}", "color": C["fn"], "name": "The gradient", "say": "\"nabla theta L\", or \"the gradient of the loss\"",
             "what": "∇ (nabla) means \"the gradient\": for every weight, how much the loss would rise if that weight grew a little. Stepping against it lowers the loss."},
    "gt": {"tex": "g_t", "color": C["fn"], "name": "This step's gradient", "say": "\"g sub t\"", "what": "The gradient computed at step t."},
    "odot": {"tex": r"\odot", "color": C["fn"], "name": "Element-wise product", "say": "\"circle-dot\"", "what": "⊙ multiplies two vectors position by position: the first number by the first number, the second by the second, and so on."},
    "tanh": {"tex": r"\tanh", "color": C["fn"], "name": "Tanh", "say": "\"tanch\" or \"tan-h\"", "what": "A squashing function that maps any number into the range −1 to 1."},
    "sig": {"tex": r"\sigma", "color": C["fn"], "name": "The sigmoid", "say": "sigma: \"SIG-muh\"", "what": "Maps any number into the range 0 to 1. Used as a gate: near 0 means close, near 1 means open."},
    "eps": {"tex": r"\epsilon", "color": C["clip"], "name": "Epsilon: a tiny number", "say": "epsilon: \"EP-sih-lon\"", "what": "A very small constant (like 0.00001) added so the formula never divides by zero."},
    "noise": {"tex": r"\boldsymbol{\epsilon}", "color": C["clip"], "name": "Random noise", "say": "epsilon: \"EP-sih-lon\"", "what": "Here ε (epsilon) is random noise drawn from a standard normal distribution: mean 0, spread 1."},
    "gam": {"tex": r"\gamma", "color": C["coef"], "name": "Gamma: a learned scale", "say": "gamma: \"GAM-uh\"", "what": "γ (gamma) is a learned number per feature that stretches the normalised value back to a useful size."},
    "bet": {"tex": r"\beta", "color": C["coef"], "name": "Beta: a learned shift", "say": "beta: \"BAY-tuh\"", "what": "Here β (beta) is a learned number per feature that shifts the normalised value."},
    "mu": {"tex": r"\mu", "color": C["agg"], "name": "Mu: the mean", "say": "mu: \"myoo\"", "what": "μ (mu) is the average of the numbers."},
    "sd": {"tex": r"\sigma", "color": C["agg"], "name": "Sigma: the spread", "say": "sigma: \"SIG-muh\"", "what": "Here σ (sigma) is the standard deviation: how far the numbers typically sit from their mean."},
    "theta": {"tex": r"\theta", "color": C["policy"], "name": "The model's weights", "say": "theta: \"THAY-tuh\"", "what": "θ (theta) stands for all the numbers inside the model that training changes."},
    "sum": {"tex": r"\sum", "color": C["agg"], "name": "Sum: add them all up", "say": "capital sigma, read as \"the sum of\"", "what": "Capital Σ means add up the thing after it, once for each value of the counter written underneath."},
    "prod": {"tex": r"\prod", "color": C["agg"], "name": "Product: multiply them all", "say": "capital pi, read as \"the product of\"", "what": "Capital Π means multiply the things after it together, one per value of the counter."},
    "log": {"tex": r"\log", "color": C["fn"], "name": "Logarithm", "what": "−log(p) is the \"surprise\" of an event with probability p: 0 when p = 1, large when p is tiny."},
    "E": {"tex": r"\mathbb{E}", "color": C["agg"], "name": "Expected value: the average", "what": "Take the average over many examples."},
    "L": {"tex": r"\mathcal{L}", "color": C["agg"], "name": "The loss", "what": "The number training tries to make smaller."},
    "ptok": {"tex": "p", "color": C["policy"], "name": "The model's probability", "what": "How likely the model thinks something is, from 0 to 1."},
    "Ncnt": {"tex": "N", "color": C["count"], "name": "A count", "what": "How many there are (GPUs, tokens, items, depending on the formula)."},
    "Psi": {"tex": r"\Psi", "color": C["count"], "name": "Psi: number of parameters", "say": "psi: \"sigh\" (or \"psee\")", "what": "Ψ (psi) is the number of weights in the model, for example 7 billion."},
    "sc": {"tex": "s", "color": C["coef"], "name": "The scale", "what": "How much real value one integer step stands for."},
    "zp": {"tex": "z", "color": C["coef"], "name": "The zero point", "what": "Which integer stands for the real value 0."},
    "round": {"tex": r"\operatorname{round}", "color": C["fn"], "name": "Round to the nearest integer", "what": "Snaps a number to the closest whole number."},
}

G = {}

# --------------------------------------------------------------------------- Data & Tokenization
G["dataset_corpus"] = {"plain": "The raw text the model learns from. Its size, cleanliness and mix of topics decide much of what the model can do.",
                       "role": "The very start of a training pipeline; feeds the data loader or a cleaning step."}
G["data_loader"] = {"plain": "Reads the dataset in shuffled batches and hands them to the training loop fast enough that the GPUs never wait.",
                    "role": "Between the dataset (or tokenizer) and the training loop."}
G["data_cleaning_dedup"] = {"tex": [r"J(A,B) = \frac{|A \cap B|}{|A \cup B|}, \qquad \text{drop } B \text{ if } J(A,B) > [[tau]]"],
                            "parts": {"tau": {"tex": r"\tau", "color": C["coef"], "name": "Tau: the duplicate threshold", "say": "tau: \"tow\"", "what": "Documents more similar than τ (tau), for example 0.8, count as duplicates."}},
                            "plain": "Break each document into short word sequences. Two documents are near-duplicates when the overlap of those sequences divided by their union is above {{tau:a threshold}}. MinHash estimates this quickly for billions of documents.",
                            "example": "A has 100 five-word sequences, B has 100, they share 90: J = 90 / 110 = 0.82, above 0.8, so one is dropped.",
                            "role": "Right after the raw dataset, before tokenization."}
G["data_augmentation"] = {"plain": "Makes extra training examples by changing existing ones a little: paraphrasing, back-translation, cropping or flipping images.",
                          "role": "Between the dataset and the data loader."}
G["tokenizer_bpe"] = {"tex": [r"(a^{*}, b^{*}) = \arg\max_{(a,b)} \operatorname{count}(a\,b) \;\;\Rightarrow\;\; \text{merge } a^{*}b^{*} \text{ into one token}"],
                      "plain": "Start from single bytes. Repeatedly find the pair of neighbouring pieces that appears most often in the corpus and merge it into a new token, until the vocabulary is the size you want.",
                      "example": "If \"t h\" is the most common pair, it becomes the token \"th\"; later \"th e\" may become \"the\".",
                      "role": "Turns text into token ids; feeds the embedding layer."}
G["tokenizer_wordpiece_sentencepiece"] = {"tex": [r"\operatorname{score}(a,b) = \frac{\operatorname{count}(ab)}{\operatorname{count}(a)\,\operatorname{count}(b)}"],
                                          "plain": "WordPiece merges the pair whose joint count is highest relative to how common each half is alone, so it prefers pairs that truly belong together. SentencePiece works on raw text including spaces, so it needs no language-specific splitting.",
                                          "role": "Turns text into token ids; feeds the embedding layer."}
G["vocabulary"] = {"plain": "The fixed list of all tokens the model knows, each with an id number. Its size V sets the width of the embedding table and of the output layer.",
                   "role": "Shared by the tokenizer, the embedding layer and the output projection."}
G["input_embedding_lookup"] = {"tex": [r"[[hv]]_0 = [[Em]][\,\text{token id}\,]"],
                               "plain": "Look up {{Em:the embedding table}} at the row for each token id. That row is the token's first {{hv:vector}}.",
                               "example": "Token id 1734 with a 4096-wide model becomes row 1734 of a V × 4096 table: 4096 numbers.",
                               "role": "Right after the tokenizer; feeds the positional encoding or the first block."}
G["data_sharding_streaming"] = {"plain": "Splits a dataset too big for one disk into shards and streams them to each training process, so every GPU sees different data.",
                                "role": "Between the dataset and the data loader in distributed training."}

# --------------------------------------------------------------------------- Transformer Architecture
G["input_embedding_layer"] = {"tex": [r"[[hv]]_0 = [[Em]][x_t] + P_t"],
                              "parts": {"P": {"tex": "P_t", "color": C["coef"], "name": "Position vector"}},
                              "plain": "Each token id picks its row from {{Em:the embedding table}}. Models with absolute positions also add a position vector; RoPE models skip that and rotate inside attention instead.",
                              "role": "Right after the tokenizer; feeds the first transformer block."}
G["positional_encoding"] = {"tex": [r"P_{t,2i} = \sin\!\left(\frac{t}{10000^{2i/d}}\right), \qquad P_{t,2i+1} = \cos\!\left(\frac{t}{10000^{2i/d}}\right)"],
                            "plain": "Position t is turned into a vector of sines and cosines at many different speeds. Low i changes fast with position, high i changes slowly, so every position gets a unique pattern.",
                            "role": "Added to the token embeddings, before the first block."}
G["rope"] = {"tex": [r"\begin{pmatrix} q'_{2i} \\ q'_{2i+1} \end{pmatrix} = \begin{pmatrix} \cos t[[th]]_i & -\sin t[[th]]_i \\ \sin t[[th]]_i & \cos t[[th]]_i \end{pmatrix} \begin{pmatrix} q_{2i} \\ q_{2i+1} \end{pmatrix}, \qquad [[th]]_i = 10000^{-2i/d}"],
             "parts": {"th": {"tex": r"\theta", "color": C["coef"], "name": "Theta: the rotation speed of each pair", "say": "theta: \"THAY-tuh\"", "what": "Here θ_i is not a weight. It is how fast pair i of the vector rotates per position."}},
             "plain": "Split each query and key into pairs of numbers and rotate each pair by an angle that grows with the token's position t, at {{th:a different speed per pair}}. The score between two tokens then depends only on how far apart they are.",
             "role": "Inside attention, applied to the queries and keys."}
G["alibi_bias"] = {"tex": [r"\operatorname{score}_{ij} = \frac{q_i \cdot k_j}{\sqrt{[[dk]]}} - [[m]]\,(i - j)"],
                   "parts": {"m": {"tex": "m", "color": C["coef"], "name": "The slope for this head", "what": "A fixed number per head. Steeper slopes make a head focus on nearby tokens."}},
                   "plain": "Subtract a penalty that grows with distance from every attention score. Far-away tokens get lower scores, and there are no position vectors at all.",
                   "role": "Inside attention, added to the scores before the softmax."}
G["self_attention"] = {"tex": [r"\operatorname{Attention}([[Qm]],[[Km]],[[Vm]]) = [[smx]]\!\left(\frac{[[Qm]][[Km]]^{\top}}{\sqrt{[[dk]]}}\right)[[Vm]]"],
                       "plain": "Every token compares {{Qm:what it is looking for}} with {{Km:what every other token offers}}. The scores become weights with {{smx:softmax}}, and each token takes a weighted mix of {{Vm:the others' information}}.",
                       "example": "If a token's scores against three tokens are 2, 1 and 0, softmax gives weights 0.67, 0.24 and 0.09, so its output is mostly the first token's value.",
                       "role": "The core of every transformer block, between the normalisation and the residual."}
G["multi_head_attention"] = {"tex": [r"\operatorname{MHA}(x) = \operatorname{Concat}(\text{head}_1,\dots,\text{head}_H)\,[[Wm]]^{O}, \qquad \text{head}_h = \operatorname{Attention}(x[[Wm]]^{Q}_h, x[[Wm]]^{K}_h, x[[Wm]]^{V}_h)"],
                             "plain": "Run attention H times in parallel, each head with its own small {{Wm:projections}}, so different heads can look for different relationships. Glue the heads' outputs together and mix them with one more matrix.",
                             "role": "Inside each transformer block."}
G["gqa"] = {"tex": [r"H_{kv} < H, \qquad \text{each group of } H / H_{kv} \text{ query heads shares one key head and one value head}"],
            "plain": "Keep many query heads but fewer key/value heads; several query heads share each key/value pair. The KV cache shrinks by H / H_kv.",
            "example": "32 query heads with 8 key/value heads: groups of 4, and the KV cache is 4 times smaller than full multi-head attention.",
            "role": "A drop-in replacement for multi-head attention inside the block."}
G["mqa"] = {"tex": [r"H_{kv} = 1"], "plain": "The extreme case of grouped-query attention: all query heads share a single key head and a single value head. Smallest KV cache, some quality cost.",
            "role": "A drop-in replacement for multi-head attention."}
G["flash_attention"] = {"tex": [r"m_{\text{new}} = \max(m, \max_j s_j), \qquad \ell_{\text{new}} = e^{m - m_{\text{new}}}\ell + \sum_j e^{s_j - m_{\text{new}}}"],
                        "plain": "Computes exactly the same attention, but block by block in fast on-chip memory. It keeps a running maximum m and a running sum ℓ so the softmax can be finished without ever storing the full score matrix.",
                        "role": "A faster way to run the attention inside a block; nothing else changes."}
G["sliding_window_attention"] = {"tex": [r"\text{token } i \text{ attends to } j \text{ only if } i - w \le j \le i"],
                                 "plain": "Each token only looks back over the last w tokens. Cost grows linearly with length instead of quadratically; stacked layers still pass information further.",
                                 "role": "Replaces full attention inside a block for long inputs."}
G["kv_cache"] = {"tex": [r"\text{step } t: \;\; [[Km]]_{1:t} = [[Km]]_{1:t-1} \cup \{k_t\}, \;\; [[Vm]]_{1:t} = [[Vm]]_{1:t-1} \cup \{v_t\}"],
                 "plain": "While generating, store every past token's {{Km:keys}} and {{Vm:values}}. Each new token computes only its own and reuses the stored ones, instead of reprocessing the whole text.",
                 "role": "Attached to attention during generation."}
G["qkv_projections"] = {"tex": [r"[[Qm]] = x[[Wm]]^{Q}, \qquad [[Km]] = x[[Wm]]^{K}, \qquad [[Vm]] = x[[Wm]]^{V}"],
                        "plain": "Three learned {{Wm:matrices}} turn each token's vector into its {{Qm:query}}, {{Km:key}} and {{Vm:value}}.",
                        "role": "The first step inside attention."}
G["attention_softmax"] = {"tex": [r"a_{ij} = \frac{e^{s_{ij}}}{\sum_{k} e^{s_{ik}}}"],
                          "plain": "Turns one token's scores against all tokens into weights that are positive and add up to 1.",
                          "example": "Scores 2, 1, 0: e² = 7.39, e¹ = 2.72, e⁰ = 1; total 11.1; weights 0.67, 0.24, 0.09.",
                          "role": "Inside attention, between the scores and the weighted sum of values."}
G["feed_forward_network"] = {"tex": [r"\operatorname{FFN}(x) = [[Wm]]_2\big(\operatorname{SiLU}([[Wm]]_1 x) [[odot]] [[Wm]]_3 x\big)"],
                             "plain": "Widen each token's vector (often to about 3–4 times its size), apply a non-linear gate, then project it back. This is SwiGLU, used by Llama; older models use W₂·GELU(W₁x). Each token is processed on its own.",
                             "role": "The second half of every transformer block, after attention."}
G["activation"] = {"tex": [r"\operatorname{SiLU}(x) = x\,[[sig]](x), \qquad \operatorname{GELU}(x) \approx x\,[[sig]](1.702\,x)"],
                   "plain": "Bends the straight-line output of a layer so the network can learn curved relationships. Without it, stacked layers would collapse into one linear map.",
                   "role": "Inside the feed-forward network."}
G["layer_normalization"] = {"tex": [r"\operatorname{LN}(x) = [[gam]] \odot \frac{x - [[mu]]}{\sqrt{[[sd]]^2 + [[eps]]}} + [[bet]]"],
                            "plain": "Across the features of one token, subtract {{mu:the mean}} and divide by {{sd:the spread}}, then apply {{gam:a learned scale}} and {{bet:a learned shift}}. It keeps values in a stable range layer after layer.",
                            "role": "Before (pre-norm) or after (post-norm) attention and the feed-forward network."}
G["rmsnorm"] = {"tex": [r"\operatorname{RMSNorm}(x) = [[gam]] \odot \frac{x}{\sqrt{\tfrac{1}{d}\sum_{i} x_i^{2} + [[eps]]}}"],
                "plain": "Like layer norm without subtracting the mean: divide by the root-mean-square size of the vector, then apply {{gam:a learned scale}}. Cheaper, and works as well in practice.",
                "example": "x = (3, 4): mean square = (9 + 16)/2 = 12.5, root = 3.54, so x becomes (0.85, 1.13) before scaling.",
                "role": "Before attention and before the feed-forward network in Llama-style blocks."}
G["residual_connection"] = {"tex": [r"y = x + F(x)"],
                            "plain": "Add the block's input back to its output. The block only has to learn a correction, and gradients can flow straight through the addition, which makes deep networks trainable.",
                            "role": "After attention and after the feed-forward network in every block."}
G["dropout"] = {"tex": [r"y_i = \frac{m_i\, x_i}{1 - p}, \qquad m_i \sim \operatorname{Bernoulli}(1 - p)"],
                "plain": "During training, set each value to zero with probability p and scale the rest up so the average stays the same. It stops the network from relying on any single unit. Turned off at inference.",
                "example": "p = 0.1: about 1 in 10 values becomes 0, the others are multiplied by 1/0.9 = 1.11.",
                "role": "After attention or the feed-forward network, mostly in smaller or older models."}
G["encoder_block"] = {"plain": "One layer of an encoder: attention that sees the whole input in both directions, then a feed-forward network, each wrapped in normalisation and a residual. Stack many to build BERT-style models.",
                      "role": "Repeated N times between the embeddings and the output head."}
G["decoder_block"] = {"plain": "One layer of a GPT/Llama-style model: masked attention (each token sees only earlier tokens), then a feed-forward network, each with normalisation and a residual. Open the box to see the order.",
                      "role": "Repeated N times between the embeddings and the LM head."}
G["moe_layer"] = {"tex": [r"y = \sum_{i \in \operatorname{TopK}} [[gi]]_i(x)\,E_i(x)"],
                  "parts": {"gi": {"tex": "g", "color": C["fn"], "name": "The router's gate weight", "what": "How much expert i's output counts for this token; zero for experts that were not picked."}},
                  "plain": "Replace one feed-forward network with many experts. For each token, a router picks the top k experts and mixes their outputs with {{gi:its gate weights}}. The model has many more weights but each token only uses a few.",
                  "example": "8 experts, top-2: each token runs 2 of 8, so it uses about a quarter of the expert compute.",
                  "role": "In place of the feed-forward network inside a block."}
G["moe_router"] = {"tex": [r"g(x) = [[smx]]\big(\operatorname{TopK}([[Wm]]_g\, x)\big)"],
                   "plain": "A small learned layer scores every expert for this token, keeps the top k, and turns their scores into weights. An extra balancing loss keeps all experts in use.",
                   "role": "The first part of a mixture-of-experts layer."}
G["output_projection_lm_head"] = {"tex": [r"z = [[Wm]]_U\,[[hv]]_L"],
                                  "plain": "Multiply the last layer's {{hv:hidden state}} by a V-wide {{Wm:matrix}} to get one score (logit) per vocabulary token.",
                                  "role": "After the last block; feeds the softmax over the vocabulary."}
G["output_softmax_logits"] = {"tex": [r"p(v) = \frac{e^{z_v / T}}{\sum_{u} e^{z_u / T}}"],
                              "plain": "Turn the logits into a probability for every token, then sample or pick the most likely one. T is the temperature.",
                              "role": "The last step of the model; feeds the loss in training and the sampler at inference."}

# --------------------------------------------------------------------------- Alternative Architectures
G["cnn"] = {"plain": "A stack of convolution, activation and pooling layers that finds local patterns (edges, textures, shapes) and then classifies them with dense layers. Open the box to see the stack.",
            "role": "Takes images; feeds a classifier or a later stage."}
G["rnn"] = {"tex": [r"[[hv]]_t = [[tanh]]\big([[Wm]]_h\,[[hv]]_{t-1} + [[Wm]]_x\,x_t + [[bv]]\big)"],
            "plain": "Read the sequence one step at a time. Each {{hv:hidden state}} mixes the previous one with the new input. Simple, but it struggles to remember far back.",
            "role": "Takes a sequence; its states feed a dense output layer."}
G["lstm"] = {"tex": [r"c_t = f_t [[odot]] c_{t-1} + i_t [[odot]] \tilde{c}_t, \qquad [[hv]]_t = o_t [[odot]] [[tanh]](c_t)"],
             "plain": "An RNN with a separate memory cell c and three gates: forget (f) decides what to keep, input (i) what to add, output (o) what to show. This lets it remember over long sequences.",
             "role": "Takes a sequence; its states feed a dense output layer."}
G["gru"] = {"tex": [r"[[hv]]_t = (1 - z_t) [[odot]] [[hv]]_{t-1} + z_t [[odot]] \tilde{h}_t"],
            "plain": "A lighter LSTM with two gates. The update gate z blends the old state with a new candidate; there is no separate memory cell.",
            "role": "Takes a sequence; its states feed a dense output layer."}
G["ssm_mamba"] = {"tex": [r"[[hv]]_t = \bar{A}\,[[hv]]_{t-1} + \bar{B}\,x_t, \qquad y_t = C\,[[hv]]_t"],
                  "plain": "A state-space model carries a fixed-size {{hv:state}} through the sequence, updated by matrices. Mamba makes B, C and the step size depend on the input, so it can choose what to remember. Cost grows linearly with length.",
                  "role": "In place of attention in the block."}
G["encoder_decoder_seq2seq"] = {"plain": "An encoder reads the whole input; a decoder writes the output one token at a time while attending to the encoder's states. Used for translation and summarisation (T5, BART).",
                                "role": "Takes source tokens, produces target tokens."}
G["diffusion_model"] = {"tex": [r"x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,[[noise]], \qquad [[L]] = \big\| [[noise]] - \epsilon_\theta(x_t, t) \big\|^2"],
                        "plain": "Training adds {{noise:noise}} to a clean image in t steps and teaches a network to predict that noise. Generation starts from pure noise and removes the predicted noise step by step.",
                        "role": "Takes noise (and often a text prompt); produces images or latents."}
G["gan"] = {"tex": [r"\min_G \max_D \;\; [[E]]_x[\log D(x)] + [[E]]_z[\log(1 - D(G(z)))]"],
            "plain": "Two networks compete. The generator G turns random noise into fakes; the discriminator D tries to tell real from fake. G improves by fooling D.",
            "role": "Takes random noise; the generator's output is the product."}
G["autoencoder_vae"] = {"tex": [r"[[L]] = -[[E]]_{q(z|x)}[\log p(x|z)] + D_{\mathrm{KL}}\big(q(z|x)\,\|\,\mathcal{N}(0, I)\big)"],
                        "plain": "Encode the input into a small latent code, decode it back, and penalise both a poor reconstruction and a latent distribution that strays from a standard normal. The second term lets you sample new latents.",
                        "role": "Takes data; its latents feed generation or compression (Stable Diffusion runs in a VAE's latent space)."}
G["gnn"] = {"plain": "A network for graphs. Each layer lets every node collect messages from its neighbours and update its own vector. Open the box for the steps.",
            "role": "Takes a graph; its node vectors feed a classifier."}
G["conv_layer"] = {"tex": [r"y_{i,j} = \sum_{a,b} w_{a,b}\; x_{i+a,\,j+b} + b"],
                   "plain": "Slide a small learned filter over the image and, at each position, add up the filter weights times the pixels under it. The same filter is reused everywhere, so it finds the same pattern anywhere.",
                   "role": "Early in a CNN, before activation and pooling."}
G["pooling_layer"] = {"tex": [r"y_{i,j} = \max_{(a,b) \in \text{window}} x_{2i+a,\,2j+b}"],
                      "plain": "Shrink the feature map by keeping the largest value in each small window. It halves the size and makes the network tolerate small shifts.",
                      "role": "After a convolution and its activation."}
G["flatten_layer"] = {"plain": "Unrolls a grid of features into one long vector so dense layers can use it.", "role": "Between the last convolution/pooling and the dense layers."}
G["dense_layer"] = {"tex": [r"y = [[Wm]]\,x + [[bv]]"], "plain": "Every output is a weighted sum of every input plus {{bv:a bias}}. The basic learned layer.",
                    "role": "At the end of CNNs, RNNs and GNNs as the classifier."}
G["recurrent_cell"] = {"tex": [r"[[hv]]_t = [[tanh]]\big([[Wm]]_h\,[[hv]]_{t-1} + [[Wm]]_x\,x_t + [[bv]]\big)"], "plain": "One step of a plain RNN: mix the previous state with the new input.", "role": "Inside an RNN."}
G["lstm_cell"] = {"tex": [r"f_t = [[sig]]([[Wm]]_f[h_{t-1}, x_t] + b_f), \quad i_t = [[sig]]([[Wm]]_i[\cdot] + b_i), \quad o_t = [[sig]]([[Wm]]_o[\cdot] + b_o)"],
                  "plain": "Three {{sig:sigmoid}} gates read the previous state and the new input and decide what to forget, what to write and what to show.", "role": "Inside an LSTM."}
G["gru_cell"] = {"tex": [r"z_t = [[sig]]([[Wm]]_z[h_{t-1}, x_t]), \quad r_t = [[sig]]([[Wm]]_r[h_{t-1}, x_t]), \quad \tilde{h}_t = [[tanh]]([[Wm]][r_t [[odot]] h_{t-1}, x_t])"],
                 "plain": "The update gate z and reset gate r decide how much of the old state to keep and how much to use when making the new candidate.", "role": "Inside a GRU."}
G["ssm_block"] = {"plain": "One Mamba-style layer: a selective state-space scan plus a gated projection, used in place of attention.", "role": "Inside an SSM / Mamba model."}
G["generator_net"] = {"tex": [r"\hat{x} = G(z), \qquad z \sim \mathcal{N}(0, I)"], "plain": "Turns a random noise vector z into a fake sample.", "role": "Inside a GAN; its fakes go to the discriminator."}
G["discriminator_net"] = {"tex": [r"D(x) \in (0, 1)"], "plain": "Outputs the probability that its input is real rather than generated.", "role": "Inside a GAN, after the generator."}
G["latent_space"] = {"tex": [r"z = [[mu]] + [[sd]] \odot [[noise]]"],
                     "plain": "The compressed code in the middle of an autoencoder. In a VAE it is sampled as the mean plus the spread times random noise (the reparameterisation trick), so gradients can flow through the sampling.",
                     "role": "Between the encoder and the decoder."}
G["noise_scheduler"] = {"tex": [r"\bar\alpha_t = \prod_{s=1}^{t} (1 - \beta_s)"],
                        "plain": "Fixes how much noise is added at each diffusion step. ᾱ_t is the share of the original signal left after t steps.",
                        "example": "With β = 0.02 at every step, after 10 steps ᾱ = 0.98¹⁰ = 0.82.",
                        "role": "Inside a diffusion model, alongside the U-Net."}
G["message_passing"] = {"tex": [r"[[hv]]_v' = \phi\Big([[hv]]_v,\; \bigoplus_{u \in \mathcal{N}(v)} \psi([[hv]]_v, [[hv]]_u)\Big)"],
                        "plain": "Every node gathers a message from each neighbour, combines them (sum, mean or max), and updates its own vector with a small learned network.",
                        "role": "The core step inside a GNN."}
G["graph_aggregation"] = {"tex": [r"[[hv]]_G = \frac{1}{|V|}\sum_{v} [[hv]]_v"], "plain": "Combines all node vectors into one vector for the whole graph, here by averaging.", "role": "After message passing, before the classifier."}
G["generic_encoder"] = {"plain": "Any network that turns an input into a compact representation.", "role": "The first half of an encoder–decoder or autoencoder."}
G["generic_decoder"] = {"plain": "Any network that turns a representation back into an output.", "role": "The second half of an encoder–decoder or autoencoder."}

# --------------------------------------------------------------------------- Training
G["loss_cross_entropy"] = {"tex": [r"[[L]] = -\sum_{v} y_v [[log]]\, [[ptok]]_v = -[[log]]\, [[ptok]]_{\text{correct}}"],
                           "plain": "Take the probability the model gave the correct answer and return −log of it. Confident and right costs almost nothing; confident and wrong costs a lot.",
                           "example": "p = 0.9 gives 0.105; p = 0.1 gives 2.30.", "role": "After the output softmax; feeds backpropagation."}
G["loss_contrastive"] = {"tex": [r"[[L]] = -[[log]] \frac{e^{\operatorname{sim}(a, p)/\tau}}{\sum_{n} e^{\operatorname{sim}(a, n)/\tau}}"],
                         "plain": "Pull an anchor's vector toward its matching pair p and push it away from everything else in the batch (InfoNCE). τ is a temperature.",
                         "role": "Trains embedding models and CLIP."}
G["optimizer_sgd"] = {"tex": [r"[[theta]] \leftarrow [[theta]] - [[eta]]\, [[grad]]"],
                      "plain": "Move {{theta:every weight}} a small step, set by {{eta:the learning rate}}, against {{grad:its gradient}}.",
                      "role": "After backpropagation, once per step."}
G["optimizer_adam_adamw"] = {"tex": [r"m_t = \beta_1 m_{t-1} + (1-\beta_1)[[gt]], \qquad v_t = \beta_2 v_{t-1} + (1-\beta_2)[[gt]]^2",
                                     r"[[theta]] \leftarrow [[theta]] - [[eta]]\left(\frac{\hat m_t}{\sqrt{\hat v_t} + [[eps]]} + \lambda [[theta]]\right)"],
                             "plain": "Keep a running average of {{gt:the gradient}} (m) and of its square (v). Step in the direction of m, divided by √v so every weight gets a sensibly sized step. AdamW also shrinks every weight slightly (λ, weight decay), separately from the gradient.",
                             "example": "Typical settings: β₁ = 0.9, β₂ = 0.999 (0.95 for LLMs), ε = 1e-8, λ = 0.1.",
                             "role": "After backpropagation, once per step. Its two moment buffers are why training needs about 16 bytes per parameter."}
G["lr_scheduler"] = {"tex": [r"[[eta]]_t = [[eta]]_{\min} + \tfrac{1}{2}([[eta]]_{\max} - [[eta]]_{\min})\left(1 + \cos\frac{\pi t}{T}\right)"],
                     "plain": "Change {{eta:the learning rate}} over training: usually a short linear warm-up, then a cosine decay from the peak to a small floor.",
                     "role": "Attached to the optimizer."}
G["weight_initialization"] = {"tex": [r"\operatorname{Var}(w) = \frac{2}{n_{\text{in}}} \;\;(\text{He}), \qquad \operatorname{Var}(w) = \frac{2}{n_{\text{in}} + n_{\text{out}}} \;\;(\text{Xavier})"],
                              "plain": "Start the weights as small random numbers whose spread depends on the layer width, so signals neither explode nor vanish as they pass through many layers.",
                              "role": "Before training starts."}
G["backprop_autograd"] = {"tex": [r"\frac{\partial [[L]]}{\partial w} = \frac{\partial [[L]]}{\partial y}\,\frac{\partial y}{\partial w}"],
                          "plain": "Apply the chain rule backwards from the loss through every layer to get the gradient of every weight. Frameworks record the forward pass and do this automatically.",
                          "role": "Between the loss and the optimizer."}
G["gradient_accumulation"] = {"tex": [r"g = \frac{1}{K}\sum_{k=1}^{K} g_k"],
                              "plain": "Run K small batches, add up their gradients, and update once. You get the effect of a K-times larger batch without the memory.",
                              "example": "Batch 8 per GPU, 4 GPUs, K = 8: effective batch 8 × 4 × 8 = 256.", "role": "Between backpropagation and the optimizer."}
G["gradient_clipping"] = {"tex": [r"g \leftarrow g \cdot \min\!\left(1, \frac{c}{\|g\|}\right)"],
                          "plain": "If the gradient's overall size is above c, shrink it to size c, keeping its direction. Stops one bad batch from blowing up training.",
                          "example": "c = 1.0 and ‖g‖ = 4: every gradient value is multiplied by 0.25.", "role": "Between backpropagation and the optimizer."}
G["checkpointing"] = {"plain": "Saves the weights, optimizer state and step counter regularly so training can resume after a crash and so you can evaluate earlier points.",
                      "role": "Alongside the training loop."}
G["pretraining_loop"] = {"tex": [r"[[L]] = -\frac{1}{T}\sum_{t=1}^{T} [[log]]\, [[ptok]]_\theta(x_t \mid x_{<t})"],
                         "plain": "Show the model huge amounts of text and train it to predict each next token. This is where it learns language and facts.",
                         "role": "The first stage; post-training (SFT, RLHF) starts from its result."}
G["adapter_prefix_tuning"] = {"tex": [r"\operatorname{Attention}\big(Q,\; [P_K; K],\; [P_V; V]\big)"],
                              "plain": "Keep the whole model frozen. Learn a few extra key and value vectors (P_K, P_V) that are placed in front of every layer's real keys and values, steering the model without changing its weights.",
                              "role": "Wraps a frozen model; open the box to see what is trainable."}
G["lora"] = {"tex": [r"W' = W + \frac{\alpha}{r}\,B A, \qquad B \in \mathbb{R}^{d \times r},\; A \in \mathbb{R}^{r \times k}"],
            "plain": "Keep the weight matrix W frozen and learn two thin matrices B and A beside it. Their product BA has the same shape as W but only r columns of freedom, so a rank r of 8 to 64 trains about 1% of the weights. The scale α / r sets how strongly the change is applied.",
            "example": "A 4096 × 4096 matrix has 16.8 million weights. With r = 16, B and A together have 2 × 4096 × 16 = 131,072, which is 0.8%.",
            "role": "Wraps the weights of a frozen model during fine-tuning."}
G["qlora"] = {"plain": "LoRA on top of a model loaded in 4 bits. The frozen weights are stored in the 4-bit NF4 format and turned back into 16-bit only for each multiplication, while the LoRA matrices stay in 16-bit and are the only part that trains.",
             "example": "A 7B model needs about 14 GB in 16-bit but about 4 GB in 4-bit, so QLoRA fine-tunes it on a 16 GB GPU.",
             "role": "Wraps the weights of a frozen, 4-bit model during fine-tuning."}

# --------------------------------------------------------------------------- Training Optimization
G["data_parallelism"] = {"tex": [r"g = \frac{1}{[[Ncnt]]}\sum_{i=1}^{[[Ncnt]]} g_i"],
                         "plain": "Every GPU holds a full copy of the model, works on different data, and the {{Ncnt:N}} gradients are averaged before each update.",
                         "role": "The simplest way to use many GPUs; often combined with sharding."}
G["ddp"] = {"plain": "PyTorch's DistributedDataParallel: data parallelism where gradients are averaged with all-reduce while the backward pass is still running, so communication overlaps compute.",
            "role": "Wraps the model in data-parallel training."}
G["tensor_parallelism"] = {"tex": [r"Y = X\,[\,[[Wm]]_1 \;|\; [[Wm]]_2\,] = [\,X[[Wm]]_1 \;|\; X[[Wm]]_2\,]"],
                           "plain": "Split each big {{Wm:weight matrix}} across GPUs by columns (or rows). Each GPU computes its slice and the slices are joined. Needs very fast links, so it stays inside one node.",
                           "role": "Inside each layer, across the GPUs of one node."}
G["pipeline_parallelism"] = {"tex": [r"\text{idle share} = \frac{p - 1}{m + p - 1}"],
                             "plain": "Put different layers on different GPUs and pass micro-batches along like an assembly line. With p stages and m micro-batches, some time is lost while the pipeline fills and empties.",
                             "example": "p = 4 stages, m = 16 micro-batches: 3 / 19 = 16% idle.", "role": "Across nodes for very large models."}
G["fsdp"] = {"tex": [r"\text{memory per GPU} \approx \frac{16\,[[Psi]]}{[[Ncnt]]}"],
             "plain": "Fully Sharded Data Parallel: each GPU keeps only a 1/N slice of the weights, gradients and optimizer state, and gathers the full weights of one layer just before using it.",
             "example": "A 7B model needs about 16 × 7 = 112 GB for weights, gradients and Adam state; across 8 GPUs that is 14 GB each.",
             "role": "Wraps the model for training on many GPUs."}
G["zero_sharding"] = {"tex": [r"\text{ZeRO-1: } 4[[Psi]] + \frac{12[[Psi]]}{N}, \quad \text{ZeRO-2: } 2[[Psi]] + \frac{14[[Psi]]}{N}, \quad \text{ZeRO-3: } \frac{16[[Psi]]}{N} \;\text{bytes}"],
                      "plain": "DeepSpeed ZeRO splits training memory across N GPUs in stages: stage 1 splits the optimizer state, stage 2 also the gradients, stage 3 also the weights.",
                      "role": "Wraps the model, like FSDP."}
G["mixed_precision"] = {"tex": [r"\text{compute in bf16/fp16}, \qquad \text{master weights and optimizer in fp32}"],
                        "plain": "Do the heavy maths in 16-bit numbers, which is about twice as fast and half the memory, but keep a 32-bit master copy of the weights for the updates. fp16 also needs loss scaling to avoid tiny gradients rounding to zero; bf16 does not.",
                        "role": "Applies to the whole training loop."}
G["gradient_activation_checkpointing"] = {"plain": "Keep only some layers' activations during the forward pass and recompute the rest during the backward pass. About 30% more compute for much less memory.",
                                          "role": "Applies to the layers of the model during training."}
G["activation_recomputation"] = {"plain": "The same idea as activation checkpointing: throw activations away and recompute them when the backward pass needs them.", "role": "Applies to the layers during training."}
G["fused_kernels"] = {"plain": "Combines several small GPU operations (for example add, normalise, activate) into one kernel, so data is read from memory once instead of several times.", "role": "Inside layers, at the kernel level."}
G["compilation_xla"] = {"plain": "A compiler (XLA, torch.compile) traces the model and turns it into optimised kernels for the hardware.", "role": "Wraps the model code."}

# --------------------------------------------------------------------------- Quantization
_Q = {"tex": [r"q = [[round]]\!\left(\frac{x}{[[sc]]}\right) + [[zp]], \qquad \hat{x} = [[sc]]\,(q - [[zp]])"]}
G["ptq_int8"] = {**_Q, "plain": "After training, store each weight as an 8-bit integer q. {{sc:The scale}} says how much one step is worth, {{zp:the zero point}} which integer means 0. Halves memory versus 16-bit.",
                 "example": "Weights between −1 and 1 in int8: s = 2 / 255 = 0.0078, so 0.5 is stored as 64.", "role": "Applied to a trained model before serving."}
G["ptq_int4"] = {**_Q, "plain": "The same as int8 but with only 16 levels, usually with a separate scale per small group of weights (for example 128) to keep accuracy. A quarter of 16-bit memory.",
                 "role": "Applied to a trained model before serving."}
G["gptq"] = {"tex": [r"\min_{\hat{W}} \big\| W X - \hat{W} X \big\|_2^2"],
             "plain": "Quantise the weights one column at a time and adjust the remaining columns to cancel the error, using a small calibration set X, so the layer's outputs barely change.",
             "role": "Applied to a trained model before serving."}
G["awq"] = {"tex": [r"Q(w \cdot s)\,\frac{x}{s}"],
            "plain": "Activation-aware quantisation: find the 1% of weight channels that matter most (those with large activations), scale them up by s before quantising and divide the input by s, so they lose less precision.",
            "role": "Applied to a trained model before serving."}
G["gguf_llamacpp"] = {"plain": "llama.cpp's file format for quantised models: weights in blocks with their own scale, in many bit widths (for example Q4_K_M), built to run on CPUs and laptops.", "role": "The final export for local inference."}
G["bitsandbytes"] = {"plain": "A library for 8-bit and 4-bit loading. Its 8-bit mode keeps rare large outlier values in 16-bit; its 4-bit NF4 mode is what QLoRA uses.", "role": "Applied when loading a model for training or inference."}
G["dynamic_quantization"] = {"plain": "Weights are stored quantised; activations are quantised on the fly at run time with a scale computed from each batch.", "role": "Applied at inference."}
G["static_quantization"] = {"plain": "Both weights and activations are quantised with scales fixed in advance from a calibration run. Fastest, but needs calibration data.", "role": "Applied before inference."}
G["qat"] = {"tex": [r"\text{forward: } \hat{w} = [[round]](w / [[sc]])\,[[sc]], \qquad \text{backward: } \frac{\partial \hat{w}}{\partial w} \approx 1"],
            "plain": "Train with rounding in the forward pass so the model learns to cope with it. Rounding has no useful gradient, so the backward pass pretends it is the identity (the straight-through estimator).",
            "role": "During training or fine-tuning, before quantised serving."}
G["mixed_precision_quantization"] = {"plain": "Different layers get different bit widths: sensitive layers stay at 8 or 16 bits, the rest go to 4.", "role": "Applied to a trained model before serving."}
