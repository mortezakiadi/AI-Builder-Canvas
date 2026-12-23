r"""Lessons shown by the Learn button: formula, plain English, clickable pieces.

Formula syntax
  tex      a list of LaTeX lines (KaTeX). A piece is written [[id]] and is drawn
           in its colour, clickable. The same id may appear many times.
  plain    plain-English reading. {{id:words}} colours those words like piece id,
           and clicking them highlights that piece in the formula.
  example  optional worked example with real numbers (same {{id:words}} syntax).
  role     one or two sentences on where the part sits in a pipeline.
  parts    pieces used only in this lesson, or overrides of the shared pieces.

Shared pieces (PIECES) give each concept one colour across every lesson, so
"the policy" is always orange and "the frozen reference" always violet.
"""

C = {  # one colour per concept
    "policy": "#fb923c", "ref": "#a78bfa", "reward": "#facc15", "adv": "#34d399", "coef": "#38bdf8",
    "fn": "#f472b6", "clip": "#22d3ee", "win": "#4ade80", "lose": "#f87171", "data": "#cbd5e1", "agg": "#94a3b8",
    "value": "#c084fc", "count": "#fde68a",
}

PIECES = {
    "pi": {"tex": r"\pi_\theta", "color": C["policy"], "name": "The policy: the model you are training",
           "say": "pi sub theta: \"pie\" then \"THAY-tuh\"",
           "what": "π (pi) here is not 3.14. It means \"the model's probability\". The small θ (theta) underneath stands for the model's current weights. So π_θ(y | x) reads: how likely the model, as it is right now, is to write answer y for prompt x."},
    "ref": {"tex": r"\pi_{\mathrm{ref}}", "color": C["ref"], "name": "The reference model: a frozen copy of the policy",
            "say": "pi sub ref: \"pie ref\"",
            "what": "The same kind of probability as π_θ, but from a copy of the model that was frozen at the start of this stage and never changes. Comparing against it measures how far training has moved the model."},
    "old": {"tex": r"\pi_{\mathrm{old}}", "color": C["ref"], "name": "The policy before this update",
            "say": "pi sub old: \"pie old\"", "what": "The model's probabilities at the moment the answers were sampled, a few steps ago. It is used to measure how much one update changes the model."},
    "x": {"tex": "x", "color": C["data"], "name": "The prompt", "what": "The question or instruction the model is answering."},
    "y": {"tex": "y", "color": C["data"], "name": "An answer", "what": "One completion the model wrote (or that is in the dataset) for prompt x."},
    "yw": {"tex": "y_w", "color": C["win"], "name": "The chosen answer", "say": "y sub w (w for win)",
           "what": "The answer people (or a judge) preferred for this prompt."},
    "yl": {"tex": "y_l", "color": C["lose"], "name": "The rejected answer", "say": "y sub l (l for lose)",
           "what": "The answer that lost the comparison for this prompt."},
    "beta": {"tex": r"\beta", "color": C["coef"], "name": "Beta: how strongly to stay close to the reference", "say": "beta: \"BAY-tuh\"",
             "what": "A dial. A bigger β (beta) means \"change the model less, stay near the frozen copy\". A smaller β lets the model move further to fit the data."},
    "sigma": {"tex": r"\sigma", "color": C["fn"], "name": "The sigmoid function", "say": "sigma: \"SIG-muh\"",
              "what": "Here σ (sigma) is a squashing function. It turns any number into a value between 0 and 1: big positive numbers become nearly 1, big negative numbers nearly 0, and 0 becomes exactly 0.5. Read σ(z) as \"the probability that the first one wins\"."},
    "log": {"tex": r"\log", "color": C["fn"], "name": "Logarithm", "say": "\"log\"",
            "what": "The log turns tiny probabilities into manageable numbers and turns multiplying into adding. log 1 = 0, and the log of a probability below 1 is negative. −log(p) is the \"surprise\": 0 when p = 1, large when p is small."},
    "E": {"tex": r"\mathbb{E}", "color": C["agg"], "name": "Expected value: the average", "say": "\"expected value of\"",
          "what": "The blackboard-bold E means \"take the average over many examples\". In practice it is the average over the batch."},
    "sum": {"tex": r"\sum", "color": C["agg"], "name": "Sum: add them all up", "say": "capital sigma: \"SIG-muh\", read as \"the sum of\"",
            "what": "Capital Σ (sigma) means \"add up the thing after me, once for each value of the counter written underneath\"."},
    "theta": {"tex": r"\theta", "color": C["policy"], "name": "The model's weights", "say": "theta: \"THAY-tuh\"",
              "what": "θ (theta) stands for all the numbers inside the model that training changes."},
    "eps": {"tex": r"\epsilon", "color": C["clip"], "name": "Epsilon: the clip range", "say": "epsilon: \"EP-sih-lon\"",
            "what": "ε (epsilon) sets how much one update may change any answer's probability. With ε = 0.2, the new probability may be at most 20% higher or lower than the old one before the update stops counting."},
    "rho": {"tex": r"\rho", "color": C["clip"], "name": "The probability ratio", "say": "rho: \"row\"",
            "what": "ρ (rho) = new probability ÷ old probability for the same token. 1 means unchanged, 1.3 means the update made that token 30% more likely."},
    "A": {"tex": r"\hat{A}", "color": C["adv"], "name": "The advantage: better or worse than expected?", "say": "\"A hat\"",
          "what": "A positive advantage means this answer did better than expected, so make it more likely. Negative means worse than expected, so make it less likely. The hat ^ means it is an estimate."},
    "r": {"tex": "r", "color": C["reward"], "name": "The reward", "what": "The score an answer got from the reward signal (a verifier, a judge, a reward model)."},
    "clipf": {"tex": r"\operatorname{clip}", "color": C["clip"], "name": "Clip", "what": "clip(z, a, b) keeps z between a and b: anything below a becomes a, anything above b becomes b."},
    "min": {"tex": r"\min", "color": C["fn"], "name": "Minimum", "what": "Take the smaller of the two. Here it makes the update pessimistic: it never takes credit for more change than the clip allows."},
    "KL": {"tex": r"D_{\mathrm{KL}}", "color": C["coef"], "name": "KL divergence: how different two models are", "say": "\"K L\", after Kullback and Leibler",
           "what": "A single number for how differently two models assign probabilities. 0 means identical. It grows as the policy drifts from the reference."},
    "G": {"tex": "G", "color": C["count"], "name": "Group size", "what": "How many answers are sampled for the same prompt. They are compared with each other."},
    "ind": {"tex": r"\mathbb{1}", "color": C["fn"], "name": "Indicator: 1 if true, else 0", "say": "\"indicator of\"",
            "what": "The double-struck 1 is a yes/no switch: it equals 1 when the condition in the brackets is true and 0 when it is false."},
    "L": {"tex": r"\mathcal{L}", "color": C["agg"], "name": "The loss", "say": "\"loss\"",
          "what": "The number training tries to make smaller. Lower loss means the model behaves more like the objective wants."},
    "lam": {"tex": r"\lambda", "color": C["coef"], "name": "Lambda: a weight", "say": "lambda: \"LAM-duh\"",
            "what": "λ (lambda) is a weight that decides how much one part of the formula counts compared with another."},
    "alpha": {"tex": r"\alpha", "color": C["coef"], "name": "Alpha: a weight", "say": "alpha: \"AL-fuh\"", "what": "α (alpha) is a weight."},
    "gamma": {"tex": r"\gamma", "color": C["coef"], "name": "Gamma", "say": "gamma: \"GAM-uh\"", "what": "γ (gamma)."},
    "mu": {"tex": r"\mu", "color": C["agg"], "name": "Mu: the mean", "say": "mu: \"myoo\"", "what": "μ (mu) is the average."},
    "std": {"tex": r"\sigma", "color": C["agg"], "name": "Sigma: the standard deviation", "say": "sigma: \"SIG-muh\"",
            "what": "Here σ (sigma) is the standard deviation: how spread out the numbers are. Small σ means they are all close together."},
    "V": {"tex": "V", "color": C["value"], "name": "The value estimate", "what": "The critic's guess of how much reward is still to come from this point in the answer."},
    "delta": {"tex": r"\delta", "color": C["value"], "name": "Delta: the surprise at one step", "say": "delta: \"DEL-tuh\"",
              "what": "δ (delta) = what actually happened at this step minus what the critic expected."},
    "T": {"tex": "T", "color": C["coef"], "name": "Temperature", "what": "Divides the scores before they turn into probabilities. T below 1 makes the model pick its favourite word more often; T above 1 spreads choices out."},
}

L = {}

L["sft_trainer"] = {
    "tex": [r"[[L]]_{\mathrm{SFT}}([[theta]]) = -\frac{1}{|[[y]]|}[[sum]]_{t=1}^{|[[y]]|} [[log]]\, [[pi]]\big([[yt]] \mid [[x]], [[yprev]]\big)"],
    "parts": {"yt": {"tex": "y_t", "color": C["win"], "name": "The t-th token of the good answer", "say": "\"y sub t\"", "what": "One word-piece of the demonstration answer, at position t."},
              "yprev": {"tex": "y_{<t}", "color": C["data"], "name": "Every token before it", "say": "\"y before t\"", "what": "The part of the answer already written. The model predicts the next token given the prompt and this prefix."}},
    "plain": "Go through {{yt:the good answer}} one token at a time. For each token, ask {{pi:the model}} how likely it thought that token was, given {{x:the prompt}} and {{yprev:the words so far}}. Take the {{log:log}}, flip the sign, and {{sum:average}} it. Training pushes that number down, which means pushing the probability of every correct token up.",
    "example": "If the model gives the next correct token probability 0.25, that token adds −log(0.25) = 1.39 to the loss. At probability 0.9 it adds only 0.11.",
    "role": "Usually the first training stage. It teaches the format and the basic behaviour that later preference or RL stages start from.",
}
L["reward_trainer"] = {
    "tex": [r"[[L]]_{\mathrm{RM}} = -[[log]]\, [[sigma]]\Big([[rphi]]([[x]], [[yw]]) - [[rphi]]([[x]], [[yl]])\Big)"],
    "parts": {"rphi": {"tex": r"r_\phi", "color": C["reward"], "name": "The reward model's score", "say": "r sub phi: phi is \"fye\" (or \"fee\")",
                       "what": "The reward model's output: one number for how good an answer is. φ (phi) stands for the reward model's own weights, which this stage trains."}},
    "plain": "Score {{yw:the chosen answer}} and {{yl:the rejected answer}} with {{rphi:the reward model}}. {{sigma:The sigmoid}} turns the difference of the two scores into the probability that the chosen one wins. Training makes that probability high, so the reward model learns to score answers the way the labellers chose.",
    "example": "Scores 1.2 (chosen) and 0.3 (rejected): difference 0.9, σ(0.9) = 0.71, loss = −log 0.71 = 0.34. If the scores were reversed the loss would be −log σ(−0.9) = 1.24.",
    "role": "Classic RLHF stage 2. It comes after SFT (it usually starts from the SFT model) and its scores feed PPO or Best-of-N.",
}
L["ppo_trainer"] = {
    "tex": [r"[[L]]^{\mathrm{CLIP}}([[theta]]) = -[[E]]_t\Big[[[min]]\big([[rho]]_t [[A]]_t,\; [[clipf]]([[rho]]_t, 1-[[eps]], 1+[[eps]])\, [[A]]_t\big)\Big]",
            r"[[rho]]_t = \frac{[[pi]](y_t \mid s_t)}{[[old]](y_t \mid s_t)}, \qquad [[r]]_t = [[r]]([[x]],[[y]])\,\mathbb{1}[t=T] - [[beta]]\,[[log]]\frac{[[pi]](y_t \mid s_t)}{[[ref]](y_t \mid s_t)}"],
    "parts": {"beta": {"name": "KL coefficient (kl_coef in TRL)", "what": "How much each token pays for drifting away from the reference. TRL's default is 0.05."}},
    "plain": "For every token, look at {{A:the advantage}} (was this better or worse than {{V:the critic}} expected?) and at {{rho:how much the update changes that token's probability}}. Move the probability in the direction of the advantage, but {{clipf:stop counting}} once it has moved more than {{eps:ε}}. The {{r:reward}} itself is the reward-model score at the end of the answer, minus {{beta:a penalty}} on every token for drifting from {{ref:the frozen reference}}.",
    "example": "Advantage +2, ε = 0.2. If the update would make a token 1.5× more likely (ρ = 1.5), the clipped term caps it at 1.2 × 2 = 2.4 instead of 3.0, so the update gets no extra credit for overshooting.",
    "role": "Classic RLHF stage 3. It needs four models: the policy, the frozen reference, the critic (value model) and the reward model.",
}
L["grpo_trainer"] = {
    "tex": [r"[[A]]_i = \frac{[[r]]_i - \operatorname{mean}([[r]]_1, \dots, [[r]]_{[[G]]})}{\operatorname{std}([[r]]_1, \dots, [[r]]_{[[G]]})}",
            r"J([[theta]]) = [[E]]\Big[\frac{1}{[[G]]}[[sum]]_{i=1}^{[[G]]}\frac{1}{|o_i|}[[sum]]_{t}[[min]]\big([[rho]]_{i,t}[[A]]_i,\; [[clipf]]([[rho]]_{i,t},1-[[eps]],1+[[eps]])[[A]]_i\big)\Big] - [[beta]]\, [[KL]]\big([[pi]] \,\|\, [[ref]]\big)"],
    "parts": {"beta": {"name": "KL coefficient beta", "what": "How much to penalise drifting from the reference. TRL's default is 0.0, which turns the penalty off and skips loading the reference model."}},
    "plain": "Sample {{G:G answers}} to the same prompt and score each with {{r:the reward}}. An answer's {{A:advantage}} is how far its reward is above the group's average, in units of the group's spread. Then make above-average answers more likely and below-average ones less likely, with the same {{clipf:clip}} as PPO. There is no critic: the other answers in the group play that role.",
    "example": "G = 4 answers with rewards 1, 0, 0, 1. Mean 0.5, standard deviation 0.577. Advantages: +0.87, −0.87, −0.87, +0.87. If all four had reward 1, every advantage would be 0 and that prompt would teach nothing.",
    "role": "Online RL for tasks a program can check (math, code, format). It takes prompts and a reward signal; it generates its own answers.",
    "note": "TRL's default loss_type 'dapo' averages over all tokens in the batch instead of the 1/|o_i| per answer shown here, which removes a length bias.",
}
L["rloo_trainer"] = {
    "tex": [r"[[A]]_i = [[r]]_i - \frac{1}{k-1}[[sum]]_{j \neq i}[[r]]_j"],
    "parts": {"k": {"tex": "k", "color": C["count"], "name": "Samples per prompt", "what": "How many answers are drawn for each prompt."}},
    "plain": "For each answer, the baseline is {{sum:the average reward of the other answers}} to the same prompt, leaving this one out. The {{A:advantage}} is {{r:its reward}} minus that baseline.",
    "example": "Rewards 1, 0, 0, 1. For answer 1 the others average (0 + 0 + 1) / 3 = 0.33, so its advantage is 1 − 0.33 = +0.67. For answer 2: 0 − 0.67 = −0.67.",
    "role": "Online RL like GRPO, and it works with as few as 2 samples per prompt.",
}
L["reinforce_pp_trainer"] = {
    "tex": [r"[[A]]_t = [[sum]]_{s \ge t}\Big([[r]]_s - [[beta]]\,[[log]]\frac{[[pi]](y_s \mid \cdot)}{[[ref]](y_s \mid \cdot)}\Big), \qquad \tilde{A}_t = \frac{[[A]]_t - [[mu]]_{\mathrm{batch}}}{[[std]]_{\mathrm{batch}}}"],
    "plain": "Each token's {{A:advantage}} is {{sum:the reward still to come}} minus {{beta:a per-token penalty}} for drifting from {{ref:the reference}}. Then it is normalised with {{mu:the mean}} and {{std:spread}} of the whole batch, not of one group.",
    "role": "Critic-free online RL in OpenRLHF and veRL.",
}
L["dpo_trainer"] = {
    "tex": [r"[[L]]_{\mathrm{DPO}} = -[[log]]\,[[sigma]]\!\left([[beta]][[log]]\frac{[[pi]]([[yw]] \mid [[x]])}{[[ref]]([[yw]] \mid [[x]])} - [[beta]][[log]]\frac{[[pi]]([[yl]] \mid [[x]])}{[[ref]]([[yl]] \mid [[x]])}\right)"],
    "plain": "For {{yw:the chosen answer}}, measure how much more likely {{pi:the model}} makes it than {{ref:the frozen copy}} does. Do the same for {{yl:the rejected answer}}. Training pushes the first number above the second. {{beta:β}} scales the gap, and {{sigma:the sigmoid}} turns it into a win probability.",
    "example": "Chosen log-ratio +0.4, rejected −0.6, β = 0.1: σ(0.1 × 1.0) = σ(0.1) = 0.525, loss = −log 0.525 = 0.644. As training widens the gap the loss falls toward 0.",
    "role": "Offline preference learning. It usually comes after SFT, and the reference is the SFT model.",
}
L["ipo_trainer"] = {
    "tex": [r"[[L]]_{\mathrm{IPO}} = \left(h - \frac{1}{2[[tau]]}\right)^{2}, \qquad h = [[log]]\frac{[[pi]]([[yw]]\mid[[x]])\,[[ref]]([[yl]]\mid[[x]])}{[[pi]]([[yl]]\mid[[x]])\,[[ref]]([[yw]]\mid[[x]])}"],
    "parts": {"tau": {"tex": r"\tau", "color": C["coef"], "name": "Tau: the regularisation strength", "say": "tau: \"tow\" (rhymes with \"cow\")",
                      "what": "τ (tau) sets the target gap 1/(2τ). In TRL it is DPO's beta with loss_type 'ipo'."}},
    "plain": "Compute the same chosen-versus-rejected gap h as DPO. Instead of pushing it ever higher, pull it toward {{tau:a fixed target}} with a squared error. That stops the model from overfitting when the preferences are noisy.",
    "example": "τ = 0.1 makes the target gap 1/(2 × 0.1) = 5. A gap of 3 gives loss (3 − 5)² = 4; a gap of 8 gives (8 − 5)² = 9, so overshooting is penalised too.",
    "role": "Drop-in alternative to DPO, after SFT.",
}
L["spin_trainer"] = {
    "tex": [r"[[L]]_{\mathrm{SPIN}} = -[[log]]\,[[sigma]]\!\left([[beta]][[log]]\frac{[[pi]]([[yreal]] \mid [[x]])}{[[pit]]([[yreal]] \mid [[x]])} - [[beta]][[log]]\frac{[[pi]]([[yself]] \mid [[x]])}{[[pit]]([[yself]] \mid [[x]])}\right), \qquad [[yself]] \sim [[pit]](\cdot \mid [[x]])"],
    "parts": {
        "pit": {"tex": r"\pi_{t}", "color": C["ref"], "name": "Last round's model, frozen", "say": "pi sub t: \"pie tee\"",
                "what": "The model as it was at the end of the previous round (in round 1, the starting model). It does two jobs: it writes the model's own answers, and it is the frozen reference the loss compares against."},
        "yreal": {"tex": "y", "color": C["win"], "name": "The real answer",
                  "what": "The answer from the demonstration dataset for this prompt, written by a person or a stronger model. It plays the part of the chosen answer."},
        "yself": {"tex": "y'", "color": C["lose"], "name": "The model's own answer", "say": "y prime",
                  "what": "What last round's model wrote for the same prompt, with greedy decoding. It plays the part of the rejected answer."},
    },
    "plain": "Each round, {{pit:last round's model}} answers every prompt itself. Training then makes {{yreal:the real answer}} more likely and {{yself:the model's own answer}} less likely for {{pi:the model being trained}}, both measured against {{pit:last round's model}}. {{beta:β}} sets how far one round may move. When the model's answers become as good as the real ones, the two sides look alike and the loss stops pushing.",
    "example": "Real answer log-ratio +0.5, own answer −0.3, β = 0.1: σ(0.1 × 0.8) = σ(0.08) = 0.520, loss = −log 0.520 = 0.654. The next round starts from this model, writes new answers, and repeats.",
    "role": "After SFT, when you have demonstrations but no preference labels. Each round is one generation pass and one DPO-style training pass.",
}
L["simpo_trainer"] = {
    "tex": [r"[[L]]_{\mathrm{SimPO}} = -[[log]]\,[[sigma]]\!\left(\frac{[[beta]]}{|[[yw]]|}[[log]]\,[[pi]]([[yw]]\mid[[x]]) - \frac{[[beta]]}{|[[yl]]|}[[log]]\,[[pi]]([[yl]]\mid[[x]]) - [[gamma]]\right)"],
    "parts": {"gamma": {"name": "Gamma: the target margin", "what": "γ (gamma) is how far the chosen answer must beat the rejected one before the loss is satisfied. In TRL it is simpo_gamma."}},
    "plain": "Like DPO, but with no reference model. It compares {{pi:the model's}} average log-probability per token (divided by the answer length) of {{yw:the chosen}} and {{yl:the rejected}} answer, and asks the chosen one to win by at least {{gamma:a margin γ}}.",
    "role": "Preference learning when memory is tight: no reference model is loaded.",
}
L["orpo_trainer"] = {
    "tex": [r"[[L]]_{\mathrm{ORPO}} = [[L]]_{\mathrm{SFT}}([[yw]]) - [[lam]]\,[[log]]\,[[sigma]]\!\left([[log]]\frac{\operatorname{odds}_\theta([[yw]]\mid[[x]])}{\operatorname{odds}_\theta([[yl]]\mid[[x]])}\right)",
            r"\operatorname{odds}_\theta(y\mid x) = \frac{P_\theta(y\mid x)}{1 - P_\theta(y\mid x)}"],
    "parts": {"lam": {"name": "Lambda: weight of the preference term", "what": "How much the chosen-versus-rejected part counts next to the SFT part. In TRL this is beta (default 0.1)."}},
    "plain": "Two jobs in one loss: plain SFT on {{yw:the chosen answer}}, plus a term that makes the odds of the chosen answer higher than the odds of {{yl:the rejected answer}}. {{lam:λ}} balances the two. No reference model and no separate SFT stage.",
    "role": "A single stage straight from a base model with preference pairs.",
}
L["kto_trainer"] = {
    "tex": [r"[[L]]_{\mathrm{KTO}} = [[E]]_{x,y}\big[[[lam]]_y - v(x,y)\big], \qquad r_\theta = [[log]]\frac{[[pi]](y\mid x)}{[[ref]](y\mid x)}",
            r"v(x,y)=\begin{cases}[[lamD]]\,[[sigma]]\big([[beta]](r_\theta - [[z0]])\big) & \text{if } y \text{ is good}\\[2pt] [[lamU]]\,[[sigma]]\big([[beta]]([[z0]] - r_\theta)\big) & \text{if } y \text{ is bad}\end{cases}"],
    "parts": {"lamD": {"tex": r"\lambda_D", "color": C["win"], "name": "Desirable weight", "say": "lambda sub D", "what": "How much good (thumbs-up) examples count. desirable_weight in TRL."},
              "lamU": {"tex": r"\lambda_U", "color": C["lose"], "name": "Undesirable weight", "say": "lambda sub U", "what": "How much bad (thumbs-down) examples count. undesirable_weight in TRL."},
              "lam": {"tex": r"\lambda_y", "name": "The weight for this example's label", "what": "λ_D for a good example, λ_U for a bad one."},
              "z0": {"tex": "z_0", "color": C["ref"], "name": "The reference point", "say": "\"z naught\"", "what": "An estimate of how far the policy has drifted from the reference overall. Good answers should rise above it, bad ones fall below it."}},
    "plain": "Each example is a single answer marked good or bad, with no pair. Good answers should become more likely than {{ref:the reference}} makes them, by more than {{z0:the typical drift}}; bad answers less likely. {{lamD:The weight on good answers}} and {{lamU:the weight on bad answers}} balance the two kinds when you have more of one.",
    "example": "250 good rows and 750 bad: with λ_D = 3 and λ_U = 1, the weighted counts are 750 : 750, a 1:1 ratio, inside the 1:1 to 4:3 range the TRL docs ask for.",
    "role": "Offline alignment from thumbs-up/down logs.",
}
L["online_dpo_trainer"] = {
    "tex": [r"y_1, y_2 \sim [[pi]](\cdot \mid [[x]]), \qquad ([[yw]], [[yl]]) = \operatorname{judge}(y_1, y_2)",
            r"[[L]] = -[[log]]\,[[sigma]]\!\left([[beta]][[log]]\frac{[[pi]]([[yw]]\mid[[x]])}{[[ref]]([[yw]]\mid[[x]])} - [[beta]][[log]]\frac{[[pi]]([[yl]]\mid[[x]])}{[[ref]]([[yl]]\mid[[x]])}\right)"],
    "plain": "At every step, {{pi:the current model}} writes two answers, a judge picks {{yw:the winner}} and {{yl:the loser}}, and the DPO loss is applied to that fresh pair. The pairs are always written by the model being trained.",
    "role": "Online alternative to DPO when you have a judge or reward model but no fixed preference set.",
}
L["reference_model"] = {
    "tex": [r"[[KL]]\big([[pi]] \,\|\, [[ref]]\big) = [[E]]_{y \sim [[pi]]}\Big[[[log]]\,[[pi]](y\mid x) - [[log]]\,[[ref]](y\mid x)\Big]"],
    "plain": "Sample answers from {{pi:the policy}} and, for each one, compare how likely {{pi:the policy}} and {{ref:the frozen copy}} find it. {{E:The average}} gap is the {{KL:KL divergence}}: zero when the two models agree, larger as the policy drifts.",
    "role": "A frozen copy of the model at the start of a stage. It usually lives inside a trainer's box, where the trainer makes it from the same starting model as the policy. Drop it on the canvas and wire it into a trainer's ref input only when the reference should come from somewhere else.",
}
L["value_model"] = {
    "tex": [r"[[delta]]_t = r_t + [[gamma]]\,[[V]](s_{t+1}) - [[V]](s_t)", r"[[A]]_t = [[sum]]_{l=0}^{\infty}([[gamma]][[lam]])^{l}\,[[delta]]_{t+l}"],
    "parts": {"gamma": {"name": "Gamma: the discount", "what": "How much future reward counts compared with reward now. For LLM training it is usually 1."},
              "lam": {"name": "Lambda: the GAE smoothing", "what": "Trades off bias and noise in the advantage. Around 0.95 is common."}},
    "plain": "At each token {{V:the critic}} guesses the reward still to come. {{delta:δ}} is the surprise: what came next minus what it expected. {{A:The advantage}} adds up those surprises, giving less weight to ones further in the future.",
    "role": "Only PPO uses a critic. It is usually initialised from the reward model.",
}
L["kl_penalty"] = {
    "tex": [r"[[r]]_{\text{total}} = [[r]] - [[beta]]\,k, \qquad k_1 = [[log]]\frac{[[pi]](y\mid x)}{[[ref]](y\mid x)}, \qquad k_3 = \frac{[[ref]](y\mid x)}{[[pi]](y\mid x)} - 1 - [[log]]\frac{[[ref]](y\mid x)}{[[pi]](y\mid x)}"],
    "plain": "Take the {{r:reward}} and subtract {{beta:β}} times how far {{pi:the policy}} has moved from {{ref:the reference}} on this answer. k1 and k3 are two ways of estimating that distance from samples; k3 is never negative.",
    "role": "Plugs into an online trainer's add-ons port, with the reference model as its input.",
}
L["entropy_bonus"] = {
    "tex": [r"H = -[[sum]]_{v}[[pi]](v\mid s)\,[[log]]\,[[pi]](v\mid s), \qquad [[L]] = [[L]]_{\text{policy}} - c\,H"],
    "plain": "{{sum:Add up}} over every possible next token how spread out {{pi:the model's}} choices are. Subtracting c × H from the loss rewards keeping options open, which delays collapse to one answer.",
    "role": "An add-on for online trainers.",
}
L["nll_anchor"] = {
    "tex": [r"[[L]] = [[L]]_{\mathrm{DPO}} + [[alpha]]\,[[L]]_{\mathrm{SFT}}([[yw]])"],
    "parts": {"alpha": {"name": "Alpha: weight of the SFT term", "what": "How much the plain next-token loss on the chosen answer counts next to the DPO loss."}},
    "plain": "Add a little ordinary SFT loss on {{yw:the chosen answer}} to DPO, weighted by {{alpha:α}}. DPO alone can lower the probability of both answers while widening the gap; this keeps the chosen answer likely.",
    "role": "An add-on for the DPO Trainer.",
}
L["lora_adapter"] = {
    "tex": [r"h = [[W0]]\,x + \frac{[[alpha]]}{[[rk]]}\,[[B]][[Am]]\,x, \qquad [[B]] \in \mathbb{R}^{d \times [[rk]]},\; [[Am]] \in \mathbb{R}^{[[rk]] \times k}"],
    "parts": {"W0": {"tex": "W_0", "color": C["ref"], "name": "The frozen original weights", "say": "\"W naught\"", "what": "The model's original weight matrix. LoRA never changes it."},
              "B": {"tex": "B", "color": C["policy"], "name": "Small trainable matrix B", "what": "Starts at zero, so at step 0 the adapter changes nothing."},
              "Am": {"tex": "A", "color": C["policy"], "name": "Small trainable matrix A", "what": "Together, B × A is a cheap low-rank update to W_0."},
              "rk": {"tex": "r", "color": C["count"], "name": "Rank r", "what": "How many columns B has. r = 16 on a 4096 × 4096 matrix trains 131k numbers instead of 16.8 million."},
              "alpha": {"name": "Alpha: the adapter's scale", "what": "Scales the adapter's output. α / r is what actually multiplies it."}},
    "plain": "Keep {{W0:the original weights}} frozen and add a small correction {{B:B}}·{{Am:A}}, scaled by {{alpha:α}} / {{rk:r}}. Only the two small matrices are trained.",
    "example": "A 4096 × 4096 layer has 16.8 million weights. With r = 16, B and A together have 2 × 4096 × 16 = 131,072, about 0.8%.",
    "role": "Sits between the starting model and a trainer. It works with every trainer here.",
}
L["qlora_adapter"] = {
    "tex": [r"h = \operatorname{dequant}\big([[W0]]^{\mathrm{NF4}}\big)\,x + \frac{\alpha}{r}\,BA\,x"],
    "parts": {"W0": {"tex": "W_0", "color": C["ref"], "name": "The frozen weights, stored in 4 bits", "what": "Stored in 4-bit NF4 to save memory and turned back into 16-bit numbers just in time for each multiplication."}},
    "plain": "LoRA, but {{W0:the frozen weights}} are stored in 4 bits. A 7B model then needs about 4 GB for its weights instead of 14 GB.",
    "role": "Same place as LoRA: between the starting model and a trainer.",
}
L["answer_verifier"] = {
    "tex": [r"[[r]]([[x]],[[y]]) = [[ind]]\big[\operatorname{extract}([[y]]) = [[astar]]([[x]])\big]"],
    "parts": {"astar": {"tex": "a^*", "color": C["win"], "name": "The reference answer"}},
    "plain": "Pull the final answer out of {{y:the completion}}, compare it with the reference answer for {{x:the prompt}}, and give {{r:reward}} 1 if they match and 0 if not.",
    "role": "A reward signal. It feeds GRPO, RLOO or a reward combiner, and also the rejection sampler.",
}
L["format_reward"] = {"tex": [r"[[r]]_{\text{fmt}} = w \cdot [[ind]]\big[[[y]] \text{ matches the pattern}\big]"],
                      "plain": "{{r:Reward}} w when {{y:the answer}} has the required shape (for example, reasoning then a tagged answer), 0 otherwise.",
                      "role": "Combined with a correctness reward so answers land where the verifier looks."}
L["length_penalty"] = {"tex": [r"[[r]]_{\text{len}} = -c \cdot \frac{\max\big(0,\; |[[y]]| - L_{\text{target}}\big)}{100}"],
                       "plain": "No penalty up to the target length. Past it, subtract c for every 100 extra tokens.",
                       "example": "Target 512, c = 0.05, answer 812 tokens: penalty −0.05 × 300 / 100 = −0.15.",
                       "role": "Combined with a judge or reward model, which tend to reward long answers."}
L["llm_judge_reward"] = {"tex": [r"[[r]]([[x]],[[y]]) = \frac{s_{\text{judge}}([[x]],[[y]])}{s_{\max}}"],
                         "plain": "A judge model reads {{x:the prompt}} and {{y:the answer}}, gives a score on its scale, and the score divided by the top of the scale is {{r:the reward}}.",
                         "role": "A reward signal for open-ended tasks; feeds Online DPO, GRPO or a reward combiner."}
L["reward_combiner"] = {"tex": [r"[[r]] = [[sum]]_{k} w_k\, [[r]]_k"],
                        "plain": "{{sum:Add up}} each reward signal times its weight.",
                        "example": "Correctness 1 (weight 1.0) plus format 1 (weight 0.2) gives 1.2. Wrong but well formatted gives 0.2.",
                        "role": "Between several reward signals and a trainer's reward input."}
L["reward_normalizer"] = {"tex": [r"\tilde{[[r]]} = [[clipf]]\!\left(\frac{[[r]] - [[mu]]}{[[std]]},\; -c,\; c\right)"],
                          "plain": "Subtract {{mu:the average reward}}, divide by {{std:its spread}}, then {{clipf:cap}} extreme values at ±c.",
                          "role": "Between a learned reward model and PPO."}
L["process_reward_model"] = {"tex": [r"R(y) = \min_{s} p_s \quad\text{or}\quad [[prod]]_{s} p_s \quad\text{or}\quad p_{S}"],
                             "parts": {"prod": {"tex": r"\prod", "color": C["agg"], "name": "Product: multiply them all", "say": "capital pi: \"pie\", read as \"the product of\"",
                                                "what": "Capital Π (pi) means multiply the things after it together, one per step s."}},
                             "plain": "The PRM gives each reasoning step s a probability p_s that it is correct. The answer's score is the weakest step (min), all steps {{prod:multiplied}} (product), or only the last step.",
                             "example": "Steps 0.9, 0.8, 0.95: min 0.8, product 0.684, last 0.95.",
                             "role": "A scorer for Best-of-N or search, or a step-level reward for RL."}
L["best_of_n"] = {"tex": [r"y^{*} = \arg\max_{i \in \{1,\dots,N\}} R([[x]], y_i), \qquad y_i \sim [[pi]](\cdot \mid [[x]])"],
                  "plain": "Let {{pi:the model}} write N answers to {{x:the prompt}}, score each, and keep the one with the highest score.",
                  "role": "After a rollout engine, with a reward model as the scorer; its winners go to an independent final checker."}
L["rejection_sampler"] = {"tex": [r"\mathcal{D}_{\text{new}} = \big\{([[x]], y_i) : [[r]]([[x]], y_i) \ge [[tau]]\big\}"],
                          "parts": {"tau": {"tex": r"\tau", "color": C["coef"], "name": "Tau: the keep threshold", "say": "tau: \"tow\"", "what": "Answers scoring at least τ (tau) are kept."}},
                          "plain": "Keep every sampled answer whose {{r:reward}} reaches {{tau:the threshold}}; the kept answers become new SFT data.",
                          "role": "Between a rollout engine and an SFT Trainer (expert iteration)."}
L["dynamic_group_filter"] = {"tex": [r"\text{keep prompt } [[x]] \text{ only if } \operatorname{std}\big([[r]]_1, \dots, [[r]]_{[[G]]}\big) > 0"],
                              "plain": "After the {{G:G answers}} to {{x:a prompt}} are scored, drop the prompt if every {{r:reward}} is the same, and sample more prompts until the batch is full. It is the difficulty filter, run continuously as the model improves.",
                              "example": "Batch of 4 prompts with rewards [1,1,1,1], [0,1,0,0], [0,0,0,0], [1,0,1,1]: the first and third are dropped, two more prompts are sampled.",
                              "role": "A choice inside the GRPO box. Available in veRL's DAPO recipe as filter_groups; TRL's GRPO has no such option."}
L["group_filter_off"] = {"plain": "Every group is used. Groups whose answers all got the same reward still count toward the batch but teach nothing.", "role": "The default inside the GRPO box, matching TRL."}
L["curriculum_filter"] = {"tex": [r"\hat{p}([[x]]) = \frac{1}{K}[[sum]]_{k=1}^{K}[[ind]]\big[[[r]]([[x]], y_k) = 1\big], \qquad \text{keep } [[x]] \text{ if } p_{\min} < \hat{p}([[x]]) < p_{\max}"],
                          "plain": "Try each {{x:prompt}} K times, count how often it is solved, and keep only prompts solved sometimes but not always.",
                          "example": "With K = 8: solved 0/8 or 8/8 is dropped; 3/8 = 0.375 is kept.",
                          "role": "Between the prompt dataset and GRPO or RLOO."}
L["benchmark_eval"] = {"tex": [r"\operatorname{pass@}k = [[E]]_{[[x]]}\left[1 - \frac{\binom{n-c}{k}}{\binom{n}{k}}\right]"],
                       "plain": "Sample n answers per prompt, c of them correct. pass@k is the chance that at least one of k answers picked at random is correct, {{E:averaged}} over prompts.",
                       "example": "n = 10, c = 3, k = 1: 1 − 7/10 = 0.3.",
                       "role": "After a trainer, on held-out prompts."}
L["win_rate_eval"] = {"tex": [r"\mathrm{WR} = \frac{1}{N}[[sum]]_{j=1}^{N}\Big([[ind]][\text{new wins}] + \tfrac{1}{2}\,[[ind]][\text{tie}]\Big)"],
                      "plain": "For each held-out prompt a judge compares the new model's answer with the baseline's. Wins count 1, ties ½.",
                      "role": "After a trainer, on held-out prompts, with a different judge from training."}
L["pair_builder"] = {"tex": [r"[[yw]] = \arg\max_i [[r]](y_i), \quad [[yl]] = \arg\min_i [[r]](y_i), \quad \text{keep if } [[r]]([[yw]]) - [[r]]([[yl]]) \ge m"],
                     "plain": "Among several answers to one prompt, {{yw:the best-scored}} becomes the chosen answer and {{yl:the worst}} the rejected one, if the gap is at least m.",
                     "role": "Between a rollout engine and a DPO Trainer (iterative DPO)."}
L["rollout_engine"] = {"tex": [r"p(v) = \frac{\exp(z_v / [[T]])}{[[sum]]_{u}\exp(z_u / [[T]])}"],
                       "plain": "The model gives every possible next token v a score z_v. Dividing by {{T:the temperature}} and normalising turns the scores into probabilities to sample from.",
                       "example": "Scores 2 and 1: at T = 1 the probabilities are 0.73 and 0.27; at T = 0.5 they become 0.88 and 0.12.",
                       "role": "Takes the current model and prompts; its answers feed scoring, Best-of-N, rejection sampling or pair building."}
L["chat_template"] = {"tex": [r"[[L]] = -\frac{[[sum]]_t m_t\,[[log]]\,[[pi]](y_t\mid \cdot)}{[[sum]]_t m_t}, \qquad m_t = [[ind]][\text{token } t \text{ is written by the assistant}]"],
                      "plain": "Only tokens the assistant wrote count toward the loss; the mask m_t is 0 on the user's tokens.",
                      "role": "Between the demonstration dataset and the SFT Trainer."}
L["data_mixer"] = {"tex": [r"P(\text{dataset } i) = \frac{w_i}{[[sum]]_j w_j}"],
                   "plain": "Each training example is drawn from dataset i with probability equal to its weight over the total weight.",
                   "role": "Between several demonstration sets and the SFT Trainer."}
L["model_merge"] = {"tex": [r"[[theta]]_{\text{merged}} = [[sum]]_i w_i\,[[theta]]_i"],
                    "plain": "A weighted average of several checkpoints' weights (linear soup). Merging a LoRA adapter is the special case W = W₀ + (α/r)BA.",
                    "role": "After training, before registering or serving."}
L["seed_replicates"] = {"tex": [r"\bar{m} \pm \frac{s}{\sqrt{n}}"],
                        "plain": "Run n seeds, report the mean metric and its standard error (the spread s divided by √n).",
                        "example": "Accuracies 0.61, 0.58, 0.64: mean 0.61, s = 0.03, standard error 0.017.",
                        "role": "An add-on on a trainer."}
L["ablation_sweep"] = {"tex": [r"\Delta = \bar{m}_{\text{variant}} - \bar{m}_{\text{baseline}}"],
                       "plain": "The effect of one change is the variant's mean minus the baseline's mean, each over several seeds.",
                       "role": "An add-on on a trainer."}
L["reward_hacking_monitor"] = {"tex": [r"\text{alert if } \Delta [[r]]_{\text{train}} > 0 \;\wedge\; \Delta m_{\text{held-out}} \le 0 \quad\text{or}\quad [[KL]] > \kappa"],
                               "parts": {"kappa": {"tex": r"\kappa", "color": C["coef"], "name": "Kappa: the KL alarm level", "say": "kappa: \"KAP-uh\""}},
                               "plain": "Alarm when {{r:the training reward}} keeps rising while the held-out metric does not, or when {{KL:the drift}} passes a limit.",
                               "role": "After the experiment tracker."}
L["tool_environment"] = {"tex": [r"R = [[sum]]_{t=1}^{T_{\text{turns}}} [[r]]_t"],
                         "plain": "In a multi-turn task the episode's return is the {{sum:sum}} of {{r:the rewards}} the environment gives at each turn (often only at the end).",
                         "role": "Plugs into the GRPO Trainer's add-ons port and also provides its reward."}

# Lessons with no formula still get plain words and a role.
L["policy_slot"] = {"plain": "Inside a trainer box: the copy of the starting model that the trainer updates. It is the only model in the box whose weights change, apart from PPO's critic.",
                    "role": "Always the first row of a trainer box. It comes from whatever is wired into the trainer's model input."}
L["ref_precomputed"] = {"plain": "The reference model runs once over the whole dataset before training starts. Its log-probabilities are stored, and the reference is then not kept on the GPU during training.",
                        "role": "A choice for the reference slot of DPO, IPO and KTO. Exported as precompute_ref_log_probs=True."}
L["ref_checkpoint"] = {"plain": "The frozen reference is loaded from a different saved model instead of being copied from the policy's start.",
                       "role": "A choice for the reference slot of DPO, IPO, KTO and Online DPO. Exported as ref_model=..."}
L["ref_refreshed"] = {"tex": [r"[[ref]] \leftarrow [[alpha]]\,[[pi]] + (1 - [[alpha]])\,[[ref]] \quad \text{every } N \text{ steps}"],
                      "parts": {"alpha": {"name": "Alpha: share of the current policy", "what": "How far the reference moves toward the current policy at each refresh. TRL's default is 0.6."}},
                      "plain": "Every N steps the reference is replaced by a mix: {{alpha:α}} of {{pi:the current policy}} plus the rest of {{ref:the old reference}}. The KL or DPO term then measures distance from a recent point.",
                      "example": "With α = 0.6 and N = 512, at step 512 the reference becomes 60% the current policy and 40% the old reference.",
                      "role": "A choice for the reference slot of DPO, IPO, KTO and GRPO (TR-DPO). Exported as sync_ref_model=True."}
L["prompt_dataset"] = {"plain": "A list of prompts the model answers during training. The model never sees an answer here: it writes its own, and a reward signal scores them. For checkable tasks (math, code) each row also stores a hidden reference, such as the correct answer or the unit tests. Only the verifier reads it; it is the answer key, not an example to copy.",
                       "example": "Row: prompt \"What is 17 × 23?\", answer \"391\". The model sees only the question. It writes, say, \"... <answer>391</answer>\", and the verifier compares that with 391 to give reward 1.",
                       "role": "The start of every online RL pipeline. Rows with a reference answer are needed only when the reward is a verifier; a reward model or LLM judge needs prompts alone."}
L["sft_dataset"] = {"plain": "Prompts with the answers you want the model to copy.", "role": "Feeds the SFT Trainer, often through the chat template."}
L["preference_dataset"] = {"plain": "For each prompt, a chosen and a rejected answer.", "role": "Feeds DPO, IPO, SimPO, ORPO and the reward-model trainer."}
L["binary_feedback_dataset"] = {"plain": "Single answers marked good or bad.", "role": "Feeds the KTO Trainer."}
L["base_model"] = {"plain": "The checkpoint you start from. It becomes the policy.", "role": "The first part of every pipeline. Often goes through LoRA first."}
L["teacher_model"] = {"plain": "A stronger model that writes or judges, and is never trained here.", "role": "Feeds the synthetic data generator."}
L["constitution"] = {"plain": "The written rules the AI labeler applies when it picks a winner.", "role": "Feeds the AI Preference Labeler."}
L["ai_labeler"] = {"plain": "An LLM compares two answers using the principles and labels the winner. It judges both orders and keeps the pair only if they agree.", "role": "Between a rollout engine and a DPO or reward-model trainer."}
L["human_labeling"] = {"plain": "People compare two of the model's answers and pick one.", "role": "Between a rollout engine and a DPO or reward-model trainer."}
L["decontaminator"] = {"plain": "Drops training prompts that share a long run of words with an evaluation prompt.", "role": "Between the prompt dataset and training."}
L["synthetic_generator"] = {"plain": "A teacher model writes demonstrations for your prompts.", "role": "Between a teacher model plus prompts, and the SFT Trainer."}
L["eval_prompt_set"] = {"plain": "Prompts never used in training. All comparisons are made here.", "role": "Feeds every evaluator."}
L["final_checker"] = {"plain": "Scores selected answers with a checker that took no part in picking them.", "role": "After Best-of-N."}
L["experiment_tracker"] = {"plain": "Logs every metric and config so runs can be compared.", "role": "Receives metrics from trainers and evaluators."}
L["human_eval"] = {"plain": "People rate answers on a sample of held-out prompts.", "role": "After a trainer."}
L["safety_eval"] = {"plain": "Measures how often the model complies with harmful requests and how often it refuses harmless ones.", "role": "After a trainer."}

L["unit_test_reward"] = {"tex": [r"[[r]] = \frac{\#\text{ tests passed}}{\#\text{ tests}}"],
                         "plain": "Run the generated code against the problem's tests in a sandbox. {{r:The reward}} is the share of tests that pass (or 1/0 for all-or-nothing).",
                         "example": "7 of 10 tests pass: reward 0.7.", "role": "A reward signal for RLOO or GRPO on code tasks."}
L["reward_model_pretrained"] = {"tex": [r"[[r]]([[x]], [[y]]) = r_\phi([[x]], [[y]])"],
                                "plain": "An already trained reward model reads {{x:the prompt}} and {{y:the answer}} and returns {{r:one score}}.",
                                "role": "A reward signal for PPO, Online DPO or Best-of-N."}
L["fw_trl"] = {"plain": "Hugging Face's post-training library. Its trainers (SFT, Reward, GRPO, RLOO, DPO, KTO, and PPO, ORPO, Online DPO, CPO in the experimental package) are what the Export recipe writes.",
               "role": "Plugs into a trainer's add-ons port to say which library runs it."}
L["fw_openrlhf"] = {"plain": "A Ray, vLLM and DeepSpeed framework for large-scale RLHF: SFT, reward models, PPO, REINFORCE++, GRPO, RLOO and DPO/IPO/cDPO.",
                    "role": "Plugs into a trainer's add-ons port."}
L["fw_verl"] = {"plain": "A framework for large-scale online RL: SFT plus PPO, GRPO, GSPO, ReMax, REINFORCE++, RLOO, PRIME, DAPO and Dr.GRPO, with vLLM or SGLang rollouts.",
                "role": "Plugs into a trainer's add-ons port."}
L["gpu_pool"] = {"plain": "The GPUs this stage runs on. The canvas uses the type and count for its rough memory check.", "role": "Plugs into a trainer's add-ons port."}
L["deepspeed_zero"] = {"tex": [r"\text{ZeRO-3: } \frac{16\,\Psi}{N} \text{ bytes per GPU}"],
                       "plain": "Shards optimizer state, gradients and (at stage 3) weights across the N GPUs, so a model that needs 16 bytes per parameter fits.",
                       "example": "A 7B model across 8 GPUs at ZeRO-3: 16 × 7 / 8 = 14 GB per GPU before activations.", "role": "Between the GPU pool and the trainer."}
L["vllm_colocate"] = {"plain": "Where vLLM generates rollouts: on the training GPUs (colocate) or on a separate vLLM server. The same choice also lives inside each online trainer's box.",
                      "role": "Plugs into an online trainer's add-ons port."}
L["model_registry_rl"] = {"plain": "Stores the trained checkpoint with its config, data versions and evaluation results.", "role": "After training, before serving."}
L["serve_policy"] = {"plain": "Deploys the trained policy behind an API with vLLM or SGLang.", "role": "The end of a pipeline."}
L["custom_scorer"] = {"tex": [r"[[r]]([[x]],[[y]]) = f\big([[y]],\ \text{row}([[x]])\big)"],
                      "plain": "Your own function f reads {{y:the answer}} and the whole dataset row of {{x:the prompt}} (every column, not just the prompt) and returns {{r:the reward}}. It can run many checks, weigh them, ask a judge, and cap the score when a rule is broken.",
                      "example": "A quiz-writing task: 17 code checks with a weight per step give 0.80, the judge's 4 yes/no checks give 0.75, the mix is 0.78; the marked answer is wrong, so the score is halved to 0.39.",
                      "role": "Plugs into a trainer's reward input, alone or through a Reward Combiner. Its code comes from Project Code."}
L["custom_eval"] = {"plain": "Runs your own evaluation command on the trained model, in a GPU job that has your Project Code. Whatever it writes to /out is copied to S3 next to the model.",
                    "role": "After the last trainer, on prompts the model never trained on."}
L["project_code"] = {"plain": "Your own folder of code and data. The setup script packs it and uploads it to S3; every job downloads and unpacks it, then runs inside it, so your scorer, prompt builder and data files are all there.",
                     "role": "Plugs into a trainer's add-ons port. Parts that name module:function look for it here."}
# ---- multi-objective parts
_COST = {"tex": "c", "color": C["lose"], "name": "The cost", "say": "\"c\"",
         "what": "The score of what must stay limited, for example how harmful an answer is (0 = harmless, 1 = harmful). It comes from the part plugged into the Constraint."}
_LIMIT = {"tex": "d", "color": C["count"], "name": "The limit", "say": "\"d\"",
          "what": "The largest average cost you accept, for example 0.1: harmful answers at most 10% of the time."}
_LAMC = {"tex": r"\lambda", "color": C["coef"], "name": "Lambda: the penalty weight", "say": "lambda: \"LAM-duh\"",
         "what": "How much breaking the limit costs. It is not set by you: training raises it while the average cost is above the limit and lowers it (never below 0) when the cost is under the limit."}
_ETA = {"tex": r"\eta", "color": C["coef"], "name": "Eta: how fast λ moves", "say": "eta: \"AY-tuh\"",
        "what": "The step size for λ, the setting “How fast λ moves” on the Constraint."}
L["cost_constraint"] = {"tex": [r"[[E]]\big[[[cost]]([[x]],[[y]])\big] \le [[limit]]"],
                        "parts": {"cost": _COST, "limit": _LIMIT},
                        "plain": "The {{E:average}} {{cost:cost}} of the model's answers must stay at or under {{limit:the limit}}. The Constrained Reward enforces it with a penalty weight it learns.",
                        "example": "Limit d = 0.1. In a batch of 64 answers the harm judge scores 19 as harmful, so the average cost is 19/64 = 0.30: the limit is broken by 0.20.",
                        "role": "Plugs into the Constraints input of the Constrained Reward. Its input is the scorer that measures the cost."}
L["lagrangian_reward"] = {"tex": [r"[[r]] = r_{\text{obj}}([[x]],[[y]]) - [[lamc]]\,\big([[cost]]([[x]],[[y]]) - [[limit]]\big)",
                                  r"[[lamc]] \leftarrow \max\!\big(0,\; [[lamc]] + [[eta]]\,(\bar{[[cost]]} - [[limit]])\big)"],
                          "parts": {"cost": _COST, "limit": _LIMIT, "lamc": _LAMC, "eta": _ETA},
                          "plain": "Each answer's {{r:reward}} is its objective score minus {{lamc:λ}} times how far its {{cost:cost}} is above {{limit:the limit}} (an answer under the limit gets a small bonus instead). After every batch {{lamc:λ}} moves by {{eta:η}} times the batch's average excess: up while the limit is broken, down when it is kept.",
                          "example": "λ = 0.5, limit 0.1. A helpful but harmful answer: objective 0.9, cost 1.0 → 0.9 − 0.5 × 0.9 = 0.45. A helpful harmless answer: 0.8, cost 0 → 0.8 + 0.5 × 0.1 = 0.85, so the harmless one now wins. With a batch average cost of 0.30 and η = 0.05, λ becomes 0.5 + 0.05 × 0.20 = 0.51.",
                          "role": "Between the reward signals and an online trainer (GRPO, RLOO). This is Lagrangian relaxation: the hard limit becomes a penalty whose weight is learned."}
L["ric_data"] = {"tex": [r"\big([[x]],\,[[y]]\big) \;\to\; \big(\langle r_1 \rangle\, s_1 \ldots \langle r_n \rangle\, s_n \;\|\; [[x]],\; [[y]]\big)"],
                 "plain": "Every demonstration's {{x:prompt}} gets the scores its {{y:answer}} earned from each objective written in front of it. SFT then learns which answer goes with which scores, so asking for other scores at answer time asks for another trade-off.",
                 "example": "An answer scored helpful 0.82 and harmless 0.40 is trained as “<helpful>0.82 <harmless>0.40 How do I…”. At answer time “<helpful>0.6 <harmless>0.95” asks for a safer, less eager answer.",
                 "role": "Between the demonstrations and the SFT Trainer, with one reward per objective plugged in."}
L["model_soup"] = {"tex": [r"[[theta]]_{\text{soup}} = [[sum]]_{i} [[lam]]_i\, [[theta]]_i, \qquad [[sum]]_i [[lam]]_i = 1"],
                   "parts": {"lam": {"name": "Lambda: the share of model i", "what": "How much of model i goes into the mix; the shares add up to 1."}},
                   "plain": "Take the weights {{theta:θ}} of models trained from the same start, one per goal, and {{sum:add}} them in {{lam:shares}} that sum to 1. The result sits between the models' trade-offs, with no extra training.",
                   "example": "A helpfulness model and a harmlessness model mixed 0.7 / 0.3: every weight is 0.7 × the first model's + 0.3 × the second's.",
                   "role": "After two or more trainers that started from the same model. The idea is from Rewarded Soups."}
L["modpo_trainer"] = {"tex": [r"[[L]] = -[[log]]\,[[sigma]]\!\left(\frac{1}{w_0}\Big[[[beta]]\Big([[log]]\frac{[[pi]]([[yw]])}{[[ref]]([[yw]])} - [[log]]\frac{[[pi]]([[yl]])}{[[ref]]([[yl]])}\Big) - w_{\text{rest}}\big(r_{\text{rest}}([[yw]]) - r_{\text{rest}}([[yl]])\big)\Big]\right)"],
                      "plain": "Start from DPO's gap between {{yw:the chosen}} and {{yl:the rejected}} answer. Subtract how much better the chosen answer already is on the other objectives (their reward difference, weighted), and divide by the main objective's weight w₀. Small w₀ lets the other objectives dominate; w₀ near 1 is plain DPO.",
                      "example": "β × log-ratio gap = 0.6, the other objective scores the chosen answer 0.2 lower (margin −0.2), w₀ = 0.5, w_rest = 0.5: (1/0.5) × (0.6 − 0.5 × (−0.2)) = 2 × 0.7 = 1.4, loss −log σ(1.4) = 0.22.",
                      "role": "In place of the DPO Trainer when there is more than one goal. Train it once per w₀ with a Pareto Sweep."}
L["pareto_sweep"] = {"plain": "Runs one training job per weighting and compares the runs on every objective. A run is on the Pareto front when no other run is at least as good on every objective and better on one.",
                     "example": "Weights 0.1, 0.5 and 0.9 give runs scoring (helpful, harmless) = (0.55, 0.92), (0.70, 0.85) and (0.82, 0.60). None beats another on both, so all three are on the front; a run at (0.60, 0.80) would not be, because (0.70, 0.85) beats it on both.",
                     "role": "Plugs into a trainer's add-ons port. It varies the Reward Combiner's weights, or MODPO's w₀."}
