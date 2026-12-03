# Proposal: forgetting decomposed in parameter space, against the KL frontier (2026-12-02)

Next steps after the Fisher tests ([FISHER.md](FISHER.md)) and the first mitigation arms (self-distillation repo,
`logs/project-run-{1,2}.log`, `logs/klold-run-A.log`). Setting as before: Qwen3-0.6B, tool use → science,
SFT vs SDFT, damage = KL(before ‖ after) and tool-use accuracy.

## 0. The question

Is forgetting under SFT mostly **collateral** (directions that damage tool use and buy little science, so it can
be avoided) or **instrumental** (the same directions that learn science, so it cannot be avoided without
learning less)? And which weights carry each kind? Two quantities answer both questions at once:

- the **frontier**: the best trade-off any method can reach with old data (KL to the old model on old prompts);
- the **spectrum** of r = damage / benefit over the components of the stage's weight change Δθ.

## 1. What we know

| Result | Number | Source |
|---|---|---|
| Stream rotation's share of the damage at L22 | 47% (cc) / 47% (R), IG | FISHER §4 |
| Damage concentration | 3 planes of R → 50%, 11 → 80% (L22); 2/11 at L25, 2/7 at L27 | FISHER §8 |
| Where the decisions are written | opener at layers 11–19; stop at 25–27 | FISHER §6 |
| Opener as behaviour | forcing " I" recovers 36 of 106 lost science-stage tool-use items | FISHER §5 |
| SDFT | +1.3 (no forgetting); damage spread out, 82% outside the crosscoder | FISHER §7, §9 |
| Baselines (2 seeds, tool use before ≈ 44.9) | SFT −12.5, warmup30 −5.0, +anchor −3.8, +rotdir −3.7 | essay |
| Write projection out of the damage planes | L22 k11 −5.1, L22+25+27 k11 −4.5, L22 k3 −5.1 | project-run-1/2 |
| rotdir on three layers | −5.5 | project-run-2 |
| ‖Δh in U‖ at L22 (train-split prompts) | warmup30 29.4, proj 27.7, rotdir 16.8, rotdir-multi 17.1 | `stream_in_u.py` |

Two lessons from the arms:

1. **An activation subspace is not a weight subspace.** A write changes as Δ(Wx) = ΔW·x + W·Δx. Projecting ΔW
   blocks only the first term; old writers fed changed inputs rebuild the rotation (−6% in U).
2. **Energy in U at one layer does not track accuracy.** rotdir on L22 alone and on three layers take the same out
   of U and differ by ~2 points; the +1.3 of rotdir is inside the 2-point minimum detectable difference.

So the next decomposition has to live in **parameter space**, with the metric of the damage itself.

## 2. Theory

Near θ₀, with 𝓕_old and 𝓕_new the output Fishers pulled back to the parameters:

    damage(Δθ) ≈ ½ Δθᵀ G_old Δθ,     G_old = Σ_x J_θ(x)ᵀ F_z(x) J_θ(x) over tool-use inputs

In the generalized eigenbasis of (G_old, G_new), each direction j has r_j = μ_j^old / μ_j^new.

| Method | Effect on direction j | What it is |
|---|---|---|
| KL on old prompts | s_j / (1 + λ r_j) | the Pareto frontier in KL (it is the objective) |
| Binary projection out of the top-r directions | 0 or s_j | near the frontier only if r is **bimodal** |
| KL on new prompts with SFT | s_j / (1 + λc), the same for every j | = training less |

The frontier binds **mitigations**, in **KL**, **with the same old data**, in the **quadratic regime**. There are
three ways past it:

- **another metric**: accuracy is decided by margins at a few tokens;
- **fewer old samples**: a low-rank structure, once identified, generalizes past the sampled prompts;
- **another problem**: changing the objective (SDFT) or the data (the opener artifact) moves the frontier itself.

Explanation is not bound by it at all. Its job is to say *where* the frontier is and why.

## 3. Work packages

### WP0 · Hygiene (blocks every claim; ~1 h)

- R, the damage planes and the plane attribution were fit on the tool-use **eval** answers. Refit all three on the
  tool-use **train** split (`data/tooluse_api_split/train_data`, golden responses, teacher-forced).
- From here on, every diagnostic uses train-split prompts and every reported accuracy uses the held-out eval split.
- Check: the overlap (principal angles) between the old and refit U. `stream_in_u.py` already shows that the old U
  captures 34% of the change on train prompts (2% if random), so a large overlap is expected.

### WP1 · The frontier (running)

- `kl_old` (`regularize.py`): KL(tool-use model ‖ current) on train-split tool-use responses, one old example
  every 4 science prompts, in units of warmup30's 0.098 nats/token.
- Batch A: λ ∈ {0.1, 0.3, 1}, seed 42 (~1.6 h). Batch B: seed 43 for the best λ (~30 min).
- Variant `kl_old_decision`, which tests the metric way past the frontier: weight the KL at the first answer
  token and at end-of-turn by w (e.g. 5), the rest by 1. Same budget.
- Reading:

| Outcome | Interpretation |
|---|---|
| Forgetting → ~0 with < 2 pts of science lost | collateral; WP2 should find few components |
| Forgetting falls only as science falls | instrumental; the question becomes why the tasks share directions |

### WP2 · Damage and benefit per weight component (new; ~1 h per method)

The stream IG (`fisher.integrated`) carries over to the parameters directly. Along θ(α) = θ₀ + αΔθ:

    ḡ_old = mean over α of ∇_θ KL_old(θ(α))      (midpoint rule, 8 steps, ~100 train-split tool-use prompts)
    ḡ_new = mean over α of ∇_θ L_science(θ(α))   (~100 science train prompts)

For **any linear decomposition** Δθ = Σ c_i, ⟨ḡ_old, c_i⟩ is c_i's share of the damage and −⟨ḡ_new, c_i⟩ its share
of the learning. The shares are additive and complete: they sum to KL(full), resp. ΔL. One backward per α per
prompt gives every decomposition at once:

- **per matrix** (28 layers × 7 projections + embedding): which modules and layers;
- **per rank-1 component** of each ΔW = U S Vᵀ, c_k = s_k u_k v_kᵀ: ⟨ḡ, c_k⟩ = s_k u_kᵀ ḡ v_k, free once ḡ is known;
- **per attention head**: the columns of o_proj and the rows of q/k/v that belong to the head.

Outputs:

- the table of damage share, benefit share and r_i per component;
- the **spectrum of r**, the central figure: bimodal or flat;
- the concentration curve (components for 50% / 80% of the damage), to compare with the 3 / 11 planes.

Checks:

- completeness (Σ shares vs measured KL; the stream IG gave ≈ 1);
- stability across 2 seeds of the stage: do the same matrices come out?

Implementation: `fisher_run.py` test `params`, config `params.yaml`. It needs the before model, the after model
(the stage's Δθ, fp32) and the gradient w.r.t. the weights in place of the stream. Memory: two fp32 0.6B models
plus gradients ≈ 8 GB.

### WP3 · Causal tests of the components (~1 h)

- **Ablation:** θ₀ + Δθ − Σ_{top-k by r} c_i, with k ∈ {1, 4, 16, 64}. Measure KL, tool-use accuracy and science
  accuracy (vLLM, eval split).
- If the top-r components really are collateral, this is **zero-training-cost surgery**. It goes on the same plot
  as the `kl_old` frontier.
- Control: remove random components of the same norm.
- Watch: removal is second order too; cross terms (19% in the stream) can make ablations non-additive. Report the
  sum of single ablations against the joint one.

### WP4 · Localize (~1 h, mostly analysis)

For the top components of WP2:

- **Read side** (v_k, the input direction): cosine with the opener features of layers 11–19 (FISHER §6), with the
  crosscoder encoder rows of the top latents (15268, 5288), and the tokens and positions where it fires.
- **Write side** (u_k): overlap with the damage planes U at L22/25/27 (refit, WP0), and with the decoder changes
  Δd⊥ of the top latents.
- Goal: one picture tying three levels together:

| Level | What it shows |
|---|---|
| Weights | which component |
| Activations | which plane it rotates |
| Latents / behaviour | which decision it flips (opener / stop) |

### WP5 · Mitigation from the mechanism (conditional on WP1–WP3)

| Arm | When | What |
|---|---|---|
| Surgery (WP3) | always | post-hoc removal; 0 training |
| Jacobian projection | if r is bimodal | project the AdamW update (after m/√v, as in `project.py`) out of the top-k directions of the decision-token gradients (OGD-style, train split); first the singular-value spectrum, then 2 seeds |
| Opener data intervention | if WP4 pins the opener | prepend the tool-use opener format to a share of the science demos, or train with the format token masked from the loss; tests the "another problem" way past the frontier |

### WP6 · SDFT contrast (~1 h)

- The same WP2 on SDFT's Δθ. Prediction: small total damage, a flatter r and no dominant component, i.e. SDFT
  picks the low-r solution among the many its on-policy objective allows.
- The parameter-space attribution is not limited by the crosscoder's 82% dark matter, so this is the clean version
  of FISHER §7.

## 4. Decision rules

- **r bimodal + WP1 near 0 forgetting:** the essay's claim becomes "forgetting under SFT is mostly collateral and
  sits in k components". Lead with surgery and the Jacobian projection.
- **r flat + WP1 trades science 1:1:** the claim becomes "the tasks share directions". Lead with WP4 (why they
  share) and the SDFT contrast (how a different objective avoids it).
- **Mixed:** report the collateral share as a number, η = 1 − instrumental share, with its seed spread.

## 5. Budget on the GB10 (one heavy job at a time, < 20 GB, < 2 h per batch)

| Step | Time |
|---|---|
| WP0 refit | ~1 h |
| WP1 batch A (running) + B | ~2.1 h |
| WP1 decision-weighted variant | ~1 h |
| WP2 for SFT + 2nd seed + SDFT | ~3 h |
| WP3 ablations (vLLM evals) | ~1 h |
| WP4 | ~1 h |
| WP5 Jacobian arms (2 seeds) | ~1.2 h |
| **Total** | **~10 h of machine time**, roughly two nights |

## 6. Risks

- **The second order breaks.** The full change is ~2× super-quadratic and KL/Q = 16 at the first token. The IG
  path keeps the attribution exact, but r_i from shares is not a curvature. Report both: the IG shares and the
  JVP quadratic ½ c_iᵀ G c_i.
- **SVD components are not mechanisms.** Rank-1 pieces of one matrix can split a mechanism, or mix two. If the
  spectrum looks smeared, move to a learned decomposition (APD/SPD-style) with the damage as the attribution
  metric.
- **Seeds.** Single-seed arms cannot rank λs closer than ~2 pts. Claims rest on the 2-seed rows only.
- **Leakage.** Handled by WP0. Until then, every number that used U or R from eval answers is a pilot.

## 7. Related work to position against

- EWC (diagonal Fisher) and OGD (gradient projection on old outputs): the parameter-space penalties and projections
  WP5 instantiates.
- Fisher-weighted merging: the same G_old metric, used for combining models.
- APD / SPD (parameter decomposition for interpretability, 2025): decompositions of the weights, not of a weight
  *change*, and not with the forgetting metric.
- RL's Razor, and "LoRA learns less and forgets less": on-policy / low-rank updates as implicit frontier selection.
  WP6 tests the mechanism behind them.

## 8. What would change in the essay

- The rotation section stays as the **activation-level description** (§4–§8 of FISHER).
- A new section answers *what in the weights causes it* (WP2–WP4) and *how much of it is avoidable* (WP1 + r).
- rotdir and the write projection move to a negative-results paragraph: the activation-subspace lesson, with the
  `stream_in_u.py` numbers.
