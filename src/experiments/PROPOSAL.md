# Proposal: forgetting decomposed in parameter space, against the KL frontier (2026-12-02)

Next steps after the Fisher tests ([FISHER.md](FISHER.md)) and the first mitigation arms (self-distillation repo,
`logs/project-run-{1,2}.log`, `logs/klold-run-A.log`). Setting as before: Qwen3-0.6B, tool use → science,
SFT vs SDFT, damage = KL(before ‖ after) and tool-use accuracy.

## Update after WP1 (2026-12-02, evening): the frontier in accuracy is the "train less" line

Seed 42, tool use before 44.9; interpolation θ₀ + α(θ_warmup30 − θ₀) on warmup30-s43 (`interpolate.py`).

| Arm | Tool use | Science | Per-token KL on tool use (train) | p(" I") at the first token (eval) |
|---|---|---|---|---|
| warmup30 (s42 / s43) | 39.6 / 40.2 | 59.7 / 59.4 | 0.098 | 0.17 |
| `kl_old` λ=0.1 | 40.9 | 57.0 | 0.034 | 0.97 |
| `kl_old` λ=0.3 | 40.2 | 47.9 | 0.045 | 0.97 |
| `kl_old` λ=1 | 43.4 | 44.4 | 0.042 | 0.98 |
| interpolation α=0.75 | 41.0 | 54.6 | | |
| interpolation α=0.5 | 43.2 | 45.2 | | |

- **`kl_old` does exactly what it targets in KL, and it buys almost no accuracy beyond training less.** It removes
  the opener change completely (on eval prompts too) and cuts the per-token KL to a third. Yet λ=1 equals α=0.5 on
  both axes, and λ=0.1 sits within noise of α=0.75 (+2.4 science; SE ≈ 2.2 pts at n = 507).
- **The opener is collateral in KL but not in accuracy.** In warmup30, 517 eval answers open with something
  other than " I" and most are still correct. FISHER §5's 36 recovered items were measured under plain SFT
  (−12.5), not warmup30.
- **What is lost is content.** With `kl_old`, all 45 lost items are well formatted:
  - 31 call another (often invented) action;
  - 14 change an argument value ("en" for "English", addressLine2 folded into addressLine1).

  These are low-margin precision tokens that the per-token mean KL barely weighs. Two seeds of warmup30 disagree
  on only 37 items, so the losses are systematic, not noise.
- **λ=0.3 is unstable.** It loses more science than λ=1, and its KL is not lower. With one old example every
  4 prompts the term is high-variance. A larger old batch, or spreading the term over every micro-batch, would
  clean the λ curve but not change its endpoints.

**Reading (decision rules of §4).** In accuracy the generalized spectrum behaves as **flat**: the damage that
costs tool-use answers comes from the same directions that learn science (instrumental). The part that is
collateral, the opener, is large in KL and nearly free in accuracy. Consequences:

- **WP2 changes metric.** Attribute with the **margin of the chosen token on action names and argument values**
  of the lost items, not the mean KL. Report both, because their disagreement is itself the finding.
- **WP5's Jacobian projection is deprioritized.** A binary filter cannot beat a flat spectrum, and its spectrum
  test on decision-token gradients would mostly find the opener, which is free anyway.
- **Lead with WP4 + WP6.** Why do science and tool-use content share directions, and how does SDFT's
  objective avoid paying for it?
- **Seed 43 confirms it.** `kl_old` λ=1 s43: tool use 43.0, science 40.0, against α=0.5 from the same seed at 43.2 / 45.2. Two-seed mean of λ=1: 43.2 / 42.2. Old-data KL lands *on or below* the train-less line in accuracy.

## Update 2026-12-03: the question moves to SDFT (WP6 leads)

The SFT-side arms have closed their own question: with old data, no mitigation beats training less in accuracy,
and the lost items are content shared with science (instrumental). SDFT sits off that line: at science 57.4 it
keeps tool use at +1.3, where every SFT arm at the same science loses ~4–5. **New question: what in SDFT's
objective lets it learn science through directions that tool-use content does not share?**

### A known confound, never controlled: the two methods do not start from the same place

Already in the essay (Discussion, error analysis: SFT's θ₀ format collapse at 3.2%, SDFT keeps its reasoning) and
in note 10 (4B: "SDFT, otro punto de partida"). What was missing is the controlled run, `sdft-from-sft0` below.

| Model | Tool use | Science |
|---|---|---|
| SFT tool-use model (SFT's θ₀) | 44.9 | **3.2** |
| SFT after science | 32.8 (−12.1) | 60.2 (+57.0) |
| SDFT tool-use model (SDFT's θ₀) | 38.4 | **30.2** |
| SDFT after science | 39.7 (+1.3) | 57.4 (+27.2) |

"Both learn science almost equally" holds at the end point only. SFT's tool-use stage broke science (empty
`<think>`, the tool-use opener), so its science stage has to climb twice as far; SDFT's θ₀ still reasons. SDFT
also starts 6.5 points lower on tool use, with less precise content to lose. Every SFT-vs-SDFT number so far
compares two different stages.

**Retrace check (null).** Does SFT's science stage walk back its tool-use stage? `retrace.py` (self-distillation
repo, `results/retrace/`): −cos(Δθ_tool, Δθ_sci) = −0.046 (SFT) and −0.043 (SDFT); the share of Δθ_sci along
−Δθ_tool is ~0. Not a weight-space undo. SFT's science step is 2.1× longer (‖Δθ_sci‖ 7.6 vs 3.6).

### The ingredient ladder (running, `logs/ladder-run.sh`, all from SFT's θ₀ unless noted, seed 42, 168 steps)

| Arm | What it isolates | Data / objective |
|---|---|---|
| `sdft-from-sft0` | the starting point (the confound above) | SDFT from SFT's θ₀ |
| `sft-rft-sft0` | on-policy *data* alone | SFT on θ₀'s own samples, 8 per prompt at T=1, first correct kept (`gen_science.py student`) |
| `sft-teachertext-sft0` | the teacher's *text* alone, no on-policy loss | SFT on the demonstration-conditioned θ₀'s samples (`gen_science.py teacher`) |
| `sdft-sdft0-s43` | seed spread of the +1.3 | SDFT from SDFT's θ₀, seed 43 |

Reading:

| Outcome | Interpretation |
|---|---|
| `sdft-from-sft0` also keeps tool use | the objective, not the start; go down the ladder |
| `sdft-from-sft0` forgets like SFT | the advantage is the starting model (a reasoning θ₀ that needs a short science step) |
| `sft-teachertext` ≈ SDFT | the targets (self-generated, in-distribution text) do the work, not the on-policy KL |
| `sft-rft` ≈ SDFT, teacher-text ≈ SFT | on-policy data is the ingredient (RL's Razor) |
| only full SDFT keeps tool use | the per-token KL to a moving teacher on student samples is the ingredient |

**Results (seed 42, 2026-12-03).** The SFT train-less line at science ~34–40 sits near tool use 43.5.

| Arm | Tool use | Science |
|---|---|---|
| `sdft-from-sft0` | 39.0 (−5.9; 59 lost / 15 won) | 32.5 |
| `sft-teachertext-sft0` (2459 samples, 58% correct) | 41.8 (−3.1) | 33.9 |
| `sft-rft-sft0` (1048 prompts kept, mostly lucky guesses) | 41.3 (−3.6) | 40.2 |

- **From the same θ₀, SDFT forgets**, below the train-less line, and does not restore reasoning (empty `<think>` in
  all 507 science answers). The retention in the sequence comes from where SDFT's science stage starts, i.e. from
  its tool-use stage, not from its science-stage objective.
- No single ingredient (teacher text, own correct samples) beats training less either.
- So the question moves to stage 1: why does SDFT's tool-use stage leave a model from which science is learned
  without paying tool use? Seed 43 of SDFT from its own θ₀ (38.4 / 30.2) confirms the retention there:
  tool use 40.6 (+2.2; 34 lost / 51 won), science 53.6.

**The 2×2 (seed 42; `sft-from-sdft0` added 2026-12-03).** Change of tool use, science after the stage:

| Science stage | from SFT's θ₀ (44.9 / 3.2) | from SDFT's θ₀ (38.4 / 30.2) |
|---|---|---|
| SFT | −12.1, 60.2 | **−16.5, 59.6** (142 lost / 18 won) |
| SDFT | −5.9, 32.5 | +1.3, 57.4 (s43: +2.2, 53.6) |

- This corrects the reading above: the start alone does not protect. Plain SFT from SDFT's reasoning θ₀ forgets
  *more* than SFT from its own θ₀, and its tool-use answers all switch to an empty `<think>` (753/753; θ₀: 0).
- So it is an interaction. SDFT keeps a reasoning model reasoning; SFT's demonstrations (rendered after an empty
  `<think>`) switch the model to no-think, and the old task breaks when it was done in the other mode. The
  candidate mechanism is the **think / no-think format**, the "spurious forgetting" of Zheng et al. (ICLR 2025).
- Pending to place `sft-from-sdft0` against its own train-less line: interpolation α ∈ {0.25, 0.5} (no training).

### Non-thinking replication: Gemma-3-1B-it (2026-12-04, seed 42)

Base 13.6 tool use / 19.1 science. Stage 1: SFT 36.7 / **0.0** (science answers open with "I need to…", loop, no
`<answer>`: the tool-use format collapse without any `<think>`); SDFT 28.3 / 21.9. Science stage (tool use change;
science strict, lenient letter extraction in brackets):

| Science stage | from SFT's stage 1 | from SDFT's stage 1 |
|---|---|---|
| SFT | −5.0; 57.0 (57.0) | **−1.2**; 55.0 (55.0) |
| SDFT | −3.9; 0.0 (6.5) | **−9.2**; 6.9 (46.9) |

- Qwen's −16.5 for SFT from SDFT's start was the think → no-think switch: without thinking it is the mildest cell.
- At 1B, SDFT does not retain. From its own start it forgets the most, and its strict science fails because the
  "example" teacher template ("including the thinking process") teaches narration ("Okay, let's…"); only 83/507
  answers close with `<answer>`, while lenient extraction shows it learned (25 → 46.9). From SFT's collapsed start it
  learns nothing, the paper's own limitation ("a fundamental shift in generation patterns"). The paper reports
  SDFT below SFT under ~3B (weak ICL), so this is the expected regime.
- Common reading for both models: at this scale the forgetting follows the **format shifts** each stage induces
  (opener, stop, think / no-think, narration), whatever the method.

### Format vs content (`rescore_lenient.py`, 2026-12-04)

Lenient parsers on the saved answers (tool use: actions as a set, normalized names, brace-matched inputs with a
Python-literal fallback; science: any recoverable A–D). Tool-use change = content + format:

| Stage | Strict | Content | Format |
|---|---|---|---|
| Qwen SFT science | −12.1 | −9.7 | −2.4 |
| Qwen warmup30 | −5.3 | −4.8 | −0.5 |
| Qwen `kl_old` λ=1 | −1.5 | −2.1 | +0.7 |
| Qwen SDFT from SFT's start | −5.8 | −4.5 | −1.3 |
| Qwen SFT from SDFT's start | −16.5 | −9.8 | **−6.6** |
| Gemma SFT from SFT | −5.0 | −4.4 | −0.7 |
| Gemma SDFT from SDFT | −9.2 | −9.7 | +0.5 |

- **Tool-use forgetting is content** in every arm but one (Qwen's think → no-think switch). This corrects the
  "forgetting follows format shifts" reading above: format explains the **science** collapses (Qwen SFT stage 1
  3.2 → 28.2 lenient, Gemma 0.0 → 10.5, both at or below the 25% chance of a guessed letter; Gemma SDFT 6.9 → 46.9)
  and the think/no-think case, while what tool use loses is wrong actions and argument values, as the `kl_old`
  analysis found.

Then WP2 in parameter space on SDFT's Δθ, but measured in **SFT's** G_old and science benefit: (a) SDFT just
moves less (KL 0.027 vs 0.073, ‖Δθ‖ half) or (b) it picks low-r directions SFT's off-policy loss cannot reach.

Caveat on `sft-rft`: θ₀ scores 3.2% greedy, so the kept set may be small; it is repeated to 168 steps, and its
size is in `data/gen/rft-sft0/gen_stats.json`.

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
- **Decision 2026-12-03: second-seed runs are postponed** until there are more experimental results to build on.
  Exploration goes ahead on single-seed arms (e.g. `sdft-from-sft0`, the ladder), accepting the risk that a
  single-seed result sends us to a wrong conclusion. Mark every single-seed number as such, and run the seeds
  before any claim goes into the essay.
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
