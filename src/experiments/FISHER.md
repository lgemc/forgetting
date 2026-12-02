# Fisher tests of the rotation (2026-12-02, overnight on the DGX Spark)

Code: `src/core/fisher.py`, runner `src/experiments/fisher_run.py`, one YAML per test in
`src/experiments/configs/fisher/`. Outputs (gitignored): `artifacts/fisher/<run>/summary.json` plus arrays.
All runs are SFT, science stage (sft-tooluse → sft-science), the 753 tool use answers of sft-tooluse, layer 22,
the model before the stage in fp32 (the essay used bf16, so the shares move by 2–3 points).
`R` is refit (explains 62.3% of the change, mean angle 6.2°, as in the essay).

Definitions. Patches added to the stream of sft-tooluse at layer 22, on the answer positions:
`full` = Δh; `cc_rot` = Δ⊥ (crosscoder); `cc_rest` = Δh − Δ⊥; `cc_rand` = fake turn; `R_rot` = h(R − I);
`R_rest` = Δh − R_rot; `shift` = mean of Δh over all tokens (Palit et al.'s common translation).
"First token" = answer position 4, the first token after `<think>\n\n</think>\n\n` (" I" in 753/753 answers).

## 1. Scaling: is the damage meter quadratic? (`scaling.yaml`, 91 min)

KL(α·v) / (α² KL(v)) — 1 in the quadratic regime:

| patch | α=0.1 | 0.25 | 0.5 | 1 | 1.5 | KL share at α=1 (essay) |
|---|---|---|---|---|---|---|
| full | 0.52 | 0.52 | 0.54 | 1 | 1.12 | 100% |
| cc_rest | 0.85 | 0.87 | 0.90 | 1 | 1.35 | 27.1% (24%) |
| cc_rot | 0.96 | 0.95 | 0.95 | 1 | 1.42 | 19.4% (17%) |
| cc_rand | 0.93 | 0.95 | 0.97 | 1 | 1.05 | 2.1% (2%) |
| R_rest | 0.76 | 0.78 | 0.82 | 1 | 1.69 | 29.4% (26%) |
| R_rot | 0.92 | 0.91 | 0.92 | 1 | 1.19 | 26.9% (25%) |
| shift | 1.08 | 1.06 | 1.04 | 1 | 0.97 | 3.8% |

- The rotations alone are quadratic up to α = 1; the full change is not: its KL at α = 1 is ~2× what its small-α
  second order predicts.
- **48.5% of the full damage is one token**, the first answer token (mean KL 3.85 nats there, a decision flip).
  On it, removing the rotation leaves 2.7% (crosscoder) / 6.3% (R), and the rotation alone gives 9.4% / 15.1%.
  On every other token: rest 50% / 51%, rotation 29% / 38% — far closer to additive.
- The common translation (`shift`) is 3.8%; removing it leaves 81.6%. Palit et al.'s mechanism is not ours.
- The end of turn carries 0.9% of the KL: the layer-22 patch barely moves the stop decision (see §6).

## 2. Exact second order Q = ½ (Jv)ᵀ F (Jv) with a JVP (`quadratic.yaml`, 46 min)

| | rest | rotation | cross term | cos_G(rest, rot) | KL/Q of full |
|---|---|---|---|---|---|
| crosscoder, all tokens | 43.9% | 36.5% | 19.7% | 0.25 | 1.92 |
| R, all tokens | 42.3% | 47.9% | 9.8% | 0.11 | |
| crosscoder, without first token | 45.8% | 35.3% | 18.9% | 0.24 | 1.05 |
| R, without first token | 44.5% | 44.6% | 10.9% | 0.12 | |

- Without the first token the meter is quadratic (KL/Q = 1.05) and the split is close to additive: the rotation
  is 35–45% of the damage, the cross term only 11–19%. The "cos_G = 1.46" computed from the essay's KL shares is an
  artifact of the non-quadratic first token, not of Fisher alignment.
- On the first token the second order explains only 5.7% of the damage it ends up having (KL/Q = 16), and in Q
  terms the rotation carries all of the full change's sensitivity there (R_rot: 103% of Q(full); Δ⊥: 56%). The
  rotation points the decision, the rest of the change provides the push that flips it.
- Token by token Q tracks KL (r = 0.76–0.98 for the pieces; 0.40 for the full change, because of the flips).

## 3. Spectrum of the pooled Fisher in the stream (`spectrum.yaml`, 20 min)

Per-position block of the Fisher, Monte Carlo (4 draws), pooled over 81,577 tokens.
- Effective rank 151 of 1,024; the top 64 eigenvectors hold 49% of the trace.
- Alignment vᵀGv / (|v|² tr G / d): rotation 2.0 (R 2.2), rest 1.6, fake turn 0.96 (≈ isotropic).
  Energy in the top 64: rotation 13.8%, fake 5.9% (random 6.25%).
- So with one pooled G the rotation is only ~2× more harmful than a random turn, while the exact per-token meter
  says ~10×: the sensitivity is position specific (mostly the first token), not one global damage subspace.
  This is consistent with `rotdir` using a per-token direction h₀(R − I).

## 4. Additive attribution with integrated gradients (`latents.yaml`, 45 min)

IG of KL(before ‖ patched) along α·Δh (6 steps, completeness 1.00): the damage of the full change split into
the rotation and the rest, with no interaction term left over.

| | rotation (crosscoder) | rotation (R) | rotation alone / full |
|---|---|---|---|
| all tokens | **47.7%** | **46.7%** | 19.4% |
| first token | 54.7% | 47.5% | 9.4% |
| other tokens | 41.2% | 45.9% | 28.8% |

- Both methods agree: **about half of the damage is the rotation**, in an additive (path) split. This replaces
  the "17% alone / 76% removed" pair, which are the two ends of a non-additive interaction.
- Per latent: **5 latents give 50% of the rotation's contribution and 22 give 80%**, of 7,843 eligible (8% negative).
  The top two (15268, turned 86°; 5288, 53°) fire right after `</think>` and decide the opener " I"; 9245 (28°)
  fires after `Action Input: {...}\n` (what comes after a tool call); 6920 and 7509 are dense latents (fire on
  ~81k tokens) turned by only 9–10°.
- In the rotation alone the same latents weigh much less (15268: 23.5% inside the full change, 3.3% alone): the
  interaction is concentrated in the opener latents.

## 5. Behaviour: forcing the opener (`prefill.yaml`, `prefill-tooluse.yaml`, vLLM greedy, budget 2048)

| model | forced start of the answer | tool use acc. | hits the budget |
|---|---|---|---|
| sft-science | (none) | 32.5% | 32.4% |
| sft-science | " I" | 36.3% | 24.6% |
| sft-science | " I need to use the" | 36.9% | 23.2% |
| sft-tooluse | (none) | 44.1% | 2.0% |
| sft-tooluse | "To" | 42.8% | 2.7% |
| sft-tooluse | "The" | 42.6% | 2.8% |

- Teacher forced on the tool use answers, sft-science gives p(" I") = 0.007 at the first token (sft-tooluse: 0.97).
  It never opens with " I" on its own (it opens with "To…" 465 times, "The…" 181).
- Forcing the opener recovers 3.8–4.4 of the 12.4 points (31–35%); the lost items go 106 → 70. Forcing a science
  opener on the tool use model costs only 1.3–1.5 points. **The first token dominates the KL meter (48.5%) but
  only about a third of the accuracy**: the meter over-weights it.

## 6. Where each forgetting lives: the full change patched layer by layer (`layers.yaml`, 40 min)

| layer | KL first token | KL end of turn | KL other (per item) | p(end of turn) patched |
|---|---|---|---|---|
| 3 | 0.005 | 0.000 | 0.12 | 0.979 |
| 11 | 0.35 | 0.001 | 0.83 | 0.978 |
| 15 | 0.99 | 0.003 | 1.65 | 0.976 |
| 19 | 2.91 | 0.020 | 3.21 | 0.963 |
| 22 | 3.86 | 0.069 | 4.09 | 0.929 |
| 25 | 4.47 | 0.250 | 4.58 | 0.843 |
| 27 | 5.28 | 0.727 | 5.52 | 0.635 |

(sft-science itself, teacher forced: p(end of turn) = 0.636; sft-tooluse: 0.979.)
- **Two forgettings in two places.** The opener is written in the middle layers (11 → 19; 73% of its final KL is
  there by layer 22). The stop decision is written only in the last blocks: at layer 22 the patch drops p(end of
  turn) to 0.93, and only at layer 27 does it reach the science model's 0.64.
- So the layer 22 analysis (crosscoder, R, rotdir) sees the opener and the content, but **cannot see the "does not
  stop" forgetting**, which the essay counts as ~7 of the 12 points. That fits §5 (forcing the opener leaves most
  of the budget hits) and why `rotdir` at layer 22 adds little over the warmup.

## 7. SDFT contrast (`latents-sdft.yaml`)

Same IG test on the SDFT science stage (sdft-tooluse → sdft-science, its own 753 answers, which keep their
reasoning: 367,587 answer tokens). Its R explains 35.4% of the change (SFT: 62.3%) with a mean angle of 2.1° (6.2°).

| | SFT | SDFT |
|---|---|---|
| mean KL per answer token, full change | 0.073 | 0.027 |
| rotation share of the damage, crosscoder (IG) | 47.7% | 15.5% |
| rotation share of the damage, R (IG) | 46.7% | 26.8% |
| latents for 50% / 80% of the rotation's contribution | 5 / 22 | 24 / 86 |
| negative contributions | 8% | 40% |

- SDFT moves the outputs less, and what it moves is mostly not a rotation (15–27% against ~47%). Its rotation is
  diffuse and partly cancels itself (40% negative), with no small set of latents carrying it; the top ones are dense
  latents turned by 3–4°. This is the mechanistic side of H1's "SFT rotates about 4 times more", now in units of
  damage instead of angles.
- The "first token" split does not apply to SDFT (its answers start with a reasoning block), so ignore that row.

## What changes in the essay

1. Report the IG split (≈ half of the damage is the rotation, both methods) instead of, or next to, 17% / 76%.
2. Explain the non-additivity as a threshold at one decision token (KL/Q = 16 there, 1.05 elsewhere), not as
   Fisher alignment; drop the two-people-and-a-car analogy, or ground it in this.
3. Say that the KL meter over-weights the opener: half of the KL, a third of the accuracy.
4. State the limitation: the stop forgetting lives after layer 22 (blocks 25–28); a layer 25–27 analysis is the
   next step, and the natural place for a `rotdir`-style penalty on the stop decision.
5. The damage is carried by very few latents (5 → 50%), which makes a latent-level penalty a cheap candidate.
