# Proposal: forgetting geometry in models small enough to compute exactly (2026-12-04)

## Why

The LLM arms (Qwen3-0.6B, Gemma-3-1B; `../experiments/PROPOSAL.md`) left three findings and one open question:

- With old data, no mitigation beats training less in accuracy (`kl_old` ≈ interpolation).
- What tool use loses is **content** (wrong actions and argument values), not format (`rescore_lenient.py`).
- Our "orthogonal" mitigation projected the *writes* of three layers and failed: Δ(Wx) = ΔW·x + W·Δx.
- Open: is the damage **instrumental** (a flat spectrum of r = damage / benefit, nothing to protect without
  learning less) or did we just use the wrong tool? We never measured r, never ran a full-Fisher penalty in
  parameter space, and never ran GPM (Saha et al. 2021), which projects the *input* side of every layer and so
  keeps old activations exact.

The theory that answers this lives in small models:

- Lee, Goldt & Saxe (ICML 2021) and Hiratani (NeurIPS 2024): in a teacher-student setup, forgetting depends on
  feature and readout similarity separately; similar features with dissimilar readouts is catastrophic, and a
  full-Fisher penalty retains in every regime while its diagonal does not.
- Ramasesh et al. (ICLR 2021): forgetting peaks at intermediate similarity.
- The 1990s (McCloskey & Cohen; Ratcliff; French): interference comes from overlapping distributed
  representations; orthogonalizing them trades retention for transfer. Robins (1995): pseudo-rehearsal on the
  network's own outputs, the ancestor of SDFT.
- RL's Razor (Shenfeld et al., ICLR 2026): forgetting follows the KL to the base model on the *new* task;
  on-policy updates pick KL-minimal solutions.

## Level A · Teacher-student, exact (done 2026-12-05: [RESULTS.md](RESULTS.md))

**Setup** (`teacher_student.py`, configs in `configs/`):

- Inputs: task t draws x = U_t z, z ~ N(0, I_d), U_t ∈ R^{N×d} orthonormal. **Input overlap** ρ_in: U_B = ρ_in U_A +
  √(1−ρ_in²) U_⊥ (all principal cosines = ρ_in).
- Teachers: y_t = v_t · g(W_t x), g = erf(·/√2), M hidden units. **Feature similarity** ρ_f: W_B = ρ_f W_A + √(1−ρ_f²) W′.
  **Readout similarity** ρ_r: v_B = ρ_r v_A + √(1−ρ_r²) v′.
- Student: the same form with K > 2M hidden units and **one shared head**, as in an LLM (one output space).
- Stage A, then stage B, Adam, fresh samples each step (infinite data). Losses are relative MSE (1 = predicting 0).

**Arms on stage B**, all from θ_A:

| Arm | What it is | LLM counterpart |
|---|---|---|
| `plain` | train on B | SFT |
| `interp` | θ_A + α(θ_plain − θ_A) | the train-less line |
| `func` | + λ·E_{x~A}(f_θ − f_θA)² | `kl_old` (function-space, exact) |
| `ewc_full` | + λ/2 Δθᵀ G_A Δθ, full Gauss-Newton Fisher at θ_A | never run (the linearized `func`) |
| `ewc_diag` | the same with diag(G_A) | EWC |
| `gpm` | project every step's update out of the span of old *inputs* of both layers (energy ε) | never run |
| `gpm_l1` | GPM on the first layer only; the head stays free | our write projection (protects only part of the path) |
| `joint` | A and B batches mixed | the reachable optimum with full replay |

**Measurements**, per cell (ρ_in, ρ_f, ρ_r) and seed:

- forgetting = relMSE_A after B − after A, and relMSE_B; every arm's points against the interpolation line, and the
  **gain** = forgetting reduction at equal B loss.
- **the spectrum of r**: generalized eigenvectors of (G_A, G_B) at θ_A; the plain update Δθ expanded in them gives,
  per direction, its share of the B change (c_j²) and of the quadratic damage (c_j² r_j). Weighted quantiles of r,
  and the directions needed for 50 / 80% of the damage (the counterpart of FISHER §8's 3 / 11 planes).
- `func` vs `ewc_full` gives how far the quadratic approximation holds (FISHER: KL/Q = 16 at one token).

**Predictions** (written before running):

1. Forgetting is largest at high ρ_in, high ρ_f, low ρ_r (Hiratani) and peaks at intermediate similarity along
   ρ_in (Ramasesh).
2. r is **bimodal** where inputs barely overlap (ρ_in low): GPM ≈ `joint`, gain > 0. It is **flat** where inputs
   overlap and readouts conflict: every arm sits on the interpolation line (the LLM result).
3. `gpm_l1` fails where `gpm` succeeds, because the shared head carries the damage (the Δ(Wx) lesson).
4. `ewc_full` is robust across cells; `ewc_diag` is not (Hiratani).
5. `func` ≥ `ewc_full` wherever the update leaves the quadratic regime.

**What it decides for the LLM work.** If predictions 2–3 hold, the next LLM step is to place tool use / science on
this map. That means measuring the principal angles between the two tasks' layer inputs (ρ_in) and the alignment of
their readout gradients (ρ_r), and running GPM on every layer only if ρ_in is low. If prediction 2 fails, meaning r
is bimodal even with overlapping inputs, then a parameter-space method should beat `kl_old` in the LLM as well, and
WP2/WP5 come back.

## Level B · A tiny transformer with format and content (after A)

- ~1–5M parameters, 2–4 layers, synthetic and exactly verifiable tasks sharing a vocabulary:
  - task A ("tool use"): an API spec in context and a query → `CALL name(arg=value)` + STOP;
  - task B ("science"): a different rule over context → `<answer>X</answer>`.
- A knob for **shared machinery** (e.g. both need to retrieve a value from context) plays the role of ρ_in/ρ_f.
- Base model pretrained on a mixture; then A, then B.
- Arms:
  - Level A's arms;
  - on-policy arms the regression cannot have: self-distillation from the model's own samples and on-policy
    distillation from a frozen expert, to test RL's Razor;
  - a format-masked loss.
- Format and content scored exactly and separately. 5–10 seeds per cell (minutes each on the GB10), so the
  single-seed risk of the LLM work goes away here.

## Budget

| Step | Time |
|---|---|
| Level A code + grid (30 cells × 3 seeds, 20 CPU workers) | ~½ day, the grid itself < 1 h |
| Level A analysis and write-up | ~½ day |
| Level B | ~2–3 days |
