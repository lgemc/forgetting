# Level A results: forgetting geometry in a teacher-student model (2026-12-04 → 05)

Code: `src/toy/teacher_student.py`, summary `src/toy/summarize.py`, configs `src/toy/configs/grid-{a,b,c}.yaml`.
Outputs (gitignored): `artifacts/toy/grid-{a,b,c}/` (one JSON per cell and seed), logs `artifacts/toy-grid-*.log`.
Setup and predictions: [PROPOSAL.md](PROPOSAL.md), Level A. N = 100, d = 10, M = 4 teacher units, K = 16 student
units (P = 1616 parameters), Adam lr 3e-3, batch 256, 4000 steps per stage, fresh samples every step. 3 seeds per
cell, 20 CPU workers, ~20 min per cell (median 1194 s); grid-a 90 min, grid-b 72 min, grid-c 94 min.

| Grid | What varies | Cells |
|---|---|---|
| a | ρ_in ∈ {0, 0.5, 0.8, 0.95, 1} × ρ_f ∈ {0, 1} × ρ_r ∈ {0, 0.5, 1} | 30 × 3 seeds |
| b | ρ_in ∈ {0.98, 0.99, 0.995, 0.999}, the boundary grid-a jumps over | 24 × 3 |
| c | ρ_in ∈ {0, 0.5, 0.8, 0.95, 0.99} with isotropic input noise σ_in = 0.3 in all N dims, labels from the clean x | 30 × 3 |

Definitions. *Forgetting* = relMSE_A after stage B − after stage A (relMSE 1 = predicting 0). *Gain* of an arm =
forgetting of the interpolation line θ_A + α(θ_plain − θ_A) at the arm's B loss minus the arm's forgetting, best over
its λ / ε among points that learn B at least as well as the line at α = 0.5; positive = beats training less.
*dirs 50/80* = generalized eigendirections of (G_A, G_B) needed for 50 / 80% of the plain update's quadratic damage.
*Q/true* = ½ Δθᵀ G_A Δθ over the true forgetting. With relMSE = E(f − y)²/Var and G_A = E[JJᵀ]/Var, the Hessian at a
zero-residual θ_A is 2 G_A, so the second-order forgetting is Δθᵀ G_A Δθ: **an exact quadratic model gives Q/true = 0.5**.

## 1. The three grids in one table

Means over the 15 (ρ_f, ρ_r, seed) cells with ρ_f = ρ_r = 1 left out (identical tasks, no forgetting to protect):

| grid | ρ_in | plain | joint | func | ewc_full | ewc_diag | gpm (valid) | gpm_l1 | dirs 50/80 | Q/true |
|---|---|---|---|---|---|---|---|---|---|---|
| a | 0 | 0.06 | 0.000 | +0.06 | +0.06 | +0.05 | +0.06 (15/15) | +0.02 | 2/4 | 0.52 |
| a | 0.5 | 0.39 | 0.000 | +0.39 | +0.38 | +0.16 | +0.39 (15/15) | +0.27 | 2/4 | 0.53 |
| a | 0.8 | 1.01 | 0.000 | +1.01 | +1.00 | +0.23 | +1.01 (15/15) | +0.65 | 2/4 | 0.49 |
| a | 0.95 | 1.43 | 0.000 | +1.43 | +1.24 | +0.07 | +1.42 (15/15) | +0.33 | 2/4 | 0.51 |
| b | 0.98 | 1.50 | 0.000 | +1.50 | +0.99 | +0.02 | +1.43 (15/15) | +0.36 | 2/4 | 0.51 |
| b | 0.99 | 1.52 | 0.001 | +1.52 | +0.70 | +0.01 | +1.27 (15/15) | +0.31 | 2/4 | 0.53 |
| b | 0.995 | 1.53 | 0.001 | +1.52 | +0.44 | +0.00 | +1.05 (14/15) | +0.16 | 2/4 | 0.53 |
| b | 0.999 | 1.54 | 0.005 | +1.51 | +0.12 | +0.00 | +0.05 (5/15) | −0.37 | 2/4 | 0.54 |
| a | 1 | 1.53 | 0.532 | +0.04 | +0.00 | +0.00 | −0.42 (3/15) | −0.28 | 17/46 | 0.55 |
| c | 0 | 0.99 | 0.026 | +0.58 | +0.13 | +0.08 | −0.07 (3/15) | −0.73 | 9/165 | 0.40 |
| c | 0.5 | 1.14 | 0.037 | +0.71 | +0.19 | +0.16 | −0.24 (2/15) | −0.66 | 26/200 | 0.44 |
| c | 0.8 | 1.30 | 0.083 | +0.74 | +0.07 | +0.12 | — (0/15) | −0.66 | 54/245 | 0.50 |
| c | 0.95 | 1.38 | 0.221 | +0.47 | +0.01 | +0.03 | — (0/15) | −0.65 | 106/343 | 0.55 |
| c | 0.99 | 1.40 | 0.389 | +0.16 | +0.01 | +0.01 | — (0/15) | −0.51 | 138/389 | 0.56 |

"gpm (valid)" counts the cells where some ε learns B at least as well as the line's midpoint; elsewhere GPM's
projection leaves too little room to learn B and it has no comparable point. B plain is 0.000 in grids a and b and
~0.09 in grid c (the noise floor). Per-cell tables: appendix.

## 2. What the grids show

**Without noise (a, b) the regime is all-or-nothing, and the switch is at ρ_in = 1 exactly.**

- For every ρ_in < 1, up to 0.999, `joint` forgets ≤ 0.005: the tasks fit together. With infinite clean data, any
  component of B's inputs outside A's subspace, however small (√(1 − 0.999²) ≈ 0.045), lets a network separate them.
  Forgetting there is only the cost of training that ignores A, and `func` removes all of it (gain ≈ plain).
- At ρ_in = 1 the inputs are identical and a single head must map them to two teachers: the tasks contradict each
  other. `joint` forgets 0.53, and no arm beats the interpolation line (`func` +0.04, EWC 0, GPM negative). This is
  the LLM result (`kl_old` ≈ interpolation).

**Parameter-space protection degrades long before the switch.** Between 0.95 and 0.999, `func` keeps a full gain
(~1.5) while `ewc_full` falls from 1.24 to 0.12 and `gpm` from 1.42 to 0.05 (valid in 5/15). The separating margin
shrinks with √(1 − ρ_in²); a quadratic penalty at θ_A, or a projection out of A's input span at energy ε, stops
finding it. The function-space penalty, which samples A's inputs and compares outputs, does not depend on that margin.

**Concentrated damage does not mean a parameter-space method can avoid it.** In grids a and b, 2 directions carry
50% and 4 carry 80% of the plain update's damage at every ρ_in < 1, including 0.999, where EWC and GPM fail. The
spectrum says where the damage is, not whether a method that only sees θ_A can steer around it.

**With input noise (c) the regime becomes graded, and closer to an LLM.**

- `joint`'s forgetting rises smoothly with overlap: 0.03, 0.04, 0.08, 0.22, 0.39.
- Plain training forgets ~1 already at ρ_in = 0 (0.06 without noise). B's noise covers A's directions and B's labels
  ignore them, so training on B teaches the network to ignore those directions, which erases A. The tasks share no
  signal and still interfere, because they share the input support, as two tasks share a residual stream.
- `func` is the only arm that holds, and its gain over training less shrinks with overlap: +0.58–0.74 at ρ_in ≤ 0.8,
  +0.47 at 0.95, +0.16 at 0.99. Even at ρ_in = 0 it recovers ~60% of the forgetting where `joint` recovers ~97%.
- EWC (full or diagonal) gains ≤ 0.19 and ~0 from 0.95. GPM has no valid point from 0.8: the noise makes A's inputs
  span all N dimensions, so the projection blocks everything. `gpm_l1` is worse than training less everywhere.
- The damage spreads out: 9–138 directions for 50% and 165–389 for 80%, growing with ρ_in. This is the flat r
  spectrum of prediction 2, and with noise it arrives gradually instead of at ρ_in = 1.

**The quadratic model explains nearly all of the plain update's forgetting** (Q/true 0.40–0.56, i.e. true / Δθᵀ G_A Δθ
between 0.9 and 1.25; see the definition above). *Corrected 2026-12-05: the first version of this file read Q/true
≈ 0.5 as "half the damage", missing the factor 2.* So the gap between `func` and `ewc_full` does not come from the
plain update leaving the quadratic regime; the likelier source is that G_A is fixed at θ_A while each penalized arm
moves along its own path.

## 3. The predictions

| # | Prediction (written before running) | Verdict |
|---|---|---|
| 1 | Forgetting largest at high ρ_in, high ρ_f, low ρ_r; peaks at intermediate ρ_in | **Half.** The maximum is at (ρ_in, ρ_f, ρ_r) = (1, 1, 0), 2.43 (grid a). Forgetting rises monotonically with ρ_in; the intermediate peak only appears with ρ_f = ρ_r = 1 (0.21 at 0.5–0.8, 0 at 1). |
| 2 | r bimodal at low ρ_in (GPM ≈ joint, gain > 0); flat where inputs overlap and readouts conflict (every arm on the line) | **Holds, with a correction.** Without noise the concentrated regime lasts up to 0.999 and the flat one appears only at ρ_in = 1, where the tasks contradict each other; noise makes the transition graded. Concentration is not sufficient for parameter-space methods (grid b). |
| 3 | `gpm_l1` fails where `gpm` succeeds | **Holds.** E.g. +0.33 vs +1.42 at ρ_in = 0.95; negative in every grid-c cell. |
| 4 | `ewc_full` robust, `ewc_diag` not | **Half.** `ewc_diag` fails everywhere. `ewc_full` is robust only with clean, separable inputs: it decays from ρ_in 0.98 and is ~0 with noise. |
| 5 | `func` ≥ `ewc_full` wherever the update leaves the quadratic regime | **Holds**, in every cell; the gap is largest near ρ_in → 1 and with noise. |

## 4. What it decides for the LLM work

The proposal's branch: *if predictions 2–3 hold, place tool use / science on this map; run GPM on every layer only if
ρ_in is low.* They hold, and grid c sharpens the condition:

- **GPM and EWC need inputs on separable, clean subspaces.** When the two tasks share input support (noise here, a
  shared residual stream in an LLM), parameter-space protection fails even at ρ_in = 0. Running GPM in the LLM is
  only worth it if a layer's inputs for the two tasks are low-rank *and* separated, which can be checked before
  training: principal angles between the two tasks' layer inputs, and the effective rank of each (the energy ε
  GPM would need).
- **The function-space penalty (`kl_old`) is the arm to keep**, and its margin over training less should shrink with
  overlap. The LLM result (`kl_old` ≈ interpolation) places tool use / science at high overlap on this map.
- **Concentrated damage (FISHER §8: 3 / 11 rotation planes) is not a reason to expect a parameter-space method to
  work** (grid b).

The measurement to run next on the LLM side: principal angles and effective rank of the layer inputs of the two
tasks, layer by layer, on the saved activations; then place each layer on the (ρ_in, noise) map above.

## 5. Caveats

- The model is tiny (P = 1616) and the data infinite; the noise of grid c is isotropic, a crude stand-in for shared
  support. A single σ_in (0.3) was run.
- The gain criterion fixes "learns B at least as well as the line at α = 0.5". A different bar moves the numbers,
  not the ordering of the arms.
- `func` uses fresh old-task inputs at each step (unlimited old data); in the LLM `kl_old` uses a finite set.

## Appendix · Per-cell tables (mean over 3 seeds)

### grid-a

| ρ_in | ρ_f | ρ_r | n | forget plain | B plain | forget joint | gain func | gain ewc_full | gain ewc_diag | gain gpm | gain gpm_l1 | best gpm (F, B) | dirs 50/80 | Q/true |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.0 | 0.0 | 0.0 | 3 | 0.044 | 0.000 | -0.000 | +0.044 | +0.043 | +0.034 | +0.044 | +0.011 | 0.000, 0.000 | 2/5 | 0.48 |
| 0.0 | 0.0 | 0.5 | 3 | 0.058 | 0.000 | -0.000 | +0.058 | +0.058 | +0.054 | +0.058 | -0.000 | 0.000, 0.000 | 1/3 | 0.51 |
| 0.0 | 0.0 | 1.0 | 3 | 0.071 | 0.000 | 0.000 | +0.071 | +0.070 | +0.054 | +0.071 | +0.037 | 0.000, 0.000 | 2/4 | 0.56 |
| 0.0 | 1.0 | 0.0 | 3 | 0.088 | 0.000 | -0.000 | +0.088 | +0.088 | +0.078 | +0.088 | +0.029 | 0.000, 0.000 | 1/4 | 0.56 |
| 0.0 | 1.0 | 0.5 | 3 | 0.052 | 0.000 | -0.000 | +0.052 | +0.052 | +0.043 | +0.052 | +0.016 | 0.000, 0.000 | 2/4 | 0.48 |
| 0.0 | 1.0 | 1.0 | 3 | 0.072 | 0.000 | -0.000 | +0.072 | +0.071 | +0.058 | +0.072 | +0.025 | 0.000, 0.000 | 3/5 | 0.51 |
| 0.5 | 0.0 | 0.0 | 3 | 0.403 | 0.000 | 0.000 | +0.403 | +0.401 | +0.167 | +0.403 | +0.268 | 0.000, 0.000 | 2/4 | 0.53 |
| 0.5 | 0.0 | 0.5 | 3 | 0.385 | 0.000 | 0.000 | +0.385 | +0.383 | +0.181 | +0.385 | +0.195 | 0.000, 0.000 | 2/4 | 0.61 |
| 0.5 | 0.0 | 1.0 | 3 | 0.404 | 0.000 | 0.000 | +0.404 | +0.402 | +0.119 | +0.404 | +0.300 | 0.000, 0.000 | 2/3 | 0.55 |
| 0.5 | 1.0 | 0.0 | 3 | 0.391 | 0.000 | 0.000 | +0.391 | +0.387 | +0.178 | +0.391 | +0.309 | 0.000, 0.000 | 2/5 | 0.49 |
| 0.5 | 1.0 | 0.5 | 3 | 0.349 | 0.000 | 0.000 | +0.349 | +0.345 | +0.138 | +0.349 | +0.279 | 0.000, 0.000 | 2/4 | 0.47 |
| 0.5 | 1.0 | 1.0 | 3 | 0.209 | 0.000 | 0.000 | +0.209 | +0.206 | +0.031 | +0.209 | +0.150 | 0.000, 0.000 | 2/5 | 0.54 |
| 0.8 | 0.0 | 0.0 | 3 | 0.840 | 0.000 | 0.000 | +0.839 | +0.825 | +0.181 | +0.838 | +0.448 | 0.000, 0.000 | 2/4 | 0.51 |
| 0.8 | 0.0 | 0.5 | 3 | 0.876 | 0.000 | 0.000 | +0.876 | +0.861 | +0.196 | +0.875 | +0.509 | 0.000, 0.000 | 2/4 | 0.58 |
| 0.8 | 0.0 | 1.0 | 3 | 1.146 | 0.000 | 0.000 | +1.146 | +1.134 | +0.195 | +1.145 | +0.814 | 0.000, 0.000 | 2/3 | 0.42 |
| 0.8 | 1.0 | 0.0 | 3 | 1.315 | 0.000 | 0.000 | +1.315 | +1.291 | +0.305 | +1.314 | +0.891 | 0.000, 0.000 | 1/4 | 0.44 |
| 0.8 | 1.0 | 0.5 | 3 | 0.883 | 0.000 | 0.000 | +0.883 | +0.868 | +0.256 | +0.883 | +0.579 | 0.000, 0.000 | 1/4 | 0.52 |
| 0.8 | 1.0 | 1.0 | 3 | 0.217 | 0.000 | 0.000 | +0.217 | +0.211 | -0.010 | +0.217 | +0.201 | 0.000, 0.000 | 2/5 | 0.51 |
| 0.95 | 0.0 | 0.0 | 3 | 1.075 | 0.000 | 0.000 | +1.075 | +0.923 | +0.055 | +1.067 | +0.176 | 0.001, 0.001 | 2/5 | 0.56 |
| 0.95 | 0.0 | 0.5 | 3 | 1.127 | 0.000 | 0.000 | +1.126 | +0.961 | +0.054 | +1.121 | +0.488 | 0.001, 0.000 | 2/5 | 0.59 |
| 0.95 | 0.0 | 1.0 | 3 | 1.752 | 0.000 | 0.000 | +1.751 | +1.559 | +0.054 | +1.744 | +0.694 | 0.000, 0.001 | 2/4 | 0.47 |
| 0.95 | 1.0 | 0.0 | 3 | 2.107 | 0.000 | 0.000 | +2.106 | +1.818 | +0.097 | +2.100 | +0.137 | 0.001, 0.001 | 2/4 | 0.43 |
| 0.95 | 1.0 | 0.5 | 3 | 1.084 | 0.000 | 0.000 | +1.084 | +0.956 | +0.099 | +1.079 | +0.159 | 0.000, 0.001 | 2/4 | 0.51 |
| 0.95 | 1.0 | 1.0 | 3 | 0.098 | 0.000 | 0.000 | +0.098 | +0.093 | -0.007 | +0.098 | +0.093 | 0.000, 0.000 | 3/5 | 0.54 |
| 1.0 | 0.0 | 0.0 | 3 | 1.142 | 0.000 | 0.565 | +0.047 | +0.001 | +0.004 | -0.552 | -0.490 | 0.647, 1.062 | 19/48 | 0.67 |
| 1.0 | 0.0 | 0.5 | 3 | 1.109 | 0.000 | 0.396 | +0.037 | +0.002 | +0.002 | +nan | -0.170 | 0.546, 0.706 | 16/45 | 0.69 |
| 1.0 | 0.0 | 1.0 | 3 | 1.893 | 0.000 | 0.444 | +0.043 | +0.006 | +0.004 | +nan | -1.238 | 0.174, 1.483 | 16/45 | 0.51 |
| 1.0 | 1.0 | 0.0 | 3 | 2.435 | 0.000 | 0.767 | +0.056 | +0.009 | +0.011 | -0.536 | -0.104 | 0.558, 2.056 | 17/47 | 0.42 |
| 1.0 | 1.0 | 0.5 | 3 | 1.094 | 0.000 | 0.488 | +0.038 | +0.000 | +0.003 | -0.176 | -0.049 | 0.590, 0.773 | 17/48 | 0.48 |
| 1.0 | 1.0 | 1.0 | 3 | 0.000 | 0.000 | -0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | 0.000, 0.000 | 19/48 | 64842.42 |

### grid-b

| ρ_in | ρ_f | ρ_r | n | forget plain | B plain | forget joint | gain func | gain ewc_full | gain ewc_diag | gain gpm | gain gpm_l1 | best gpm (F, B) | dirs 50/80 | Q/true |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.98 | 0.0 | 0.0 | 3 | 1.126 | 0.000 | 0.000 | +1.123 | +0.727 | +0.029 | +1.026 | +0.167 | 0.001, 0.014 | 2/5 | 0.58 |
| 0.98 | 0.0 | 0.5 | 3 | 1.144 | 0.000 | 0.000 | +1.141 | +0.761 | +0.012 | +1.049 | +0.284 | 0.001, 0.008 | 2/5 | 0.57 |
| 0.98 | 0.0 | 1.0 | 3 | 1.844 | 0.000 | 0.000 | +1.841 | +1.193 | -0.008 | +1.764 | +0.944 | 0.002, 0.004 | 2/4 | 0.50 |
| 0.98 | 1.0 | 0.0 | 3 | 2.295 | 0.000 | 0.000 | +2.294 | +1.483 | +0.040 | +2.236 | +0.263 | 0.003, 0.008 | 2/3 | 0.42 |
| 0.98 | 1.0 | 0.5 | 3 | 1.098 | 0.000 | 0.000 | +1.097 | +0.768 | +0.033 | +1.071 | +0.154 | 0.003, 0.002 | 2/4 | 0.48 |
| 0.98 | 1.0 | 1.0 | 3 | 0.047 | 0.000 | -0.000 | +0.047 | +0.043 | -0.001 | +0.047 | +0.043 | 0.000, 0.000 | 2/5 | 0.51 |
| 0.99 | 0.0 | 0.0 | 3 | 1.137 | 0.000 | 0.001 | +1.131 | +0.530 | +0.016 | +0.888 | +0.156 | 0.002, 0.052 | 2/5 | 0.61 |
| 0.99 | 0.0 | 0.5 | 3 | 1.147 | 0.000 | 0.001 | +1.139 | +0.536 | +0.005 | +0.884 | +0.179 | 0.002, 0.033 | 2/4 | 0.62 |
| 0.99 | 0.0 | 1.0 | 3 | 1.878 | 0.000 | 0.000 | +1.870 | +0.870 | -0.011 | +1.513 | +0.801 | 0.004, 0.027 | 2/4 | 0.53 |
| 0.99 | 1.0 | 0.0 | 3 | 2.363 | 0.000 | 0.001 | +2.361 | +1.047 | +0.018 | +2.091 | +0.278 | 0.013, 0.065 | 2/3 | 0.43 |
| 0.99 | 1.0 | 0.5 | 3 | 1.097 | 0.000 | 0.000 | +1.096 | +0.535 | +0.010 | +0.959 | +0.143 | 0.001, 0.013 | 2/4 | 0.46 |
| 0.99 | 1.0 | 1.0 | 3 | 0.025 | 0.000 | 0.000 | +0.025 | +0.022 | -0.000 | +0.024 | +0.021 | 0.000, 0.000 | 2/5 | 0.49 |
| 0.995 | 0.0 | 0.0 | 3 | 1.142 | 0.000 | 0.002 | +1.126 | +0.348 | +0.008 | +0.704 | +0.138 | 0.003, 0.175 | 2/5 | 0.61 |
| 0.995 | 0.0 | 0.5 | 3 | 1.140 | 0.000 | 0.002 | +1.125 | +0.332 | +0.002 | +0.729 | +0.044 | 0.003, 0.080 | 2/5 | 0.63 |
| 0.995 | 0.0 | 1.0 | 3 | 1.891 | 0.000 | 0.001 | +1.876 | +0.517 | -0.015 | +1.469 | +0.254 | 0.008, 0.268 | 2/5 | 0.50 |
| 0.995 | 1.0 | 0.0 | 3 | 2.399 | 0.000 | 0.002 | +2.392 | +0.662 | +0.012 | +1.693 | +0.203 | 0.108, 0.176 | 2/3 | 0.43 |
| 0.995 | 1.0 | 0.5 | 3 | 1.099 | 0.000 | 0.000 | +1.095 | +0.351 | +0.004 | +0.774 | +0.155 | 0.044, 0.052 | 2/4 | 0.45 |
| 0.995 | 1.0 | 1.0 | 3 | 0.013 | 0.000 | 0.000 | +0.013 | +0.011 | +0.000 | +0.009 | +0.006 | 0.003, 0.000 | 2/5 | 0.47 |
| 0.999 | 0.0 | 0.0 | 3 | 1.144 | 0.000 | 0.007 | +1.105 | +0.107 | +0.003 | +0.110 | +0.055 | 0.543, 0.623 | 3/5 | 0.65 |
| 0.999 | 0.0 | 0.5 | 3 | 1.125 | 0.000 | 0.006 | +1.086 | +0.089 | -0.001 | -0.154 | -0.942 | 0.002, 0.903 | 2/4 | 0.67 |
| 0.999 | 0.0 | 1.0 | 3 | 1.900 | 0.000 | 0.005 | +1.853 | +0.125 | -0.002 | +nan | -0.814 | 0.935, 0.930 | 2/4 | 0.52 |
| 0.999 | 1.0 | 0.0 | 3 | 2.428 | 0.000 | 0.007 | +2.407 | +0.183 | +0.008 | +0.145 | -0.374 | 0.377, 1.424 | 1/3 | 0.42 |
| 0.999 | 1.0 | 0.5 | 3 | 1.099 | 0.000 | 0.002 | +1.087 | +0.099 | +0.002 | +0.062 | +0.205 | 0.618, 0.669 | 1/3 | 0.47 |
| 0.999 | 1.0 | 1.0 | 3 | 0.003 | 0.000 | 0.000 | +0.003 | +0.002 | -0.000 | +nan | -0.002 | 0.140, 0.107 | 2/5 | 0.48 |

### grid-c (σ_in = 0.3)

| ρ_in | ρ_f | ρ_r | n | forget plain | B plain | forget joint | gain func | gain ewc_full | gain ewc_diag | gain gpm | gain gpm_l1 | best gpm (F, B) | dirs 50/80 | Q/true |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.0 | 0.0 | 0.0 | 3 | 0.988 | 0.096 | 0.029 | +0.615 | +0.150 | +0.162 | +nan | -0.635 | 0.266, 0.385 | 14/167 | 0.46 |
| 0.0 | 0.0 | 0.5 | 3 | 0.970 | 0.094 | 0.023 | +0.545 | +0.068 | +0.058 | +nan | -0.692 | 0.200, 0.378 | 4/134 | 0.42 |
| 0.0 | 0.0 | 1.0 | 3 | 1.027 | 0.094 | 0.027 | +0.658 | +0.222 | +0.149 | -0.073 | -0.735 | 0.250, 0.302 | 16/205 | 0.26 |
| 0.0 | 1.0 | 0.0 | 3 | 0.984 | 0.092 | 0.023 | +0.550 | +0.119 | -0.024 | -0.058 | -0.711 | 0.232, 0.308 | 5/158 | 0.44 |
| 0.0 | 1.0 | 0.5 | 3 | 1.002 | 0.095 | 0.026 | +0.544 | +0.112 | +0.031 | +nan | -0.845 | 0.324, 0.362 | 8/158 | 0.41 |
| 0.0 | 1.0 | 1.0 | 3 | 1.039 | 0.095 | 0.025 | +0.619 | +0.194 | +0.113 | +nan | -0.743 | 0.286, 0.337 | 11/188 | 0.27 |
| 0.5 | 0.0 | 0.0 | 3 | 1.016 | 0.093 | 0.035 | +0.604 | +0.121 | +0.099 | +nan | -0.529 | 0.375, 0.470 | 30/203 | 0.53 |
| 0.5 | 0.0 | 0.5 | 3 | 0.989 | 0.092 | 0.033 | +0.600 | +0.133 | +0.148 | +nan | -0.476 | 0.281, 0.421 | 24/195 | 0.42 |
| 0.5 | 0.0 | 1.0 | 3 | 1.224 | 0.090 | 0.039 | +0.779 | +0.271 | +0.188 | -0.199 | -0.785 | 0.434, 0.449 | 29/208 | 0.31 |
| 0.5 | 1.0 | 0.0 | 3 | 1.351 | 0.092 | 0.045 | +0.853 | +0.250 | +0.185 | -0.272 | -0.947 | 0.515, 0.428 | 23/194 | 0.47 |
| 0.5 | 1.0 | 0.5 | 3 | 1.130 | 0.092 | 0.035 | +0.709 | +0.173 | +0.167 | +nan | -0.672 | 0.345, 0.515 | 26/200 | 0.46 |
| 0.5 | 1.0 | 1.0 | 3 | 0.798 | 0.094 | 0.025 | +0.452 | +0.131 | +0.065 | +nan | -0.188 | 0.339, 0.361 | 47/244 | 0.32 |
| 0.8 | 0.0 | 0.0 | 3 | 1.024 | 0.092 | 0.080 | +0.574 | +0.067 | +0.106 | +nan | -0.576 | 0.358, 0.841 | 59/255 | 0.60 |
| 0.8 | 0.0 | 0.5 | 3 | 1.047 | 0.091 | 0.063 | +0.579 | +0.047 | +0.099 | +nan | -0.420 | 0.434, 0.595 | 57/251 | 0.49 |
| 0.8 | 0.0 | 1.0 | 3 | 1.467 | 0.089 | 0.083 | +0.831 | +0.072 | +0.137 | +nan | -0.848 | 0.595, 0.691 | 57/253 | 0.39 |
| 0.8 | 1.0 | 0.0 | 3 | 1.827 | 0.092 | 0.121 | +1.059 | +0.098 | +0.149 | +nan | -0.963 | 0.517, 1.205 | 44/230 | 0.55 |
| 0.8 | 1.0 | 0.5 | 3 | 1.151 | 0.090 | 0.068 | +0.635 | +0.042 | +0.107 | +nan | -0.548 | 0.454, 0.634 | 50/237 | 0.48 |
| 0.8 | 1.0 | 1.0 | 3 | 0.371 | 0.091 | 0.022 | +0.174 | +0.041 | -0.012 | +nan | +nan | 0.041, 0.397 | 87/308 | 0.35 |
| 0.95 | 0.0 | 0.0 | 3 | 1.031 | 0.091 | 0.215 | +0.366 | +0.003 | +0.031 | +nan | -0.487 | 0.287, 1.426 | 104/345 | 0.69 |
| 0.95 | 0.0 | 0.5 | 3 | 1.057 | 0.092 | 0.157 | +0.362 | +0.026 | +0.034 | +nan | -0.290 | 0.171, 1.234 | 109/339 | 0.52 |
| 0.95 | 0.0 | 1.0 | 3 | 1.619 | 0.089 | 0.196 | +0.527 | +0.008 | +0.029 | +nan | -1.250 | 0.480, 1.181 | 109/351 | 0.42 |
| 0.95 | 1.0 | 0.0 | 3 | 2.113 | 0.093 | 0.366 | +0.720 | +0.018 | +0.042 | +nan | -0.840 | 0.419, 2.511 | 102/341 | 0.57 |
| 0.95 | 1.0 | 0.5 | 3 | 1.082 | 0.090 | 0.169 | +0.357 | +0.008 | +0.017 | +nan | -0.420 | 0.408, 0.979 | 107/340 | 0.53 |
| 0.95 | 1.0 | 1.0 | 3 | 0.105 | 0.090 | 0.015 | +0.023 | -0.002 | -0.003 | +nan | +nan | -0.000, 0.194 | 133/375 | 0.44 |
| 0.99 | 0.0 | 0.0 | 3 | 1.042 | 0.091 | 0.421 | +0.149 | -0.002 | +0.010 | +nan | -0.419 | 0.329, 1.642 | 145/396 | 0.72 |
| 0.99 | 0.0 | 0.5 | 3 | 1.042 | 0.092 | 0.278 | +0.143 | +0.022 | +0.024 | +nan | -0.238 | 0.101, 1.367 | 141/385 | 0.55 |
| 0.99 | 0.0 | 1.0 | 3 | 1.676 | 0.090 | 0.336 | +0.186 | +0.002 | +0.020 | +nan | +nan | 0.232, 1.381 | 136/383 | 0.43 |
| 0.99 | 1.0 | 0.0 | 3 | 2.195 | 0.091 | 0.596 | +0.218 | +0.011 | +0.006 | +nan | -0.804 | 0.636, 2.732 | 135/392 | 0.58 |
| 0.99 | 1.0 | 0.5 | 3 | 1.032 | 0.090 | 0.313 | +0.121 | +0.016 | -0.003 | +nan | -0.403 | 0.206, 1.216 | 135/389 | 0.50 |
| 0.99 | 1.0 | 1.0 | 3 | 0.022 | 0.089 | 0.004 | +0.005 | +0.003 | -0.005 | +nan | +nan | 0.000, 0.112 | 145/396 | 0.56 |

The Q/true of 64842 in cell (1, 1, 1) of grid a divides by a forgetting of ~0 (identical tasks) and means nothing.
