# Where would GPM have room? Input overlap of tool use and science in Qwen3-0.6B (2026-12-05)

Code: `src/experiments/input_overlap.py` (definitions and predictions in its docstring, committed before running in
35d4bfc). Output (gitignored): `artifacts/input-overlap/sft-tooluse/summary.json`, log
`artifacts/input-overlap-sft-tooluse.log`. Checkpoint θ_A = sft-tooluse, bf16 on the GB10, 1200 demonstrations per
set: 830k tokens in A and A2 (two halves of tool use), 737k in B (science), 59k in W (WikiText test). 13 min of
forward passes, 20 min of eigendecompositions.

For each block and each linear input (`attn_in` = q/k/v_proj, `o_in`, `mlp_in` = gate/up_proj, `down_in`), with
M_A(ε) GPM's energy-ε basis of tool use's inputs: β_S = share of set S's input energy inside M_A; excess_B =
β_A2 − β_B, the energy science keeps outside tool use's span beyond what more tool use also keeps there.

## Result (ε = 0.99, raw second moments, medians over the 28 layers)

| input | k_A (share of width) | β_A2 | β_B | β_W | excess_B | range over layers |
|---|---|---|---|---|---|---|
| attn_in | 0.69 | 0.990 | 0.942 | 0.948 | 0.048 | 0.029–0.059 |
| o_in | 0.66 | 0.989 | 0.939 | 0.930 | 0.050 | 0.026–0.072 |
| mlp_in | 0.77 | 0.990 | 0.938 | 0.945 | 0.052 | 0.032–0.065 |
| down_in | 0.72 | 0.989 | 0.883 | 0.908 | 0.106 | 0.040–0.210 |

- At ε = 0.9 the median excess is 0.16–0.29; at ε = 0.999, 0.006–0.016. Centering changes little (0.040–0.105 at 0.99).
- `down_in` layers with the most excess: 20 (0.21), 4 (0.18), 6 (0.17), 22 and 23 (0.16).
- Science is as foreign to tool use's span as WikiText: β_B ≈ β_W everywhere.

## Predictions

| # | Prediction | Verdict |
|---|---|---|
| P1 | raw β_B(0.99) ≥ 0.98 at most sites | **Refuted**: medians 0.88–0.94 |
| P2 | excess_B(0.99) < 0.01 (the noisy-toy signature) | **Refuted**: 0.04–0.05, and 0.10 in down_in |
| P3 | centering lowers β_B but it stays ≥ 0.9 | **Half**: centering barely moves it; down_in stays at 0.88 |
| P4 | if any input has room, it is down_in | **Holds**: twice the excess of the others |

## Placing the LLM on the toy's map

- **By rank it looks like the noisy toy**: the ε = 0.99 basis takes 66–77% of the width (toy: 0.10 clean, 0.98 with
  σ_in = 0.3). GPM would freeze most directions.
- **By excess it looks like the clean toy at ρ_in ≈ 0.975**: 1 − ρ_in² = 0.05, where GPM still gained (+1.43 at
  ρ_in = 0.98).

## What it decides

The rule written before running: if P1–P3 hold, GPM in the LLM is the noisy-toy regime and not worth running. P1 and
P2 fail, so **GPM is not ruled out**. The excess is energy, not necessarily the signal science needs, and the high
rank leaves little room. Next: run GPM in the LLM, starting with `down_proj` in the layers with the most excess, and
compare it with the interpolation line as in the toy. One checkpoint and one data seed.

The math behind these measures is in the course `m/courses/geometria-del-olvido/` (chapter 7).

## Follow-up: GPM on down_proj (2026-12-05)

Run in `m/projects/python/model-diffing/self-distillation` and written up in
`m/proposals/sdft-model-diffing/12-gpm-down-proj.md`. The setup is GPM on all 28 `down_proj`s in the science stage
(warmup30 recipe), with energy bases ε 0.9/0.99/0.999 of tool use's inputs. After fixing a bf16 rounding leak in the
projection:

- Freezing 93% of each `down_proj`'s input directions costs no science (59.8% vs 60.0%). The room the excess
  measure showed is real.
- No ε leaves warmup30's interpolation line beyond noise (−1.9 to +0.9 tool-use points).
- Room to learn is not protection from forgetting. The damage goes through the rest of the block, as with the toy's
  `gpm_l1`.

**Update (2026-12-06):** `m/proposals/sdft-model-diffing/13-gpm-completo.md` covers full GPM, with all seven linears of
every block protected, the norms and embedding frozen, and position 0 (the attention sink) given its own basis.
- At ε = 0.9 it keeps tool use at 44.4% (−0.5) with 54.8% science.
- That is +3.4 over the interpolation line at equal science, and it replicates on seed 43 (+2.8; paired p ≤ 0.003).
- The room the excess measure found is enough for science once every input of the block is covered.
