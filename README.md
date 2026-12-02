# Catastrophic forgetting from a mechanistic point of view

Code for the essay in [`essay/`](essay/): Qwen3-0.6B is fine-tuned on tool use and then on science, with SFT and
with self distill learning (SDFT), and a joint crosscoder over the five checkpoints shows that the forgetting comes
with the rotation of the latents both tasks share.

Models, the crosscoder and the data live in one Hugging Face repo,
[`lgmc/mechanistic-analysis-of-forgetting`](https://huggingface.co/lgmc/mechanistic-analysis-of-forgetting):

| Folder | What |
|---|---|
| `sft/tooluse`, `sft/science` | SFT after each stage (tool use, then science) |
| `sdft/tooluse`, `sdft/science` | SDFT after each stage, each with its EMA `teacher/` |
| `crosscoders/joint-layer22` | the joint BatchTopK crosscoder over the five checkpoints |
| `crosscoders/deprecated-joint-layer22-randomsplit` | deprecated: an earlier crosscoder over fine-tunes with a random tool use split (not in the repo), kept for its `latents/`: 2,044 delphi labels, the latent report and the autointerp cache |
| `data/` | the tool use API split, the science split, and every checkpoint's saved eval answers |

The base model is `Qwen/Qwen3-0.6B`.

## Setup

```bash
uv sync                 # analysis and SFT
uv sync --extra vllm    # + vLLM, for SDFT training and fast evaluation
uv sync --extra autointerp   # + delphi (and vLLM), for labelling latents
```

Then open the notebooks with the `.venv` kernel.

## Layout

```
src/core/        the code; the notebooks only import it
  hub.py           where every artifact lives on the Hub, loading and uploading
  data.py          the two tasks, the prompts of each method, the scoring rules
  training.py      SFT and SDFT with the essay's hyperparameters, and the two-stage sequence
  sdft/            the authors' SDFT trainer, vendored unchanged
  evaluation.py    greedy evaluation (budget of 2048 new tokens)
  crosscoder.py    the joint BatchTopK crosscoder
  activations.py   the residual stream of several models on the same text
  joint.py         training the crosscoder
  rotation.py      chapter 2: cross-task latents, bent shares, rotating back, Procrustes
  latents.py       the latents made readable: autointerp cache, logit lens per model, report, label table, cards
  autointerp.py    naming the target latents with delphi (needs the autointerp extra)
src/notebooks/
  datasets.ipynb                       the data, what each method sees, the accuracy of the five checkpoints
  sft.train.ipynb                      one SFT stage
  sdl.train.ipynb                      one SDFT stage
  train.ipynb                          chapter 1 end to end: both methods, both stages, the accuracy table
  crosscoder.train.ipynb               training the joint crosscoder
  crosscoder.rotation_analysis.ipynb   chapter 2's analyses
  crosscoder.label_latents.ipynb       labelling a crosscoder's latents with delphi, and uploading the labels
  crosscoder.latent_labels.ipynb       the labels: score quality, verdicts per fine-tune, search, cards
```

Every training notebook has a `SMOKE` flag (on by default) that runs a few steps to check the pipeline.

## Where the code comes from

- The SDFT trainer is the official code of *Self-Distillation Enables Continual Learning* (Shenfeld et al., 2026),
  <https://github.com/Continual-Intelligence/Self-Distillation>, a fork of TRL 0.24's GRPO trainer, vendored in
  `src/core/sdft/` as it was run for the essay. That is why `trl`, `transformers` and `vllm` are pinned.
- The crosscoder and the rotation analyses are ported from the study's own research code.
- Latents are labelled with [delphi](https://github.com/EleutherAI/delphi) (EleutherAI), with Qwen3.8-27B as
  explainer and scorer.
