"""Naming the crosscoder's target latents with delphi (EleutherAI), and saying what each model's decoder writes.

Two readings per latent, because a crosscoder latent has one encoder and five decoders:

- **What it reads.** Delphi's default explainer over the latent's activating contexts from the cache
  (`latents.build`), scored with detection and fuzzing as balanced accuracy (0.5 is chance). The activation
  is joint, so this reading is the same for every model.
- **What each model writes.** The per-model logit lens from the report, handed with the reading to the same
  model, which says in a line what the base's decoder writes and whether each fine-tune left it unchanged,
  weakened it, replaced it, or turned it into noise. This is the half the bent cosine is about.

Explainer and scorer are any OpenAI-compatible chat endpoint (`Gateway`); the labels in the repo were made
with Qwen3.8-27B behind a LiteLLM gateway. Resumable: every finished latent is one line of `labels.jsonl`
and a rerun skips those.

Needs the `autointerp` extra (`uv sync --extra autointerp`): delphi imports vLLM at import time.
Ported from the study's code (model-diffing `autointerp/label_latents.py`).
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch
from delphi.clients import OpenRouter
from delphi.config import ConstructorConfig, SamplerConfig
from delphi.explainers import DefaultExplainer
from delphi.latents import LatentDataset
from delphi.scorers import DetectionScorer, FuzzingScorer

GATEWAY = os.environ.get("AUTOINTERP_URL", "http://localhost:30086/v1/chat/completions")
MODEL = os.environ.get("AUTOINTERP_MODEL", "qwen3.8-27b")
# The held-out sets are small (tens of thousands of rows), so delphi's default of 200 would drop most latents.
MIN_EXAMPLES = 40
LENS_SHOWN = 10
UNPARSED = "Explanation could not be parsed."

CHANGE_PROMPT = """A crosscoder was trained jointly on the residual stream of a base language model and four \
fine-tunes of it. Each latent fires on the same tokens in every model, but each model has its own decoder \
direction, i.e. its own idea of what the latent writes.

This latent fires on: {reading}

What each model's decoder direction promotes and suppresses, read through that model's unembedding \
(cosine to the base's direction in brackets):
{lens}

In one short line each, say what the base's version writes, and for every fine-tune whether that is \
unchanged, weakened, or replaced by something else (and by what). Logit-lens lists of a direction that \
no longer means anything look like unrelated multilingual fragments; say "noise" for those.
Answer with JSON only: {{{keys}}}"""


class Gateway(OpenRouter):
    """Delphi's OpenRouter client pointed at any OpenAI-compatible endpoint, Qwen's thinking off, errors raised"""

    async def generate(self, prompt, max_retries: int = 4, **kwargs):
        kwargs.pop("schema", None)
        data = {"model": self.model, "messages": prompt, "max_tokens": kwargs.pop("max_tokens", self.max_tokens),
                "temperature": kwargs.pop("temperature", self.temperature),
                "chat_template_kwargs": {"enable_thinking": False}}
        for attempt in range(max_retries):
            try:
                response = await self.client.post(url=self.url, json=data, headers=self.headers, timeout=600)
                response.raise_for_status()
                return self.postprocess(response)
            except Exception:
                if attempt == max_retries - 1:
                    raise
                await asyncio.sleep(2 ** attempt)


def client(model: str = MODEL, url: str = GATEWAY, api_key: Optional[str] = None, max_tokens: int = 1000,
           temperature: float = 0.0) -> Gateway:
    """The explainer/scorer client; the key defaults to `$AUTOINTERP_API_KEY`, then `$LITELLM_API_KEY`"""
    api_key = api_key or os.environ.get("AUTOINTERP_API_KEY") or os.environ["LITELLM_API_KEY"]
    return Gateway(model, api_key=api_key, base_url=url, max_tokens=max_tokens, temperature=temperature)


class Explainer(DefaultExplainer):
    """Delphi's default explainer with its answer format restated last

    Many science contexts are multiple-choice questions, and with them last in the prompt the model answered
    the question ("<answer>A</answer>") instead of describing the latent, for a quarter of a first sample.
    """

    def _build_prompt(self, examples):
        messages = super()._build_prompt(examples)
        messages[-1]["content"] += ("\n\nDo not answer or continue any of the texts above. Describe the latent, "
                                    "and end with a line of the form [EXPLANATION]: <your explanation>")
        return messages


def balanced(output) -> Dict[str, float]:
    """Detection/fuzzing as balanced accuracy over the samples the scorer could parse (0.5 is chance)"""
    rows = [s for s in output.score if s.prediction is not None]
    on = [s.correct for s in rows if s.activating]
    off = [s.correct for s in rows if not s.activating]
    recall = sum(on) / len(on) if on else float("nan")
    specificity = sum(off) / len(off) if off else float("nan")
    return {"balanced": (recall + specificity) / 2, "recall": recall, "specificity": specificity,
            "parsed": len(rows), "shown": len(output.score)}


def lens_block(row: Dict[str, Any], models: Sequence[str]) -> str:
    lines = []
    for name in models:
        cosine = "" if name == models[0] else f" [{row['cosine_to_base'][name]:.2f}]"
        lens = row["lens"][name]
        lines.append(f"- {name}{cosine}: promotes {lens['promotes'][:LENS_SHOWN]!r}; "
                     f"suppresses {lens['suppresses'][:LENS_SHOWN // 2]!r}")
    return "\n".join(lines)


def parse_json(text: str) -> Dict[str, Any]:
    found = re.search(r"\{.*\}", text, re.S)
    try:
        return json.loads(found.group(0)) if found else {"raw": text}
    except json.JSONDecodeError:
        return {"raw": text}


async def label(record, row: Dict[str, Any], models: Sequence[str], llm: Gateway, explainer: Explainer,
                detection, fuzzing) -> Dict[str, Any]:
    """Both readings of one latent (a delphi record plus its report row)"""
    started = time.time()
    explained = await explainer(record)
    if explained.explanation == UNPARSED:
        # A fresh explainer, not the shared one at another temperature: the latents run concurrently.
        explained = await Explainer(llm, threshold=explainer.threshold, temperature=0.7)(record)
    record.explanation = explained.explanation
    scores = {}
    for name, scorer in (("detection", detection), ("fuzzing", fuzzing)):
        try:
            scores[name] = balanced(await scorer(record))
        except Exception as error:
            scores[name] = {"error": repr(error)}
    prompt = CHANGE_PROMPT.format(reading=explained.explanation, lens=lens_block(row, models),
                                  keys=", ".join(f'"{name}": "..."' for name in models))
    change = await llm.generate([{"role": "user", "content": prompt}], max_tokens=600)
    return {"latent": row["latent"], "text": row["text"], "cosine_to_base": row["cosine_to_base"],
            "reads": explained.explanation, "scores": scores, "writes": parse_json(change.text),
            "examples": len(record.examples), "seconds": round(time.time() - started, 1)}


async def label_latents(folder: str | Path, llm: Gateway, latents: Optional[Sequence[int]] = None,
                        limit: int = 0, concurrency: int = 16) -> Path:
    """Label the report's targets (or `latents`) in `folder`, appending to `folder/labels.jsonl`; returns its path

    `folder` holds what `latents.build` wrote: `latents.json` and `cache/layers.<layer>/`. Latents with fewer
    than `MIN_EXAMPLES` activations in the cache are listed in `labels-skipped.json`.
    """
    folder = Path(folder)
    out, skipped_path = folder / "labels.jsonl", folder / "labels-skipped.json"
    report = json.loads((folder / "latents.json").read_text())
    models = report["models"]
    rows = {row["latent"]: row for row in report["latents"] if row["target"]}
    wanted = list(latents) if latents is not None else sorted(rows)
    done = {json.loads(line)["latent"] for line in out.read_text().splitlines() if line.strip()} if out.exists() \
        else set()
    todo = [latent for latent in wanted if latent not in done][: limit or None]
    print(f"{len(rows)} targets, {len(done)} already labelled, {len(todo)} to go", flush=True)
    if not todo:
        return out

    cache = folder / "cache"
    explainer = Explainer(llm, threshold=0.3)
    detection = DetectionScorer(llm, n_examples_shown=5)
    fuzzing = FuzzingScorer(llm, n_examples_shown=5)
    modules = [p.name for p in cache.iterdir() if p.is_dir()]
    dataset = LatentDataset(cache, SamplerConfig(n_examples_train=30, n_examples_test=20, n_quantiles=10),
                            ConstructorConfig(min_examples=MIN_EXAMPLES, n_non_activating=20, example_ctx_len=32),
                            modules=modules, latents={m: torch.tensor(todo) for m in modules})
    records = [record async for record in dataset]
    skipped = set(todo) - {record.latent.latent_index for record in records}
    print(f"{len(records)} with at least {MIN_EXAMPLES} examples, {len(skipped)} skipped as too rare", flush=True)

    gate = asyncio.Semaphore(concurrency)
    finished, started = 0, time.time()

    async def one(record):
        nonlocal finished
        async with gate:
            try:
                result = await label(record, rows[record.latent.latent_index], models, llm, explainer, detection,
                                     fuzzing)
            except Exception as error:
                print(f"latent {record.latent.latent_index} failed: {error!r}", flush=True)
                return
        with out.open("a") as handle:
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
        finished += 1
        if finished % 25 == 0 or finished == len(records):
            rate = (time.time() - started) / finished
            print(f"{finished}/{len(records)}  {rate:.1f}s/latent  eta {rate * (len(records) - finished) / 60:.0f} min",
                  flush=True)

    await asyncio.gather(*(one(record) for record in records))
    before = set(json.loads(skipped_path.read_text())) if skipped_path.exists() else set()
    skipped_path.write_text(json.dumps(sorted(skipped | before)))
    return out
