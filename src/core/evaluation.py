"""Greedy evaluation on the two tasks, the way the essay's numbers were produced (budget of 2048 new tokens)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

from . import data, hub

BUDGET = 2048


def _generate_vllm_here(path: str, prompts: List[str], budget: int, subfolder: Optional[str]) -> List[str]:
    from vllm import LLM, SamplingParams

    if subfolder:  # vLLM wants a folder, so fetch the subfolder first
        path = str(hub.download(subfolder, path))
    llm = LLM(model=path, dtype="bfloat16", max_model_len=4096 if budget <= 2048 else budget + 2048,
              gpu_memory_utilization=0.6)
    tokenizer = llm.get_tokenizer()
    params = SamplingParams(temperature=0.0, max_tokens=budget, stop_token_ids=[tokenizer.eos_token_id])
    outputs = llm.generate(prompts, params)
    return [o.outputs[0].text for o in outputs]


def _generate_vllm(path: str, prompts: List[str], budget: int, subfolder: Optional[str]) -> List[str]:
    """vLLM in a process of its own: an engine does not give its memory back when deleted, so in one
    process a second evaluation, or one after SDFT training, would find too little free memory"""
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as pool:
        return pool.submit(_generate_vllm_here, path, prompts, budget, subfolder).result()


def _generate_hf(path: str, prompts: List[str], budget: int, subfolder: Optional[str], batch: int = 16) -> List[str]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    kwargs = {"subfolder": subfolder} if subfolder else {}
    tokenizer = AutoTokenizer.from_pretrained(path, padding_side="left", **kwargs)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, **kwargs).cuda().eval()
    out = []
    for i in range(0, len(prompts), batch):
        enc = tokenizer(prompts[i:i + batch], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=budget, do_sample=False)
        out += tokenizer.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return out


def evaluate(key_or_path: str, task: str, budget: int = BUDGET, use_vllm: Optional[bool] = None,
             output: Optional[str | Path] = None, limit: Optional[int] = None) -> Dict:
    """Accuracy of one checkpoint on one task; `key_or_path` is a checkpoint key ("sft-science") or a folder"""
    from .training import _has_vllm

    if key_or_path in hub.CHECKPOINTS or key_or_path.endswith("-teacher"):
        ckpt = hub.checkpoint(key_or_path)
    else:
        ckpt = hub.checkpoint("local", key_or_path)
    tokenizer = hub.load_tokenizer("local", ckpt.repo) if not ckpt.subfolder else hub.load_tokenizer(key_or_path)
    items = data.eval_items(task)[:limit]
    prompts = [tokenizer.apply_chat_template(it["messages"], tokenize=False, add_generation_prompt=True)
               for it in items]
    use_vllm = _has_vllm() if use_vllm is None else use_vllm
    generate = _generate_vllm if use_vllm else _generate_hf
    responses = generate(ckpt.repo, prompts, budget, ckpt.subfolder)
    rows = []
    for item, prompt, response in zip(items, prompts, responses):
        row = {"prompt": prompt, "response": response, "correct": bool(data.score(task, response, item["answer"]))}
        row.update({k: item[k] for k in ("api", "origin") if k in item})
        rows.append(row)
    result = {"checkpoint": key_or_path, "task": task, "accuracy": sum(r["correct"] for r in rows) / len(rows),
              "n": len(rows), "rows": rows}
    if output:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        Path(output).write_text(json.dumps(rows, indent=1))
    return result
