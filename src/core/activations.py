"""What the crosscoder reads: the residual stream of several models at one layer, on the same text, side by side.

- `stream_at`: the residual stream after one block, stopping the forward pass there.
- `training_stream`: fixed-length packed chunks, alternating WikiText-103 train and the two tasks' demonstrations.
- `fill`: a shuffled buffer of rows [rows, models, width] from that stream, position 0 dropped (its norm is the
  attention sink's and would dominate the loss).
- `held_out`: rows per text set the crosscoder never trained on: WikiText test passages, and the base model's
  own eval answers on each task (answer positions only), the same characters for every model.
"""

from __future__ import annotations

import random
from typing import Dict, Iterator, List, Sequence, Tuple

import torch

from . import data


class _Stop(Exception):
    pass


def stream_at(model, ids: torch.Tensor, layer: int) -> torch.Tensor:
    """The residual stream after block `layer` for ids [rows, positions] -> [rows, positions, width]"""
    seen = {}

    def keep(_module, _inputs, out):
        seen["h"] = (out[0] if isinstance(out, tuple) else out).detach()
        raise _Stop

    handle = model.model.layers[layer].register_forward_hook(keep)
    try:
        with torch.no_grad():
            model(input_ids=ids)
    except _Stop:
        pass
    finally:
        handle.remove()
    return seen["h"]


def add_after(model, layer: int, delta: torch.Tensor):
    """A hook adding `delta` [positions, width] to block `layer`'s output; returns the handle (remove it after)"""

    def hook(_module, _inputs, out):
        if isinstance(out, tuple):
            return (out[0] + delta.to(out[0].dtype),) + out[1:]
        return out + delta.to(out.dtype)

    return model.model.layers[layer].register_forward_hook(hook)


def training_stream(tokenizer, chunk: int = 1024, seed: int = 0) -> Iterator[List[int]]:
    """Fixed-length chunks, alternating WikiText-103 train and the demonstrations, each reshuffled per pass"""
    from datasets import load_dataset

    prose = [r for r in load_dataset("wikitext", "wikitext-103-raw-v1", split="train")["text"] if len(r) > 200]
    chat = data.training_texts("tooluse", tokenizer) + data.training_texts("science", tokenizer)
    generator = random.Random(seed)
    eos = tokenizer.eos_token_id

    def packed(texts: List[str]) -> Iterator[List[int]]:
        buffer: List[int] = []
        while True:
            order = list(range(len(texts)))
            generator.shuffle(order)
            for index in order:
                buffer.extend(tokenizer(texts[index], add_special_tokens=False)["input_ids"] + [eos])
                while len(buffer) >= chunk:
                    yield buffer[:chunk]
                    buffer = buffer[chunk:]

    sources, turn = [packed(prose), packed(chat)], 0
    while True:
        yield next(sources[turn])
        turn = 1 - turn


def fill(models: Sequence, source: Iterator[List[int]], layer: int, rows: int, chunks_per_pass: int = 16,
         device: str = "cuda") -> torch.Tensor:
    """`rows` shuffled rows [rows, models, width] in bf16, written straight into a preallocated buffer"""
    order = torch.randperm(rows, device=device)
    inverse = torch.empty_like(order)
    inverse[order] = torch.arange(rows, device=device)
    buffer, have = None, 0
    while have < rows:
        ids = torch.tensor([next(source) for _ in range(chunks_per_pass)], device=device)
        stacked = torch.stack([stream_at(m, ids, layer)[:, 1:] for m in models], dim=2).flatten(0, 1)
        if buffer is None:
            buffer = torch.empty(rows, *stacked.shape[1:], dtype=torch.bfloat16, device=device)
        take = min(stacked.shape[0], rows - have)
        buffer[inverse[have: have + take]] = stacked[:take].to(torch.bfloat16)
        have += take
        del stacked
    return buffer


def batched_rows(models: Sequence, items: Sequence[Tuple[torch.Tensor, int]], layer: int, device: str = "cuda",
                 tokens: int = 2 ** 14) -> List[torch.Tensor]:
    """Rows [positions - start, models, width] for each (ids [1, positions], start), shortest first, right padded"""
    order = sorted(range(len(items)), key=lambda i: items[i][0].shape[1])
    out: List[torch.Tensor] = [torch.empty(0)] * len(items)

    def run(group: List[int]) -> None:
        ids = torch.zeros(len(group), items[group[-1]][0].shape[1], dtype=torch.long)
        for row, index in enumerate(group):
            ids[row, : items[index][0].shape[1]] = items[index][0][0]
        stacked = torch.stack([stream_at(m, ids.to(device), layer) for m in models], dim=2)
        for row, index in enumerate(group):
            sequence, start = items[index]
            out[index] = stacked[row, start: sequence.shape[1]].to(torch.bfloat16)

    group: List[int] = []
    for index in order:
        if group and (len(group) + 1) * items[index][0].shape[1] > tokens:
            run(group)
            group = []
        group.append(index)
    if group:
        run(group)
    return out


def held_out(models: Sequence, tokenizer, layer: int, text_source: str = "base", chunk: int = 1024,
             max_positions: int = 3072, device: str = "cuda") -> Dict[str, Dict]:
    """Rows per held-out set: {"wikitext", "tooluse", "science"} -> {"rows", "origin", "ids"}"""
    sequences: Dict[str, List[Tuple[torch.Tensor, int]]] = {"wikitext": []}
    for text in data.wikitext_passages(64):
        ids = tokenizer(text, return_tensors="pt", truncation=True, max_length=chunk)["input_ids"]
        sequences["wikitext"].append((ids, 1))
    for task in data.TASKS:
        sequences[task] = []
        for item in data.task_texts(text_source, task, tokenizer):
            prompt = tokenizer(item["prompt"], add_special_tokens=False)["input_ids"]
            answer = tokenizer(item["answer"], add_special_tokens=False)["input_ids"]
            ids = (prompt + answer)[:max_positions]
            if len(ids) - len(prompt) >= 2:
                sequences[task].append((torch.tensor([ids]), len(prompt)))
    sets = {}
    for name, items in sequences.items():
        origin = [(i, p) for i, (ids, start) in enumerate(items) for p in range(start, ids.shape[1])]
        sets[name] = {"rows": torch.cat(batched_rows(models, items, layer, device)), "origin": origin,
                      "ids": [ids for ids, _ in items]}
    return sets


def batches(rows: torch.Tensor, size: int) -> Iterator[torch.Tensor]:
    for begin in range(0, rows.shape[0], size):
        yield rows[begin: begin + size]
