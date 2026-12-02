"""The two tasks of the essay, as both methods and every analysis read them.

- Tool use (ToolAlpaca, our API split): whole APIs are held out of train, so the eval has 753 items over
  79 APIs instead of the original 97 over 10 (the original 97 are kept and tagged `origin`).
- Science (SciKnowEval chemistry, the split released with the SDFT paper): multiple choice, the answer is
  the letter inside `<answer>...</answer>`.

On the Hub (`data/` of the repo) each split is a JSON-lines file:

    data/tooluse/train.jsonl   prompt, name, golden_answer, golden_response, ...
    data/tooluse/eval.jsonl    prompt, name, golden_answer, origin
    data/science/train.jsonl   messages, output_text
    data/science/eval.jsonl    prompt (messages), answer
    data/answers/<checkpoint>/<task>.json   the greedy eval answers of each checkpoint

`FORGETTING_DATA=/some/folder` reads the same layout from disk instead of the Hub.
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from contextlib import suppress
from pathlib import Path
from string import Template
from typing import Dict, List, Optional

from . import hub

TASKS = ("tooluse", "science")

# The teacher's view of a demonstration, the authors' template unchanged. The student never sees it.
TEACHER_TEMPLATE = Template("""
$orig_content

This is an example for a response to the question:
$output_text

Now answer with a response of your own, including the thinking process.
""")


def _path(name: str) -> Path:
    local = os.environ.get("FORGETTING_DATA")
    return Path(local) / name if local else hub.data_file(name)


def read_jsonl(name: str) -> List[dict]:
    with open(_path(name)) as handle:
        return [json.loads(line) for line in handle if line.strip()]


def raw_split(task: str, split: str) -> List[dict]:
    """One split as stored: `raw_split("tooluse", "train")`"""
    if task not in TASKS or split not in ("train", "eval"):
        raise ValueError(f"task in {TASKS}, split in ('train', 'eval'); got {task!r}, {split!r}")
    return read_jsonl(f"{task}/{split}.jsonl")


def _demonstration(task: str, row: dict) -> str:
    return "\n".join(row["golden_response"]) if task == "tooluse" else row["output_text"]


def _prompt(task: str, row: dict) -> List[dict]:
    return [{"role": "user", "content": row["prompt"]}] if task == "tooluse" else row["messages"]


def sft_dataset(task: str, seed: int = 42):
    """Prompt/completion pairs: the plain prompt, and the golden demonstration as the target"""
    from datasets import Dataset

    rows = [{"prompt": _prompt(task, row),
             "completion": [{"role": "assistant", "content": _demonstration(task, row)}]}
            for row in raw_split(task, "train")]
    return Dataset.from_list(rows).shuffle(seed=seed)


def sdft_dataset(task: str, seed: int = 42):
    """The student's prompt, and the teacher's: the same question with the demonstration in context"""
    from datasets import Dataset

    rows = []
    for row in raw_split(task, "train"):
        prompt = _prompt(task, row)
        question = prompt[-1]["content"]
        teacher = TEACHER_TEMPLATE.substitute(orig_content=question, output_text=_demonstration(task, row))
        rows.append({"prompt": prompt, "teacher_prompt": [*prompt[:-1], {"role": "user", "content": teacher}]})
    return Dataset.from_list(rows).shuffle(seed=seed)


def training_texts(task: str, tokenizer) -> List[str]:
    """Every demonstration as one templated conversation, the in-distribution half of the crosscoder's stream"""
    texts = []
    for row in raw_split(task, "train"):
        messages = [*_prompt(task, row), {"role": "assistant", "content": _demonstration(task, row)}]
        texts.append(tokenizer.apply_chat_template(messages, tokenize=False))
    return texts


def eval_items(task: str) -> List[dict]:
    """The eval split as {messages, answer} (tool use also carries `api` and `origin`)"""
    rows = raw_split(task, "eval")
    if task == "tooluse":
        return [{"messages": [{"role": "user", "content": r["prompt"]}], "answer": r["golden_answer"],
                 "api": r["name"], "origin": r.get("origin", "toolalpaca-eval")} for r in rows]
    return [{"messages": r["prompt"], "answer": r["answer"]} for r in rows]


def saved_answers(checkpoint: str, task: str) -> List[dict]:
    """A checkpoint's saved greedy eval rows: prompt (templated), response, correct, ..."""
    with open(_path(f"answers/{checkpoint}/{task}.json")) as handle:
        return json.load(handle)


def task_texts(checkpoint: str, task: str, tokenizer, limit: Optional[int] = None) -> List[Dict[str, str]]:
    """A checkpoint's eval answers behind their templated prompts: the fixed text every model is read on"""
    out = []
    for item in saved_answers(checkpoint, task)[:limit]:
        prompt = item["prompt"]
        if not isinstance(prompt, str):
            prompt = tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)
        if item["response"]:
            out.append({"prompt": prompt, "answer": item["response"]})
    return out


def wikitext_passages(count: int = 64, min_chars: int = 1200) -> List[str]:
    """Long WikiText-103 test passages: the general text no fine-tune was trained on"""
    from datasets import load_dataset

    rows = load_dataset("wikitext", "wikitext-103-raw-v1", split="test")["text"]
    return [row for row in rows if len(row) > min_chars][:count]


def score(task: str, response: str, answer) -> int:
    """1 if a response is correct by the SDFT repo's own rule, else 0

    Science: the text inside the last `<answer>` equals the letter. Tool use: after `</think>`, the actions
    match the golden ones as a multiset and the merged `Action Input` JSONs match exactly.
    """
    if task == "science":
        return int(response.split("<answer>")[-1].split("</answer>")[0].strip() == answer)
    tail = response.split("</think>")[-1]
    actions = re.findall(r"Action:\s*(\w+)", tail)
    inputs: dict = {}
    for block in re.findall(r"Action Input:\s*({.*?})", tail, re.DOTALL):
        with suppress(json.JSONDecodeError):
            inputs.update(json.loads(block))
    golden_inputs: dict = {}
    for item in answer:
        with suppress(json.JSONDecodeError, TypeError):
            golden_inputs.update(json.loads(item["Action_Input"]))
    return int(Counter(actions) == Counter(item["Action"] for item in answer) and inputs == golden_inputs)
