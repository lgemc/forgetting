"""The crosscoder's latents made readable: an autointerp cache, a logit lens per model, and the labels as a table.

Nothing here is trained and the crosscoder is a saved one. Three artifacts, all under `<crosscoder>/latents/`
on the Hub:

- **cache** (`cache/layers.<layer>/`): every nonzero activation over the held-out sets (`activations.held_out`),
  in delphi's split-file layout, so `autointerp` reads it as it is. The activation is the joint one: one
  encoder reads all five models, so a latent fires on a token or does not, whichever model is asked.
- **report** (`latents.json`): one row per busy latent: whether it is a *target*, the set it prefers, its
  firing rates, the cosine of each model's decoder to the base's, what each decoder promotes and suppresses
  through that model's own unembedding (the logit lens), and for the targets the contexts it fires on hardest.
  A target is busy, settled, free, and bent away from the base by the last stage of some method.
- **labels** (`labels.jsonl`, written by `autointerp.label_latents`): per target, what it reads (delphi's
  explanation, with detection and fuzzing scores) and what each model's decoder writes.

`labels_table` joins the last two into one DataFrame for the visualizer; `card` shows one latent.

Ported from the study's code (mi-lab `scripts/phase2_crosscoder_joint_latents.py` and
`src/domains/lm/analysis/crosscoding.py`).
"""

from __future__ import annotations

import html
import itertools
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from . import activations as act
from . import rotation
from .crosscoder import Crosscoder, pairwise_cosines, settled

WINDOW = 256       # delphi's default context length; a held-out answer longer than this spans several windows
SPLITS = 8         # the cache is split into this many files by latent range
LENS_TOP = 10      # tokens kept per direction by the logit lens
CONTEXTS = 6       # top contexts kept per target in the report
METHODS_LAST = ("sft-science", "sdft-science")   # a target is bent away from the base by one of these


# --- the cache -----------------------------------------------------------------------------------------
def context(tokenizer, ids: torch.Tensor, position: int, width: int = 12) -> str:
    """The text around one position, the token itself in [[double brackets]]"""
    sequence = ids[0].tolist()
    before = tokenizer.decode(sequence[max(0, position - width): position])
    here = tokenizer.decode(sequence[position: position + 1])
    after = tokenizer.decode(sequence[position + 1: position + 4])
    return f"{before}[[{here}]]{after}"


def latent_cache(coder: Crosscoder, sets: Dict[str, Dict], window: int = WINDOW, pad: int = 0,
                 batch: int = 2 ** 12) -> Dict[str, Any]:
    """Every nonzero activation of the held-out sets, located in fixed-length windows of their text

    Delphi's layout: `tokens` [windows, window] and one row of `locations` (window, position in it, latent)
    per `activations` entry. Each sequence is cut into windows of its own, padded with `pad` at the end, so a
    window never joins two texts; prompt positions a held-out set does not score are in the windows as context
    and carry no activation. `where` maps a window back to (set, sequence, first position) and `ranges` gives
    each set's windows.
    """
    device = coder.b_enc.device
    tokens: List[torch.Tensor] = []
    where: List[Tuple[str, int, int]] = []
    ranges: Dict[str, Tuple[int, int]] = {}
    locations, activations = [], []
    for name, entry in sets.items():
        begin, first = len(tokens), []
        for sequence, ids in enumerate(entry["ids"]):
            first.append(len(tokens))
            flat = ids[0]
            for offset in range(0, flat.shape[0], window):
                piece = torch.full((window,), pad, dtype=torch.long)
                piece[: min(window, flat.shape[0] - offset)] = flat[offset: offset + window]
                tokens.append(piece)
                where.append((name, sequence, offset))
        ranges[name] = (begin, len(tokens))
        origin = torch.tensor(entry["origin"], dtype=torch.long)                # [rows, 2]: sequence, position
        row_window = torch.tensor(first, dtype=torch.long)[origin[:, 0]] + origin[:, 1] // window
        row_position = origin[:, 1] % window
        done = 0
        with torch.no_grad():
            for rows in act.batches(entry["rows"], batch):
                f = coder.encode(coder.normalise(rows.to(device)), batch_topk=False).cpu()
                row, latent = f.nonzero(as_tuple=True)
                locations.append(torch.stack([row_window[row + done], row_position[row + done], latent], dim=1))
                activations.append(f[row, latent])
                done += rows.shape[0]
    return {"tokens": torch.stack(tokens), "locations": torch.cat(locations), "activations": torch.cat(activations),
            "where": where, "ranges": ranges}


def save_splits(cache: Dict[str, Any], directory: Path, latents: int, splits: int = SPLITS) -> List[Path]:
    """Write a `latent_cache` as delphi's `<start>_<end>.safetensors` files, latents split into contiguous ranges

    As delphi's `LatentCache.save_splits` writes them: `end` inclusive, the latent index relative to `start`,
    activations in half precision, locations in the narrowest unsigned type that holds them, the tokens in
    every file.
    """
    import numpy as np
    from safetensors.numpy import save_file

    directory.mkdir(parents=True, exist_ok=True)
    tokens = cache["tokens"].numpy().astype(np.int32)
    latent = cache["locations"][:, 2]
    written = []
    for start, stop in itertools.pairwise(torch.linspace(0, latents, splits + 1).long().tolist()):
        end = stop - 1
        keep = (latent >= start) & (latent <= end)
        located = cache["locations"][keep].clone()
        located[:, 2] -= start
        narrow = np.uint16 if located.numel() == 0 or int(located.max()) < 2 ** 16 else np.uint32
        path = directory / f"{start}_{end}.safetensors"
        save_file({"locations": located.numpy().astype(narrow),
                   "activations": cache["activations"][keep].half().numpy(), "tokens": tokens}, str(path))
        written.append(path)
    return written


# --- the logit lens ------------------------------------------------------------------------------------
def decoder_lens(model, directions: torch.Tensor, top: int = LENS_TOP, chunk: int = 1024):
    """What each direction [latents, width] promotes and suppresses through `model`'s final norm and unembedding

    A direction has no scale of its own, so the norm's division by the root mean square is one constant per
    direction and leaves the ranking alone; what is kept is the norm's per-coordinate weight, which does
    reorder it. Directions are taken at unit norm so two models' logits for one latent are on one scale.
    Returns the top ids and logits, then the bottom ids and logits, each [latents, top], on the CPU.
    """
    weight = model.model.norm.weight.detach().float()
    unembed = model.get_output_embeddings().weight.detach().float()             # [vocabulary, width]
    out: List[List[torch.Tensor]] = [[], [], [], []]
    for part in act.batches(directions, chunk):
        unit = torch.nn.functional.normalize(part.float().to(unembed.device), dim=-1)
        logits = (unit * weight) @ unembed.T
        high, low = logits.topk(top, dim=-1), logits.topk(top, dim=-1, largest=False)
        for slot, value in zip(out, (high.indices, high.values, low.indices, low.values), strict=True):
            slot.append(value.cpu())
    return tuple(torch.cat(slot) for slot in out)


# --- the report ----------------------------------------------------------------------------------------
def build(coder: Crosscoder, models: Sequence, tokenizer, sets: Dict[str, Dict], out: str | Path,
          labels: Sequence[str], batch: int = 2 ** 12, active: float = rotation.ACTIVE,
          bent_below: float = rotation.BENT, last: Sequence[str] = METHODS_LAST) -> Dict[str, Any]:
    """Write the cache (`out/cache/layers.<layer>/`) and the report (`out/latents.json`); returns the report

    `sets` is `activations.held_out(models, ...)`, `labels` the models' keys in slot order (`hub.SLOTS`).
    """
    out = Path(out)
    layer = coder.config.layer
    cache = latent_cache(coder, sets, WINDOW, tokenizer.pad_token_id or 0, batch)
    directory = out / "cache" / f"layers.{layer}"
    files = save_splits(cache, directory, coder.latents)
    (directory / "config.json").write_text(json.dumps({
        "cache_ctx_len": WINDOW, "n_tokens": int(cache["tokens"].numel()), "model_name": tokenizer.name_or_path,
        "models": list(labels), "layer": layer, "sets": cache["ranges"],
        "activation": "joint encoder over every model, inference threshold"}, indent=1))
    (directory / "where.json").write_text(json.dumps(cache["where"]))

    # Firing rates per set, read off the cache rather than encoding again.
    names = list(sets)
    window_set = torch.empty(cache["tokens"].shape[0], dtype=torch.long)
    for index, (begin, end) in enumerate(cache["ranges"].values()):
        window_set[begin:end] = index
    hit = window_set[cache["locations"][:, 0]] * coder.latents + cache["locations"][:, 2]
    counts = torch.bincount(hit, minlength=len(names) * coder.latents).view(len(names), coder.latents).float()
    frequency = counts / torch.tensor([entry["rows"].shape[0] for entry in sets.values()]).unsqueeze(1)
    busy = (frequency >= active).any(0)
    steady = settled(coder).cpu()
    designated = torch.arange(coder.latents) < coder.shared
    cosines = pairwise_cosines(coder).cpu()
    ends = [list(labels).index(name) for name in last]
    bent = torch.zeros(coder.latents, dtype=torch.bool)
    for m in ends:
        bent |= cosines[:, 0, m] < bent_below
    target = busy & steady & ~designated & bent
    # A latent's text is the set it fires on most, relative to that set's average busy latent.
    preferred = (frequency / frequency[:, busy].mean(1, keepdim=True)).argmax(0)

    chosen = busy.nonzero().flatten()
    decoder = coder.decoder().detach()[chosen.to(coder.b_enc.device)]
    lens = {}
    for m, (name, model) in enumerate(zip(labels, models, strict=True)):
        high, _, low, _ = decoder_lens(model, decoder[:, m])
        lens[name] = {"promotes": high, "suppresses": low}
    spelled: Dict[int, str] = {}

    def spell(ids: torch.Tensor) -> List[str]:
        for token in ids.tolist():
            if token not in spelled:
                spelled[token] = tokenizer.decode([token])
        return [spelled[token] for token in ids.tolist()]

    # Top contexts of the targets: sort by activation, then stably by latent.
    order = cache["activations"].argsort(descending=True)
    order = order[cache["locations"][order, 2].argsort(stable=True)]
    by_latent = cache["locations"][order, 2]

    def contexts(latent: int) -> List[Dict[str, Any]]:
        begin = int(torch.searchsorted(by_latent, latent))
        found = []
        for index in order[begin: begin + CONTEXTS].tolist():
            window, position, which = cache["locations"][index].tolist()
            if which != latent:
                break
            name, sequence, offset = cache["where"][window]
            found.append({"set": name, "activation": float(cache["activations"][index]),
                          "context": context(tokenizer, sets[name]["ids"][sequence], offset + position)})
        return found

    rows = []
    for slot, latent in enumerate(chosen.tolist()):
        base = set(lens[labels[0]]["promotes"][slot].tolist())
        row: Dict[str, Any] = {
            "latent": latent, "designated": bool(designated[latent]), "settled": bool(steady[latent]),
            "target": bool(target[latent]), "text": names[int(preferred[latent])],
            "frequency": {name: float(frequency[s, latent]) for s, name in enumerate(names)},
            "cosine_to_base": {labels[m]: float(cosines[latent, 0, m]) for m in range(1, len(labels))},
            "lens": {name: {kind: spell(ids[slot]) for kind, ids in entry.items()} for name, entry in lens.items()},
            "lens_overlap_with_base": {name: len(base & set(entry["promotes"][slot].tolist())) / LENS_TOP
                                       for name, entry in lens.items() if name != labels[0]},
        }
        if row["target"]:
            row["contexts"] = contexts(latent)
        rows.append(row)
    targets = [row for row in rows if row["target"]]
    report = {
        "models": list(labels), "layer": layer, "bent_below": bent_below, "busy_at": active, "lens_top": LENS_TOP,
        "cache": {"files": [path.name for path in files], "window": WINDOW, "windows": cache["tokens"].shape[0],
                  "activations": cache["activations"].numel(), "sets": cache["ranges"]},
        "counts": {"busy": int(busy.sum()), "settled_free_busy": int((busy & steady & ~designated).sum()),
                   "targets": len(targets),
                   "targets_by_text": {name: sum(row["text"] == name for row in targets) for name in names}},
        "latents": rows,
    }
    (out / "latents.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    return report


# --- reading the labels --------------------------------------------------------------------------------
VERDICTS = ["unchanged", "weakened", "replaced", "noise", "unlabelled"]


def read_labels(path: str | Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def verdict(line: Optional[str]) -> str:
    """The first word of a write line folded into `VERDICTS` ("Replaced by noise" counts as noise)"""
    if not line:
        return "unlabelled"
    text = line.lower()
    if text.startswith(("noise", "replaced by noise")):
        return "noise"
    for word in ("unchanged", "weakened", "replaced"):
        if text.startswith(word):
            return word
    return "replaced"   # a free-form description of a different write


def labels_table(labels: List[Dict[str, Any]], report: Dict[str, Any]):
    """One row per labelled latent: set, scores, frequencies, and per model the cosine to the base and the verdict"""
    import pandas as pd

    by_latent = {row["latent"]: row for row in report["latents"]}
    models = report["models"]
    rows = []
    for record in labels:
        entry = by_latent[record["latent"]]
        scores = record.get("scores", {})
        row = {"latent": record["latent"], "text": record["text"], "reads": record["reads"],
               "detection": scores.get("detection", {}).get("balanced", float("nan")),
               "fuzzing": scores.get("fuzzing", {}).get("balanced", float("nan")),
               "examples": record.get("examples"), "frequency": max(entry["frequency"].values())}
        for name, value in entry["frequency"].items():
            row[f"freq.{name}"] = value
        for name in models[1:]:
            row[f"cos.{name}"] = record["cosine_to_base"][name]
        writes = record.get("writes", {})
        for name in models:
            row[f"verdict.{name}"] = verdict(writes.get(name)) if name != models[0] else None
            row[f"writes.{name}"] = writes.get(name)
        rows.append(row)
    table = pd.DataFrame(rows).set_index("latent")
    table["score"] = table[["detection", "fuzzing"]].mean(axis=1)
    return table


VERDICT_COLOUR = {"unchanged": "#c9c8c3", "weakened": "#8f8e89", "replaced": "#2a78d6", "noise": "#0b0b0b",
                  "unlabelled": "#ffffff"}


def card(latent: int, labels: List[Dict[str, Any]], report: Dict[str, Any], contexts: int = 5, lens: int = 6):
    """One latent on one card: its name and scores, what each model's decoder writes, and its top contexts

    Per model: the cosine to the base, the verdict, the explainer's line and the top promoted tokens. Then
    the contexts it fires on hardest, the firing token highlighted.
    """
    from IPython.display import HTML, display

    record = next(r for r in labels if r["latent"] == latent)
    entry = next(r for r in report["latents"] if r["latent"] == latent)
    models = report["models"]
    writes = record.get("writes", {})
    scores = " · ".join(f"{k} {v['balanced']:.2f}" for k, v in record.get("scores", {}).items() if "balanced" in v)
    freq = " · ".join(f"{k} {v:.2%}" for k, v in entry["frequency"].items())
    rows = []
    for name in models:
        cos = 1.0 if name == models[0] else record["cosine_to_base"][name]
        tag = "" if name == models[0] else verdict(writes.get(name))
        ink = "white" if tag in ("replaced", "noise") else "black"
        tokens = " ".join(f"<code>{html.escape(repr(t))}</code>" for t in entry["lens"][name]["promotes"][:lens])
        rows.append(f"<tr><td><b>{name}</b></td><td>{cos:.2f}</td>"
                    f"<td><span style='background:{VERDICT_COLOUR.get(tag, '#ffffff')};color:{ink};"
                    f"padding:0 4px;border-radius:3px'>{tag}</span></td>"
                    f"<td>{html.escape(writes.get(name) or '')}</td><td>{tokens}</td></tr>")

    def highlight(text: str) -> str:
        return re.sub(r"\[\[(.*?)\]\]", r"<b style='background:#ffe9a8'>\1</b>", html.escape(text))

    shown = "".join(f"<li><small>{c['set']} {c['activation']:.1f}</small> {highlight(c['context'])}</li>"
                    for c in entry.get("contexts", [])[:contexts])
    display(HTML(f"""
    <div style="border:1px solid #ccc;border-radius:6px;padding:10px;margin:8px 0">
      <div><b>latent {latent}</b> · picked from <i>{record['text']}</i> · fires {freq}</div>
      <div style="margin:6px 0;font-size:1.05em">{html.escape(record['reads'])}</div>
      <div><small>{scores} · {record.get('examples', '?')} examples</small></div>
      <table style="margin-top:6px"><tr><th>model</th><th>cos</th><th>verdict</th><th>writes</th><th>promotes</th></tr>
      {''.join(rows)}</table>
      <ul style="margin-top:6px">{shown}</ul>
    </div>"""))
