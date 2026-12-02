"""The analyses of chapter 2 on a trained joint crosscoder.

- `latent_table`: one row per latent: designated or free, settled, how often it fires on each held-out set,
  and the cosine of each model's decoder to the base's.
- `population`: the latents every count is over: they fire often (>= 0.1% of some set), their decoders
  left their random start, and they are free (5,676 in the essay's crosscoder).
- `cross_task`: of those, the ones which fire on both tasks (2,714).
- `bent_shares`: the share of the population whose decoder cosine between two models is below 0.9.
- `rotate_back`: the causal test of H3, patching layer 22 of the model before the stage.
- `procrustes`: the single orthogonal map between two models' streams (the rotation as an artifact).

Slots follow `hub.SLOTS`: base, sft-tooluse, sft-science, sdft-tooluse, sdft-science.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from . import activations as act
from .crosscoder import Crosscoder, pairwise_cosines, settled

ACTIVE = 1e-3      # a latent fires "often" on a set if it is active on at least 0.1% of its tokens
BENT = 0.9         # a latent is bent between two models when the cosine of its decoders is below this
# The stage the forgetting happens in, per method: (slot before, slot after)
STAGES = {"sft": (1, 2), "sdft": (3, 4)}


def latent_table(coder: Crosscoder, activity: Dict[str, Dict], labels: Sequence[str]):
    """A DataFrame with one row per latent (see the module docstring)"""
    import pandas as pd

    cos = pairwise_cosines(coder).cpu()
    steady = settled(coder).cpu()
    table = pd.DataFrame({"latent": np.arange(coder.latents),
                          "designated": np.arange(coder.latents) < coder.shared,
                          "settled": steady.numpy()})
    for name, entry in activity.items():
        table[f"freq_{name}"] = entry["frequency"].numpy()
    freq_cols = [f"freq_{name}" for name in activity]
    table["busy"] = table[freq_cols].max(axis=1) >= ACTIVE
    for m, label in enumerate(labels):
        if m:
            table[f"cos_base_{label}"] = cos[:, 0, m].numpy()
    return table


def population(table) -> "np.ndarray":
    """Busy, settled, free latents: the set every count of chapter 2 is over"""
    return (table["busy"] & table["settled"] & ~table["designated"]).to_numpy()


def cross_task(table, firing: float = ACTIVE):
    """The essay's mini table: latents which fire on each task, and the share of them which fire on both"""
    import pandas as pd

    pop = table[population(table)]
    tool, sci = pop["freq_tooluse"] > firing, pop["freq_science"] > firing
    both = tool & sci
    n = len(pop)
    rows = [("Tool use", int(tool.sum()), 100 * tool.sum() / n, 100 * both.sum() / tool.sum()),
            ("Science", int(sci.sum()), 100 * sci.sum() / n, 100 * both.sum() / sci.sum()),
            ("Both (cross-task)", int(both.sum()), 100 * both.sum() / n, float("nan"))]
    out = pd.DataFrame(rows, columns=["task", "latents", "% of population", "% of those cross-task"])
    out.attrs["population"] = n
    out.attrs["cross_task"] = pop.loc[both, "latent"].tolist()
    return out


def bent_shares(table, coder: Crosscoder, labels: Sequence[str], threshold: float = BENT):
    """Share of the population bent between the pairs the essay reports, per method"""
    import pandas as pd

    cos = pairwise_cosines(coder).cpu()[torch.as_tensor(population(table))]
    index = {label: m for m, label in enumerate(labels)}
    rows = []
    for name, (first, second) in [("base -> after tool use", ("base", "tooluse")),
                                  ("base -> after science", ("base", "science")),
                                  ("after tool use -> after science", ("tooluse", "science"))]:
        row = {"pair": name}
        for method in ("sft", "sdft"):
            a = index[first] if first == "base" else index[f"{method}-{first}"]
            b = index[f"{method}-{second}"]
            row[method.upper()] = float(100 * (cos[:, a, b] < threshold).float().mean())
        rows.append(row)
    return pd.DataFrame(rows)


def item_ids(tokenizer, row: Dict, max_positions: int = 3072):
    """(ids [1, n], first answer position) for one saved eval row, or None when the answer is too short"""
    prompt = row["prompt"]
    if not isinstance(prompt, str):
        prompt = tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)
    head = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    tail = tokenizer(row["response"] or "", add_special_tokens=False)["input_ids"]
    ids = (head + tail)[:max_positions]
    return None if len(ids) - len(head) < 2 else (torch.tensor([ids]), len(head))


def _log_probs(model, ids, positions, layer: Optional[int] = None, delta: Optional[torch.Tensor] = None):
    handle = act.add_after(model, layer, delta) if delta is not None else None
    try:
        with torch.no_grad():
            logits = model(input_ids=ids).logits[0, positions].float()
    finally:
        if handle:
            handle.remove()
    return torch.log_softmax(logits, -1)


def _kl(p: torch.Tensor, q: torch.Tensor) -> float:
    """Mean over positions of KL(p || q), both log-probabilities"""
    return float((p.exp() * (p - q)).sum(-1).mean())


def rotate_back(models: Sequence, coder: Crosscoder, tokenizer, eligible: np.ndarray, before_answers: List[Dict],
                method: str = "sft", max_positions: int = 3072, seed: int = 0) -> Dict:
    """The rotate-back test of H3 for one method's science stage

    The change of layer 22 from the model before the stage to the one after, `dh`, is patched into the model
    before the stage (so blocks 23-28 are still its own), and read as KL(before || patched) on its own tool use
    answers. Each latent's write change is split into a part along its previous decoder (the norm) and a
    perpendicular part (the rotation). Patches: the full change; the change minus the rotation (rotate back);
    the rotation alone; a random perpendicular change of the same size per latent; and the change with the
    rotation swapped for that random one.
    """
    b, a = STAGES[method]
    layer = coder.config.layer
    device = coder.b_enc.device
    before = models[b]
    width = coder.config.width
    mask = torch.zeros(coder.latents, dtype=torch.bool, device=device)
    mask[torch.as_tensor(np.flatnonzero(eligible), device=device)] = True
    raw = coder.decoder().detach().float() / coder.scales.view(1, -1, 1)       # writes in the raw stream's scale
    change = raw[:, a] - raw[:, b]
    unit = torch.nn.functional.normalize(raw[:, b], dim=-1)
    perp = change - (change * unit).sum(-1, keepdim=True) * unit
    xi = torch.randn(raw.shape[0], width, generator=torch.Generator().manual_seed(seed)).to(device)
    xi = torch.nn.functional.normalize(xi - (xi * unit).sum(-1, keepdim=True) * unit, dim=-1)
    rand = perp.norm(dim=-1, keepdim=True) * xi
    m = mask.float().unsqueeze(-1)
    perp, rand = perp * m, rand * m

    rows = []
    for item in before_answers:
        got = item_ids(tokenizer, item, max_positions)
        if got is None:
            continue
        ids, start = got[0].to(device), got[1]
        n = ids.shape[1]
        pos = torch.arange(start - 1, n - 1, device=device)
        with torch.no_grad():
            streams = torch.stack([act.stream_at(model, ids, layer)[0] for model in models], dim=1)
            f = coder.encode(coder.normalise(streams), batch_topk=False)[pos].float() * mask
        dh = (streams[pos, a] - streams[pos, b]).float()
        v_perp, v_rand = f @ perp, f @ rand
        p = _log_probs(before, ids, pos)

        def patched(delta):
            full = torch.zeros(n, width, device=device)
            full[pos] = delta
            return _kl(p, _log_probs(before, ids, pos, layer, full))

        rows.append({"full change": patched(dh), "change minus the rotation": patched(dh - v_perp),
                     "only the rotation": patched(v_perp), "random turn of the same size": patched(v_rand),
                     "rotation swapped for random": patched(dh - v_perp + v_rand)})
    full = np.array([r["full change"] for r in rows])
    ok = full > 1e-6
    shares = {k: float(np.array([r[k] for r in rows])[ok].sum() / full[ok].sum()) for k in rows[0]}
    return {"items": len(rows), "share_of_full_kl": shares,
            "recovered_by_rotating_back": 1 - shares["change minus the rotation"], "rows": rows}


def orthogonal(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """The orthogonal R minimising |a R - b| (rows are points)"""
    u, _, vt = torch.linalg.svd(a.T @ b)
    return u @ vt


def procrustes(h_before: torch.Tensor, h_after: torch.Tensor) -> Dict:
    """The rigid rotation between two streams on the same tokens, and the share of the change it explains"""
    rot = orthogonal(h_before.float(), h_after.float())
    total = float(((h_after - h_before) ** 2).sum())
    return {"R": rot, "explained": 1 - float(((h_after - h_before @ rot) ** 2).sum()) / total}
