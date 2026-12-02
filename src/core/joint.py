"""Training the joint crosscoder over the five checkpoints, with the schedule of the essay's run.

20M positions in batches of 4,096 rows, Adam at 2e-4 with a short warmup and a linear decay over the last
20%, reading buffers of 2^19 rows refilled from the training stream (`activations.training_stream`).
On the GB10 this took about 2.5 hours for the five 0.6B models.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Sequence

import torch

from . import activations as act
from .crosscoder import Crosscoder, CrosscoderConfig, train_step


@dataclass
class Schedule:
    positions: int = 20_000_000
    batch: int = 2 ** 12
    buffer: int = 2 ** 19
    lr: float = 2e-4
    chunk: int = 1024
    chunks_per_pass: int = 16
    log_every: int = 200


def train_joint(models: Sequence, tokenizer, config: CrosscoderConfig, schedule: Schedule = Schedule(),
                device: str = "cuda") -> tuple[Crosscoder, List[Dict]]:
    """Train a crosscoder over `models` (in slot order, the base first) at `config.layer`"""
    torch.manual_seed(config.seed)
    coder = Crosscoder(config).to(device)
    optimiser = torch.optim.Adam(coder.parameters(), lr=schedule.lr, betas=(0.9, 0.999))
    total = schedule.positions // schedule.batch
    warmup, decay_from = min(200, total // 10), int(0.8 * total)
    lr_at = torch.optim.lr_scheduler.LambdaLR(
        optimiser, lambda s: min(1.0, (s + 1) / warmup) if s < decay_from
        else max(0.0, (total - s) / max(1, total - decay_from)))
    source = act.training_stream(tokenizer, schedule.chunk, config.seed)
    done, history, started = 0, [], time.time()
    while done < total:
        buffer = act.fill(models, source, config.layer, schedule.buffer, schedule.chunks_per_pass, device)
        if done == 0:
            coder.fit_scales(buffer[: 2 ** 16])
        for rows in act.batches(buffer, schedule.batch):
            if done >= total or rows.shape[0] < schedule.batch:
                break
            metrics = train_step(coder, optimiser, coder.normalise(rows))
            lr_at.step()
            done += 1
            if done % schedule.log_every == 0 or done == total:
                metrics["step"] = done
                history.append(metrics)
                eta = (time.time() - started) / done * (total - done) / 60
                fvu = "/".join(f"{v:.3f}" for v in metrics["fvu"])
                print(f"step {done}/{total}  loss {metrics['loss']:.3f}  fvu {fvu}  l0 {metrics['l0']:.0f}  "
                      f"dead {metrics['dead']}  eta {eta:.0f} min")
        del buffer
    return coder, history


def activity(coder: Crosscoder, sets: Dict[str, Dict], batch: int = 2 ** 12) -> Dict[str, Dict]:
    """Per held-out set: the share of rows each latent fires on, and the FVU per model"""
    out = {}
    models = coder.config.models
    for name, entry in sets.items():
        device = coder.b_enc.device
        fired = torch.zeros(coder.latents, device=device)
        residual = torch.zeros(models, device=device)
        centred = torch.zeros(models, device=device)
        mean = coder.normalise(entry["rows"].to(device)).mean(0, keepdim=True)
        with torch.no_grad():
            for rows in act.batches(entry["rows"], batch):
                x = coder.normalise(rows.to(device))
                reconstruction, f = coder(x, batch_topk=False)
                fired += (f > 0).float().sum(0)
                residual += ((x - reconstruction) ** 2).sum((0, 2))
                centred += ((x - mean) ** 2).sum((0, 2))
        out[name] = {"frequency": (fired / entry["rows"].shape[0]).cpu(), "fvu": (residual / centred).tolist(),
                     "rows": entry["rows"].shape[0]}
    return out
