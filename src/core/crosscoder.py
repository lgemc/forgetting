"""The joint BatchTopK crosscoder of chapter 2: one encoder over several models, one decoder per model.

The crosscoder of Lindsey et al. (2024) with the corrections of later work built in:

- BatchTopK (Bussmann et al. 2024) instead of an L1 penalty, following Minder et al. (2025): a TopK budget
  charges a latent for being active, not for its decoder norm, which removes complete shrinkage.
- Designated shared latents: the first `shared` latents have a single decoder for every model and their own
  budget `shared_k`, so they take the variance all models share. They cannot rotate by construction and are
  left out of every count of bent latents.
- AuxK (Gao et al. 2024) keeps latents from dying.

Inputs are normalised per model to unit mean squared norm per dimension (`fit_scales`), so every model's
reconstruction weighs the same.

Ported from the study's code (mi-lab `src/methods/crosscoder.py`); the random start is built the same way,
so `settled` can rebuild an untrained twin of a saved crosscoder from its config alone.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict

import torch
from torch import nn

# A decoder still this close to its random initial direction has not been trained (see `settled`).
NEAR_START = 0.3


@dataclass
class CrosscoderConfig:
    """The essay's crosscoder: 16,384 latents, k = 64, 20% designated shared with their own k = 64"""

    width: int = 1024
    latents: int = 16384
    k: int = 64
    models: int = 5
    seed: int = 0
    shared: int = 3276          # int(0.2 * 16384)
    shared_k: int = 64
    tied: bool = False
    layer: int = 22             # the residual stream after block 22 of 28 (80% of the depth)


class Crosscoder(nn.Module):
    def __init__(self, config: CrosscoderConfig):
        super().__init__()
        c = self.config = config
        free = c.latents - c.shared
        if not 0 < c.k <= free:
            raise ValueError(f"k must be in 1..{free}, got {c.k}")
        if c.shared < 0 or c.shared >= c.latents or (c.shared > 0) != (0 < c.shared_k <= c.shared):
            raise ValueError("designated shared latents need 0 <= shared < latents and 0 < shared_k <= shared")
        generator = torch.Generator().manual_seed(c.seed)
        decoder = torch.randn(c.latents, c.models, c.width, generator=generator)
        if c.shared:
            decoder[: c.shared] = decoder[: c.shared, :1]
        if c.tied:
            decoder[:] = decoder[:, :1]
        decoder = decoder / decoder.norm(dim=-1, keepdim=True) * 0.1
        self.W_enc = nn.Parameter(decoder.permute(1, 2, 0).clone())          # [models, width, latents]
        self.W_dec = nn.Parameter(decoder[c.shared:].clone())                 # [free, models, width]
        if c.shared:
            self.W_shared = nn.Parameter(decoder[: c.shared, 0].clone())      # [shared, width]
            self.register_buffer("threshold_shared", torch.zeros(()))
        self.b_enc = nn.Parameter(torch.zeros(c.latents))
        self.b_dec = nn.Parameter(torch.zeros(c.models, c.width))
        self.register_buffer("scales", torch.ones(c.models))
        self.register_buffer("threshold", torch.zeros(()))
        self.register_buffer("idle", torch.zeros(c.latents, dtype=torch.long))

    @property
    def shared(self) -> int:
        return self.config.shared

    @property
    def latents(self) -> int:
        return self.config.latents

    def decoder(self) -> torch.Tensor:
        """[latents, models, width]; the designated shared latents' single decoder repeated per model"""
        if not self.shared:
            return self.W_dec
        return torch.cat([self.W_shared.unsqueeze(1).expand(-1, self.config.models, -1), self.W_dec])

    def fit_scales(self, sample: torch.Tensor) -> None:
        """Per-model scale so that the mean squared norm per dimension is one, from rows [rows, models, width]"""
        mean_square = (sample.float() ** 2).sum(-1).mean(0)
        self.scales.copy_((sample.shape[-1] / mean_square).sqrt())

    def normalise(self, x: torch.Tensor) -> torch.Tensor:
        return x.float() * self.scales.view(1, -1, 1)

    def preactivations(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(torch.einsum("bmw,mwl->bl", x, self.W_enc) + self.b_enc)

    def encode(self, x: torch.Tensor, batch_topk: bool = True) -> torch.Tensor:
        """Sparse codes for normalised rows: the batch's top k*rows when training, a threshold at inference"""
        pre = self.preactivations(x)
        if not self.shared:
            return _batch_topk(pre, self.config.k) if batch_topk else pre * (pre > self.threshold)
        tied, free = pre[:, : self.shared], pre[:, self.shared:]
        if batch_topk:
            return torch.cat([_batch_topk(tied, self.config.shared_k), _batch_topk(free, self.config.k)], -1)
        return torch.cat([tied * (tied > self.threshold_shared), free * (free > self.threshold)], -1)

    def decode(self, f: torch.Tensor) -> torch.Tensor:
        return torch.einsum("bl,lmw->bmw", f, self.decoder()) + self.b_dec

    def forward(self, x: torch.Tensor, batch_topk: bool = True):
        f = self.encode(x, batch_topk)
        return self.decode(f), f

    # --- saving -------------------------------------------------------------------------------------
    def save(self, folder: str | Path) -> None:
        from safetensors.torch import save_file

        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        save_file({k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()},
                  str(folder / "crosscoder.safetensors"))
        (folder / "config.json").write_text(json.dumps(asdict(self.config), indent=1))

    @classmethod
    def load(cls, folder: str | Path, device: str = "cpu") -> "Crosscoder":
        from safetensors.torch import load_file

        folder = Path(folder)
        coder = cls(CrosscoderConfig(**json.loads((folder / "config.json").read_text())))
        coder.load_state_dict(load_file(str(folder / "crosscoder.safetensors")))
        return coder.to(device)


def _batch_topk(pre: torch.Tensor, k: int) -> torch.Tensor:
    keep = min(k * pre.shape[0], pre.numel())
    values, flat = pre.flatten().topk(keep)
    return torch.zeros_like(pre).flatten().scatter(0, flat, values).view_as(pre)


def train_step(coder: Crosscoder, optimiser, x: torch.Tensor, aux_k: int = 256, aux_weight: float = 1 / 32,
               dead_after: int = 400, threshold_rate: float = 0.01) -> Dict[str, float]:
    """One step on normalised rows [rows, models, width]; returns the loss terms and the FVU per model

    The inference threshold follows the smallest value BatchTopK kept (running average), so
    `encode(..., batch_topk=False)` activates about k latents per row without a batch.
    """
    f = coder.encode(x, batch_topk=True)
    error = x - coder.decode(f)
    main = (error ** 2).sum(-1).mean()

    coder.idle.add_(1).masked_fill_((f > 0).any(0), 0)
    dead = coder.idle > dead_after
    auxiliary = torch.zeros((), device=x.device)
    if dead.any():
        pre = coder.preactivations(x) * dead
        values, index = pre.topk(min(aux_k, int(dead.sum())), dim=-1)
        guess = torch.einsum("bl,lmw->bmw", torch.zeros_like(pre).scatter(-1, index, values), coder.decoder())
        target = error.detach()
        auxiliary = ((target - guess) ** 2).sum(-1).mean() / (target ** 2).sum(-1).mean().clamp(min=1e-8)
    loss = main + aux_weight * auxiliary
    optimiser.zero_grad(set_to_none=True)
    loss.backward()
    optimiser.step()

    with torch.no_grad():
        blocks = [(f[:, coder.shared:], coder.threshold)]
        if coder.shared:
            blocks.append((f[:, : coder.shared], coder.threshold_shared))
        for block, threshold in blocks:
            kept = block[block > 0]
            if kept.numel():
                threshold.mul_(1 - threshold_rate).add_(threshold_rate * kept.min())
        centred = ((x - x.mean(0, keepdim=True)) ** 2).sum((0, 2))
        fvu = (error ** 2).sum((0, 2)) / centred.clamp(min=1e-8)
    return {"loss": float(main), "auxiliary": float(auxiliary), "dead": int(dead.sum()), "fvu": fvu.tolist(),
            "l0": float((f > 0).float().sum(-1).mean())}


def pairwise_cosines(coder: Crosscoder) -> torch.Tensor:
    """[latents, models, models]: the cosine between every two of a latent's decoder directions"""
    d = torch.nn.functional.normalize(coder.decoder().detach().float(), dim=-1)
    return torch.einsum("lmw,lnw->lmn", d, d)


def settled(coder: Crosscoder, near: float = NEAR_START) -> torch.Tensor:
    """[latents] bool: every model's decoder has left its random start (cosine to it at most `near`)

    A latent the optimiser barely moved keeps its random, near-orthogonal start in every model and would
    read as "bent" in every pair; the untrained twin is rebuilt from the same config and seed.
    """
    start = Crosscoder(coder.config)
    now = torch.nn.functional.normalize(coder.decoder().detach().float(), dim=-1)
    then = torch.nn.functional.normalize(start.decoder().detach().float().to(now.device), dim=-1)
    return (now * then).sum(-1).amax(-1) <= near
