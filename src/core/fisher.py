"""The damage meter as geometry: the second order of KL(before || patched) at layer 22.

For a patch v added to the stream of the model before the stage, KL(p || p_v) ~ 1/2 (Jv)^T F_z (Jv), with J the
Jacobian of the logits with respect to the layer 22 stream (blocks 23-28 and the head), and F_z = diag(p) - p p^T
the Fisher of the softmax. `quadratic` computes that exactly per position with one forward-mode JVP, so the
crosscoder is never needed for the meter itself; it only builds some of the patches.

- `Setup` / `setup`: the five checkpoints (bf16, to read the crosscoder), the before/after models of one stage in
  fp32 (to patch and to differentiate), the crosscoder and its eligible latents.
- `item_streams`: everything per item: streams, the crosscoder's per-latent rotation, positions.
- `fit_R`: the Procrustes rotation over all items' answer tokens (the essay's R).
- `patches`: the vectors injected (full change, rotation and rest from the crosscoder and from R, random turn,
  the common translation).
- `kl_per_position`, `quadratic`: measured KL and its second-order prediction per position.
- `stream_fisher`: the per-position block of the Fisher in the stream, pooled over tokens (Monte Carlo).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import torch

from . import activations as act
from . import hub
from .crosscoder import Crosscoder, settled
from .rotation import STAGES, item_ids


@dataclass
class Setup:
    coder: Crosscoder
    models: list            # the five slots, bf16, only to encode with the crosscoder
    before: torch.nn.Module  # fp32, the model before the stage: patched and differentiated
    after: torch.nn.Module   # fp32, the model after the stage
    tokenizer: object
    perp: torch.Tensor      # [latents, width] perpendicular part of each eligible latent's write change
    rand: torch.Tensor      # [latents, width] random perpendicular vector of the same size
    mask: torch.Tensor      # [latents] eligible latents
    a: int
    b: int
    layer: int


def setup(method: str = "sft", seed: int = 0, device: str = "cuda", layer: Optional[int] = None) -> Setup:
    coder = Crosscoder.load(hub.crosscoder(), device)
    tokenizer = hub.load_tokenizer("base")
    models = [hub.load_model(key, device=device) for key in hub.SLOTS]
    b, a = STAGES[method]
    before = hub.load_model(hub.SLOTS[b], device=device, dtype=torch.float32)
    after = hub.load_model(hub.SLOTS[a], device=device, dtype=torch.float32)
    for m in (before, after):
        m.config._attn_implementation = "eager"   # forward-mode AD through attention
        for p in m.parameters():
            p.requires_grad_(False)
    # the essay's rotate-back set: settled, free latents
    mask = settled(coder).to(device) & (torch.arange(coder.latents, device=device) >= coder.shared)
    raw = coder.decoder().detach().float() / coder.scales.view(1, -1, 1)
    change = raw[:, a] - raw[:, b]
    unit = torch.nn.functional.normalize(raw[:, b], dim=-1)
    perp = change - (change * unit).sum(-1, keepdim=True) * unit
    xi = torch.randn(raw.shape[0], raw.shape[-1], generator=torch.Generator().manual_seed(seed)).to(device)
    xi = torch.nn.functional.normalize(xi - (xi * unit).sum(-1, keepdim=True) * unit, dim=-1)
    rand = perp.norm(dim=-1, keepdim=True) * xi
    m = mask.float().unsqueeze(-1)
    # at another layer than the crosscoder's, only the raw-stream tests make sense (no codes)
    return Setup(coder, models, before, after, tokenizer, perp * m, rand * m, mask, a, b,
                 coder.config.layer if layer is None else layer)


def answers(s: Setup, method: str, limit: Optional[int], append_eos: bool) -> List[Dict]:
    """The before model's saved tool use answers; with `append_eos` the end of turn it emitted is scored too"""
    from . import data

    rows = data.saved_answers(f"{method}-tooluse", "tooluse")[:limit]
    if append_eos:
        rows = [{**r, "response": (r["response"] or "") + "<|im_end|>"} if r["response"] else r for r in rows]
    return rows


def item_streams(s: Setup, row: Dict, max_positions: int = 3072, with_reconstruction: bool = False) -> Optional[Dict]:
    got = item_ids(s.tokenizer, row, max_positions)
    if got is None:
        return None
    device = s.coder.b_enc.device
    ids, start = got[0].to(device), got[1]
    n = ids.shape[1]
    pos = torch.arange(start - 1, n - 1, device=device)
    codes = s.layer == s.coder.config.layer
    with torch.no_grad():
        if codes:
            streams = torch.stack([act.stream_at(m, ids, s.layer)[0] for m in s.models], dim=1)
            f_all = s.coder.encode(s.coder.normalise(streams), batch_topk=False)[pos].float()
        else:
            f_all = torch.zeros(len(pos), s.coder.latents, device=device)
        f = f_all * s.mask
        hb = act.stream_at(s.before, ids, s.layer)[0, pos].float()
        ha = act.stream_at(s.after, ids, s.layer)[0, pos].float()
    out = {"ids": ids, "pos": pos, "n": n, "f": f, "hb": hb, "ha": ha, "targets": ids[0, pos + 1].tolist()}
    if with_reconstruction:
        with torch.no_grad():
            recon = s.coder.decode(f_all) / s.coder.scales.view(1, -1, 1)     # raw scale, [positions, models, width]
        out.update({"recon_b": recon[:, s.b], "recon_a": recon[:, s.a],
                    "stream_b": streams[pos, s.b].float(), "stream_a": streams[pos, s.a].float()})
    return out


def fit_R(s: Setup, rows: List[Dict]) -> Dict:
    from .rotation import procrustes

    hb, ha = [], []
    for row in rows:
        it = item_streams(s, row)
        if it is not None:
            hb.append(it["hb"].cpu())
            ha.append(it["ha"].cpu())
    hb, ha = torch.cat(hb), torch.cat(ha)
    out = procrustes(hb, ha)
    out["mean_shift"] = (ha - hb).mean(0)
    out["tokens"] = hb.shape[0]
    angles = torch.linalg.eigvals(out["R"]).angle().abs()
    out["mean_angle_deg"] = float(angles.mean() * 180 / np.pi)
    return out


def patches(s: Setup, it: Dict, R: torch.Tensor, mean_shift: torch.Tensor) -> Dict[str, torch.Tensor]:
    dh = it["ha"] - it["hb"]
    cc_rot = it["f"] @ s.perp
    r_rot = it["hb"] @ R - it["hb"]
    shift = mean_shift.to(dh.device).expand_as(dh)
    return {"full": dh, "cc_rest": dh - cc_rot, "cc_rot": cc_rot, "cc_rand": it["f"] @ s.rand,
            "R_rest": dh - r_rot, "R_rot": r_rot, "shift": shift, "full_minus_shift": dh - shift}


def _logits(model, ids, pos, layer, delta_pos: Optional[torch.Tensor]):
    n = ids.shape[1]
    if delta_pos is None:
        return model(input_ids=ids).logits[0, pos].float()
    full = torch.zeros(n, delta_pos.shape[-1], device=ids.device, dtype=delta_pos.dtype)
    full = full.index_add(0, pos, delta_pos)
    handle = act.add_after(model, layer, full)
    try:
        return model(input_ids=ids).logits[0, pos].float()
    finally:
        handle.remove()


@torch.no_grad()
def base_logp(s: Setup, it: Dict) -> torch.Tensor:
    return torch.log_softmax(_logits(s.before, it["ids"], it["pos"], s.layer, None), -1)


@torch.no_grad()
def kl_per_position(s: Setup, it: Dict, logp: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    q = torch.log_softmax(_logits(s.before, it["ids"], it["pos"], s.layer, delta), -1)
    return (logp.exp() * (logp - q)).sum(-1)


def quadratic(s: Setup, it: Dict, logp: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    """Per position 1/2 (Jv)^T F_z (Jv), the second-order KL of the patch `delta` (exact JVP)"""
    from torch.func import jvp

    def fn(d):
        return _logits(s.before, it["ids"], it["pos"], s.layer, d)

    with torch.no_grad():
        _, jv = jvp(fn, (torch.zeros_like(delta),), (delta,))
    p = logp.exp()
    mean = (p * jv).sum(-1, keepdim=True)
    return 0.5 * (p * (jv - mean) ** 2).sum(-1)


def stream_fisher(s: Setup, it: Dict, samples: int = 2, generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """sum over positions of g g^T, g = d log p(y) / d h_t at layer 22 with y ~ p (Monte Carlo), [width, width]

    This is the diagonal (same position) block of the Fisher in the stream, which the patches mostly live in.
    """
    ids, pos = it["ids"], it["pos"]
    width = it["hb"].shape[-1]
    G = torch.zeros(width, width, device=ids.device)
    for _ in range(samples):
        holder = {}

        def keep(_m, _i, out):
            h = (out[0] if isinstance(out, tuple) else out).detach().requires_grad_(True)
            holder["h"] = h
            return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h

        handle = s.before.model.layers[s.layer].register_forward_hook(keep)
        try:
            with torch.enable_grad():
                logits = s.before(input_ids=ids).logits[0, pos].float()
                logp = torch.log_softmax(logits, -1)
                y = torch.multinomial(logp.exp().detach(), 1, generator=generator).squeeze(-1)
                logp.gather(-1, y[:, None]).sum().backward(inputs=[holder["h"]])
        finally:
            handle.remove()
        g = holder["h"].grad[0, pos].float()
        G += g.T @ g
    return G / samples


def kl_grad(s: Setup, it: Dict, logp: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    """d/d delta of sum over positions of KL(before || patched by delta), [positions, width]"""
    d = delta.detach().clone().requires_grad_(True)
    with torch.enable_grad():
        q = torch.log_softmax(_logits(s.before, it["ids"], it["pos"], s.layer, d), -1)
        kl = (logp.exp() * (logp - q)).sum()
        (g,) = torch.autograd.grad(kl, d)
    return g


def integrated(s: Setup, it: Dict, logp: torch.Tensor, path: torch.Tensor, steps: int) -> torch.Tensor:
    """Mean gradient along alpha * path (midpoint rule): <result, path> sums to KL(path) (completeness)"""
    g = torch.zeros_like(path)
    for k in range(steps):
        g += kl_grad(s, it, logp, (k + 0.5) / steps * path)
    return g / steps


def rotation_planes(R: torch.Tensor):
    """Real Schur form of the orthogonal R (row convention h -> h R): R = Q T Q^T with T block diagonal.

    Returns Q [width, width], the blocks as (start, size) and each block's angle in degrees. Plane k acts on the
    columns Q[:, start:start+size]; a 1x1 block is a fixed (+1) or reflected (-1) direction."""
    import scipy.linalg

    T, Q = scipy.linalg.schur(R.double().cpu().numpy(), output="real")
    blocks, i, d = [], 0, T.shape[0]
    while i < d:
        size = 2 if i + 1 < d and abs(T[i + 1, i]) > 1e-10 else 1
        B = T[i:i + size, i:i + size]
        angle = float(np.degrees(np.arccos(np.clip(np.trace(B) / size, -1, 1))))
        blocks.append((i, size, angle))
        i += size
    return torch.tensor(Q, dtype=torch.float32), torch.tensor(T, dtype=torch.float32), blocks


def plane_parts(h: torch.Tensor, Q: torch.Tensor, T: torch.Tensor, blocks) -> torch.Tensor:
    """h (R - I) split per plane: [planes, positions, width], summing to h (R - I) exactly"""
    z = h @ Q                                   # coordinates in the Schur basis
    dz = z @ T - z                              # T is block diagonal, so each block only mixes its own coords
    parts = []
    for start, size, _ in blocks:
        parts.append(dz[:, start:start + size] @ Q[:, start:start + size].T)
    return torch.stack(parts)
