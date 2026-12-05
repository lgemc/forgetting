"""Where would GPM have room? The overlap of the two tasks' layer inputs in the LLM, layer by layer.

Level A (src/toy/RESULTS.md) says parameter-space protection (GPM, EWC) works only when the new task's layer inputs
keep energy outside the old task's input span, and that with shared support (input noise) GPM blocks everything.
This measures that quantity in Qwen3-0.6B at theta_A (the tool use checkpoint, before the science stage).

For every block and every linear input site
  attn_in  (input of q/k/v_proj, width 1024)    o_in    (input of o_proj, 2048)
  mlp_in   (input of gate/up_proj, 1024)         down_in (input of down_proj, 3072)
it accumulates the second moment C = sum x x^T over every position but 0 (the attention sink) of four text sets:
  A  = tool use demonstrations (half),  A2 = the other half (same-task control),
  B  = science demonstrations,          W  = WikiText test passages (general text).
Then, with M_A(eps) the top eigenvectors of C_A holding an eps share of its energy (GPM's basis):
  k_A(eps)           = dim M_A / width
  blocked_S(eps)     = tr(M_A^T C_S M_A) / tr(C_S): the share of set S's input energy GPM would remove from S's update
  free_B(eps)        = 1 - blocked_B(eps): the room left to learn B
  excess_B(eps)      = blocked_A2 - blocked_B: B's energy outside A's span beyond what a fresh sample of A also has
                       there. free_B alone cannot tell signal from noise (toy: 0.020 clean at rho_in 0.99, where GPM
                       works; 0.026 with noise at rho_in 0, where it fails); the excess can (~0 with noise).
both raw (as GPM uses them) and centered (C - n mu mu^T: without the mean / outlier direction that dominates raw energy).

Toy reference (layer-1 inputs, eps = 0.99; `--toy` recomputes it from the toy's own sampler): clean, free_B =
1 - rho_in^2 and k_A = 0.1: 0.10 at rho_in 0.95 (GPM gain +1.42), 0.01 at 0.995 (+1.05, valid 14/15), 0.002 at 0.999
(+0.05, valid 5/15). With sigma_in = 0.3, k_A = 0.98 and free_B = 0.01-0.026 at every rho_in, but it is noise: GPM has
no valid point from rho_in 0.8.

Predictions (written before running, 2026-12-05):
  P1  raw blocked_B(0.99) >= 0.98 at most sites and layers: the tasks share input support, as in grid c.
  P2  excess_B(0.99) < 0.01 at most sites and layers: science inputs are about as covered by tool use's span as
      more tool use is (the noisy-toy signature), not the clean-toy one.
  P3  centering lowers blocked_B but it stays >= 0.9 in most layers.
  P4  if any site has room (free_B > 0.02), it is down_in, the widest and sparsest input.
If P1-P3 hold, GPM in the LLM is the noisy-toy regime and is not worth running; the function-space arm (kl_old)
stays the only one.

Usage: python src/experiments/input_overlap.py [--ckpt sft-tooluse] [--seqs 1200] [--toy]
Output: artifacts/input-overlap/<ckpt>/summary.json
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from core import data, hub  # noqa: E402

SITES = {  # name -> (module path inside a decoder layer, width attribute)
    "attn_in": "self_attn.q_proj",
    "o_in": "self_attn.o_proj",
    "mlp_in": "mlp.gate_proj",
    "down_in": "mlp.down_proj",
}
EPS = (0.9, 0.99, 0.999)
SETS = ("A", "A2", "B", "W")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def get_module(layer, path):
    m = layer
    for part in path.split("."):
        m = getattr(m, part)
    return m


class Moments:
    """Running sum x x^T, sum x and count per (layer, site), in float64, fed in float32 chunks."""

    def __init__(self, n_layers, widths, device):
        self.C = {(l, s): torch.zeros(w, w, dtype=torch.float64, device=device)
                  for l in range(n_layers) for s, w in widths.items()}
        self.mu = {k: torch.zeros(v.shape[0], dtype=torch.float64, device=device) for k, v in self.C.items()}
        self.n = {k: 0 for k in self.C}

    def add(self, key, x):  # x [tokens, width]
        x = x.float()
        self.C[key] += (x.T @ x).double()
        self.mu[key] += x.sum(0).double()
        self.n[key] += x.shape[0]


def texts_for(tokenizer, seqs, seed):
    rng = random.Random(seed)
    tool = data.training_texts("tooluse", tokenizer)
    rng.shuffle(tool)
    sci = data.training_texts("science", tokenizer)
    rng.shuffle(sci)
    half = min(seqs, len(tool) // 2)
    return {"A": tool[:half], "A2": tool[half:2 * half], "B": sci[:seqs],
            "W": data.wikitext_passages(count=min(seqs, 400))}


def accumulate(model, tokenizer, texts, max_len, device):
    layers = model.model.layers
    widths = {s: get_module(layers[0], p).in_features for s, p in SITES.items()}
    mom = Moments(len(layers), widths, device)
    current = {}
    handles = []
    for li, layer in enumerate(layers):
        for s, p in SITES.items():
            def pre(_m, inputs, li=li, s=s):
                x = inputs[0][0, 1:]            # one sequence per forward; drop position 0
                mom.add((li, s), x)
            handles.append(get_module(layer, p).register_forward_pre_hook(pre))
    try:
        for i, t in enumerate(texts):
            ids = tokenizer(t, return_tensors="pt", truncation=True, max_length=max_len).input_ids.to(device)
            with torch.no_grad():
                model(input_ids=ids)
            if (i + 1) % 200 == 0:
                log(f"  {i + 1}/{len(texts)}")
    finally:
        for h in handles:
            h.remove()
    return mom


def basis(C, eps):
    lam, V = torch.linalg.eigh(C.cpu())
    lam, V = lam.flip(0).clamp_min(0), V.flip(1)
    cum = lam.cumsum(0) / lam.sum()
    return {e: V[:, : int((cum < e).sum()) + 1] for e in eps}


def blocked(M, C):
    C = C.cpu()
    return float(torch.trace(M.T @ C @ M) / torch.trace(C))


def analyse(moms, n_layers):
    out = []
    for l in range(n_layers):
        for s in SITES:
            row = {"layer": l, "site": s}
            for centered in (False, True):
                Cs = {}
                for name in SETS:
                    m = moms[name]
                    C = m.C[(l, s)]
                    if centered:
                        mu = m.mu[(l, s)] / m.n[(l, s)]
                        C = C - m.n[(l, s)] * torch.outer(mu, mu)
                    Cs[name] = C
                width = Cs["A"].shape[0]
                bases = {name: basis(Cs[name], EPS) for name in ("A", "B")}
                tag = "c" if centered else "raw"
                for e in EPS:
                    M = bases["A"][e]
                    row[f"{tag}_kA_{e}"] = M.shape[1] / width
                    row[f"{tag}_kB_{e}"] = bases["B"][e].shape[1] / width
                    for name in ("A2", "B", "W"):
                        row[f"{tag}_blocked_{name}_{e}"] = blocked(M, Cs[name])
                    MB = bases["B"][e]
                    row[f"{tag}_cos2_AB_{e}"] = float((M.T.double() @ MB.double()).pow(2).sum()
                                                      / min(M.shape[1], MB.shape[1]))
            out.append(row)
        log(f"layer {l}: raw blocked_B(0.99) " + " ".join(
            f"{r['site']}={r['raw_blocked_B_0.99']:.4f}" for r in out[-len(SITES):]) + " | centered " + " ".join(
            f"{r['site']}={r['c_blocked_B_0.99']:.4f}" for r in out[-len(SITES):]))
    return out


def toy_reference():
    """free_B on the toy's layer-1 inputs, from its own sampler, for the grid-a/b/c rho values"""
    sys.path.insert(0, str(ROOT / "src"))
    from toy.teacher_student import Cell
    import yaml
    rows = []
    for cfg_name, rhos in (("grid-a", [0.0, 0.5, 0.8, 0.95]), ("grid-b", [0.99, 0.995, 0.999]),
                           ("grid-c", [0.0, 0.5, 0.8, 0.95, 0.99])):
        c = yaml.safe_load(open(ROOT / f"src/toy/configs/{cfg_name}.yaml"))
        for r in rhos:
            cell = Cell(c, r, 0.0, 0.0, 0)
            xa, _ = cell.sample("A", 20000)
            xa2, _ = cell.sample("A", 20000)
            xb, _ = cell.sample("B", 20000)
            CA, CA2, CB = (xa.T @ xa).double(), (xa2.T @ xa2).double(), (xb.T @ xb).double()
            B = basis(CA, EPS)
            rows.append({"grid": cfg_name, "rho_in": r, **{f"free_B_{e}": 1 - blocked(B[e], CB) for e in EPS},
                         **{f"excess_B_{e}": blocked(B[e], CA2) - blocked(B[e], CB) for e in EPS},
                         **{f"kA_{e}": B[e].shape[1] / CA.shape[0] for e in EPS}})
    for x in rows:
        print(x)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="sft-tooluse")
    ap.add_argument("--seqs", type=int, default=1200)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--toy", action="store_true", help="only print the toy reference numbers")
    a = ap.parse_args()
    out_dir = ROOT / "artifacts" / "input-overlap" / a.ckpt
    out_dir.mkdir(parents=True, exist_ok=True)
    if a.toy:
        json.dump(toy_reference(), open(out_dir.parent / "toy-reference.json", "w"), indent=1)
        return
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = hub.load_tokenizer()
    model = hub.load_model(a.ckpt, device=device)
    texts = texts_for(tok, a.seqs, a.seed)
    log(f"{a.ckpt}: " + ", ".join(f"{k}={len(v)}" for k, v in texts.items()))
    moms = {}
    for name in SETS:
        log(f"set {name}")
        moms[name] = accumulate(model, tok, texts[name], a.max_len, device)
    tokens = {name: moms[name].n[(0, "attn_in")] for name in SETS}
    log("tokens", tokens)
    del model
    torch.cuda.empty_cache()
    rows = analyse(moms, len(next(iter(moms.values())).C) // len(SITES))
    json.dump({"ckpt": a.ckpt, "seqs": a.seqs, "tokens": tokens, "eps": EPS, "rows": rows},
              open(out_dir / "summary.json", "w"), indent=1)
    log("wrote", out_dir / "summary.json")


if __name__ == "__main__":
    main()
