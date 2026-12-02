"""Run one Fisher test from a YAML run file: `python src/experiments/fisher_run.py src/experiments/configs/fisher/<run>.yaml`

Every parameter is in the run file; outputs go to artifacts/fisher/<run name>/ (summary.json + arrays).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from core import fisher  # noqa: E402

KNOWN = {"layer", "R_file", "save_basis", "layers", "steps", "conditions", "gpu_memory_utilization", "budget", "test", "method", "limit", "append_eos", "alphas", "seed", "samples", "eval_limit", "top_k", "top"}
CC = ["full", "cc_rest", "cc_rot", "cc_rand", "R_rest", "R_rot", "shift", "full_minus_shift"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def get_R(s, cfg, out_root):
    if cfg.get("R_file"):
        # an R written by mi-lab's phase4_rotdir_prep (e.g. from SFT's step-22 checkpoint, at any layer)
        from safetensors import safe_open
        with safe_open(cfg["R_file"], framework="pt") as f:
            meta = f.metadata()
            R = f.get_tensor("R").float()
        if int(meta["layer"]) != s.layer:
            raise SystemExit(f"R_file is for layer {meta['layer']}, the run is at layer {s.layer}")
        angles = torch.linalg.eigvals(R).angle().abs()
        return {"R": R, "explained": float("nan"), "mean_angle_deg": float(angles.mean() * 180 / np.pi),
                "mean_shift": torch.zeros(R.shape[0])}
    path = out_root / f"R-{cfg['method']}.pt"
    if path.exists():
        return torch.load(path)
    log("fitting R over all answer tokens")
    rows = fisher.answers(s, cfg["method"], None, append_eos=False)
    got = fisher.fit_R(s, rows)
    torch.save(got, path)
    log(f"R: explained {got['explained']:.3f}, tokens {got['tokens']}, mean angle {got['mean_angle_deg']:.2f} deg")
    return got


def items(s, cfg):
    for i, row in enumerate(fisher.answers(s, cfg["method"], cfg.get("limit"), cfg.get("append_eos", True))):
        it = fisher.item_streams(s, row)
        if it is None:
            continue
        eos = torch.zeros(len(it["targets"]), dtype=torch.bool)
        if cfg.get("append_eos", True):
            eos[-1] = it["targets"][-1] == s.tokenizer.convert_tokens_to_ids("<|im_end|>")
        it["eos"] = eos
        it["index"] = i
        yield it


def shares(per_item, key_ref="full"):
    ref = np.array([r[key_ref] for r in per_item])
    ok = ref > 1e-6
    return {k: float(np.array([r[k] for r in per_item])[ok].sum() / ref[ok].sum()) for k in per_item[0]}


def run_scaling(s, cfg, R, out):
    alphas = cfg["alphas"]
    body, eos_part, per_pos = [], [], {k: [] for k in CC}
    meta = {"item": [], "target": [], "eos": []}
    for n, it in enumerate(items(s, cfg)):
        logp = fisher.base_logp(s, it)
        P = fisher.patches(s, it, R["R"].to(it["hb"].device), R["mean_shift"])
        rb, re = {}, {}
        for k, v in P.items():
            for a in alphas:
                kl = fisher.kl_per_position(s, it, logp, a * v).cpu()
                rb[f"{k}@{a}"] = float(kl[~it["eos"]].sum())
                re[f"{k}@{a}"] = float(kl[it["eos"]].sum())
                if a == 1.0:
                    per_pos[k].append(kl.numpy())
        body.append(rb)
        eos_part.append(re)
        meta["item"] += [it["index"]] * len(it["targets"])
        meta["target"] += it["targets"]
        meta["eos"] += it["eos"].tolist()
        if n % 50 == 0:
            log(f"item {n}")
    ref = "full@1.0"
    tot_body = {k: float(sum(r[k] for r in body)) for k in body[0]}
    tot_eos = {k: float(sum(r[k] for r in eos_part)) for k in eos_part[0]}
    summary = {"items": len(body), "tokens_body": int(len(meta["eos"]) - sum(meta["eos"])),
               "eos_tokens": int(sum(meta["eos"])),
               "share_of_full_body": {k: v / tot_body[ref] for k, v in tot_body.items()},
               "share_of_full_with_eos": {k: (tot_body[k] + tot_eos[k]) / (tot_body[ref] + tot_eos[ref])
                                          for k in tot_body},
               "eos_fraction_of_kl": {k: tot_eos[k] / max(tot_body[k] + tot_eos[k], 1e-12) for k in tot_body},
               "quadratic_ratio_body": {}, "mean_kl_body_full": tot_body[ref] / (len(meta["eos"]) - sum(meta["eos"]))}
    # KL(alpha v) / (alpha^2 KL(v)): 1 for every alpha in the quadratic regime
    for k in CC:
        summary["quadratic_ratio_body"][k] = {a: tot_body[f"{k}@{a}"] / (a * a * tot_body[f"{k}@1.0"])
                                              for a in alphas}
    np.savez_compressed(out / "per_position.npz", **{k: np.concatenate(v) for k, v in per_pos.items()},
                        **{k: np.array(v) for k, v in meta.items()})
    return summary


def run_quadratic(s, cfg, R, out):
    keys = ["full", "cc_rest", "cc_rot", "cc_rand", "R_rest", "R_rot", "shift"]
    Q, K = {k: [] for k in keys}, {k: [] for k in keys}
    meta = {"item": [], "target": [], "eos": []}
    for n, it in enumerate(items(s, cfg)):
        logp = fisher.base_logp(s, it)
        P = fisher.patches(s, it, R["R"].to(it["hb"].device), R["mean_shift"])
        for k in keys:
            Q[k].append(fisher.quadratic(s, it, logp, P[k]).cpu().numpy())
            K[k].append(fisher.kl_per_position(s, it, logp, P[k]).cpu().numpy())
        meta["item"] += [it["index"]] * len(it["targets"])
        meta["target"] += it["targets"]
        meta["eos"] += it["eos"].tolist()
        if n % 50 == 0:
            log(f"item {n}")
    Q = {k: np.concatenate(v) for k, v in Q.items()}
    K = {k: np.concatenate(v) for k, v in K.items()}
    eos = np.array(meta["eos"])
    summary = {"items": len(set(meta["item"]))}
    for name, mask in [("body", ~eos), ("with_eos", np.ones_like(eos)), ("eos_only", eos)]:
        if mask.sum() == 0:
            continue
        q = {k: float(Q[k][mask].sum()) for k in keys}
        kk = {k: float(K[k][mask].sum()) for k in keys}
        d = {"Q_share": {k: q[k] / q["full"] for k in keys},
             "KL_share": {k: kk[k] / kk["full"] for k in keys},
             "KL_over_Q": {k: kk[k] / max(q[k], 1e-12) for k in keys}}
        for tag, rest, rot in [("cc", "cc_rest", "cc_rot"), ("R", "R_rest", "R_rot")]:
            cross = q["full"] - q[rest] - q[rot]                      # = (Jr)^T F (Ja), times 1 (both halves)
            d[f"{tag}_cross_share_Q"] = cross / q["full"]
            d[f"{tag}_cosG"] = cross / (2 * np.sqrt(q[rest] * q[rot]))
            crossK = kk["full"] - kk[rest] - kk[rot]
            d[f"{tag}_cross_share_KL"] = crossK / kk["full"]
            d[f"{tag}_cosG_from_KL"] = crossK / (2 * np.sqrt(kk[rest] * kk[rot]))
        summary[name] = d
    # how well the second order tracks the measured KL token by token
    for k in keys:
        a, b = Q[k][~eos], K[k][~eos]
        summary.setdefault("token_corr_Q_vs_KL", {})[k] = float(np.corrcoef(a, b)[0, 1])
    np.savez_compressed(out / "per_position.npz", **{f"Q_{k}": v for k, v in Q.items()},
                        **{f"KL_{k}": v for k, v in K.items()}, **{k: np.array(v) for k, v in meta.items()})
    return summary


def run_spectrum(s, cfg, R, out):
    gen = torch.Generator(device="cuda").manual_seed(cfg["seed"])
    width = s.coder.config.width
    G = torch.zeros(width, width, device="cuda")
    tokens = 0
    est_cfg = {**cfg, "limit": cfg["limit"]}
    for n, it in enumerate(items(s, est_cfg)):
        G += fisher.stream_fisher(s, it, cfg["samples"], gen)
        tokens += len(it["targets"])
        if n % 50 == 0:
            log(f"G item {n}")
    G /= tokens
    evals, evecs = torch.linalg.eigh(G)
    evals, evecs = evals.flip(0), evecs.flip(1)
    torch.save({"G": G.cpu(), "evals": evals.cpu(), "evecs": evecs.cpu(), "tokens": tokens}, out / "G.pt")
    trace = float(evals.sum())
    eff_rank = float(evals.sum() ** 2 / (evals ** 2).sum())
    keys = ["full", "cc_rest", "cc_rot", "cc_rand", "R_rest", "R_rot", "shift"]
    energy = {k: {kk: 0.0 for kk in cfg["top_k"]} for k in keys}
    norm2 = {k: 0.0 for k in keys}
    vGv = {k: 0.0 for k in keys}
    eval_cfg = {**cfg, "limit": cfg.get("eval_limit")}
    for n, it in enumerate(items(s, eval_cfg)):
        P = fisher.patches(s, it, R["R"].to(it["hb"].device), R["mean_shift"])
        for k in keys:
            v = P[k]
            proj = v @ evecs
            norm2[k] += float((v ** 2).sum())
            vGv[k] += float(((v @ G) * v).sum())
            for kk in cfg["top_k"]:
                energy[k][kk] += float((proj[:, :kk] ** 2).sum())
        if n % 100 == 0:
            log(f"eval item {n}")
    summary = {"tokens_for_G": tokens, "trace": trace, "effective_rank": eff_rank,
               "top_eigvals_share": {kk: float(evals[:kk].sum() / evals.sum()) for kk in cfg["top_k"]},
               "alignment": {k: vGv[k] / (norm2[k] * trace / width) for k in keys},
               "energy_in_top_k": {k: {kk: energy[k][kk] / norm2[k] for kk in cfg["top_k"]} for k in keys},
               "random_energy_in_top_k": {kk: kk / width for kk in cfg["top_k"]},
               "vGv_share_of_full": {k: vGv[k] / vGv["full"] for k in keys}}
    return summary


def run_latents(s, cfg, R, out):
    """Integrated gradients of KL(before || patched) along the full change: an additive split of the full damage
    into the rotation (crosscoder and R) and the rest, per position and per latent; and along the rotation alone"""
    steps = cfg["steps"]
    L = s.perp.shape[0]
    c_full = torch.zeros(L, device="cuda")   # latent j's turn, inside the full change
    c_solo = torch.zeros(L, device="cuda")   # latent j's turn, the rotation alone
    fires = torch.zeros(L, device="cuda")
    rows = []
    where = {}
    for n, it in enumerate(items(s, cfg)):
        logp = fisher.base_logp(s, it)
        P = fisher.patches(s, it, R["R"].to(it["hb"].device), R["mean_shift"])
        gF = fisher.integrated(s, it, logp, P["full"], steps)
        gR = fisher.integrated(s, it, logp, P["cc_rot"], steps)
        kl_full = fisher.kl_per_position(s, it, logp, P["full"])
        kl_rot = fisher.kl_per_position(s, it, logp, P["cc_rot"])
        per_full = it["f"] * (gF @ s.perp.T)              # [positions, latents]
        c_full += per_full.sum(0)
        c_solo += (it["f"] * (gR @ s.perp.T)).sum(0)
        fires += (it["f"] > 0).float().sum(0)
        first = torch.zeros(len(it["targets"]), dtype=torch.bool, device="cuda")
        first[min(4, len(first) - 1)] = True
        for name, m in [("first", first), ("other", ~first & ~it["eos"].cuda())]:
            rows.append({"item": it["index"], "part": name,
                         "kl_full": float(kl_full[m].sum()), "kl_rot": float(kl_rot[m].sum()),
                         "ig_cc_rot": float((gF * P["cc_rot"])[m].sum()), "ig_cc_rest": float((gF * P["cc_rest"])[m].sum()),
                         "ig_R_rot": float((gF * P["R_rot"])[m].sum()), "ig_R_rest": float((gF * P["R_rest"])[m].sum()),
                         "ig_solo_rot": float((gR * P["cc_rot"])[m].sum())})
        top = per_full.max(0)
        for j in torch.nonzero(top.values > 0).flatten().tolist():
            val = float(top.values[j])
            if j not in where or val > where[j][0]:
                t = int(top.indices[j])
                p_ = int(it["pos"][t])
                where[j] = (val, it["targets"][t], it["ids"][0, max(0, p_ - 12): p_ + 1].tolist())
        if n % 50 == 0:
            log(f"item {n}")
    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(out / "per_item.csv", index=False)
    summary = {}
    for name, part in [("all", df), ("first", df[df.part == "first"]), ("other", df[df.part == "other"])]:
        t = part.sum(numeric_only=True)
        summary[name] = {"kl_full": float(t.kl_full),
                         "completeness": float((t.ig_cc_rot + t.ig_cc_rest) / t.kl_full),
                         "rot_share_cc": float(t.ig_cc_rot / t.kl_full), "rest_share_cc": float(t.ig_cc_rest / t.kl_full),
                         "rot_share_R": float(t.ig_R_rot / t.kl_full), "rest_share_R": float(t.ig_R_rest / t.kl_full),
                         "solo_rot_over_full": float(t.kl_rot / t.kl_full),
                         "solo_completeness": float(t.ig_solo_rot / max(t.kl_rot, 1e-12))}
    tok = s.tokenizer
    raw = s.coder.decoder().detach().float() / s.coder.scales.view(1, -1, 1)
    cosang = torch.nn.functional.cosine_similarity(raw[:, s.a], raw[:, s.b], dim=-1)
    tot = float(c_full.sum())
    top = []
    for j in torch.argsort(c_full, descending=True)[: cfg["top"]].tolist():
        w = where.get(j)
        top.append({"latent": j, "share_of_rotation_in_full": float(c_full[j] / tot),
                    "share_of_rotation_alone": float(c_solo[j] / c_solo.sum()), "fires": int(fires[j]),
                    "angle_deg": float(torch.rad2deg(torch.arccos(cosang[j].clamp(-1, 1)))),
                    "context": tok.decode(w[2]) if w else None, "next": tok.decode([w[1]]) if w else None})
    c = np.sort(c_full.cpu().numpy())[::-1]
    pos = c[c > 0]
    summary["latents"] = {"for_50pct": int(np.searchsorted(np.cumsum(pos) / c.sum(), 0.5) + 1),
                          "for_80pct": int(np.searchsorted(np.cumsum(pos) / c.sum(), 0.8) + 1),
                          "negative_share": float(-c[c < 0].sum() / c.sum()), "eligible": int(s.mask.sum()),
                          "top": top}
    np.save(out / "c_full.npy", c_full.cpu().numpy())
    np.save(out / "c_solo.npy", c_solo.cpu().numpy())
    return summary


def run_layers(s, cfg, out):
    """The full change of one layer's stream, (after - before) at the answer positions, patched into the model
    before the stage at that layer: KL(before || patched) on the first answer token, the end of turn, the rest"""
    from core import activations as act

    rows = []
    for n, it in enumerate(items(s, cfg)):
        logp = fisher.base_logp(s, it)
        first = torch.zeros(len(it["targets"]), dtype=torch.bool)
        first[min(4, len(first) - 1)] = True
        parts = {"first": first, "eos": it["eos"], "other": ~first & ~it["eos"]}
        for L in cfg["layers"]:
            with torch.no_grad():
                hb = act.stream_at(s.before, it["ids"], L)[0, it["pos"]].float()
                ha = act.stream_at(s.after, it["ids"], L)[0, it["pos"]].float()
                n_ = it["ids"].shape[1]
                full = torch.zeros(n_, hb.shape[-1], device=hb.device).index_add(0, it["pos"], ha - hb)
                handle = act.add_after(s.before, L, full)
                try:
                    q = torch.log_softmax(s.before(input_ids=it["ids"]).logits[0, it["pos"]].float(), -1)
                finally:
                    handle.remove()
                kl = (logp.exp() * (logp - q)).sum(-1).cpu()
                eos_id = s.tokenizer.convert_tokens_to_ids("<|im_end|>")
                p_eos = float(q[-1, eos_id].exp()) if bool(it["eos"][-1]) else float("nan")
            row = {"item": it["index"], "layer": L, "p_eos_patched": p_eos}
            row.update({f"kl_{k}": float(kl[m].sum()) for k, m in parts.items()})
            rows.append(row)
        if n % 100 == 0:
            log(f"item {n}")
    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(out / "per_item.csv", index=False)
    g = df.groupby("layer")
    summary = {"by_layer": {int(L): {"kl_first_mean": float(x.kl_first.mean()), "kl_eos_mean": float(x.kl_eos.mean()),
                                     "kl_other_sum_per_item": float(x.kl_other.mean()),
                                     "p_eos_patched_mean": float(x.p_eos_patched.mean()),
                                     "frac_p_eos_below_half": float((x.p_eos_patched < 0.5).mean())}
                            for L, x in g}}
    return summary


def concentration(c):
    c = np.asarray(c, dtype=float)
    pos = np.sort(c[c > 0])[::-1]
    cum = np.cumsum(pos) / c.sum()
    return {"units": int(len(c)), "for_50pct": int(np.searchsorted(cum, 0.5) + 1),
            "for_80pct": int(np.searchsorted(cum, 0.8) + 1),
            "top1_share": float(pos[0] / c.sum()), "top5_share": float(pos[:5].sum() / c.sum()),
            "participation_ratio": float(np.abs(c).sum() ** 2 / (c ** 2).sum()),
            "negative_share": float(-c[c < 0].sum() / c.sum())}


def run_planes(s, cfg, R, out):
    """IG of KL(before || patched) along the full change, attributed to each rotation plane of R (real Schur form),
    and along R's rotation alone; compared with the per-latent concentration of `latents/`"""
    Q, T, blocks = fisher.rotation_planes(R["R"])
    Q, T = Q.cuda(), T.cuda()
    owner = torch.zeros(Q.shape[0], dtype=torch.long, device="cuda")
    for k, (start, size, _) in enumerate(blocks):
        owner[start:start + size] = k
    K = len(blocks)
    c_full, c_solo, c_first = (torch.zeros(K, device="cuda") for _ in range(3))
    best = {}
    tot_full = tot_rotfull = 0.0
    for n, it in enumerate(items(s, cfg)):
        logp = fisher.base_logp(s, it)
        P = fisher.patches(s, it, R["R"].cuda(), R["mean_shift"])
        gF = fisher.integrated(s, it, logp, P["full"], cfg["steps"])
        gR = fisher.integrated(s, it, logp, P["R_rot"], cfg["steps"])
        z = it["hb"] @ Q
        dz = z @ T - z
        per_full = torch.zeros(len(it["targets"]), K, device="cuda").index_add_(1, owner, (gF @ Q) * dz)
        per_solo = torch.zeros(len(it["targets"]), K, device="cuda").index_add_(1, owner, (gR @ Q) * dz)
        c_full += per_full.sum(0)
        c_solo += per_solo.sum(0)
        c_first += per_full[min(4, len(it["targets"]) - 1)]
        tot_full += float((gF * P["full"]).sum())
        tot_rotfull += float((gF * P["R_rot"]).sum())
        top = per_full.max(0)
        for k in torch.argsort(top.values, descending=True)[:20].tolist():
            val = float(top.values[k])
            if k not in best or val > best[k][0]:
                t = int(top.indices[k])
                p_ = int(it["pos"][t])
                best[k] = (val, it["targets"][t], it["ids"][0, max(0, p_ - 12): p_ + 1].tolist())
        if n % 50 == 0:
            log(f"item {n}")
    cf = c_full.cpu().numpy()
    angles = np.array([b[2] for b in blocks])
    order = np.argsort(cf)[::-1]
    tok = s.tokenizer
    top = []
    for k in order[: cfg["top"]]:
        w = best.get(int(k))
        top.append({"plane": int(k), "angle_deg": float(angles[k]), "share_of_rotation_in_full": float(cf[k] / cf.sum()),
                    "share_of_rotation_alone": float(c_solo[k] / c_solo.sum()),
                    "share_first_token": float(c_first[k] / c_first.sum()),
                    "context": tok.decode(w[2]) if w else None, "next": tok.decode([w[1]]) if w else None})
    summary = {"planes": K, "rotation_share_of_full": tot_rotfull / tot_full,
               "angle_mean": float(angles.mean()), "angle_damage_corr": float(np.corrcoef(angles, cf)[0, 1]),
               "planes_concentration": concentration(cf), "planes_concentration_alone": concentration(c_solo.cpu().numpy()),
               "top": top}
    # the same yardstick on the crosscoder's latents (from the latents run), and where the top latents' turns sit
    lat_path = ROOT / "artifacts" / "fisher" / ("latents" if cfg["method"] == "sft" else f"latents-{cfg['method']}") / "c_full.npy"
    if lat_path.exists() and s.layer == s.coder.config.layer:
        cl = np.load(lat_path)
        summary["latents_concentration"] = concentration(cl[cl != 0])
        rank = {int(k): r for r, k in enumerate(order)}
        match = []
        for j in np.argsort(cl)[::-1][:10]:
            u = torch.nn.functional.normalize(s.perp[int(j)], dim=0)
            energy = torch.zeros(K, device="cuda").index_add_(0, owner, (u @ Q) ** 2)
            kbest = int(energy.argmax())
            match.append({"latent": int(j), "latent_share": float(cl[j] / cl.sum()), "best_plane": kbest,
                          "energy_in_best_plane": float(energy[kbest]), "best_plane_damage_rank": rank[kbest],
                          "energy_in_top10_damage_planes": float(energy[torch.as_tensor(order[:10].copy(), device="cuda")].sum())})
        summary["top_latents_in_planes"] = match
    np.save(out / "c_planes.npy", cf)
    if cfg.get("save_basis"):
        # the damage planes in order, for a training-time projection: basis [width, 2 * planes] and angles
        cols, kept = [], []
        for k in order[: cfg["save_basis"]]:
            start, size, _ = blocks[int(k)]
            cols.append(Q[:, start:start + size].cpu())
            kept.append(int(k))
        from safetensors.torch import save_file
        save_file({"basis": torch.cat(cols, 1).contiguous(), "planes": torch.tensor(kept),
                   "sizes": torch.tensor([blocks[k][1] for k in kept]),
                   "damage_share": torch.tensor(cf[order[: cfg["save_basis"]]] / cf.sum())},
                  str(out / "basis.safetensors"),
                  metadata={"layer": str(s.layer), "method": cfg["method"], "R_file": str(cfg.get("R_file", ""))})
    return summary


def run_reconstruction(s, cfg, R, out):
    """How much of the stage's change of the stream the crosscoder reconstructs, and how much of the damage lives in
    what it does not (the dark matter), with IG along the full change"""
    acc = {k: 0.0 for k in ["err_b", "ss_b", "err_a", "ss_a", "dh_err", "dh_ss", "dh_cc_ss", "dh_dot"]}
    s1b = s2b = None
    ntok = 0
    ig = {k: 0.0 for k in ["full", "cc_explained", "dark", "cc_rot", "R_rot"]}
    for n, it in enumerate(fisher_items_recon(s, cfg)):
        e_b = it["stream_b"] - it["recon_b"]
        e_a = it["stream_a"] - it["recon_a"]
        dh_true = it["stream_a"] - it["stream_b"]
        dh_cc = it["recon_a"] - it["recon_b"]
        acc["err_b"] += float((e_b ** 2).sum()); acc["err_a"] += float((e_a ** 2).sum())
        acc["ss_b"] += float((it["stream_b"] ** 2).sum()); acc["ss_a"] += float((it["stream_a"] ** 2).sum())
        s1b = it["stream_b"].sum(0) if s1b is None else s1b + it["stream_b"].sum(0)
        ntok += len(it["targets"])
        acc["dh_err"] += float(((dh_true - dh_cc) ** 2).sum()); acc["dh_ss"] += float((dh_true ** 2).sum())
        acc["dh_cc_ss"] += float((dh_cc ** 2).sum()); acc["dh_dot"] += float((dh_true * dh_cc).sum())
        logp = fisher.base_logp(s, it)
        P = fisher.patches(s, it, R["R"].cuda(), R["mean_shift"])
        gF = fisher.integrated(s, it, logp, P["full"], cfg["steps"])
        dark = P["full"] - dh_cc
        for k, v in [("full", P["full"]), ("cc_explained", dh_cc), ("dark", dark), ("cc_rot", P["cc_rot"]),
                     ("R_rot", P["R_rot"])]:
            ig[k] += float((gF * v).sum())
        if n % 50 == 0:
            log(f"item {n}")
    mean_sq = float((s1b / ntok).pow(2).sum()) * ntok
    summary = {"tokens": ntok,
               "fvu_before": acc["err_b"] / (acc["ss_b"] - mean_sq), "rel_err_before": acc["err_b"] / acc["ss_b"],
               "rel_err_after": acc["err_a"] / acc["ss_a"],
               "change_explained": 1 - acc["dh_err"] / acc["dh_ss"],
               "change_cosine": acc["dh_dot"] / np.sqrt(acc["dh_ss"] * acc["dh_cc_ss"]),
               "change_norm_ratio": float(np.sqrt(acc["dh_cc_ss"] / acc["dh_ss"])),
               "ig_completeness": (ig["cc_explained"] + ig["dark"]) / ig["full"],
               "damage_share": {k: v / ig["full"] for k, v in ig.items()}}
    return summary


def fisher_items_recon(s, cfg):
    for i, row in enumerate(fisher.answers(s, cfg["method"], cfg.get("limit"), cfg.get("append_eos", True))):
        it = fisher.item_streams(s, row, with_reconstruction=True)
        if it is not None:
            it["index"] = i
            yield it


def run_prefill(cfg, out):
    """Greedy tool use eval with the answer forced to start with a given text (after the empty think block)"""
    from vllm import LLM, SamplingParams
    from core import data, hub

    items = data.eval_items("tooluse")[:cfg.get("limit")]
    summary = {}
    by_model = {}
    for c in cfg["conditions"]:
        by_model.setdefault(c["model"], []).append(c)
    for key, conds in by_model.items():
        path = str(hub.download(hub.CHECKPOINTS[key]))
        if not (Path(path) / "model.safetensors").exists():   # offline, the newest snapshot may hold only part of it
            import glob
            path = next(p for p in sorted(glob.glob(str(Path(path).parents[len(Path(hub.CHECKPOINTS[key]).parts)]
                                                          / "*" / hub.CHECKPOINTS[key])))
                        if (Path(p) / "model.safetensors").exists())
        llm = LLM(model=path, dtype="bfloat16", max_model_len=4096,
                  gpu_memory_utilization=cfg["gpu_memory_utilization"], enforce_eager=True,
                  tokenizer=hub.BASE_MODEL)
        tok = llm.get_tokenizer()
        params = SamplingParams(temperature=0.0, max_tokens=cfg["budget"], stop_token_ids=[tok.eos_token_id])
        # the exact prompts of the essay's evaluation (same for every checkpoint)
        base = [r["prompt"] for r in data.saved_answers(key, "tooluse")][:len(items)]
        for c in conds:
            pre = c["prefill"]
            outs = llm.generate([b + pre for b in base], params)
            rows = []
            for it, o in zip(items, outs):
                resp = pre + o.outputs[0].text
                rows.append({"response": resp, "correct": bool(data.score("tooluse", resp, it["answer"])),
                             "hit_budget": len(o.outputs[0].token_ids) >= cfg["budget"]})
            name = f"{key} | {pre!r}"
            summary[name] = {"accuracy": sum(r["correct"] for r in rows) / len(rows),
                             "hit_budget": sum(r["hit_budget"] for r in rows) / len(rows), "n": len(rows)}
            (out / f"{key}-{c['tag']}.json").write_text(json.dumps(rows, indent=1))
            log(name, summary[name])
        del llm
        import gc
        gc.collect()
        torch.cuda.empty_cache()
    return {"prefill": summary}


def main(path):
    cfg = yaml.safe_load(open(path))
    unknown = set(cfg) - KNOWN
    if unknown:
        raise SystemExit(f"unknown keys in {path}: {unknown}")
    name = Path(path).stem
    out_root = ROOT / "artifacts" / "fisher"
    out = out_root / name
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.get("seed", 0))
    log(f"run {name}: {cfg}")
    if cfg["test"] == "prefill":
        t0 = time.time()
        summary = {"config": cfg, **run_prefill(cfg, out), "seconds": time.time() - t0}
        (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
        log(json.dumps(summary, indent=1, default=float))
        return
    s = fisher.setup(cfg["method"], cfg.get("seed", 0), layer=cfg.get("layer"))
    R = get_R(s, cfg, out_root)
    t0 = time.time()
    if cfg["test"] == "scaling":
        summary = run_scaling(s, cfg, R, out)
    elif cfg["test"] == "quadratic":
        summary = run_quadratic(s, cfg, R, out)
    elif cfg["test"] == "spectrum":
        summary = run_spectrum(s, cfg, R, out)
    elif cfg["test"] == "planes":
        summary = run_planes(s, cfg, R, out)
    elif cfg["test"] == "reconstruction":
        summary = run_reconstruction(s, cfg, R, out)
    elif cfg["test"] == "layers":
        summary = run_layers(s, cfg, out)
    elif cfg["test"] == "latents":
        summary = run_latents(s, cfg, R, out)
    else:
        raise SystemExit(f"unknown test {cfg['test']}")
    summary = {"config": cfg, "R_explained": R["explained"], "R_mean_angle_deg": R["mean_angle_deg"],
               "seconds": time.time() - t0, **summary}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    log(json.dumps(summary, indent=1, default=float)[:6000])


if __name__ == "__main__":
    main(sys.argv[1])
