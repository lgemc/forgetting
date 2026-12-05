"""Level A of PROPOSAL.md: two-stage teacher-student regression with input, feature and readout similarity knobs.

One cell = (rho_in, rho_f, rho_r, seed). Stage A trains the student on teacher A, then every arm trains stage B
from the same theta_A. Writes one JSON per cell: final losses of every arm and lambda, the interpolation line,
and the r spectrum of the plain update in the generalized eigenbasis of (G_A, G_B).

Usage: python -m toy.teacher_student configs/grid-a.yaml [--workers 20] [--only rho_in=0.5,rho_f=1,rho_r=0]
"""
import argparse
import itertools
import json
import math
import os
import time
from multiprocessing import Pool

import numpy as np
import torch
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SQ2 = math.sqrt(2.0)


def g(u):
    return torch.erf(u / SQ2)


def dg(u):
    return math.sqrt(2.0 / math.pi) * torch.exp(-u * u / 2)


# ----------------------------------------------------------------------------- data

class Cell:
    """Teachers and input subspaces for one (rho_in, rho_f, rho_r, seed)."""

    def __init__(self, c, rho_in, rho_f, rho_r, seed):
        gen = torch.Generator().manual_seed(seed)
        N, d, M = c["N"], c["d"], c["M"]
        Q, _ = torch.linalg.qr(torch.randn(N, 2 * d, generator=gen, dtype=torch.float64))
        UA, Uperp = Q[:, :d], Q[:, d:]
        self.U = {"A": UA, "B": rho_in * UA + math.sqrt(max(0.0, 1 - rho_in ** 2)) * Uperp}
        WA = torch.randn(M, N, generator=gen, dtype=torch.float64) / math.sqrt(d)
        Wp = torch.randn(M, N, generator=gen, dtype=torch.float64) / math.sqrt(d)
        vA = torch.randn(M, generator=gen, dtype=torch.float64)
        vp = torch.randn(M, generator=gen, dtype=torch.float64)
        self.W = {"A": WA, "B": rho_f * WA + math.sqrt(max(0.0, 1 - rho_f ** 2)) * Wp}
        self.v = {"A": vA, "B": rho_r * vA + math.sqrt(max(0.0, 1 - rho_r ** 2)) * vp}
        self.d = d
        self.sigma_in = c.get("sigma_in", 0.0)     # isotropic input noise in all N dims; labels use the clean x
        self.gen = gen
        # Fixed eval sets; the variance of each teacher's output normalizes its MSE.
        self.eval = {t: self.sample(t, c["n_eval"]) for t in "AB"}
        self.var = {t: float(self.eval[t][1].var()) for t in "AB"}

    def sample(self, t, n):
        z = torch.randn(n, self.d, generator=self.gen, dtype=torch.float64)
        x = z @ self.U[t].T
        y = g(x @ self.W[t].T) @ self.v[t]
        if self.sigma_in > 0:
            x = x + self.sigma_in * torch.randn(x.shape, generator=self.gen, dtype=torch.float64)
        return x.float(), y.float()


# ----------------------------------------------------------------------------- student

def init_student(c, seed):
    gen = torch.Generator().manual_seed(10_000 + seed)
    W = torch.randn(c["K"], c["N"], generator=gen) / math.sqrt(c["d"])
    v = torch.randn(c["K"], generator=gen) * c["v_init"]
    return [W, v]


def f(params, x):
    W, v = params
    return g(x @ W.T) @ v


def rel_mse(params, cell, t):
    x, y = cell.eval[t]
    with torch.no_grad():
        return float(((f(params, x) - y) ** 2).mean()) / cell.var[t]


def jacobian(params, x):
    """Per-sample df/dtheta, theta = (W flattened, v): (n, K*N + K)."""
    W, v = params
    u = x @ W.T                                      # (n, K)
    dW = (dg(u) * v)[:, :, None] * x[:, None, :]     # (n, K, N)
    return torch.cat([dW.reshape(len(x), -1), g(u)], 1)


def flat(params):
    return torch.cat([p.reshape(-1) for p in params])


def gpm_basis(X, eps):
    """Orthonormal basis of the span of the rows of X holding an eps share of their energy (GPM)."""
    _, S, Vh = torch.linalg.svd(X.double(), full_matrices=False)
    e = (S ** 2).cumsum(0) / (S ** 2).sum()
    k = int((e < eps).sum()) + 1
    return Vh[:k].T.float()                          # (dim, k)


# ----------------------------------------------------------------------------- training

def train(c, cell, params, task, steps, reg=None, project=None, mix=None):
    """Adam on fresh samples. reg(params) adds a penalty; project(deltas) edits each step's update in place."""
    params = [p.clone().requires_grad_(True) for p in params]
    opt = torch.optim.Adam(params, lr=c["lr"])
    for _ in range(steps):
        x, y = cell.sample(task, c["batch"])
        loss = ((f(params, x) - y) ** 2).mean() / cell.var[task]
        if mix:                                       # joint: an equal batch of the other task
            xo, yo = cell.sample(mix, c["batch"])
            loss = loss + ((f(params, xo) - yo) ** 2).mean() / cell.var[mix]
        if reg is not None:
            loss = loss + reg(params)
        opt.zero_grad()
        loss.backward()
        if project is None:
            opt.step()
        else:
            before = [p.detach().clone() for p in params]
            opt.step()
            with torch.no_grad():
                deltas = [p - b for p, b in zip(params, before)]
                project(deltas)
                for p, b, dl in zip(params, before, deltas):
                    p.copy_(b + dl)
    return [p.detach() for p in params]


def run_cell(job):
    c, rho_in, rho_f, rho_r, seed, out_dir = job
    torch.set_num_threads(1)
    name = f"in{rho_in}_f{rho_f}_r{rho_r}_s{seed}"
    path = os.path.join(out_dir, name + ".json")
    if os.path.exists(path):
        return path
    t0 = time.time()
    torch.manual_seed(seed)
    cell = Cell(c, rho_in, rho_f, rho_r, seed)
    theta0 = init_student(c, seed)
    thA = train(c, cell, theta0, "A", c["steps_A"])
    res = {"cell": {"rho_in": rho_in, "rho_f": rho_f, "rho_r": rho_r, "seed": seed},
           "after_A": {"A": rel_mse(thA, cell, "A"), "B": rel_mse(thA, cell, "B")}, "arms": []}

    def record(arm, params, **kw):
        res["arms"].append({"arm": arm, **kw, "A": rel_mse(params, cell, "A"), "B": rel_mse(params, cell, "B")})

    sB = c["steps_B"]
    plain = train(c, cell, thA, "B", sB)
    record("plain", plain)
    for a in c["alphas"]:
        record("interp", [pa + a * (pp - pa) for pa, pp in zip(thA, plain)], alpha=a)
    record("joint", train(c, cell, thA, "B", sB, mix="A"))

    # Old-task statistics at theta_A (old inputs only, as any method with old data would have).
    xA, _ = cell.sample("A", c["n_fisher"])
    xB, _ = cell.sample("B", c["n_fisher"])
    yA0 = f(thA, xA).detach()
    JA, JB = jacobian(thA, xA), jacobian(thA, xB)
    GA = (JA.T.double() @ JA.double()) / len(xA) / cell.var["A"]
    GB = (JB.T.double() @ JB.double()) / len(xB) / cell.var["B"]
    flatA = flat(thA)
    diagA = torch.diagonal(GA).float()
    JAf = JA / math.sqrt(len(xA) * cell.var["A"])

    for lam in c["lambdas"]:
        def func_reg(p, lam=lam):
            xs, _ = cell.sample("A", c["batch"])
            return lam * ((f(p, xs) - f(thA, xs).detach()) ** 2).mean() / cell.var["A"]

        def ewc_full(p, lam=lam):
            return lam / 2 * ((JAf @ (flat(p) - flatA)) ** 2).sum()

        def ewc_diag(p, lam=lam):
            return lam / 2 * (diagA * (flat(p) - flatA) ** 2).sum()

        record("func", train(c, cell, thA, "B", sB, reg=func_reg), lam=lam)
        record("ewc_full", train(c, cell, thA, "B", sB, reg=ewc_full), lam=lam)
        record("ewc_diag", train(c, cell, thA, "B", sB, reg=ewc_diag), lam=lam)

    HA = g(xA @ thA[0].T)                            # layer-2 inputs on old data
    for eps in c["gpm_eps"]:
        M1, M2 = gpm_basis(xA, eps), gpm_basis(HA, eps)

        def proj_all(ds, M1=M1, M2=M2):
            ds[0] -= (ds[0] @ M1) @ M1.T             # dW x_old = 0
            ds[1] -= M2 @ (M2.T @ ds[1])             # dv . h_old = 0

        def proj_l1(ds, M1=M1):
            ds[0] -= (ds[0] @ M1) @ M1.T

        record("gpm", train(c, cell, thA, "B", sB, project=proj_all), eps=eps, k1=M1.shape[1], k2=M2.shape[1])
        record("gpm_l1", train(c, cell, thA, "B", sB, project=proj_l1), eps=eps, k1=M1.shape[1])

    # The r spectrum of the plain update: generalized eigenbasis of (G_A, G_B + delta I), u_j^T (G_B+dI) u_j = 1.
    P = GA.shape[0]
    reg_b = c["spec_delta"] * float(torch.trace(GB)) / P
    L = torch.linalg.cholesky(GB + reg_b * torch.eye(P, dtype=torch.float64))
    Linv = torch.linalg.inv(L)
    r, V = torch.linalg.eigh(Linv @ GA @ Linv.T)
    r = r.clamp_min(1e-12)
    dth = (flat(plain) - flatA).double()
    cj = V.T @ (L.T @ dth)                          # coordinates: dth = Linv^T V c
    e = cj ** 2                                      # share of the (regularized) B-metric change
    dmg = e * r                                      # quadratic damage per direction (x 1/2)
    order = torch.argsort(dmg, descending=True)
    cum = dmg[order].cumsum(0) / dmg.sum()
    lr_ = torch.log10(r)
    w = e / e.sum()
    srt = torch.argsort(lr_)

    def wq(q):
        cw = w[srt].cumsum(0)
        return float(lr_[srt][int((cw < q).sum().clamp(max=P - 1))])

    res["spectrum"] = {
        "log10_r_quantiles_by_change": {q: wq(q) for q in (0.1, 0.25, 0.5, 0.75, 0.9)},
        "change_share_r_lt_0.01": float(w[r < 0.01].sum()),
        "change_share_r_gt_1": float(w[r > 1].sum()),
        "damage_dirs_50": int((cum < 0.5).sum()) + 1,
        "damage_dirs_80": int((cum < 0.8).sum()) + 1,
        "quad_damage": float(0.5 * dmg.sum()),
        "true_forgetting": res["arms"][0]["A"] - res["after_A"]["A"],
        "P": P,
    }
    res["seconds"] = time.time() - t0
    os.makedirs(out_dir, exist_ok=True)
    json.dump(res, open(path, "w"), indent=1)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--only", default="", help="e.g. rho_in=0.5,rho_f=1,rho_r=0 (one cell, all seeds)")
    a = ap.parse_args()
    c = yaml.safe_load(open(a.config))
    out = os.path.join(ROOT, c["out_dir"])          # relative out_dir is from the repo root, not the cwd
    jobs = [(c, ri, rf, rr, s, out) for ri, rf, rr, s in
            itertools.product(c["rho_in"], c["rho_f"], c["rho_r"], c["seeds"])]
    if a.only:
        want = {k: float(v) for k, v in (kv.split("=") for kv in a.only.split(","))}
        jobs = [j for j in jobs if all(abs({"rho_in": j[1], "rho_f": j[2], "rho_r": j[3]}[k] - v) < 1e-9
                                       for k, v in want.items())]
    print(f"{len(jobs)} cells -> {out}", flush=True)
    t0 = time.time()
    with Pool(a.workers) as pool:
        for i, p in enumerate(pool.imap_unordered(run_cell, jobs), 1):
            print(f"[{i}/{len(jobs)} {time.time() - t0:.0f}s] {p}", flush=True)


if __name__ == "__main__":
    main()
