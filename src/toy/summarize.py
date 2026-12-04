"""Summarize a Level A grid: per cell (mean over seeds), forgetting of each arm against the interpolation line.

gain(arm) = forgetting of the interpolation line at the arm's B loss − the arm's forgetting, best over its
lambdas / eps among points that learn B at least as well as the line's midpoint (B ≤ B at alpha = 0.5).
Positive = beats training less. Also the joint reference and the r-spectrum summary of the plain update.

Usage: python -m toy.summarize <out_dir> [--md <file>]
"""
import argparse
import glob
import json
from collections import defaultdict

import numpy as np

ARMS = ["func", "ewc_full", "ewc_diag", "gpm", "gpm_l1"]


def cell_summary(r):
    fA0, B0 = r["after_A"]["A"], r["after_A"]["B"]
    arms = r["arms"]
    plain = next(a for a in arms if a["arm"] == "plain")
    line = [(B0, 0.0)] + [(a["B"], a["A"] - fA0) for a in arms if a["arm"] == "interp"] + [(plain["B"], plain["A"] - fA0)]
    line.sort()
    Bs, Fs = np.array([b for b, _ in line]), np.array([f for _, f in line])
    B_mid = next(a["B"] for a in arms if a["arm"] == "interp" and abs(a["alpha"] - 0.5) < 1e-9)
    out = {"forget_plain": plain["A"] - fA0, "B_plain": plain["B"], "B_mid": B_mid}
    joint = next(a for a in arms if a["arm"] == "joint")
    out["forget_joint"], out["B_joint"] = joint["A"] - fA0, joint["B"]
    for arm in ARMS:
        pts = [a for a in arms if a["arm"] == arm and a["B"] <= B_mid]
        gains = [float(np.interp(a["B"], Bs, Fs)) - (a["A"] - fA0) for a in pts]
        out[f"gain_{arm}"] = max(gains) if gains else float("nan")
        best = min((a for a in arms if a["arm"] == arm), key=lambda a: (a["A"] - fA0) + a["B"])
        out[f"best_{arm}"] = (best["A"] - fA0, best["B"])
    s = r["spectrum"]
    out["dirs50"], out["dirs80"] = s["damage_dirs_50"], s["damage_dirs_80"]
    out["quad_over_true"] = s["quad_damage"] / max(s["true_forgetting"], 1e-9)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--md", default="")
    a = ap.parse_args()
    groups = defaultdict(list)
    for p in glob.glob(f"{a.out_dir}/*.json"):
        r = json.load(open(p))
        c = r["cell"]
        groups[(c["rho_in"], c["rho_f"], c["rho_r"])].append(cell_summary(r))
    head = ("| ρ_in | ρ_f | ρ_r | n | forget plain | B plain | forget joint | gain func | gain ewc_full | gain ewc_diag "
            "| gain gpm | gain gpm_l1 | best gpm (F, B) | dirs 50/80 | Q/true |")
    lines = [head, "|" + "---|" * 15]
    for key in sorted(groups):
        rs = groups[key]
        m = lambda k: float(np.nanmean([x[k] for x in rs]))
        bg = np.mean([x["best_gpm"] for x in rs], 0)
        lines.append(f"| {key[0]} | {key[1]} | {key[2]} | {len(rs)} | {m('forget_plain'):.3f} | {m('B_plain'):.3f} "
                     f"| {m('forget_joint'):.3f} | {m('gain_func'):+.3f} | {m('gain_ewc_full'):+.3f} "
                     f"| {m('gain_ewc_diag'):+.3f} | {m('gain_gpm'):+.3f} | {m('gain_gpm_l1'):+.3f} "
                     f"| {bg[0]:.3f}, {bg[1]:.3f} | {m('dirs50'):.0f}/{m('dirs80'):.0f} | {m('quad_over_true'):.2f} |")
    txt = "\n".join(lines)
    print(txt)
    if a.md:
        open(a.md, "w").write(txt + "\n")


if __name__ == "__main__":
    main()
