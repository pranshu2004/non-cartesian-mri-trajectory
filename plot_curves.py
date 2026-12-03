#!/usr/bin/env python3
"""Learning curves for the report/slides: validation SSIM vs training steps for PPO runs, with the
non-adaptive gradient baseline and radial as reference lines.

Example:
    python plot_curves.py --runs runs/ppo_residual runs/ppo_scratch runs/ppo_nonadaptive \
        --fixed runs/fixed_grad --radial 0.617 --out results/learning_curves.png
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--fixed", nargs="*", default=[], help="train_fixed.py run folders (best val SSIM drawn as a line)")
    ap.add_argument("--radial", type=float, default=None, help="radial val SSIM (dashed line)")
    ap.add_argument("--out", default="results/learning_curves.png")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for r in args.runs:
        p = os.path.join(r, "val_curve.csv")
        if not os.path.exists(p):
            print(f"skip {r}: no val_curve.csv")
            continue
        rows = read(p)
        x = [float(d["timesteps"]) / 1e3 for d in rows]
        y = [float(d["ssim"]) for d in rows]
        m = [float(d["minutes"]) for d in rows]
        ax[0].plot(x, y, marker="o", ms=3, label=os.path.basename(r.rstrip("/")))
        ax[1].plot(m, y, marker="o", ms=3, label=os.path.basename(r.rstrip("/")))
    for r in args.fixed:
        rows = read(os.path.join(r, "log.csv"))
        best = max(float(d["val_ssim"]) for d in rows)
        mins = [float(d["minutes"]) for d in rows]
        ys = [float(d["val_ssim"]) for d in rows]
        for a in ax:
            a.axhline(best, color="k", lw=1.2, label=f"{os.path.basename(r.rstrip('/'))} (non-adaptive, best)")
        ax[1].plot(mins, ys, color="k", marker="s", ms=3, lw=0.8)
    if args.radial is not None:
        for a in ax:
            a.axhline(args.radial, color="gray", ls="--", lw=1, label="radial")
    ax[0].set_xlabel("training steps (thousands)"); ax[1].set_xlabel("wall-clock minutes")
    for a in ax:
        a.set_ylabel("validation SSIM"); a.grid(alpha=0.3)
    ax[0].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(args.out, dpi=150)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
