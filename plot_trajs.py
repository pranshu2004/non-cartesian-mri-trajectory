#!/usr/bin/env python3
"""Slide figures of k-space trajectories (black background), computed through the same feasibility layer as training.

Writes, in --out (default figs/):
  fig_traj_learned_icon.png / fig_traj_learned_axes.png   runs/fixed_grad/Z.npy (clip layer)
  fig_traj_radial_icon.png  / fig_traj_radial_axes.png    golden-angle radial baseline
  fig_traj_best_icon.png    / fig_traj_best_axes.png      runs/cmp_layer_tanh/Z.npy (smooth tanh layer), if present
and prints shot count, samples per shot and max gradient / slew fractions for each.

Run from ~/health/pranshu_rl_traj:  python plot_trajs.py
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from mri_core import Hardware, hardware_check, shot_from_actions
from traj_env import radial_actions

LIM = 31.5
LIGHT = "#bbbbbb"


def shots_from(Z, hw, h, mode):
    Z = torch.as_tensor(np.asarray(Z, np.float64))
    return torch.stack([shot_from_actions(Z[s], hw, h, mode) for s in range(Z.shape[0])])   # (S, T, 2) = (k_y, k_x)


def draw(ax, k):
    S = k.shape[0]
    cmap = plt.cm.viridis
    for s in range(S):
        ax.plot(k[s, :, 1], k[s, :, 0], color=cmap(s / max(S - 1, 1)), lw=2, solid_capstyle="round")
    ax.set_xlim(-LIM, LIM); ax.set_ylim(-LIM, LIM); ax.set_aspect("equal")
    ax.set_facecolor("black")


def icon(k, path):
    fig = plt.figure(figsize=(6, 6), dpi=100, facecolor="black")
    ax = fig.add_axes([0, 0, 1, 1])
    draw(ax, k)
    ax.axis("off")
    fig.savefig(path, dpi=100, facecolor="black", bbox_inches="tight", pad_inches=0)
    plt.close(fig)


def with_axes(k, path, title=None):
    S = k.shape[0]
    fig, ax = plt.subplots(figsize=(6.6, 5.8), dpi=150, facecolor="black")
    draw(ax, k)
    for sp in ax.spines.values():
        sp.set_color(LIGHT)
    ax.tick_params(colors=LIGHT, labelsize=10)
    ax.set_xlabel(r"$k_x$ (cycles/FOV)", color=LIGHT, fontsize=11)
    ax.set_ylabel(r"$k_y$ (cycles/FOV)", color=LIGHT, fontsize=11)
    if title:
        ax.set_title(title, color=LIGHT, fontsize=11)
    sm = plt.cm.ScalarMappable(cmap=plt.cm.viridis, norm=plt.Normalize(1, S))
    cb = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.03, ticks=[1, S // 2, S])
    cb.set_label("shot index", color=LIGHT, fontsize=10)
    cb.ax.tick_params(colors=LIGHT, labelsize=9)
    cb.outline.set_edgecolor(LIGHT)
    fig.savefig(path, facecolor="black", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figs")
    ap.add_argument("--learned", default="runs/fixed_grad/Z.npy")
    ap.add_argument("--best", default="runs/cmp_layer_tanh/Z.npy")
    ap.add_argument("--n-shots", type=int, default=16)
    ap.add_argument("--n-knots", type=int, default=16)
    ap.add_argument("--knot-spacing", type=int, default=4)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    hw, h = Hardware(), args.knot_spacing

    designs = [("learned", np.load(args.learned), "clip", "Learned trajectory (gradient)"),
               ("radial", radial_actions(args.n_shots, args.n_knots, hw, h), "clip", "Golden-angle radial")]
    if os.path.exists(args.best):
        designs.append(("best", np.load(args.best), "tanh", "Learned trajectory (smooth layer)"))

    for name, Z, mode, title in designs:
        k = shots_from(Z, hw, h, mode)
        g, s = hardware_check(k, hw)
        print(f"{name:8s} ({mode}): {k.shape[0]} shots x {k.shape[1]} samples, "
              f"max grad {g:.4f}, max slew {s:.4f} of limits, max |k| {k.abs().max():.1f}")
        kn = k.numpy()
        icon(kn, os.path.join(args.out, f"fig_traj_{name}_icon.png"))
        with_axes(kn, os.path.join(args.out, f"fig_traj_{name}_axes.png"), title)
    print(f"saved figures in {args.out}/")


if __name__ == "__main__":
    main()
