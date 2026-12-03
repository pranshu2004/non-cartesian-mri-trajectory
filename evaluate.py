#!/usr/bin/env python3
"""Evaluate trajectory methods on the validation slices through the SAME environment (same budget, hardware
limits, acquisition, noise seed and reconstruction).

Methods (any number, as name=spec):
    radial                 golden-angle centre-out spokes
    spiral[:turn]          spiral-like interleaves (turn = radians of rotation per knot, default 0.6)
    random                 one fixed set of random feasible shots (seeded), same for every slice
    fixed:PATH/Z.npy       non-adaptive gradient baseline from train_fixed.py
    ppo:PATH/model.zip     PPO policy (reads config.json next to the run folder for nonadaptive / mode)

Example:
    python evaluate.py --val data/knee_val.npz --out results/eval1 --n-val 200 \
        radial spiral random fixed:runs/fixed_grad/Z.npy \
        ppo:runs/ppo_adaptive/final_model.zip ppo:runs/ppo_nonadaptive/final_model.zip

Writes results.csv (per method summary), per_slice.csv, and figures: trajectories.png, ssim_per_shot.png,
recon_examples.png. Also prints paired tests of each method against the best non-RL method.
"""
import argparse
import csv
import json
import math
import os

import numpy as np
import torch

from traj_env import TrajEnv, radial_actions, spiral_actions


def parse_method(spec):
    if ":" in spec:
        kind, arg = spec.split(":", 1)
    else:
        kind, arg = spec, None
    return kind, arg


def method_label(kind, arg):
    if kind == "ppo":
        run = os.path.basename(os.path.dirname(os.path.abspath(arg)))
        return f"ppo[{run}]"
    if kind == "fixed":
        return f"fixed[{os.path.basename(os.path.dirname(os.path.abspath(arg)))}]"
    if kind == "spiral" and arg:
        return f"spiral[{arg}]"
    return kind


def run_method(kind, arg, env_kw, val_path, n_val, seed):
    """Returns dict of arrays: final ssim/psnr per slice, ssim per shot, trajectories, recon images."""
    kw = dict(env_kw)
    model = None
    if kind == "ppo":
        from stable_baselines3 import PPO
        cfg_path = os.path.join(os.path.dirname(os.path.abspath(arg)), "config.json")
        if not os.path.exists(cfg_path):
            cfg_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(arg))), "config.json")
        if os.path.exists(cfg_path):
            cfg = json.load(open(cfg_path))
            res = cfg.get("residual", "none")
            kw.update(nonadaptive=cfg.get("nonadaptive", False), mode=cfg.get("mode", kw["mode"]),
                      residual=None if res == "none" else res)
        model = PPO.load(arg, device="cpu")
    env = TrajEnv(val_path, seed=seed, **kw)
    S, J = env.n_shots, env.J
    if kind == "radial":
        fixed = radial_actions(S, J, env.hw, env.h)
    elif kind == "spiral":
        fixed = spiral_actions(S, J, float(arg) if arg else 0.6)
    elif kind == "fixed":
        fixed = np.load(arg)
    elif kind == "random":
        fixed = None
        random_Z = np.clip(np.random.default_rng(seed).standard_normal((S, 2 * J)), -1, 1)  # one fixed design
    n = min(n_val, len(env.x64))
    out = dict(final_ssim=[], final_psnr=[], ssim_shot=[], traj=[], recon=[], gmax=[], smax=[])
    for i in range(n):
        env.gen.manual_seed(seed + i)        # identical measurement noise for every method on slice i
        obs, _ = env.reset(options={"index": i})
        curve = []
        done = False
        t = 0
        while not done:
            if model is not None:
                a, _ = model.predict(obs, deterministic=True)
            elif kind == "random":
                a = random_Z[t]
            else:
                a = fixed[t]
            obs, _, done, _, info = env.step(a)
            curve.append(info["ssim"])
            t += 1
        out["final_ssim"].append(info["final_ssim"]); out["final_psnr"].append(info["final_psnr"])
        out["gmax"].append(info["max_grad_frac"]); out["smax"].append(info["max_slew_frac"])
        out["ssim_shot"].append(curve)
        out["traj"].append(np.stack(env.shots))
        if i < 4:
            out["recon"].append(env.xhat.abs().numpy())
    out = {k: np.array(v) for k, v in out.items()}
    out["truth"] = env.x64[:4].abs().numpy()
    return out


def adaptivity_spread(traj):
    """Mean distance (cycles/FOV) of each slice's shot from the across-slice mean shot, over shots 2..S.
    Zero for a non-adaptive method; shot 1 is excluded since it never depends on the image."""
    if len(traj) < 2:
        return 0.0
    t = traj[:, 1:]                                   # (n, S-1, T, 2)
    return float(np.linalg.norm(t - t.mean(0, keepdims=True), axis=-1).mean())


def distance_from_radial(traj, env_kw):
    """Mean distance (cycles/FOV) between each shot and the golden-angle radial shot with the same index,
    averaged over slices, shots and samples. Zero for radial itself; measures how far a method moved from it."""
    from mri_core import Hardware, shot_from_actions
    S, J, h = env_kw["n_shots"], env_kw["n_knots"], env_kw["knot_spacing"]
    ref = shot_from_actions(torch.tensor(radial_actions(S, J, Hardware(), h), dtype=torch.float64), Hardware(), h)
    return float(np.linalg.norm(traj - ref.numpy()[None], axis=-1).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("methods", nargs="+")
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-val", type=int, default=200)
    ap.add_argument("--n-shots", type=int, default=16)
    ap.add_argument("--n-knots", type=int, default=16)
    ap.add_argument("--knot-spacing", type=int, default=4)
    ap.add_argument("--mode", choices=["clip", "tanh"], default="clip")
    ap.add_argument("--noise-std", type=float, default=2e-3)
    ap.add_argument("--lam", type=float, default=1e-2)
    ap.add_argument("--cg-iters", type=int, default=10)
    ap.add_argument("--seed", type=int, default=777)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    env_kw = dict(n_shots=args.n_shots, n_knots=args.n_knots, knot_spacing=args.knot_spacing, mode=args.mode,
                  noise_std=args.noise_std, lam=args.lam, cg_iters=args.cg_iters, nonadaptive=False)

    res = {}
    for spec in args.methods:
        kind, arg = parse_method(spec)
        name = method_label(kind, arg)
        print(f"evaluating {name} ...", flush=True)
        res[name] = run_method(kind, arg, env_kw, args.val, args.n_val, args.seed)
        r = res[name]
        print(f"  SSIM {r['final_ssim'].mean():.4f} +- {r['final_ssim'].std():.4f}, PSNR {r['final_psnr'].mean():.2f}, "
              f"max grad {r['gmax'].max():.3f}, max slew {r['smax'].max():.3f} (fractions of the limits), "
              f"adaptivity spread {adaptivity_spread(r['traj']):.3f}, distance from radial "
              f"{distance_from_radial(r['traj'], env_kw):.3f}", flush=True)

    # ---------------- tables ----------------
    with open(os.path.join(args.out, "results.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "ssim_mean", "ssim_std", "psnr_mean", "psnr_std", "max_grad_frac", "max_slew_frac",
                    "adaptivity_spread", "dist_from_radial", "n"])
        for name, r in res.items():
            w.writerow([name, r["final_ssim"].mean(), r["final_ssim"].std(), r["final_psnr"].mean(),
                        r["final_psnr"].std(), r["gmax"].max(), r["smax"].max(), adaptivity_spread(r["traj"]),
                        distance_from_radial(r["traj"], env_kw), len(r["final_ssim"])])
    with open(os.path.join(args.out, "per_slice.csv"), "w", newline="") as f:
        w = csv.writer(f)
        names = list(res)
        w.writerow(["slice"] + [f"{m}_ssim" for m in names] + [f"{m}_psnr" for m in names])
        for i in range(len(next(iter(res.values()))["final_ssim"])):
            w.writerow([i] + [res[m]["final_ssim"][i] for m in names] + [res[m]["final_psnr"][i] for m in names])

    # ---------------- paired tests vs best non-RL method ----------------
    non_rl = [m for m in res if not m.startswith("ppo")]
    if non_rl:
        ref = max(non_rl, key=lambda m: res[m]["final_ssim"].mean())
        try:
            from scipy.stats import wilcoxon
        except Exception:
            wilcoxon = None
        print(f"\nPaired comparison against best non-RL method: {ref}")
        for m in res:
            if m == ref:
                continue
            d = res[m]["final_ssim"] - res[ref]["final_ssim"]
            p = wilcoxon(d).pvalue if (wilcoxon and np.any(d != 0)) else float("nan")
            print(f"  {m}: mean SSIM diff {d.mean():+.4f} (better on {np.mean(d > 0) * 100:.0f}% of slices), "
                  f"Wilcoxon p = {p:.2g}")

    # ---------------- figures ----------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(res)
    # trajectories: two slices per method (shows whether the policy adapts)
    fig, ax = plt.subplots(2, len(names), figsize=(3.2 * len(names), 6.4), squeeze=False)
    for c, m in enumerate(names):
        for r_ in range(2):
            tr = res[m]["traj"][min(r_, len(res[m]["traj"]) - 1)]
            for s in range(tr.shape[0]):
                ax[r_, c].plot(tr[s, :, 1], tr[s, :, 0], lw=1, color=plt.cm.viridis(s / max(tr.shape[0] - 1, 1)))
            ax[r_, c].set_xlim(-34, 34); ax[r_, c].set_ylim(-34, 34); ax[r_, c].set_aspect("equal")
            ax[r_, c].add_patch(plt.Rectangle((-32, -32), 64, 64, fill=False, ls="--", lw=0.5))
            ax[r_, c].set_title(f"{m}\nslice {r_}", fontsize=8)
            ax[r_, c].tick_params(labelsize=6)
    plt.tight_layout(); plt.savefig(os.path.join(args.out, "trajectories.png"), dpi=110); plt.close()

    plt.figure(figsize=(6, 4))
    for m in names:
        c = res[m]["ssim_shot"]
        plt.plot(np.arange(1, c.shape[1] + 1), c.mean(0), marker="o", label=m)
    plt.xlabel("shots acquired"); plt.ylabel("mean SSIM"); plt.legend(fontsize=7); plt.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(os.path.join(args.out, "ssim_per_shot.png"), dpi=110); plt.close()

    k = min(4, len(res[names[0]]["recon"]))
    fig, ax = plt.subplots(k, len(names) + 1, figsize=(2.4 * (len(names) + 1), 2.4 * k), squeeze=False)
    for i in range(k):
        ax[i, 0].imshow(res[names[0]]["truth"][i], cmap="gray", vmin=0, vmax=1); ax[i, 0].set_title("truth", fontsize=8)
        for c, m in enumerate(names, 1):
            ax[i, c].imshow(res[m]["recon"][i], cmap="gray", vmin=0, vmax=1)
            ax[i, c].set_title(f"{m}\nSSIM {res[m]['final_ssim'][i]:.3f}", fontsize=7)
    for a in ax.ravel():
        a.axis("off")
    plt.tight_layout(); plt.savefig(os.path.join(args.out, "recon_examples.png"), dpi=110); plt.close()
    print(f"\nwrote {args.out}/results.csv, per_slice.csv, trajectories.png, ssim_per_shot.png, recon_examples.png")


if __name__ == "__main__":
    main()
