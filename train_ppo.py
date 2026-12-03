#!/usr/bin/env python3
"""Train the adaptive trajectory policy with PPO (Stable-Baselines3).

Example (aigpu, inside tmux):
    python train_ppo.py --train data/knee_train.npz --val data/knee_val.npz --out runs/ppo_adaptive \
        --n-envs 48 --timesteps 400000
    # non-adaptive control: identical, but the policy never sees the reconstruction
    python train_ppo.py ... --nonadaptive --out runs/ppo_nonadaptive

Writes to --out: config.json, progress.csv (SB3 logger), val_curve.csv (periodic deterministic validation),
checkpoints/, final_model.zip.
"""
import argparse
import csv
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from traj_env import TrajEnv


class TrajExtractor(BaseFeaturesExtractor):
    """Two CNN branches: image-domain reconstruction (2 ch) and k-space density map (1 ch), plus the shot index.
    They live in different domains (image vs k-space), so they are encoded separately and concatenated."""

    def __init__(self, observation_space, features_dim=256):
        super().__init__(observation_space, features_dim)

        def branch(c):
            return nn.Sequential(
                nn.Conv2d(c, 32, 4, 2, 1), nn.ReLU(),     # 32
                nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(),    # 16
                nn.Conv2d(64, 64, 4, 2, 1), nn.ReLU(),    # 8
                nn.Conv2d(64, 64, 4, 2, 1), nn.ReLU(),    # 4
                nn.Flatten())

        n = observation_space.shape[-1]
        self.img, self.den = branch(2), branch(1)
        flat = 64 * (n // 16) ** 2
        self.head = nn.Sequential(nn.Linear(2 * flat + 1, features_dim), nn.ReLU())

    def forward(self, obs):
        t = obs[:, 3].mean(dim=(-1, -2), keepdim=False)[:, None]
        return self.head(torch.cat([self.img(obs[:, :2]), self.den(obs[:, 2:3]), t], dim=1))


def env_kwargs_from(args):
    return dict(n_shots=args.n_shots, n_knots=args.n_knots, knot_spacing=args.knot_spacing, mode=args.mode,
                noise_std=args.noise_std, lam=args.lam, cg_iters=args.cg_iters, nonadaptive=args.nonadaptive,
                residual=None if args.residual == "none" else args.residual)


def make_env(path, seed, kw, max_slices=0):
    def _f():
        return Monitor(TrajEnv(path, seed=seed, max_slices=max_slices, single_thread=True, **kw),
                       info_keywords=("final_ssim", "final_psnr", "max_grad_frac", "max_slew_frac"))
    return _f


def evaluate_policy_on(model, env, n):
    """Deterministic rollouts over the first n slices of env's data."""
    ss, pp, g, s = [], [], [], []
    for i in range(min(n, len(env.x64))):
        obs, _ = env.reset(options={"index": i})
        done = False
        while not done:
            a, _ = model.predict(obs, deterministic=True)
            obs, _, done, _, info = env.step(a)
        ss.append(info["final_ssim"]); pp.append(info["final_psnr"])
        g.append(info["max_grad_frac"]); s.append(info["max_slew_frac"])
    return dict(ssim=float(np.mean(ss)), ssim_std=float(np.std(ss)), psnr=float(np.mean(pp)),
                max_grad_frac=float(np.max(g)), max_slew_frac=float(np.max(s)))


class ValCallback(BaseCallback):
    def __init__(self, val_path, kw, every, n_val, out_csv):
        super().__init__()
        self.env = TrajEnv(val_path, seed=123, **kw)
        self.every, self.n_val, self.out_csv = every, n_val, out_csv
        self.last = 0
        self.t0 = time.time()

    def _on_step(self):
        if self.num_timesteps - self.last >= self.every:
            self.last = self.num_timesteps
            r = evaluate_policy_on(self.model, self.env, self.n_val)
            r.update(timesteps=self.num_timesteps, minutes=(time.time() - self.t0) / 60)
            new = not os.path.exists(self.out_csv)
            with open(self.out_csv, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(r))
                if new:
                    w.writeheader()
                w.writerow(r)
            print(f"[val] steps {self.num_timesteps}: SSIM {r['ssim']:.4f} +- {r['ssim_std']:.4f}, "
                  f"PSNR {r['psnr']:.2f}, max grad {r['max_grad_frac']:.3f}, max slew {r['max_slew_frac']:.3f}",
                  flush=True)
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--timesteps", type=int, default=400_000)
    ap.add_argument("--n-envs", type=int, default=48)
    ap.add_argument("--n-shots", type=int, default=16)
    ap.add_argument("--n-knots", type=int, default=16)
    ap.add_argument("--knot-spacing", type=int, default=4, help="samples per knot; shot length = n_knots * this")
    ap.add_argument("--mode", choices=["clip", "tanh"], default="clip")
    ap.add_argument("--noise-std", type=float, default=2e-3)
    ap.add_argument("--lam", type=float, default=1e-2)
    ap.add_argument("--cg-iters", type=int, default=10)
    ap.add_argument("--nonadaptive", action="store_true", help="hide the reconstruction from the policy")
    ap.add_argument("--residual", default="radial",
                    help="radial | none | PATH/Z.npy: actions are corrections to this base design (zero action = base)")
    ap.add_argument("--gamma", type=float, default=0.9)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--n-epochs", type=int, default=5)
    ap.add_argument("--target-kl", type=float, default=0.03)
    ap.add_argument("--n-steps", type=int, default=64, help="rollout length per env (multiple of n_shots)")
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--log-std-init", type=float, default=-1.0)
    ap.add_argument("--val-every", type=int, default=20_000)
    ap.add_argument("--n-val", type=int, default=64)
    ap.add_argument("--max-train-slices", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    kw = env_kwargs_from(args)
    fns = [make_env(args.train, args.seed * 1000 + i, kw, args.max_train_slices) for i in range(args.n_envs)]
    venv = SubprocVecEnv(fns) if args.n_envs > 1 else DummyVecEnv(fns)

    model = PPO("CnnPolicy", venv, learning_rate=args.lr, n_steps=args.n_steps, batch_size=args.batch_size,
                n_epochs=args.n_epochs, target_kl=args.target_kl, gamma=args.gamma, gae_lambda=0.95, clip_range=0.2, ent_coef=0.0,
                policy_kwargs=dict(features_extractor_class=TrajExtractor, normalize_images=False,
                                   log_std_init=args.log_std_init, net_arch=dict(pi=[256], vf=[256])),
                device=args.device, seed=args.seed, verbose=1)
    model.set_logger(configure(args.out, ["stdout", "csv"]))
    cbs = [CheckpointCallback(max(args.val_every // args.n_envs, 1), os.path.join(args.out, "checkpoints")),
           ValCallback(args.val, kw, args.val_every, args.n_val, os.path.join(args.out, "val_curve.csv"))]
    model.learn(total_timesteps=args.timesteps, callback=cbs)
    model.save(os.path.join(args.out, "final_model"))
    print("done")


if __name__ == "__main__":
    main()
