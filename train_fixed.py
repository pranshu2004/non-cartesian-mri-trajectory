#!/usr/bin/env python3
"""Non-adaptive gradient baseline: one fixed set of shots for the whole dataset, optimised by gradient descent
through the SAME feasibility layer, acquisition and reconstruction as the RL environment.

This is the comparison that isolates what RL adds: both methods are feasible by construction, both use the
same budget and reconstructor; only this one is non-adaptive and gradient-trained.

The reconstruction mirrors the environment exactly: after each shot, CG warm-started from the previous image.
Loss = 1 - SSIM of the final image (the RL return is also final SSIM minus a constant).

Example:
    python train_fixed.py --train data/knee_train.npz --val data/knee_val.npz --out runs/fixed_grad \
        --steps 1500 --batch 32 --device cuda
Writes: Z.npy (n_shots, 2J raw actions), log.csv, config.json, summary.json, waveforms.png.

Penalty comparison (same optimiser, parameterisation, acquisition and recon; only constraint handling differs):
    python train_fixed.py ... --constraint penalty --mu 10 --out runs/penalty_mu10
"""
import argparse
import csv
import json
import os
import time

import numpy as np
import torch

from mri_core import (Hardware, cg_recon_batch, hardware_check, inside_grid, nudft_matrix, shot_from_actions,
                      ssim, violation_stats)
from traj_env import load_data, radial_actions, spiral_actions


def tanh_init_from(Zclip, hw, h, shrink=0.8):
    """Raw tanh-mode actions that reproduce a clip-mode design (e.g. radial) pulled slightly inside the limits.
    For each knot the clip-mode action's relative position u in its feasible interval is moved toward the centre,
    u' = 0.5 + (u - 0.5) * shrink, and inverted through a = lo + (1 + tanh z)/2 (hi - lo). Done sequentially, since
    each interval depends on the previous velocity. Avoids starting where tanh is flat (zero gradient)."""
    V, A = hw.vel * h, hw.acc * h * h
    S, D = Zclip.shape
    J = D // 2
    out = np.zeros_like(Zclip, dtype=np.float64)
    for s in range(S):
        z = Zclip[s].reshape(2, J).astype(np.float64)
        w = np.zeros(2)
        for j in range(J):
            lo, hi = np.maximum(-A, -V - w), np.minimum(A, V - w)
            target = np.clip(z[:, j] * A, lo, hi)
            u = np.where(hi > lo, (target - lo) / np.maximum(hi - lo, 1e-12), 0.5)
            u = 0.5 + (u - 0.5) * shrink
            out[s].reshape(2, J)[:, j] = np.arctanh(np.clip(2 * u - 1, -0.999999, 0.999999))
            w = w + lo + u * (hi - lo)
    return out


def all_shots(Z, hw, args, mode):
    return torch.stack([shot_from_actions(Z[s].double(), hw, args.knot_spacing, mode) for s in range(Z.shape[0])])


def rollout(Z, X64, X128, hw, args, noise=True, mode=None):
    """Z: (S, 2J) -> final reconstructions (B, n, n) for a batch of images."""
    mode = mode or args.mode
    n, N = X64.shape[-1], X128.shape[-1]
    B = X64.shape[0]
    X128f = X128.reshape(B, -1).T                                   # (N*N, B)
    Es, Ys = [], []
    x = torch.zeros(B, n, n, dtype=torch.complex64, device=X64.device)
    for s in range(Z.shape[0]):
        k = shot_from_actions(Z[s].double(), hw, args.knot_spacing, mode).float()   # (T, 2)
        k = k[inside_grid(k, n)]
        Es.append(nudft_matrix(k, n))
        y = (nudft_matrix(k, N) @ X128f) * (n / N)
        if noise and args.noise_std > 0:
            y = y + args.noise_std * torch.randn_like(y)   # complex normal, total variance 1 (as in the env)
        Ys.append(y)
        x = cg_recon_batch(torch.cat(Es), torch.cat(Ys), n, args.lam, args.cg_iters, x0=x)
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--init", choices=["radial", "spiral", "random"], default="radial")
    ap.add_argument("--n-shots", type=int, default=16)
    ap.add_argument("--n-knots", type=int, default=16)
    ap.add_argument("--knot-spacing", type=int, default=4)
    ap.add_argument("--mode", choices=["clip", "tanh"], default="clip")
    ap.add_argument("--constraint", choices=["layer", "penalty"], default="layer",
                    help="layer: feasibility by construction (ours). penalty: no layer, BJORK-style hinge penalty")
    ap.add_argument("--mu", type=float, default=10.0, help="penalty weight (constraint=penalty)")
    ap.add_argument("--n-final", type=int, default=200, help="val slices for the final summary")
    ap.add_argument("--select", choices=["best", "last"], default=None,
                    help="design to keep: best validated or last iterate (default: best for layer, last for penalty; "
                         "use last for both in the layer-vs-penalty comparison)")
    ap.add_argument("--noise-std", type=float, default=2e-3)
    ap.add_argument("--lam", type=float, default=1e-2)
    ap.add_argument("--cg-iters", type=int, default=10)
    ap.add_argument("--n-val", type=int, default=64)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    dev = torch.device(args.device)
    hw = Hardware()
    X64, X128 = [t.to(dev) for t in load_data(args.train)]
    V64, V128 = [t[:args.n_val].to(dev) for t in load_data(args.val)]

    if args.init == "radial":
        Z0 = radial_actions(args.n_shots, args.n_knots, hw, args.knot_spacing)
    elif args.init == "spiral":
        Z0 = spiral_actions(args.n_shots, args.n_knots)
    else:
        Z0 = 0.3 * np.random.default_rng(args.seed).standard_normal((args.n_shots, 2 * args.n_knots))
    # Keep the start strictly inside the clip range so gradients are not zero from the first step.
    mode = args.mode if args.constraint == "layer" else "free"
    select = args.select or ("best" if args.constraint == "layer" else "last")
    if args.constraint == "layer" and args.mode == "tanh":
        Zinit = tanh_init_from(np.asarray(Z0, np.float64), hw, args.knot_spacing)
    elif args.constraint == "layer":
        Zinit = np.clip(Z0, -0.98, 0.98)
    else:
        Zinit = Z0
    Z = torch.tensor(Zinit, dtype=torch.float32, device=dev, requires_grad=True)
    opt = torch.optim.Adam([Z], lr=args.lr)

    def val_ssim():
        with torch.no_grad():
            x = rollout(Z, V64, V128, hw, args, noise=True, mode=mode)
            return float(ssim(x.abs(), V64.abs()).mean())

    log = open(os.path.join(args.out, "log.csv"), "w", newline="")
    w = csv.writer(log)
    w.writerow(["step", "train_loss", "val_ssim", "minutes", "max_grad_frac", "max_slew_frac"])
    t0 = time.time()
    best = (val_ssim(), Z.detach().clone())
    print(f"init val SSIM {best[0]:.4f}", flush=True)
    for step in range(1, args.steps + 1):
        idx = torch.randint(len(X64), (args.batch,), device=dev)
        x = rollout(Z, X64[idx], X128[idx], hw, args, mode=mode)
        loss = 1 - ssim(x.abs(), X64[idx].abs()).mean()
        if args.constraint == "penalty":
            gf, sf = violation_stats(all_shots(Z, hw, args, mode), hw)
            loss = loss + args.mu * (torch.relu(gf - 1).mean() + torch.relu(sf - 1).mean())
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % args.eval_every == 0 or step == args.steps:
            v = val_ssim()
            if v > best[0] and select == "best":
                best = (v, Z.detach().clone())
            with torch.no_grad():
                gf, sf = violation_stats(all_shots(Z, hw, args, mode), hw)
            gm, sm = float(gf.max()), float(sf.max())
            w.writerow([step, float(loss), v, (time.time() - t0) / 60, gm, sm]); log.flush()
            print(f"step {step}: train loss {float(loss):.4f}, val SSIM {v:.4f} (best {best[0]:.4f}), "
                  f"max grad {gm:.3f}, max slew {sm:.3f} of limits", flush=True)
    # layer: keep the best validated design. penalty: keep the final design (selecting by SSIM alone would
    # reward the most infeasible iterate).
    Zb = (best[1] if select == "best" else Z.detach()).cpu()
    np.save(os.path.join(args.out, "Z.npy"), Zb.numpy())
    final_summary(Zb, hw, args, mode, args.out)


def frac_violating(gf, sf, eps=1e-9):
    """Share of samples where gradient or slew exceeds its limit on either axis. gf: (S,T,2), sf: (S,T-1,2)."""
    v = (gf > 1 + eps).any(-1)
    v[:, 1:] |= (sf > 1 + eps).any(-1)
    return float(v.double().mean())


def final_summary(Zb, hw, args, mode, out):
    """SSIM on n_final val slices for the design as trained, its hardware violations, and (penalty only) the SSIM
    after repairing it with the feasibility layer, i.e. the cost of forcing feasibility after training."""
    import json
    V64, V128 = load_data(args.val)
    V64, V128 = V64[:args.n_final], V128[:args.n_final]

    def score(m):
        torch.manual_seed(1234)
        out_ssim = []
        with torch.no_grad():
            for i in range(0, len(V64), 50):
                x = rollout(Zb, V64[i:i + 50], V128[i:i + 50], hw, args, noise=True, mode=m)
                out_ssim.append(ssim(x.abs(), V64[i:i + 50].abs()))
        return torch.cat(out_ssim)

    k_own = all_shots(Zb, hw, args, mode)
    gf, sf = violation_stats(k_own, hw)
    own = score(mode)
    res = dict(constraint=args.constraint, mu=args.mu if args.constraint == "penalty" else None,
               n=len(V64), ssim=float(own.mean()), ssim_std=float(own.std()),
               max_grad_frac=float(gf.max()), max_slew_frac=float(sf.max()),
               frac_samples_violating=frac_violating(gf, sf))
    if args.constraint == "penalty":
        rep = score(args.mode)                       # same Z through the feasibility layer
        k_rep = all_shots(Zb, hw, args, args.mode)
        res.update(ssim_repaired=float(rep.mean()), ssim_drop_from_repair=float((own - rep).mean()),
                   repair_shift_mean=float((k_own - k_rep).norm(dim=-1).mean()))
    json.dump(res, open(os.path.join(out, "summary.json"), "w"), indent=2)
    print("summary:", json.dumps(res, indent=2))
    plot_waveforms(k_own, hw, args, out)


def plot_waveforms(k, hw, args, out):
    """Gradient and slew of the most-violating shot, as fractions of the limits (slide figure)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    gf, sf = violation_stats(k, hw)
    s = int(torch.maximum(gf.amax(dim=(-1, -2)), sf.amax(dim=(-1, -2))).argmax())
    t = np.arange(gf.shape[-2]) * hw.dt * 1e3
    kk = torch.cat([torch.zeros_like(k[s, :1]), k[s]])
    g = kk.diff(dim=0) / hw.vel
    sl = g.diff(dim=0) * hw.vel / hw.acc
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
    for a, (y, name) in zip(ax, ((g, "gradient / Gmax"), (sl, "slew / Smax"))):
        a.plot(t[:len(y)], y[:, 0].numpy(), label="y axis"); a.plot(t[:len(y)], y[:, 1].numpy(), label="x axis")
        a.axhline(1, color="r", ls="--", lw=1); a.axhline(-1, color="r", ls="--", lw=1)
        a.set_xlabel("time (ms)"); a.set_ylabel(name); a.grid(alpha=0.3)
    ax[0].legend(fontsize=8)
    fig.suptitle(f"{args.constraint}: shot {s} (worst-case)", fontsize=9)
    plt.tight_layout(); plt.savefig(os.path.join(out, "waveforms.png"), dpi=130); plt.close()


if __name__ == "__main__":
    main()
