#!/usr/bin/env python3
"""Sanity checks before any training. Run: python test_core.py data/test5.npz
Each check prints PASS/FAIL with the number it is based on."""
import sys
import time

import numpy as np
import torch

from mri_core import (Hardware, acquire, cg_recon, hardware_check, inside_grid, nudft_matrix, shot_from_actions,
                      ssim)
from traj_env import TrajEnv, load_data, radial_actions, spiral_actions


def report(name, ok, detail):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)
    return ok


def main(path):
    torch.manual_seed(0)
    hw, J, h, S = Hardware(), 16, 4, 16
    print(hw)
    allok = True

    # 1. Feasibility by construction, for many random actions and both modes
    for mode in ("clip", "tanh"):
        z = torch.randn(2000, 2 * J, dtype=torch.float64) * 3
        k = shot_from_actions(z, hw, h, mode)
        g, s = hardware_check(k, hw)
        allok &= report(f"feasibility ({mode}, 2000 random shots)", g <= 1 + 1e-4 and s <= 1 + 1e-4,
                        f"max grad {g:.4f}, max slew {s:.4f} of the limits")
        allok &= report(f"start at centre ({mode})", float(k[:, 0].abs().max()) < 1e-6,
                        f"max |k(0)| = {float(k[:, 0].abs().max()):.2e}")

    # 2. Baselines are feasible; radial spokes are straight
    for name, Z in (("radial", radial_actions(S, J, hw, h)), ("spiral", spiral_actions(S, J))):
        k = shot_from_actions(torch.tensor(Z, dtype=torch.float64), hw, h)
        g, s = hardware_check(k, hw)
        reach = float(k.norm(dim=-1).max())
        frac = float(inside_grid(k, 64).double().mean())
        allok &= report(f"{name} feasible", g <= 1 + 1e-4 and s <= 1 + 1e-4,
                        f"max grad {g:.3f}, max slew {s:.3f}; reaches |k| = {reach:.1f}, {frac * 100:.0f}% of samples on grid")
    k = shot_from_actions(torch.tensor(radial_actions(S, J, hw, h), dtype=torch.float64), hw, h)
    d = k[:, -1] / k[:, -1].norm(dim=-1, keepdim=True)
    perp = (k[..., 0] * d[:, None, 1] - k[..., 1] * d[:, None, 0]).abs().max()
    allok &= report("radial straightness", float(perp) < 1e-3, f"max off-line distance {float(perp):.2e}")

    # 3. Operator consistency with the preprocessing (integer k must equal the centred FFT of x64)
    x64, x128 = load_data(path, 4)
    kk = torch.stack(torch.meshgrid(torch.arange(-32, 32.), torch.arange(-32, 32.), indexing="ij"), -1).reshape(-1, 2)
    y_hi = acquire(x128[0], kk, 64)
    F64 = torch.fft.fftshift(torch.fft.fft2(torch.fft.ifftshift(x64[0]), norm="ortho")).reshape(-1)
    rel = float((y_hi - F64).abs().norm() / F64.abs().norm())
    allok &= report("acquisition matches FFT of x64 at grid points", rel < 1e-3, f"relative error {rel:.2e}")
    y_lo = nudft_matrix(kk, 64) @ x64[0].reshape(-1)
    rel = float((y_lo - F64).abs().norm() / F64.abs().norm())
    allok &= report("NUDFT matrix matches FFT on the 64 grid", rel < 1e-3, f"relative error {rel:.2e}")

    # 4. Full Cartesian sampling reconstructs the image
    E = nudft_matrix(kk, 64)
    t0 = time.time()
    xr = cg_recon(E, y_hi, 64, lam=1e-4, iters=10)
    q = float(ssim(xr.abs(), x64[0].abs()))
    allok &= report("full sampling -> CG recon", q > 0.98, f"SSIM {q:.4f} ({time.time() - t0:.2f}s)")

    # 5. Environment: a radial episode, timing, info fields
    env = TrajEnv(path, n_shots=S, n_knots=J, knot_spacing=h)
    Z = radial_actions(S, J, hw, h)
    obs, _ = env.reset(options={"index": 0})
    t0, total = time.time(), 0.0
    for t in range(S):
        obs, r, done, _, info = env.step(Z[t])
        total += r
    dt = (time.time() - t0) / S
    allok &= report("env episode (radial)", done and abs(total - (info["final_ssim"] - env.ssim_start)) < 1e-6,
                    f"final SSIM {info['final_ssim']:.4f}, PSNR {info['final_psnr']:.2f}, "
                    f"{dt * 1000:.0f} ms/step, obs {obs.shape} range [{obs.min():.2f}, {obs.max():.2f}]")
    allok &= report("env hardware check", info["max_grad_frac"] <= 1 + 1e-4 and info["max_slew_frac"] <= 1 + 1e-4,
                    f"grad {info['max_grad_frac']:.3f}, slew {info['max_slew_frac']:.3f}")

    # 6. Gradients flow through layer + acquisition + CG (needed by train_fixed.py)
    from types import SimpleNamespace
    from train_fixed import rollout
    a = SimpleNamespace(knot_spacing=h, mode="clip", noise_std=2e-3, lam=1e-2, cg_iters=10)
    Zt = torch.tensor(np.clip(Z, -0.98, 0.98), dtype=torch.float32, requires_grad=True)
    t0 = time.time()
    xb = rollout(Zt, x64[:4], x128[:4], hw, a)
    loss = 1 - ssim(xb.abs(), x64[:4].abs()).mean()
    loss.backward()
    gn = float(Zt.grad.norm())
    allok &= report("gradient through the pipeline", np.isfinite(gn) and gn > 0,
                    f"loss {loss.item():.4f}, |grad| {gn:.3e}, {time.time() - t0:.1f}s for batch 4 (CPU)")
    print("\nALL PASS" if allok else "\nSOME CHECKS FAILED")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/test5.npz")
