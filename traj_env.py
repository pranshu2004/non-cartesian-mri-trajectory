"""Gymnasium environment: adaptive non-Cartesian trajectory design, one shot per step.

Episode = one image slice. At each step the policy sees the current reconstruction and where k-space has been
sampled, and outputs 2*J raw numbers for the next shot. The feasibility layer (mri_core) turns them into a
hardware-feasible spline trajectory starting at the k-space centre. The shot is acquired from the
high-resolution truth, the image is reconstructed from all shots so far, and the reward is the SSIM gain.

Observation (4, n, n) float32:
    0, 1  real and imaginary parts of the current reconstruction (zeros if nonadaptive=True)
    2     sampled-density map: log(1 + samples per k-space grid cell) / log(1 + max_count), k-space coordinates
    3     constant plane = shots taken / n_shots
"""
import math

import gymnasium as gym
import numpy as np
import torch

from mri_core import (Hardware, acquire, cg_recon, hardware_check, inside_grid, nudft_matrix, psnr,
                      shot_from_actions, ssim)


def load_data(path, max_slices=0):
    d = np.load(path)
    x64, x128 = d["x64"], d["x128"]
    if max_slices:
        x64, x128 = x64[:max_slices], x128[:max_slices]
    return torch.from_numpy(x64), torch.from_numpy(x128)


class TrajEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, data_path, n_shots=16, n_knots=16, knot_spacing=4, mode="clip", noise_std=2e-3,
                 lam=1e-2, cg_iters=10, nonadaptive=False, max_slices=0, seed=0, hardware=None,
                 sequential=False, single_thread=False, residual=None):
        super().__init__()
        if single_thread:          # worker processes of a vectorised env: one thread each
            torch.set_num_threads(1)
        self.x64, self.x128 = load_data(data_path, max_slices)
        self.n = self.x64.shape[-1]
        self.n_shots, self.J, self.h, self.mode = n_shots, n_knots, knot_spacing, mode
        self.noise_std, self.lam, self.cg_iters = noise_std, lam, cg_iters
        self.nonadaptive = nonadaptive
        self.hw = hardware or Hardware()
        self.sequential = sequential  # evaluation: iterate slices in order instead of sampling
        self._next = 0
        self.rng = np.random.default_rng(seed)
        self.gen = torch.Generator().manual_seed(seed)
        self.observation_space = gym.spaces.Box(-10.0, 10.0, (4, self.n, self.n), np.float32)
        self.max_count = n_shots * self.J * self.h
        # residual="radial" (or a path to a saved design Z.npy): the action is a correction added to that shot,
        # so a zero action reproduces the base design exactly.
        self.residual = residual
        if residual == "radial":
            self.base = radial_actions(n_shots, self.J, self.hw, self.h)
        elif residual:                                   # path to a fixed design, e.g. runs/fixed_grad/Z.npy
            self.base = np.load(residual).astype(np.float64)
            assert self.base.shape == (n_shots, 2 * self.J), f"{residual}: shape {self.base.shape}"
        else:
            self.base = None
        # Radial values reach +-1, so residual actions need +-2 for radial + correction to cover the full [-1, 1]
        # range on every axis (values beyond +-1 simply saturate in the feasibility layer).
        bound = 2.0 if self.base is not None else 1.0
        self.action_space = gym.spaces.Box(-bound, bound, (2 * self.J,), np.float32)

    # ------------------------------------------------------------------
    def _obs(self):
        o = np.zeros((4, self.n, self.n), np.float32)
        if not self.nonadaptive:
            o[0] = self.xhat.real.numpy()
            o[1] = self.xhat.imag.numpy()
        o[2] = np.log1p(self.density) / math.log1p(self.max_count)
        o[3] = self.t / self.n_shots
        return o

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if options and "index" in options:
            self.idx = int(options["index"])
        elif self.sequential:
            self.idx = self._next % len(self.x64)
            self._next += 1
        else:
            self.idx = int(self.rng.integers(len(self.x64)))
        self.truth = self.x64[self.idx]
        self.truth_hi = self.x128[self.idx]
        self.target = self.truth.abs()
        self.E = torch.zeros(0, self.n * self.n, dtype=torch.complex64)
        self.y = torch.zeros(0, dtype=torch.complex64)
        self.xhat = torch.zeros(self.n, self.n, dtype=torch.complex64)
        self.density = np.zeros((self.n, self.n), np.float32)
        self.t = 0
        self.shots = []
        self.ssim_now = float(ssim(self.xhat.abs(), self.target))
        self.ssim_start = self.ssim_now
        return self._obs(), {}

    def step(self, action):
        a = np.asarray(action, np.float64)
        if self.base is not None:
            a = a + self.base[self.t]
        z = torch.as_tensor(a)
        k64 = shot_from_actions(z, self.hw, self.h, self.mode)          # (T, 2) as (k_y, k_x), float64
        self.shots.append(k64.numpy())
        k = k64.float()
        keep = inside_grid(k, self.n)
        kk = k[keep]
        if len(kk):
            self.E = torch.cat([self.E, nudft_matrix(kk, self.n)])
            self.y = torch.cat([self.y, acquire(self.truth_hi, kk, self.n, self.noise_std, self.gen)])
            ij = np.rint(kk.numpy()).astype(int) + self.n // 2
            np.add.at(self.density, (ij[:, 0], ij[:, 1]), 1)
        self.xhat = cg_recon(self.E, self.y, self.n, self.lam, self.cg_iters, x0=self.xhat)
        new = float(ssim(self.xhat.abs(), self.target))
        reward = new - self.ssim_now
        self.ssim_now = new
        self.t += 1
        done = self.t >= self.n_shots
        info = {"ssim": new, "frac_inside": float(keep.float().mean())}
        if done:
            info["final_ssim"] = new
            info["final_psnr"] = float(psnr(self.xhat.abs(), self.target))
            g, s = hardware_check(torch.from_numpy(np.stack(self.shots)), self.hw)
            info["max_grad_frac"], info["max_slew_frac"] = g, s
        return self._obs(), reward, done, False, info


# ----------------------------------------------------------------------
# Hand-designed action sequences (non-adaptive baselines). Each returns (n_shots, 2J) raw actions.
# ----------------------------------------------------------------------
GOLDEN = math.pi * (3 - math.sqrt(5))  # golden angle for full-circle half spokes, ~137.5 deg


def radial_actions(n_shots, J, hw=None, h=4):
    """Centre-out straight spokes at golden-angle increments: accelerate as hard as allowed along a fixed
    direction, then coast at the gradient limit. Both axes are scaled together so the spoke stays straight
    (the dominant axis sets the pace)."""
    hw = hw or Hardware()
    V, A = hw.vel * h, hw.acc * h * h
    out = []
    for s in range(n_shots):
        th = s * GOLDEN
        d = np.array([math.sin(th), math.cos(th)])
        d = d / np.abs(d).max()
        z = np.zeros((2, J), np.float32)
        w = 0.0                                   # knot velocity of the dominant axis
        for j in range(J):
            a = min(A, V - w)                     # dominant axis: full slew until the gradient limit
            w += a
            z[:, j] = d * a / A
        out.append(z.reshape(-1))
    return np.stack(out)


def spiral_actions(n_shots, J, turn=0.6):
    """Spiral-like interleaves: the acceleration direction rotates by `turn` radians per knot, rotated
    between shots by 2*pi / n_shots. Stays feasible through the same layer."""
    out = []
    for s in range(n_shots):
        th0 = 2 * math.pi * s / n_shots
        z = np.zeros((2, J), np.float32)
        for j in range(J):
            th = th0 + turn * j
            z[0, j], z[1, j] = math.sin(th), math.cos(th)
        out.append(z.reshape(-1))
    return np.stack(out)
