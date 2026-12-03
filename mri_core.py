"""Physics core shared by the RL environment, the baselines and evaluation.

Everything is in PyTorch so the same code runs (a) step by step inside the RL environment and
(b) differentiably for the non-adaptive gradient baseline.

Units
-----
k-space is in cycles per field of view (FOV). On an n x n image grid the Nyquist box is |k_x|, |k_y| <= n/2.
Time is in ADC samples (dt = 4 us). Hardware limits are converted to these units:
    max k step per sample          VEL = gamma * G_max * dt   * FOV
    max change of that per sample  ACC = gamma * S_max * dt^2 * FOV
Limits are per axis (l-infinity), following BJORK.

Feasibility layer (quadratic uniform B-spline)
----------------------------------------------
Control points P_0..P_{J+1} with knot spacing h samples. P_0 = P_1 = 0 makes each shot start at the k-space
centre from rest. The policy outputs J second differences per axis; w_j = P_{j+1} - P_j and
a_j = w_j - w_{j-1}. Each a_j is clipped into the interval that keeps
    |w_j| <= V = VEL * h       (gradient amplitude)  and   |a_j| <= A = ACC * h^2   (slew rate).
Then on every segment the spline's velocity is a convex combination of w_i / h and w_{i+1} / h, and its
acceleration is a_{i+1} / h^2, so both limits hold at every time, not only at the knots.
"""
import math

import torch
import torch.nn.functional as F

GAMMA = 42.577e6  # Hz/T


class Hardware:
    def __init__(self, fov=0.16, gmax=26.7e-3, smax=150.0, dt=4e-6):
        self.fov, self.gmax, self.smax, self.dt = fov, gmax, smax, dt
        self.vel = GAMMA * gmax * dt * fov            # cycles/FOV per sample
        self.acc = GAMMA * smax * dt * dt * fov       # cycles/FOV per sample^2

    def __repr__(self):
        return (f"Hardware(FOV={self.fov} m, Gmax={self.gmax * 1e3:.1f} mT/m, Smax={self.smax} T/m/s, "
                f"dt={self.dt * 1e6:.0f} us -> vel {self.vel:.4f}/sample, acc {self.acc:.5f}/sample^2)")


# ----------------------------------------------------------------------------------------------
# Feasibility layer
# ----------------------------------------------------------------------------------------------
def actions_to_knots(z, hw, h, mode="clip"):
    """z: (..., 2, J) raw actions in roughly [-1, 1] per axis. Returns w: (..., 2, J+1) with w_0 = 0.

    mode="clip": a_j = clip(z_j * A, lo, hi)
    mode="tanh": a_j = lo + (1 + tanh(z_j)) / 2 * (hi - lo)     (smooth, strictly inside)
    mode="free": a_j = z_j * A, unconstrained (can violate the limits; used only by the penalty baseline)
    """
    V, A = hw.vel * h, hw.acc * h * h
    J = z.shape[-1]
    w = [torch.zeros_like(z[..., 0])]
    for j in range(J):
        prev = w[-1]
        lo = torch.clamp(-V - prev, min=-A)
        hi = torch.clamp(V - prev, max=A)
        if mode == "clip":
            a = torch.minimum(torch.maximum(z[..., j] * A, lo), hi)
        elif mode == "free":                     # no feasibility layer (for the penalty baseline only)
            a = z[..., j] * A
        else:
            a = lo + (1 + torch.tanh(z[..., j])) / 2 * (hi - lo)
        w.append(prev + a)
    return torch.stack(w, dim=-1)


def knots_to_samples(w, h):
    """w: (..., 2, J+1). Returns k: (..., T, 2) with T = J * h, sampled at integer sample times."""
    J = w.shape[-1] - 1
    P = torch.cat([torch.zeros_like(w[..., :1]), torch.cumsum(w, dim=-1)], dim=-1)  # P_0..P_{J+1}
    u = torch.arange(h, dtype=w.dtype, device=w.device) / h
    b0, b1, b2 = 0.5 * (1 - u) ** 2, 0.5 + u - u * u, 0.5 * u * u                    # (h,)
    seg0, seg1, seg2 = P[..., :J], P[..., 1:J + 1], P[..., 2:J + 2]                     # (..., 2, J)
    k = seg0[..., None] * b0 + seg1[..., None] * b1 + seg2[..., None] * b2              # (..., 2, J, h)
    k = k.flatten(-2)                                                                   # (..., 2, T)
    return k.transpose(-1, -2)


def shot_from_actions(z, hw, h, mode="clip"):
    """z: (..., 2*J) -> k-space samples (..., T, 2) of one shot."""
    z = z.reshape(*z.shape[:-1], 2, -1)
    return knots_to_samples(actions_to_knots(z, hw, h, mode), h)


def violation_stats(k, hw):
    """Per-axis finite-difference gradient and slew as fractions of the limits, for a batch of shots (..., T, 2)
    starting from rest at k=0. Returns (g_frac, s_frac) tensors (differentiable)."""
    k = torch.cat([torch.zeros_like(k[..., :1, :]), k], dim=-2)
    g = k.diff(dim=-2)
    s = g.diff(dim=-2)
    return g.abs() / hw.vel, s.abs() / hw.acc


def hardware_check(k, hw):
    """Max gradient and slew as a fraction of the limits, from finite differences of the samples.
    k: (..., T, 2). The shot starts from rest at k=0, so a zero sample is prepended."""
    k = torch.cat([torch.zeros_like(k[..., :1, :]), k], dim=-2)
    g = k.diff(dim=-2)
    s = g.diff(dim=-2)
    return (g.abs().amax() / hw.vel).item(), (s.abs().amax() / hw.acc).item()


# ----------------------------------------------------------------------------------------------
# Non-uniform DFT on an n x n grid
# ----------------------------------------------------------------------------------------------
def grid_coords(n, device=None, dtype=torch.float32):
    r = torch.arange(n, device=device, dtype=dtype) - n // 2
    yy, xx = torch.meshgrid(r, r, indexing="ij")
    return yy.reshape(-1), xx.reshape(-1)


def nudft_matrix(k, n):
    """k: (M, 2) as (k_y, k_x) in cycles/FOV. Returns E: (M, n*n) with E x = (1/n) sum_r x(r) exp(-2 pi i k.r / n).
    At integer k this equals the centred orthonormal FFT, so it is consistent with the preprocessing."""
    yy, xx = grid_coords(n, k.device, k.dtype)
    phase = -2 * math.pi * (k[:, 0:1] * yy[None] + k[:, 1:2] * xx[None]) / n
    return torch.polar(torch.full_like(phase, 1.0 / n), phase)


def acquire(x_hi, k, n_lo, noise_std=0.0, generator=None):
    """Simulated measurements of the high-resolution truth x_hi (N x N, complex) at k (M, 2).
    Scaled to match the n_lo-grid operator: at integer k the result equals nudft_matrix(k, n_lo) @ x_lo."""
    N = x_hi.shape[-1]
    y = (nudft_matrix(k, N) @ x_hi.reshape(-1)) * (n_lo / N)
    if noise_std > 0:
        nr = torch.randn(y.shape, generator=generator, dtype=k.dtype)
        ni = torch.randn(y.shape, generator=generator, dtype=k.dtype)
        y = y + noise_std * torch.complex(nr, ni) / math.sqrt(2)
    return y


def inside_grid(k, n):
    """Mask of samples inside the n-grid Nyquist box (others cannot be represented on the grid and are dropped)."""
    lim = n / 2 - 0.5          # strict: rounding to the nearest grid cell must stay within -n/2 .. n/2 - 1
    return (k[..., 0].abs() < lim) & (k[..., 1].abs() < lim)


# ----------------------------------------------------------------------------------------------
# Reconstruction: regularised least squares by conjugate gradient
# ----------------------------------------------------------------------------------------------
def cg_recon(E, y, n, lam=1e-2, iters=15, x0=None):
    """argmin_x ||E x - y||^2 + lam ||x||^2 by CG on (E^H E + lam I) x = E^H y. Differentiable (unrolled).
    E: (M, n*n) complex, y: (M,). Returns (n, n) complex."""
    if E.shape[0] == 0:
        return torch.zeros(n, n, dtype=torch.complex64, device=y.device)
    Eh = E.conj().T
    b = Eh @ y
    x = torch.zeros_like(b) if x0 is None else x0.reshape(-1)
    r = b - (Eh @ (E @ x) + lam * x)
    p = r
    rs = torch.vdot(r, r).real
    for _ in range(iters):
        Ap = Eh @ (E @ p) + lam * p
        alpha = rs / (torch.vdot(p, Ap).real + 1e-30)
        x = x + alpha * p
        r = r - alpha * Ap
        rs_new = torch.vdot(r, r).real
        p = r + (rs_new / (rs + 1e-30)) * p
        rs = rs_new
    return x.reshape(n, n)


def cg_recon_batch(E, Y, n, lam=1e-2, iters=15, x0=None):
    """Same as cg_recon for a batch of measurement vectors sharing one trajectory.
    E: (M, n*n), Y: (M, B), x0: optional (B, n, n) warm start. Returns (B, n, n)."""
    Eh = E.conj().T
    b = Eh @ Y                                             # (n*n, B)
    x = torch.zeros_like(b) if x0 is None else x0.reshape(x0.shape[0], -1).T
    r = b - (Eh @ (E @ x) + lam * x)
    p = r
    rs = (r.conj() * r).real.sum(0)
    for _ in range(iters):
        Ap = Eh @ (E @ p) + lam * p
        alpha = rs / ((p.conj() * Ap).real.sum(0) + 1e-30)
        x = x + alpha * p
        r = r - alpha * Ap
        rs_new = (r.conj() * r).real.sum(0)
        p = r + (rs_new / (rs + 1e-30)) * p
        rs = rs_new
    return x.T.reshape(-1, n, n)


# ----------------------------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------------------------
def _gauss_window(size=7, sigma=1.5, device=None, dtype=torch.float32):
    g = torch.exp(-(torch.arange(size, device=device, dtype=dtype) - size // 2) ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :])[None, None]


def ssim(a, b, data_range=1.0):
    """SSIM between real images a, b of shape (..., n, n). Gaussian window 7x7, sigma 1.5. Differentiable."""
    shp = a.shape
    a = a.reshape(-1, 1, *shp[-2:])
    b = b.reshape(-1, 1, *shp[-2:])
    w = _gauss_window(device=a.device, dtype=a.dtype)
    C1, C2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    mu_a, mu_b = F.conv2d(a, w), F.conv2d(b, w)
    saa = F.conv2d(a * a, w) - mu_a ** 2
    sbb = F.conv2d(b * b, w) - mu_b ** 2
    sab = F.conv2d(a * b, w) - mu_a * mu_b
    m = ((2 * mu_a * mu_b + C1) * (2 * sab + C2)) / ((mu_a ** 2 + mu_b ** 2 + C1) * (saa + sbb + C2))
    return m.mean(dim=(-1, -2, -3)).reshape(shp[:-2])


def psnr(a, b, data_range=1.0):
    mse = ((a - b) ** 2).mean(dim=(-1, -2))
    return 10 * torch.log10(data_range ** 2 / (mse + 1e-12))
