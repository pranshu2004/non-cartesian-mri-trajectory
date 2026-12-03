#!/usr/bin/env python3
"""Preprocess fastMRI multicoil knee k-space into small complex single-coil images.

Pipeline per slice:
  1. multicoil k-space (15, 640, 368), centred  ->  per-coil complex images (inverse FFT)
  2. crop images to the central 320x320 (removes 2x readout oversampling and the zero-filled edge columns)
  3. coil combination into one complex image (--method):
       roemer (default): pixel-wise sensitivity-weighted combination, sensitivities estimated from the
                         low-frequency centre of k-space; a smooth phase is restored from a low-resolution
                         ESC image so the result is not artificially real-valued.
       esc:              fastMRI emulated single coil, one global set of complex coil weights fitted by least
                         squares to the RSS image. Can partly cancel where coil phases vary across the FOV.
  4. downsample by cropping the centre of its k-space to 128x128 and 64x64 (same field of view,
     lower resolution, properly band-limited)
  5. scale each slice so that max |x64| = 1

Low-signal edge slices of each volume are dropped (95th-percentile RSS below --keep-frac of the volume's
best slice), as are slices whose coil combination fails (anatomy-only error above --max-err).

Inputs (pick one):
  --deconstructed DIR   per-slice files fileXXXXXXX_SSS.npy, each (15, 640, 368) complex64
  --h5 DIR              fastMRI .h5 volumes with a 'kspace' dataset (slices, 15, 640, 368)

Output: one .npz with
  x64   (N, 64, 64)   complex64   ground truth used for reconstruction / metrics
  x128  (N, 128, 128) complex64   higher-resolution version used to generate measurements (avoids the inverse crime)
  scale (N,)          float32     factor applied to each slice
  esc_rel_err (N,)    float32     || |combined| - RSS || / ||RSS|| on the anatomy at 320x320 (sanity check)
  volume (N,) str, slice_idx (N,) int

Example:
  python preprocess_knee.py --deconstructed ~/health/knee_data/train/deconstructed_train \
      --n-volumes 100 --out data/knee_train.npz --workers 16 --preview
  python preprocess_knee.py --h5 ~/health/knee_data/val/multicoil_val \
      --n-volumes 30 --out data/knee_val.npz --workers 16 --preview
"""
import argparse
import glob
import os
import re
import sys
import time
from collections import defaultdict
from multiprocessing import Pool

import numpy as np

CROP = 320


def ifft2c(k):
    return np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(k, axes=(-2, -1)), norm="ortho"), axes=(-2, -1))


def fft2c(x):
    return np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(x, axes=(-2, -1)), norm="ortho"), axes=(-2, -1))


def center_crop(x, h, w):
    H, W = x.shape[-2:]
    top, left = (H - h) // 2, (W - w) // 2
    return x[..., top:top + h, left:left + w]


def downsample(x, n):
    """Band-limited downsampling: keep the central n x n of k-space. Same FOV, coarser pixels.
    The factor n/N keeps image intensities comparable under orthonormal FFTs."""
    N = x.shape[-1]
    return ifft2c(center_crop(fft2c(x), n, n)) * (n / N)


def lowpass(x, r):
    """Keep a Hann-tapered central (2r x 2r) block of k-space: a smooth low-resolution version of x."""
    H, W = x.shape[-2:]
    win = np.zeros((H, W))
    h = np.hanning(2 * r + 2)[1:-1]
    win[H // 2 - r:H // 2 + r, W // 2 - r:W // 2 + r] = np.outer(h, h)
    return ifft2c(fft2c(x) * win)


def process_slice(kspace, method="roemer", calib=12):
    """kspace: (coils, 640, 368) complex.
    Returns a complex 320x320 single-coil image, the RSS image, and the anatomy-only error of |image| vs RSS.

    method="esc":    fastMRI-style emulated single coil (one global set of complex coil weights, least squares to RSS).
                     Can partly cancel where coil phases vary across the FOV.
    method="roemer": pixel-wise sensitivity-weighted combination with sensitivities estimated from the low-frequency
                     centre of k-space (magnitude close to RSS everywhere), then a smooth realistic phase is put back
                     from a low-resolution ESC image.
    """
    coils = center_crop(ifft2c(kspace.astype(np.complex128)), CROP, CROP)   # (C, 320, 320)
    rss = np.sqrt(np.sum(np.abs(coils) ** 2, axis=0))                        # (320, 320), real
    A = coils.reshape(coils.shape[0], -1).T                                 # (320*320, C)
    w, *_ = np.linalg.lstsq(A, rss.reshape(-1).astype(np.complex128), rcond=None)
    if method == "esc":
        img = (A @ w).reshape(CROP, CROP)
    else:
        low = lowpass(coils, calib)                                          # (C, 320, 320) low-res coil images
        sens = low / (np.sqrt(np.sum(np.abs(low) ** 2, axis=0)) + 1e-12)     # sensitivity estimates, sum |S|^2 = 1
        mag_img = np.sum(np.conj(sens) * coils, axis=0)                      # ~real, magnitude ~ RSS
        ref = np.tensordot(w, low, axes=(0, 0))                              # low-res ESC image: smooth phase reference
        img = mag_img * np.exp(1j * np.angle(ref))
    # Error measured only on the anatomy (pixels above 10% of the slice's 99th-percentile RSS),
    # so background noise does not dominate it.
    fg = rss > 0.1 * np.percentile(rss, 99)
    rel_err = np.linalg.norm(np.abs(img[fg]) - rss[fg]) / (np.linalg.norm(rss[fg]) + 1e-30)
    return img, rss, rel_err


def load_volume_slices(item):
    """item = (volume_id, kind, path_or_paths). Yields (slice_idx, kspace)."""
    vol, kind, src = item
    if kind == "npy":
        for p in src:
            s = int(re.search(r"_(\d+)\.npy$", p).group(1))
            yield s, np.load(p)
    else:
        import h5py
        with h5py.File(src, "r") as f:
            ks = f["kspace"]
            for s in range(ks.shape[0]):
                yield s, ks[s]


def process_volume(args):
    item, keep_frac, max_err, method = args
    vol = item[0]
    rows = []
    for s, k in load_volume_slices(item):
        esc, rss, err = process_slice(k, method)
        # Signal level = 95th percentile of RSS: tracks bright anatomy, barely moved by the noise floor.
        rows.append((s, esc, float(np.percentile(rss, 95)), err))
    if not rows:
        return []
    best = max(r[2] for r in rows)
    out = []
    for s, esc, m, err in rows:
        if m < keep_frac * best or err > max_err:
            continue  # low-signal edge slice, or failed coil combination
        x128 = downsample(esc, 128)
        x64 = downsample(esc, 64)
        scale = 1.0 / (np.abs(x64).max() + 1e-30)
        out.append(dict(volume=vol, slice_idx=s, x64=(x64 * scale).astype(np.complex64),
                        x128=(x128 * scale).astype(np.complex64), scale=np.float32(scale),
                        esc_rel_err=np.float32(err)))
    return out


def list_items(args):
    if args.deconstructed:
        groups = defaultdict(list)
        for p in glob.glob(os.path.join(os.path.expanduser(args.deconstructed), "*.npy")):
            m = re.match(r"(.+)_(\d+)\.npy$", os.path.basename(p))
            if m:
                groups[m.group(1)].append(p)
        items = [(v, "npy", sorted(ps)) for v, ps in sorted(groups.items())]
    else:
        files = sorted(glob.glob(os.path.join(os.path.expanduser(args.h5), "*.h5")))
        items = [(os.path.splitext(os.path.basename(p))[0], "h5", p) for p in files]
    if not items:
        sys.exit("No input files found.")
    rng = np.random.default_rng(args.seed)
    if args.n_volumes and args.n_volumes < len(items):
        idx = np.sort(rng.choice(len(items), args.n_volumes, replace=False))
        items = [items[i] for i in idx]
    return items


def save_preview(res, path, n=4):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"(preview skipped: {e})")
        return
    pick = np.linspace(0, len(res) - 1, min(n, len(res))).astype(int)
    fig, ax = plt.subplots(len(pick), 4, figsize=(12, 3 * len(pick)), squeeze=False)
    for r, i in enumerate(pick):
        d = res[i]
        k64 = fft2c(d["x64"])
        panels = [(np.abs(d["x128"]), "|x128|"), (np.abs(d["x64"]), "|x64|"),
                  (np.angle(d["x64"]), "phase x64"), (np.log1p(np.abs(k64)), "log|k64|")]
        for c, (img, t) in enumerate(panels):
            ax[r, c].imshow(img, cmap="twilight" if "phase" in t else "gray")
            ax[r, c].set_title(f"{d['volume']} s{d['slice_idx']}: {t}", fontsize=8)
            ax[r, c].axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=90)
    plt.close()
    print(f"preview saved: {path}")


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--deconstructed", help="dir of per-slice .npy files")
    src.add_argument("--h5", help="dir of fastMRI .h5 volumes")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-volumes", type=int, default=0, help="random subset of volumes (0 = all)")
    ap.add_argument("--keep-frac", type=float, default=0.5,
                    help="drop slices whose 95th-percentile RSS is below this fraction of the volume's best")
    ap.add_argument("--max-err", type=float, default=0.2,
                    help="drop slices whose ESC-vs-RSS error on the anatomy exceeds this")
    ap.add_argument("--method", choices=["roemer", "esc"], default="roemer",
                    help="coil combination: roemer (default, pixel-wise, smooth phase restored) or esc (fastMRI-style)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--preview", action="store_true")
    args = ap.parse_args()

    items = list_items(args)
    print(f"{len(items)} volumes, {args.workers} workers")
    t0 = time.time()
    res = []
    with Pool(args.workers) as pool:
        for i, out in enumerate(pool.imap_unordered(process_volume, [(it, args.keep_frac, args.max_err, args.method) for it in items]), 1):
            res.extend(out)
            print(f"  [{i}/{len(items)}] slices kept so far: {len(res)}  ({time.time() - t0:.0f}s)", flush=True)
    res.sort(key=lambda d: (d["volume"], d["slice_idx"]))
    if not res:
        sys.exit("No slices kept.")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(args.out,
             x64=np.stack([d["x64"] for d in res]),
             x128=np.stack([d["x128"] for d in res]),
             scale=np.array([d["scale"] for d in res]),
             esc_rel_err=np.array([d["esc_rel_err"] for d in res]),
             volume=np.array([d["volume"] for d in res]),
             slice_idx=np.array([d["slice_idx"] for d in res]))
    errs = np.array([d["esc_rel_err"] for d in res])
    print(f"saved {len(res)} slices to {args.out} ({os.path.getsize(args.out) / 1e6:.0f} MB) in {time.time() - t0:.0f}s")
    print(f"ESC vs RSS relative error: median {np.median(errs):.3f}, max {errs.max():.3f}")
    if args.preview:
        save_preview(res, os.path.splitext(args.out)[0] + "_preview.png")


if __name__ == "__main__":
    main()
