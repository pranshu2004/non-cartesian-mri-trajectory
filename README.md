# Hardware-feasible learned non-Cartesian MRI trajectories

Learns k-space trajectories for accelerated knee MRI (fastMRI) that satisfy the scanner's gradient and slew-rate limits exactly, by construction, using a B-spline feasibility layer. Two learners use the layer: a fixed gradient-trained design and an adaptive RL (PPO) policy.

## Code files

Suggested reading order:

1. `mri_core.py`: physics core (hardware limits, B-spline feasibility layer, NUDFT acquisition, CG reconstruction, SSIM/PSNR). Read this first; everything else builds on it.
2. `traj_env.py`: Gymnasium environment (one shot per step) and the radial, spiral and random baselines.
3. `train_fixed.py`: optimises one fixed trajectory by gradient descent through the layer; also the penalty baseline and the clip/tanh variants.
4. `train_ppo.py`: trains the adaptive PPO policy (Stable-Baselines3).
5. `evaluate.py`: scores methods on validation slices and runs the paired statistical tests.
6. `preprocess_knee.py`: turns raw fastMRI multicoil k-space into the complex 64x64 and 128x128 images used everywhere.
7. `test_core.py`: sanity checks (feasibility, operator, reconstruction, gradients).
8. `plot_curves.py`, `plot_trajs.py`: learning-curve and trajectory figures.

The data (`data/*.npz`) and PPO checkpoints are not in the repo.

## Folders

### `runs/`: one folder per training run

| Name | What it is |
|---|---|
| `fixed_grad` | Gradient-trained fixed trajectory, clip layer |
| `cmp_layer_tanh` | Gradient-trained, smooth (tanh) layer. **Best result so far** |
| `cmp_layer_mu0` | Gradient-trained, clip layer (constraint comparison) |
| `cmp_penalty_mu{1,10,100}` | Penalty baseline instead of the layer, at three penalty weights |
| `ppo_scratch` | Adaptive PPO from scratch |
| `ppo_residual` | Adaptive PPO initialised at radial |
| `ppo_on_fixed_lowstd` | Adaptive PPO initialised at `fixed_grad` |
| `ppo_on_fixed_lowstd_nonadaptive` | Same, but the policy cannot see the image (control for adaptivity) |
| `ppo_on_fixed`, `ppo_on_fixed_nonadaptive` | Earlier higher-exploration runs, stopped by hand (no final model) |
| `smoke`, `smoke2` | Short pipeline tests; ignore |

Files inside:

- Every run: `config.json`, the exact arguments used.
- Gradient runs: `Z.npy` (the learned trajectory as raw actions, shape (16 shots, 32)), `log.csv` (loss and validation SSIM over steps), `summary.json` (final SSIM on 200 slices, max gradient/slew as a fraction of the limit, share of samples violating), `waveforms.png` (gradient and slew waveforms against the limits).
- PPO runs: `final_model.zip` (the policy), `progress.csv` (training log), `val_curve.csv` (validation SSIM over training steps).

### `results/`: evaluation outputs

- `final_eval/`: the main comparison on 200 validation slices.
  - `results.csv`: one row per method: mean/std SSIM and PSNR, max gradient/slew fraction (1.0 = at the limit), adaptivity spread (how much shots vary between slices; 0 for fixed designs), distance from radial.
  - `per_slice.csv`: SSIM and PSNR per method per slice (used for the paired tests).
  - `trajectories.png`, `ssim_per_shot.png` (SSIM as shots are added), `recon_examples.png`.
- `baseline_sweep/`: early 32-slice sweep of the baselines; superseded by `final_eval/`.
- `learning_curves.png`: PPO validation SSIM against training steps, with the gradient design and radial as reference lines.

Note: tanh designs are scored in their own `summary.json`, not in `final_eval/`.

### `figs/`: slide figures

`fig_traj_{learned,radial,best}_{icon,axes}.png`: learned = `fixed_grad`, best = `cmp_layer_tanh`. `icon` has no axes; `axes` shows k in cycles/FOV, coloured by shot.
