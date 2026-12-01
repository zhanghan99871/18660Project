# Analysis

Folder `/home/chealisa/Desktop/optim/project/18660Project/results/analysis/20261201-113922_analysis`. Sections: generalization gap and Figure 4 (`generalization/`), Figure 9 (`pi/`).

## Generalization gap and Figure 4

Tags: Exp1 `exp1_main`, Exp2 `exp2_main`; scope all; test splits `test_id` (T-ID), `test_ood` (T-OOD), `test_scale_n20_fixed_area` (T-Scale), `test_scale_n50_fixed_area` (T-Scale), `test_scale_n100_fixed_area` (T-Scale), `test_scale_n20_fixed_density` (T-Scale), `test_scale_n50_fixed_density` (T-Scale), `test_scale_n100_fixed_density` (T-Scale).

- [`gap.png`](generalization/gap.png): the generalization gap per run (dots) and its median, per test set: task loss test − train (positive: worse on the test set) and success-and-collision-free train − test (positive: a drop); T-Scale is the mean over the scale splits
- [`fig4_tests.png`](generalization/fig4_tests.png): Figure 4, Fixed-5 (the Exp1 CMA-ES seeds) and Adaptive-25 / Time-25 of the protocol cell `lbfgsb_continuation` on T-ID, T-OOD and T-Scale (N at fixed area and at fixed density; N = 30 is T-ID), median over runs with the spread; dashed: hand-tuned
- [`gap.csv`](generalization/gap.csv): every run on its training split and every test split, with the gaps
- [`evaluations.json`](generalization/evaluations.json): the cached evaluations

### Generalization gap per group

Median over the group's runs [min, max]. Task loss: test − train; success-and-collision-free (s&cf): train − test. T-Scale: mean over the scale splits.

| Group | Runs | Training split | Train task loss | Train s&cf | T-ID task-loss gap | T-ID s&cf drop | T-OOD task-loss gap | T-OOD s&cf drop | T-Scale task-loss gap | T-Scale s&cf drop |
|---|---|---|---|---|---|---|---|---|---|---|
| Exp1 CMA-ES | 1 | `exp1_train` | 0.209 | 0.750 | +0.137 | +0.180 | +0.631 | +0.380 | +0.097 | +0.193 |
| Exp1 BO | 1 | `exp1_train` | 0.214 | 0.812 | +0.034 | +0.032 | +0.418 | +0.393 | +0.025 | +0.146 |
| Exp1 Diffusion Evolution | 1 | `exp1_train` | 0.257 | 0.500 | +0.325 | +0.050 | +1.712 | +0.150 | +0.251 | +0.060 |
| Exp1 Random search | 1 | `exp1_train` | 0.245 | 0.875 | +0.074 | +0.245 | +0.673 | +0.485 | +0.063 | +0.298 |
| Exp1 CMA-ES, Fixed-3 ablation | 1 | `exp1_train` | 0.306 | 0.500 | +0.357 | +0.040 | +3.215 | +0.180 | +0.272 | +0.077 |
| Exp2 CMA-ES, continuation | 1 | `exp2_train` | 0.265 | 0.594 | -0.037 | -0.036 | +0.270 | +0.174 | -0.046 | -0.006 |
| Exp2 CMA-ES, fixed soft | 1 | `exp2_train` | 0.272 | 0.625 | -0.021 | -0.135 | +0.337 | +0.215 | -0.042 | +0.002 |
| Exp2 CMA-ES, hard | 1 | `exp2_train` | 0.274 | 0.719 | -0.026 | -0.061 | +0.358 | +0.299 | -0.035 | +0.052 |
| Exp2 L-BFGS-B, continuation = theta_U | 1 | `exp2_train` | 0.277 | 0.688 | -0.013 | -0.083 | +0.332 | +0.237 | -0.039 | +0.067 |
| Exp2 L-BFGS-B, fixed soft | 1 | `exp2_train` | 0.274 | 0.719 | -0.026 | -0.061 | +0.358 | +0.299 | -0.035 | +0.052 |
| Exp2 L-BFGS-B, hard | 1 | `exp2_train` | 0.274 | 0.719 | -0.026 | -0.061 | +0.358 | +0.299 | -0.035 | +0.052 |
| Exp2 Time-25 (L-BFGS-B, continuation) | 1 | `exp2_train` | 0.274 | 0.719 | -0.026 | -0.061 | +0.358 | +0.299 | -0.035 | +0.052 |
| Exp2 H3 single map (L-BFGS-B, continuation) | 1 | `exp2_train_single_bottleneck` | 0.337 | 0.000 | -0.089 | -0.780 | +0.295 | -0.420 | -0.098 | -0.667 |

### Every test split (median over runs: task loss / s&cf)

| Group | test_id | test_ood | test_scale_n20_fixed_area | test_scale_n50_fixed_area | test_scale_n100_fixed_area | test_scale_n20_fixed_density | test_scale_n50_fixed_density | test_scale_n100_fixed_density |
|---|---|---|---|---|---|---|---|---|
| Exp1 CMA-ES | 0.346 / 0.57 | 0.840 / 0.37 | 0.314 / 0.70 | 0.252 / 0.54 | 0.162 / 0.62 | 0.247 / 0.78 | 0.432 / 0.42 | 0.426 / 0.28 |
| Exp1 BO | 0.248 / 0.78 | 0.632 / 0.42 | 0.252 / 0.80 | 0.204 / 0.76 | 0.153 / 0.68 | 0.234 / 0.88 | 0.309 / 0.54 | 0.283 / 0.34 |
| Exp1 Diffusion Evolution | 0.582 / 0.45 | 1.969 / 0.35 | 0.523 / 0.52 | 0.521 / 0.36 | 0.250 / 0.42 | 0.316 / 0.74 | 0.735 / 0.34 | 0.701 / 0.26 |
| Exp1 Random search | 0.319 / 0.63 | 0.918 / 0.39 | 0.300 / 0.74 | 0.267 / 0.58 | 0.177 / 0.60 | 0.285 / 0.82 | 0.424 / 0.46 | 0.396 / 0.26 |
| Exp1 CMA-ES, Fixed-3 ablation | 0.664 / 0.46 | 3.521 / 0.32 | 0.391 / 0.36 | 0.986 / 0.48 | 0.454 / 0.62 | 0.364 / 0.42 | 0.650 / 0.40 | 0.626 / 0.26 |
| Exp2 CMA-ES, continuation | 0.229 / 0.63 | 0.535 / 0.42 | 0.224 / 0.70 | 0.209 / 0.64 | 0.155 / 0.68 | 0.205 / 0.86 | 0.281 / 0.44 | 0.243 / 0.28 |
| Exp2 CMA-ES, fixed soft | 0.251 / 0.76 | 0.609 / 0.41 | 0.237 / 0.76 | 0.199 / 0.60 | 0.150 / 0.70 | 0.224 / 0.88 | 0.296 / 0.46 | 0.277 / 0.34 |
| Exp2 CMA-ES, hard | 0.248 / 0.78 | 0.632 / 0.42 | 0.252 / 0.80 | 0.204 / 0.76 | 0.153 / 0.68 | 0.234 / 0.88 | 0.309 / 0.54 | 0.283 / 0.34 |
| Exp2 L-BFGS-B, continuation = theta_U | 0.264 / 0.77 | 0.610 / 0.45 | 0.252 / 0.76 | 0.201 / 0.66 | 0.150 / 0.66 | 0.225 / 0.88 | 0.313 / 0.48 | 0.289 / 0.28 |
| Exp2 L-BFGS-B, fixed soft | 0.248 / 0.78 | 0.632 / 0.42 | 0.252 / 0.80 | 0.204 / 0.76 | 0.153 / 0.68 | 0.234 / 0.88 | 0.309 / 0.54 | 0.283 / 0.34 |
| Exp2 L-BFGS-B, hard | 0.248 / 0.78 | 0.632 / 0.42 | 0.252 / 0.80 | 0.204 / 0.76 | 0.153 / 0.68 | 0.234 / 0.88 | 0.309 / 0.54 | 0.283 / 0.34 |
| Exp2 Time-25 (L-BFGS-B, continuation) | 0.248 / 0.78 | 0.632 / 0.42 | 0.252 / 0.80 | 0.204 / 0.76 | 0.153 / 0.68 | 0.234 / 0.88 | 0.309 / 0.54 | 0.283 / 0.34 |
| Exp2 H3 single map (L-BFGS-B, continuation) | 0.248 / 0.78 | 0.632 / 0.42 | 0.252 / 0.80 | 0.204 / 0.76 | 0.153 / 0.68 | 0.234 / 0.88 | 0.309 / 0.54 | 0.283 / 0.34 |

### H3 (multi-map vs single-map training)

The same protocol cell `lbfgsb_continuation`: multi-map on `exp2_train`, single-map on `exp2_train_single_bottleneck`. H3 expects the smaller gap for multi-map training. The single map is one scenario (a bottleneck), easier or harder than the test mixture, so its gap also reflects that difference: compare the test values too.

| Test set | Task-loss gap, multi | single | Test task loss, multi | single | s&cf drop, multi | single | Test s&cf, multi | single |
|---|---|---|---|---|---|---|---|---|
| T-ID | -0.013 | -0.089 | 0.264 | 0.248 | -0.083 | -0.780 | 0.770 | 0.780 |
| T-OOD | +0.332 | +0.295 | 0.610 | 0.632 | +0.237 | -0.420 | 0.450 | 0.420 |
| T-Scale | -0.039 | -0.098 | 0.238 | 0.239 | +0.067 | -0.667 | 0.620 | 0.667 |

## Figure 9: partially informed swarm across p

Test sweep `/home/chealisa/Desktop/optim/project/18660Project/results/partially_informed/20261130-133836-207489_pi0.2_20261130-132045` (rules trained at p = 0.2).

Median over seeds / starts; whiskers: IQR (three runs or more) or min–max. Filled markers at T, hollow at 2T (evaluated for small p only). Uninformed arrival is undefined at p = 1.

- [`fig9_pi_test_id.png`](pi/fig9_pi_test_id.png): pi_test_id: overall (top) and uninformed (bottom) arrival vs the tested p; left: rules trained at p, right: rules trained at p = 1 and the hand-tuned rule
- [`fig9_pi_test_ood.png`](pi/fig9_pi_test_ood.png): pi_test_ood: overall (top) and uninformed (bottom) arrival vs the tested p; left: rules trained at p, right: rules trained at p = 1 and the hand-tuned rule
- [`fig9.csv`](pi/fig9.csv): the medians and spreads behind the figures; the sweep's own `summary.md` and `arrival_curves.png` (arrival over time, 2T) are in `/home/chealisa/Desktop/optim/project/18660Project/results/partially_informed/20261130-133836-207489_pi0.2_20261130-132045`

### pi_test_id: arrival / uninformed arrival at T (median over runs)

| Rule | p = 0.1 | p = 0.2 | p = 0.5 | p = 1 |
|---|---|---|---|---|
| PI Fixed-5 | 0.55 / 0.53 | 0.86 / 0.83 | 0.95 / 0.91 | 0.98 / — |
| PI Fixed-4, no alignment | 0.15 / 0.07 | 0.47 / 0.36 | 0.82 / 0.67 | 0.96 / — |
| PI Fixed-4, no cohesion | 0.20 / 0.12 | 0.42 / 0.27 | 0.74 / 0.52 | 0.98 / — |
| PI Fixed-3 | 0.11 / 0.01 | 0.22 / 0.03 | 0.50 / 0.05 | 0.97 / — |
| PI Adaptive-25 | 0.66 / 0.63 | 0.88 / 0.86 | 0.94 / 0.92 | 0.98 / — |
| FI Fixed-5 (transfer) | 0.04 / 0.00 | 0.29 / 0.27 | 0.77 / 0.73 | 0.96 / — |
| FI Fixed-4, no alignment (control) | 0.05 / 0.00 | 0.14 / 0.02 | 0.45 / 0.20 | 0.79 / — |
| FI Fixed-4, no cohesion (control) | 0.12 / 0.05 | 0.36 / 0.25 | 0.75 / 0.57 | 0.97 / — |
| FI Fixed-3 (control) | 0.09 / 0.01 | 0.18 / 0.02 | 0.41 / 0.05 | 0.77 / — |
| FI Adaptive-25, gamma = 0 (transfer) | 0.08 / 0.03 | 0.37 / 0.28 | 0.80 / 0.67 | 0.96 / — |
| FI Adaptive-25, gamma = 1 (transfer) | 0.09 / 0.03 | 0.37 / 0.28 | 0.81 / 0.68 | 0.96 / — |
| hand-tuned | 0.10 / 0.01 | 0.32 / 0.16 | 0.72 / 0.48 | 0.97 / — |

