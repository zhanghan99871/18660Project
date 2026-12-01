## Figure 9: partially informed swarm across p

Test sweep `/home/chealisa/Desktop/optim/project/18660Project/results/partially_informed/20261130-133836-207489_pi0.2_20261130-132045` (rules trained at p = 0.2).

Median over seeds / starts; whiskers: IQR (three runs or more) or min–max. Filled markers at T, hollow at 2T (evaluated for small p only). Uninformed arrival is undefined at p = 1.

- [`fig9_pi_test_id.png`](fig9_pi_test_id.png): pi_test_id: overall (top) and uninformed (bottom) arrival vs the tested p; left: rules trained at p, right: rules trained at p = 1 and the hand-tuned rule
- [`fig9_pi_test_ood.png`](fig9_pi_test_ood.png): pi_test_ood: overall (top) and uninformed (bottom) arrival vs the tested p; left: rules trained at p, right: rules trained at p = 1 and the hand-tuned rule
- [`fig9.csv`](fig9.csv): the medians and spreads behind the figures; the sweep's own `summary.md` and `arrival_curves.png` (arrival over time, 2T) are in `/home/chealisa/Desktop/optim/project/18660Project/results/partially_informed/20261130-133836-207489_pi0.2_20261130-132045`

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
