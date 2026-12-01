## Loss and success over simulation time

- [`timeline.png`](timeline.png): each method's selected rule over the episode: the task loss of the episode cut at t, the success rate at t (arrival of at least the success threshold), and the share of episodes without any contact so far. Phases 1 and 2 on `test_id`, Phase 3 on the test maps' held-out evaluation episodes; the hand-tuned rule dashed
- [`timeline.csv`](timeline.csv): the curves

| Column | Rule | Final success | Final collision-free | t to 50 % of final success (s) | t to 90 % (s) |
|---|---|---|---|---|---|
| Phase 1 | hand-tuned | 0.86 | 0.46 | 10.3 | 11.6 |
| Phase 1 | CMA-ES | 0.88 | 0.65 | 13.1 | 14.8 |
| Phase 1 | BO | 0.88 | 0.88 | 13.3 | 15.4 |
| Phase 1 | Diffusion Evolution | 0.89 | 0.47 | 12.7 | 14.3 |
| Phase 1 | Random search | 0.88 | 0.69 | 14.7 | 17.1 |
| Phase 1 | CMA-ES, Fixed-3 ablation | 0.55 | 0.63 | 16.4 | 19.2 |
| Phase 2 | hand-tuned | 0.86 | 0.46 | 10.3 | 11.6 |
| Phase 2 | CMA-ES, continuation | 0.88 | 0.68 | 10.9 | 13.1 |
| Phase 2 | CMA-ES, fixed soft | 0.88 | 0.85 | 12.1 | 14.0 |
| Phase 2 | CMA-ES, hard | 0.88 | 0.88 | 13.3 | 15.4 |
| Phase 2 | L-BFGS-B, continuation | 0.88 | 0.87 | 12.9 | 14.9 |
| Phase 2 | L-BFGS-B, fixed soft | 0.88 | 0.88 | 13.3 | 15.4 |
| Phase 2 | L-BFGS-B, hard | 0.88 | 0.88 | 13.3 | 15.4 |
| Phase 2 | Time-25 (L-BFGS-B, continuation) | 0.88 | 0.88 | 13.3 | 15.4 |
| Phase 2 | H3 single map (L-BFGS-B, continuation) | 0.88 | 0.88 | 13.3 | 15.4 |
| Phase 3 | hand-tuned | 0.75 | 0.37 | 10.3 | 11.9 |
| Phase 3 | U-0: theta_U | 0.79 | 0.68 | 13.2 | 14.9 |
| Phase 3 | A-0: g(psi) | 0.60 | 0.88 | 12.7 | 16.6 |
| Phase 3 | FT-cold @ 3200 | 0.77 | 0.50 | 8.1 | 13.3 |
| Phase 3 | FT-U @ 3200 | 0.81 | 0.56 | 8.1 | 12.8 |
| Phase 3 | FT-A @ 3200 | 0.79 | 0.60 | 8.3 | 13.1 |
| Phase 3 | oracle | 0.89 | 0.51 | 7.5 | 13.6 |
