# Analysis

Folder `/home/chealisa/Desktop/optim/project/18660Project/results/analysis/20261201-153110_analysis`. Sections, as far as they were run: generalization gap and Figure 4 (`generalization/`), loss and success along optimization (`progress/`), over simulation time (`timeline/`), Figure 9 (`pi/`), success vs the training p (`psweep/`).

## Loss and success along optimization

- [`progress_phase1.png`](progress/progress_phase1.png): Phase 1, every method's best-so-far rule tested on `test_id` along the run, vs evaluations and wall-clock seconds (median over seeds, band: spread)
- [`progress_phase2.png`](progress/progress_phase2.png): Phase 2, every method's best-so-far rule tested on `test_id` along the run, vs evaluations (validation checkpoints) and wall-clock seconds (median over starts, band: spread)
- [`progress_phase3_exp3_test_extrap.png`](progress/progress_phase3_exp3_test_extrap.png): Phase 3 on `exp3_test_extrap`: each fine-tuning method's rule at every budget, on the maps' held-out evaluation episodes, vs rollouts and wall-clock seconds (median over maps); dashed: the zero-shot starts
- [`progress_phase3_exp3_test_interp.png`](progress/progress_phase3_exp3_test_interp.png): Phase 3 on `exp3_test_interp`: each fine-tuning method's rule at every budget, on the maps' held-out evaluation episodes, vs rollouts and wall-clock seconds (median over maps); dashed: the zero-shot starts
- [`progress.csv`](progress/progress.csv): every point behind the figures

Phase 1: the best rule after k evaluations (on the training loss), k on a geometric grid. Phase 2: the rule each run would return at a validation checkpoint (the best checkpoint so far). Both tested on the hard simulator, every agent informed. Wall-clock excludes compilation (and, Phase 2, the validation checkpoints).

## Loss and success over simulation time

- [`timeline.png`](timeline/timeline.png): each method's selected rule over the episode: the task loss of the episode cut at t, the success rate at t (arrival of at least the success threshold), and the share of episodes without any contact so far. Phases 1 and 2 on `test_id`, Phase 3 on the test maps' held-out evaluation episodes; the hand-tuned rule dashed
- [`timeline.csv`](timeline/timeline.csv): the curves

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

## Success vs the training informed fraction p

Invocations: `pi0.1_20261130-133923` (p = 0.1), `pi0.2_20261130-132045` (p = 0.2), `pi0.5_20261130-130206` (p = 0.5); fully informed Exp3 `exp3_main`.

- [`psweep.png`](psweep/psweep.png): every rule type trained at p and tested at the same p, success rate (top) and success-and-collision-free (bottom), median over seeds / starts (Exp3: maps) with the spread; p = 1 holds the invocations' FI controls, the FI adaptive baseline and the fully informed Exp3. The hand-tuned rule (dashed) is not trained; it is tested at every p
- [`psweep.csv`](psweep/psweep.csv): every point

### pi_test_id: success rate, median over runs

| Rule | p = 0.1 | p = 0.2 | p = 0.5 | p = 1 |
|---|---|---|---|---|
| Fixed-5 | 0.34 (3) | 0.60 (3) | 0.82 (3) | 0.90 (9) |
| Fixed-4, no alignment | 0.00 (3) | 0.04 (3) | 0.34 (3) | 0.26 (9) |
| Fixed-4, no cohesion | 0.00 (3) | 0.00 (3) | 0.06 (3) | 0.90 (9) |
| Fixed-3 | 0.00 (3) | 0.00 (3) | 0.00 (3) | 0.24 (9) |
| Adaptive-25 | 0.54 (1) | 0.62 (1) | 0.82 (1) | 0.90 (1) |
| hand-tuned | 0.00 (1) | 0.02 (1) | 0.22 (1) | 0.90 (1) |

