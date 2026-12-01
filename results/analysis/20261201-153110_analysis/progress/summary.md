## Loss and success along optimization

- [`progress_phase1.png`](progress_phase1.png): Phase 1, every method's best-so-far rule tested on `test_id` along the run, vs evaluations and wall-clock seconds (median over seeds, band: spread)
- [`progress_phase2.png`](progress_phase2.png): Phase 2, every method's best-so-far rule tested on `test_id` along the run, vs evaluations (validation checkpoints) and wall-clock seconds (median over starts, band: spread)
- [`progress_phase3_exp3_test_extrap.png`](progress_phase3_exp3_test_extrap.png): Phase 3 on `exp3_test_extrap`: each fine-tuning method's rule at every budget, on the maps' held-out evaluation episodes, vs rollouts and wall-clock seconds (median over maps); dashed: the zero-shot starts
- [`progress_phase3_exp3_test_interp.png`](progress_phase3_exp3_test_interp.png): Phase 3 on `exp3_test_interp`: each fine-tuning method's rule at every budget, on the maps' held-out evaluation episodes, vs rollouts and wall-clock seconds (median over maps); dashed: the zero-shot starts
- [`progress.csv`](progress.csv): every point behind the figures

Phase 1: the best rule after k evaluations (on the training loss), k on a geometric grid. Phase 2: the rule each run would return at a validation checkpoint (the best checkpoint so far). Both tested on the hard simulator, every agent informed. Wall-clock excludes compilation (and, Phase 2, the validation checkpoints).
