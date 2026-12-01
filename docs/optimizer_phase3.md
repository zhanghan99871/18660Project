# Optimizer Guide — Phase 3: amortized warm starts (Exp3)

Exp3 (doc §5.5, §6.6, §8.2) asks two questions about the universal adaptive
rule θ_U from Exp2:

- **Universality.** How much does tuning the rule to one map gain over θ_U?
  This is the gap Δ_U.
- **Amortization.** A cheap predictor g(ψ(E)) maps a map's descriptor to a
  rule. Does it close part of that gap zero-shot (the gap Δ_A), or make
  fine-tuning on a new map cheaper?

The phase adds the amortized pipeline: per-map solves on training maps, a
ridge model g, fine-tuning with anytime budgets on test maps, a per-map
oracle, and the report. `phase3.sh` runs it end to end.

The phase-1 and phase-2 guides ([phase 1](optimizer_phase1.md),
[phase 2](optimizer_phase2.md)) cover the optimizers this phase reuses
(CMA-ES, the budget tracker, the swarm objective).

Contents:
1. Layout
2. The pipeline
3. Data: maps, episodes, descriptors
4. Per-map solves
5. The amortized model
6. Fine-tuning
7. The oracle
8. The report
9. Command line
10. `phase3.sh`
11. Python API
12. Tests
13. Not in this phase

---

## 1. Layout

```text
optimizer/
  amortized.py       maps, proximal problems, anytime local search, per-map solves, the ridge model,
                     fine-tuning, the oracle, report quantities
  run_amortized.py   command line: solve, fit, finetune, oracle, select, report
  swarm_problem.py   now takes episode_indices (one map's adaptation episodes)
swarm/descriptors.py map_spec_from_batch: a map's MapSpec back from a cached split
phase3.sh            the whole Exp3 protocol
tests/optimizer/phase3/
```

## 2. The pipeline

```text
Offline (training maps)
  theta_U                <- the best Exp2 adaptive rule (phase2.sh: theta_U.txt)
  for each training map m:   theta*_m <- CMA-ES on F_m(theta) + mu ||theta - theta_U||^2 from theta_U
  g(psi) = theta_U + W psi~  <- ridge regression on {(psi_m, theta*_m - theta_U)}; lambda_W on validation maps

New map E (test maps)
  zero-shot:  U-0 = theta_U,  A-0 = g(psi(E))
  fine-tune:  FT-cold from (0, b_hand), FT-U from theta_U, FT-A from g(psi(E)): CMA-ES on E's adaptation
              episodes, the best rule within B in {0, 200, 800, 3200} rollouts, scored on E's evaluation episodes
  oracle:     mu = 0 from all three starts, 6400 rollouts each, the best on the adaptation episodes
```

| Doc ID | Start | Fine-tuned |
|---|---|---|
| U-0 | θ_U (zero-shot rule of Exp2) | no |
| A-0 | g(ψ(E)) | no |
| FT-cold | (0, b_hand): the hand-tuned fixed rule | yes |
| FT-U | θ_U | yes |
| FT-A | g(ψ(E)) | yes |
| Oracle | best of θ_U, g(ψ(E)), (0, b_hand) | 3 × 6400 rollouts, μ = 0 |

## 3. Data: maps, episodes, descriptors

| Split | Maps | Episodes per map | Use |
|---|---|---|---|
| `exp3_train` | 96 | 8 adaptation + 16 evaluation | per-map solves (adaptation episodes only) |
| `exp3_val` | 16 | 8 + 16 | λ_W (and μ, σ₀) selection |
| `exp3_test_interp` | 24 | 8 + 16 | test maps within the training descriptor range |
| `exp3_test_extrap` | 8 | 8 + 16 | OOD maps, for extrapolation |

- **Adaptation vs evaluation episodes.** They are different initial states on
  the same map (the split's `adapt` / `eval` roles). Solving and fine-tuning
  only see the adaptation episodes; the evaluation episodes are used only to
  score rules.
- **The descriptor ψ(E)** has 6 features (`swarm/descriptors.py`, doc §8.1):
  obstacle count, obstacle area fraction, maximin passage width / r,
  start–goal distance / side, log N, and initial density.
- **Computing it.** `map_spec_from_batch` rebuilds each map's geometry from
  the cached split. All 96 training maps take about 1 s.
- **Standardization** is fitted on the training maps. log N is constant there
  (N = 30), so it gets scale 1 and maps to 0, and the ridge model gives it no
  weight.

## 4. Per-map solves

θ*_m = argmin over θ of F_m(θ) + μ‖θ − θ_U‖², on the training map's 8
adaptation episodes (`optimizer.amortized.solve_map`).

| Setting | Value |
|---|---|
| Objective | hard task loss at full horizon (no λ_R; the proximal term regularizes) + μ‖θ − θ_U‖², μ = 0.01 (`--mu`) |
| Solver | CMA-ES from θ_U, σ₀ = 0.2 (the doc's per-map setting), population 13, no restarts (a local search) |
| Budget | B_map = 3200 rollouts per map = 400 evaluations on 8 episodes (`--budget`) |
| Seeds | map m uses seed + m |
| Start counted | the search first evaluates θ_U itself (one evaluation of the budget), so θ*_m is never worse than θ_U on the proximal objective |

The proximal term keeps every θ*_m in θ_U's basin, so θ*_m varies smoothly
with the map and the regression target is well defined (doc §5.5).

Measured cost: about 65 s per map at B_map = 3200 on the 4-core development
container, about 49 rollouts/s. That is about 1.7 h for the 96 training maps
per value of μ.

## 5. The amortized model

g(ψ) = θ_U + W ψ̃, with ψ̃ the standardized descriptor and W ∈ R^{25×6}. It is
fitted by closed-form ridge regression of the residuals y_m = θ*_m − θ_U
(`fit_ridge`).

- **Per-coordinate weighting.** The doc's ‖·‖_D weights each coordinate by
  1 / s_j, with s_j the spread of that coordinate's residuals over the
  training maps. Coordinate j minimizes Σ_m ((ψ̃_m · w_j − y_mj) / s_j)² +
  λ_W ‖w_j‖², so w_j = (Z'Z + λ_W s_j² I)⁻¹ Z' y_j.
- **No intercept**, as in the doc's residual form: the descriptor at the
  training mean predicts θ_U. `--intercept` also fits the mean residual, an
  option beyond the doc. Because ψ̃ is centered on the training maps, W is
  the same either way.
- **Clipped** to the search box [−4, 4]^25.
- **Selection.** `fit` fits every λ_W in `--lambdas` (default 0.1, 1, 10, 100)
  for every solve folder given, i.e. every μ. It keeps the pair with the
  lowest zero-shot (A-0) task loss on the validation maps' evaluation
  episodes. `selection.json` lists every candidate, θ_U on the same maps as
  the reference, and the training R².

## 6. Fine-tuning

`finetune` runs, on each map of a split:

- **U-0 and A-0:** the zero-shot rules, scored once (budget 0).
- **FT-cold, FT-U, FT-A:** CMA-ES on the map's adaptation episodes (σ₀ = 0.2
  by default; μ = 0 unless `--ft-mu`), one search of the largest budget.

The rule reported at each budget B is the best one, on the adaptation
episodes, among the evaluations the budget pays for:

- **Budgets are in rollouts.** One evaluation on a map costs its 8 adaptation
  episodes, so B = 200 buys 25 evaluations and B = 3200 buys 400.
- **The start counts.** It is the first evaluation, so a fine-tuned rule is
  never worse than its start on the adaptation episodes. B = 0 is the start
  itself.
- **One run serves every budget.** CMA-ES is deterministic for a given seed,
  so a run with a smaller budget is exactly a prefix of the larger run
  (tested in `test_local_search_budgets_are_prefixes`).
- **Scoring:** every reported rule is scored on the map's 16 evaluation
  episodes (hard simulator, full horizon): task loss, success-and-collision-free,
  success, collision-free, arrival, contacts, completion time.

**σ₀ for fine-tuning is chosen on validation maps.** Run `finetune` on
`exp3_val` once per candidate σ₀ (methods FT-U, FT-A, the largest budget),
then let `select` pick the lowest median task loss (`phase3.sh` does this when
`SIGMAS` has several values).

## 7. The oracle

The oracle searches from each of the three starts θ_U, g(ψ(E)) and (0, b_hand)
with μ = 0 and 6400 rollouts per start (`--budget`). It keeps the best result
on the adaptation episodes and scores it on the evaluation episodes
(`oracle_map`).

- **It is a finite-budget reference.** Δ is measured against "the best rule
  found", not a true optimum.
- **It can overfit.** The oracle is chosen on 8 adaptation episodes only, so
  Δ_U can be negative. The doc asks to report that as is.
- **It is the expensive part:** about 6.5 min per map, so 3.5 h for the 32
  test maps.

## 8. The report

`report` combines fine-tuning folders (one per test split), oracle folders
and the solve folder (for the offline cost):

| Quantity | Definition |
|---|---|
| Anytime curves | median and interquartile range over the split's maps of the evaluation task loss (and success-and-collision-free) at each budget; U-0 and A-0 are flat |
| Target | 1.1 × the oracle's evaluation task loss on that map (`--target`) |
| Budget to target | smallest budget whose rule reaches the target; "> B_max" if none. The table gives how many maps reached it and the median budget |
| Δ_U, Δ_A | loss(θ_U) − loss(oracle) and loss(g(ψ)) − loss(oracle) per map, on the evaluation episodes |
| Offline cost C_off | rollouts of the per-map solves behind the selected model (96 × 3200 by default) |
| Break-even | C_off / (B_FT-U − B_FT-A), with the medians of the budgets to target: the number of new maps after which the offline solves pay off. "n/a" when FT-A is not cheaper |

Output in `results/optimizer_phase3/report/<timestamp>[_tag]/`:

| File | Content |
|---|---|
| `summary.md` | the tables per split: task loss and success-and-collision-free vs budget, budget to target, gaps, break-even |
| `anytime.png` | the anytime curves (doc Figure 5): one row per split, task loss and success-and-collision-free, IQR bands, oracle median dotted |
| `gaps.png` | Δ_U vs Δ_A per map, one marker per split (doc Figure 6); below the diagonal the amortized start is closer to the oracle |
| `maps.csv`, `rows.csv`, `report.json` | per-map gaps and budgets; every fine-tuning row; everything |

## 9. Command line

```bash
python -m optimizer.run_amortized solve --theta-u results/experiments/exp2_main/theta_U.txt
```

```bash
python -m optimizer.run_amortized fit --solves results/optimizer_phase3/solves/<dir>
```

```bash
python -m optimizer.run_amortized finetune --model results/optimizer_phase3/models/<dir> --split exp3_test_interp
```

```bash
python -m optimizer.run_amortized oracle --model results/optimizer_phase3/models/<dir> --split exp3_test_interp
```

```bash
python -m optimizer.run_amortized report --finetune <interp dir> <extrap dir> --oracle <interp dir> <extrap dir> --solves <solve dir>
```

| Subcommand | Main options (defaults) |
|---|---|
| `solve` | `--theta-u` (a run_adaptive folder, a file holding its path such as `theta_U.txt`, or `hand` for (0, b_hand)), `--split` (exp3_train), `--mu` (0.01), `--budget` (3200), `--sigma0` (0.2), `--popsize`, `--p` (1: the informed fraction; see below) |
| `fit` | `--solves` (one folder per μ), `--val-split` (exp3_val), `--lambdas` (0.1,1,10,100), `--intercept` |
| `finetune` | `--model`, `--split` (exp3_test_interp), `--methods` (all five), `--budgets` (0,200,800,3200), `--sigma0` (0.2), `--ft-mu` (0) |
| `oracle` | `--model`, `--split`, `--budget` (6400 per start), `--sigma0` (0.2) |
| `select` | `--finetune` (validation folders, one per σ₀), `--methods` (FT-U,FT-A) |
| `report` | `--finetune`, `--oracle`, `--solves`, `--target` (1.1) |
| all but `select`, `report` | `--seed` (0; map m uses seed + m), `--horizon`, `--safety-weight`, `--tag`, `--data-dir`, `--data-config`, `--results-root` |

**Subsets and resuming.** `solve`, `finetune` and `oracle` write one file per
map (`maps/map_<id>.json`, written whole):

- `--maps 0-15,20` or `--n-maps 16` runs a subset. The doc's minimum is 16
  test maps.
- `--into <folder>` adds maps to an earlier folder and skips the maps it
  already holds. It refuses if the settings differ.

So a long solve can be resumed after an interruption, or split across
processes or machines (`--maps 0-47` and `--maps 48-95 --into <the same
folder>`).

**Partially informed (Exp3-PI).** `solve --p 0.2` runs the whole pipeline at
informed fraction p:

- only the episodes' informed agents see the goal (the same nested informed
  sets as Exp2-PI), on the solves, the validation, the fine-tuning, the oracle
  and the evaluation episodes;
- the adaptive features use the frozen PI centering μ_z^PI;
- `fit`, `finetune` and `oracle` take p from the solves and the model
  (`model.json` records it), so the steps cannot disagree;
- θ_U must be a rule trained at the same p (Exp2-PI's θ_U); `solve` refuses
  another (`hand` is accepted).

`partially_informed.sh --stages exp3` runs this for you
([partially_informed.md](partially_informed.md)).

## 10. `phase3.sh`

```bash
./phase3.sh --exp2-tag exp2_main
```

```bash
./phase3.sh --mvp --exp2-tag exp2_main
```

```bash
./phase3.sh --quick --exp2-tag exp2_main
```

`--p P` runs every stage at informed fraction P (default 1), with `THETA_U` a
rule trained at P; `partially_informed.sh` calls it that way.

| Stage | What | Default time |
|---|---|---|
| `solve` | per-map solves on the 96 training maps, one folder per μ in `MUS` | 1.7 h per μ |
| `fit` | the ridge model, λ_W from `LAMBDAS` (and μ) on the 16 validation maps | a few min |
| `sigma` | only with several `SIGMAS`: FT-U, FT-A on the validation maps per σ₀, then `select` | 35 min per σ₀ |
| `finetune` | the five methods on each split in `TEST_SPLITS` | 1.9 h (32 maps) |
| `oracle` | 3 starts × 6400 rollouts on each test map | 3.5 h (32 maps) |
| `report` | the report over all test splits | seconds |

- **Totals:** about 7 h with the defaults. `--mvp` (16 interpolation test
  maps, methods U-0, A-0, FT-U, FT-A) takes about 4 h. `--quick` uses 8 / 4 /
  4 maps and small budgets.
- **Resuming.** Every stage writes the folder it made to
  `results/experiments/<tag>/`. Rerunning a per-map stage with the same
  `--tag` resumes it (`--into`), so an interrupted run only redoes the
  unfinished maps.
- **Options** (environment variables) are listed in the script's `--help`:
  `THETA_U`, the splits and map counts, `MUS`, `LAMBDAS`, `B_MAP`,
  `SOLVE_SIGMA0`, `SIGMAS`, `METHODS`, `BUDGETS`, `ORACLE_BUDGET`,
  `SAFETY_WEIGHT`, `HORIZON` and the data paths.

## 11. Python API

```python
from optimizer import amortized as am

maps = am.split_maps("exp3_train", sim, cfg, data_dir)                  # MapEpisodes: adapt / eval indices, psi
rec = am.solve_map(maps[0], theta_u, mu=0.01, rollouts=3200, sigma0=0.2, seed=0, sim=sim, cfg=cfg, data_dir=data_dir)
model = am.fit_ridge(psi, theta_star, theta_u, lam=10.0, lower=lo, upper=hi)
rows = am.finetune_map(test_map, model, am.METHODS, [0, 200, 800, 3200], 0.2, 0, sim, cfg, data_dir)
oracle = am.oracle_map(test_map, model, 6400, 0.2, 0, sim, cfg, data_dir)
search = am.local_search(problem, x0, rollouts=800, sigma0=0.2, seed=0)  # .best_within(B) for any B <= 800
```

## 12. Tests

```bash
python -m pytest tests/optimizer/phase3
```

The tests build tiny Exp3 splits (4 training, 2 validation and 2 test maps,
each with 2 adaptation and 2 evaluation episodes, 8 agents, T = 30) and take
about 45 s.

| File | Covers |
|---|---|
| `test_amortized.py` | maps, roles and descriptors (and the error for a split without roles); the proximal term's value and gradient; local search: start evaluated first, budget 0, monotone best, and smaller runs as exact prefixes; ridge: exact recovery, the D-weighted solution against brute force, the intercept, the constant descriptor, clipping, save / load; fine-tuning rows; the oracle's start choice; budget to target, gaps, break-even, quantiles |
| `test_run_amortized.py` | the CLI end to end: solve outputs, `--into` resume and refusal, map selection; θ_U from a run folder or a `theta_U.txt`; λ_W chosen on validation and its value reproduced; fine-tuning, oracle and report values; `select`; the pipeline at p = 0.5 (values at p, p carried by the model, the θ_U check); `phase3.sh` with two μ and two σ₀, resuming, and its errors |

## 13. Not in this phase

- **Objective-based amortization** (training g through the simulator). It
  inherits Exp2's gradient problems and is first on the doc's cut list.
- **The optional rows:** Fixed-map (a per-map 5-D fixed rule) and an MLP
  predictor.
- **L-BFGS-B as the per-map solver.** CMA-ES was the better Exp2 method, and
  the full-horizon gradients explode (phase-2 guide, section 9).
- **Paired statistical tests** across test maps.
