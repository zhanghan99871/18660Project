# Optimizing Swarm Intelligence

Learning generalizable swarm intelligence through adaptive local rule optimization
(18-660 Optimization final project). Python + JAX.

**Status:** Phase 0 (environment), Phase 1 (maps, episodes, datasets),
Phase 2 (differentiable simulator, metrics, hand-tuned baseline, benchmark) and
optimizer phase 1 (random search, CMA-ES, Bayesian optimization and Diffusion
Evolution for the 5-D fixed rule, with run evaluation and method comparison)
and optimizer phase 2 (CMA-ES and L-BFGS-B on the 25-D adaptive rule with
continuation) are done. `phase1.sh`, `phase2.sh` and `partially_informed.sh` run
the Exp1, Exp2 and Exp2-PI protocols. Optimizer phase 3 adds Exp3, the amortized
warm starts (`optimizer.run_amortized`, `phase3.sh`), also at an informed fraction p
(`partially_informed.sh`'s `exp3` stage).

**[User guide](docs/user_guide.md)** covers setup, datasets, the simulator API,
evaluation, animation, the hand-tuned protocol, the benchmark and the tests.
**[Optimizer guide, phase 1](docs/optimizer_phase1.md)** covers the 5-D
black-box optimizers, the budget accounting, `optimizer.run`, `optimizer.eval`
and `optimizer.compare`. **[Optimizer guide, phase 2](docs/optimizer_phase2.md)**
covers CMA-ES and L-BFGS-B on the 25-D adaptive rule (hard, fixed-soft and
continuation schedules) and `optimizer.run_adaptive`. **[Running the
experiments](docs/experiments.md)** covers `phase1.sh`, `phase2.sh` and
`partially_informed.sh`: the order, the hand-overs (b_F\*, θ_U), the options,
the outputs and the run times. **[Optimizer guide, phase 3](docs/optimizer_phase3.md)**
covers Exp3: per-map solves, the ridge model g(ψ), fine-tuning, the oracle and
the report. **[Visualizing the results](docs/visualization.md)** covers
`visualization.results`: convergence and wall-clock plots, test metrics,
trajectories and side-by-side animations of every method of Exp1–Exp3, fully
informed or at the informed fraction of a `partially_informed.sh` run (`--pi-tag`).
**[Analysis](docs/analysis.md)** covers `analyze.sh`: the generalization gap
(train vs T-ID / T-OOD / T-Scale) with H3, Figure 4 with T-Scale and Figure 9;
loss and success along optimization (evaluations and wall-clock) and over
simulation time for every method of Phases 1–3; and success vs the training p
across `partially_informed.sh` invocations.

## Setup

```bash
python3 -m venv .venv
```

```bash
.venv/bin/pip install -r requirements.txt
```

`requirements.txt` installs the CPU build of JAX. For an NVIDIA GPU, install
`jax[cuda12]==0.12.1` instead. Consumer GeForce/RTX cards run float64 far slower
than float32, which matters for the L-BFGS-B path.

**Precision.** The project runs in float64 (`numerics.precision` in
`configs/base.yaml`). `jax_enable_x64` must be set before any JAX array is
created, so every entry point calls `swarm.config.configure_jax(...)` first.

## Commands

```bash
.venv/bin/python -m pytest
```

```bash
.venv/bin/python -m experiments.build_datasets
```

```bash
.venv/bin/python -m experiments.preview_maps
```

```bash
.venv/bin/python -m experiments.hand_tuned
```

```bash
.venv/bin/python -m experiments.baseline
```

```bash
.venv/bin/python -m experiments.baseline -N 60
```

```bash
.venv/bin/python -m experiments.benchmark
```

```bash
.venv/bin/python -m visualization.animate --split val_id --index 0 --frozen
```

```bash
.venv/bin/python -m optimizer.run --method cmaes --seed 0
```

```bash
.venv/bin/python -m optimizer.eval --method cmaes --hand-tuned
```

```bash
.venv/bin/python -m optimizer.compare
```

```bash
.venv/bin/python -m optimizer.run_adaptive --method lbfgsb --sim continuation --seconds 900
```

```bash
.venv/bin/python -m optimizer.eval --method cmaes_continuation --hand-tuned
```

```bash
.venv/bin/python -m optimizer.compare --phase 2
```

```bash
./phase1.sh --quick --tag exp1_quick
```

```bash
./phase2.sh --quick --exp1-tag exp1_quick
```

```bash
./partially_informed.sh --quick --tag pi_quick
```

```bash
.venv/bin/python -m visualization.results --pi-tag pi_quick
```

```bash
./phase3.sh --quick --exp2-tag exp2_quick
```

```bash
.venv/bin/python -m visualization.results --exp1-tag exp1_quick --exp2-tag exp2_quick --exp3-tag exp3_quick
```

```bash
./analyze.sh --quick --exp1-tag exp1_quick --exp2-tag exp2_quick --exp3-tag exp3_quick --pi-tag pi_quick
```

`build_datasets` writes every split to `data/<split>.npz` + `.json` (about 13 s,
2.5 MB). These files are the common random numbers shared by all optimizers.
Each carries a hash of the settings that produced it; loading a split whose
settings have changed raises `StaleDatasetError` (rebuild with `--force`).
`preview_maps` renders every scenario type to `results/figures/map_preview.png`.
`hand_tuned` runs the logged hand-tuning trials and writes `configs/frozen.yaml`.
`baseline` runs the hand-tuned fixed rule on the test maps (metrics per scenario
type, trajectory plots, animations) into `results/baseline/`; `-N` sets the
number of agents (drones) per episode.
`benchmark` times every objective path to size the per-run budget. `animate`
writes a GIF/MP4 of one rollout. `optimizer.run` runs random search, CMA-ES,
BO or Diffusion Evolution (`--method random|cmaes|bo|diffevo`) on the Exp1
objective into `results/optimizer/`; `optimizer.eval` evaluates and animates
the best rule of the latest run; `optimizer.compare` tabulates and plots the
latest runs of all methods. `optimizer.run_adaptive` runs one cell of the Exp2
matrix (CMA-ES or L-BFGS-B × hard / fixed soft / continuation) on the 25-D
adaptive rule into `results/optimizer_phase2/`; `optimizer.eval` and
`optimizer.compare` take these cells too (`--method cmaes_continuation`,
`--phase 2`). The three scripts at the project root run whole experiments:
`phase1.sh` (Exp1: every method × 5 seeds, the ablation, the test comparison,
b_F*), `phase2.sh` (Exp2: the 2×3 matrix × 3 starts, Time-25, H3, the ID /
OOD / Scale tests, θ_U) and `partially_informed.sh` (Exp2-PI at an informed
fraction p, with a test sweep over p, and Exp3 at that p).
`data/` and `results/` are gitignored.

## Layout

```text
configs/
  base.yaml              static model constants (doc §10) and loss weights (§5.3)
  data.yaml              scenario generators, layout rules, dataset splits
  hand_tuned.yaml        logged hand-tuning trials (<= 20)
  frozen.yaml            generated: hand-tuned rule and feature centering mu_z
docs/user_guide.md       how to use everything
docs/optimizer_phase1.md black-box optimizers for the 5-D fixed rule
docs/optimizer_phase2.md CMA-ES and L-BFGS-B for the 25-D adaptive rule
docs/partially_informed.md Exp2-PI / Exp3-PI: partially_informed.sh, the test sweep over p, Exp3 at p
docs/optimizer_phase3.md Exp3: amortized warm starts, fine-tuning, oracle, report
docs/experiments.md      running the experiment scripts: order, hand-overs, options, outputs
docs/visualization.md    figures and animations of the results
docs/analysis.md         analyze.sh: generalization gap, Figure 4 (with T-Scale), Figure 9, progress, timeline, p-sweep
phase1.sh                Exp1: methods x seeds, ablation, test comparison, b_F*
phase2.sh                Exp2: 2x3 matrix x starts, Time-25, H3, ID / OOD / Scale tests, theta_U
partially_informed.sh    Exp2-PI / Exp3-PI at informed fraction p: phase 1 + ablations, FI controls, phase 2, test sweep, Exp3
phase3.sh                Exp3: per-map solves, ridge g(psi), fine-tuning, oracle, report
analyze.sh               after the experiments: generalization gap and H3, Figures 4 and 9, loss / success curves, p-sweep
swarm/
  config.py              strict SimParams loader, config hashing, precision switch
  geometry.py            differentiable norms, clipnorm, smoothstep, swept geometry (JAX)
  rng.py                 independent random streams per quantity
  maps.py                MapSpec and scenario generators
  feasibility.py         capacity rule, clearances, grid connectivity check
  episodes.py            initial states, nested informed masks, padded EpisodeBatch
  datasets.py            split building, caching, staleness checks
  descriptors.py         map descriptor psi(E) for Exp3 and its standardizer
  perception.py          hard/soft neighbors; separation, alignment, cohesion
  forces.py              goal, obstacle (normal + tangential), boundary forces
  observation.py         goal observation with partial-information masking
  features.py            local features z = [rho, o, gamma, kappa]
  controllers.py         fixed / adaptive / time-25 weight maps, masks, theta layout
  model.py               Episode, SimSpec, full control law
  dynamics.py            damped semi-implicit Euler with limits
  losses.py              swept task losses
  rollout.py             scan rollouts, batch/population objectives, gradients
  metrics.py             evaluation: contacts/events, arrival, deadlock, completion; per-step timeline
experiments/
  common.py              run directories with config snapshot and git hash
  build_datasets.py      generate and cache all splits
  preview_maps.py        visual check of the generators
  hand_tuned.py          hand-tuning protocol, lambda check, mu_z
  baseline.py            fixed rule on benchmark maps: per-scenario metrics, animations
  benchmark.py           timings, c_grad, budget planning
  pi_evaluate.py         Exp2-PI test sweep over p (2T, gamma missing 0 / 1, ablation gaps)
  analyze.py             generalization gap, H3, Figure 4; Figure 9; progress, timeline and p-sweep curves
optimizer/
  problem.py             Problem (box + batched objective), analytic test functions
  budget.py              Budget, Tracker (evals / rollouts / wall-clock), OptimizeResult
  random_search.py       random search baseline
  cmaes.py               CMA-ES (bounded, exact budgets, restarts)
  bayesopt.py            GP-EI Bayesian optimization
  diffevo.py             Diffusion Evolution (Zhang et al., ICLR 2025)
  swarm_problem.py       the swarm SAA loss as a Problem
  run.py                 command line: one optimizer run with results and validation
  eval.py                command line: evaluate and animate the latest (or a given) run, phase 1 or 2
  compare.py             command line: compare the latest runs of all methods or Exp2 cells
  lbfgsb.py              L-BFGS-B with budget stops and termination messages
  continuation.py        hard / fixed-soft / eta- and horizon-continuation schedules
  run_adaptive.py        command line: one Exp2 run on the 25-D adaptive (or Time-25) rule
  amortized.py           Exp3: per-map solves, ridge model g(psi), anytime fine-tuning, oracle, report quantities
  run_amortized.py       command line: solve, fit, finetune, oracle, select, report
visualization/
  plots.py               map, episode and trajectory drawing
  animate.py             rollout animation; animate_grid: several rules side by side
  collect.py             load the phase-script results, select the rules, evaluate and simulate them (p = 1)
  figures.py             convergence, wall-clock, test-metric, weight and trajectory figures
  results.py             command line: every figure and animation of Exp1-Exp3
  analysis_figures.py    figures of experiments.analyze: the gap, Figures 4 and 9, progress, timeline, p-sweep
tests/unit/              data and infrastructure tests
tests/simulation/        simulator tests
tests/optimizer/phase1/  optimizer tests (5-D black-box)
tests/optimizer/phase2/  optimizer tests (25-D, gradients, continuation)
tests/optimizer/phase3/  Exp3 tests (amortized pipeline, phase3.sh)
tests/scripts/           phase1.sh and phase2.sh end to end
tests/visualization/     visualization.results end to end
tests/analysis/          experiments.analyze and analyze.sh end to end
```

## Data conventions

These are choices the project doc left open, made while implementing Phase 1:

- **Layout.** The start box is on the left and the goal disk on the right of the
  domain. The start box area puts the agents at an area fraction of 0.20–0.35
  with 0.25 minimum spacing. Large swarms get taller boxes (width ≤ 25% of the
  domain).
- **Walls.** Bottleneck walls are vertical chains of overlapping circles
  (radius 0.3, spacing 0.3) that end on the boundaries. The gap is measured
  surface to surface, and centered within ±1 of where the start→goal line
  crosses the wall (generator version 2). A gap anywhere along the wall acts as
  a trap for agents that sense only 1 unit around them.
- **Large obstacles (OOD).** Radius 1.3–2.0, above every training radius
  (max 1.2); 2–4 obstacles per map.
- **Fixed density.** The domain side and horizon scale by sqrt(N/30), and
  random-obstacle counts scale with area.
- **Scenario mixture.** Scenarios are assigned to maps in balanced proportions
  before rejection sampling, so rejections can't tilt the mixture.
- **Informed agents.** Datasets store an informed *order*. The mask for fraction
  p is its first max(1, floor(pN + 0.5)) agents, so masks are nested across p.
- **Leakage.** Initial positions, velocities and the informed order never read
  the goal or obstacles, and each comes from its own random stream.
- **Corridor gap.** The descriptor's "corridor gap" is the maximin passage width
  between the start box and the goal. A literal pairwise minimum gap breaks on
  overlapping wall chains.
