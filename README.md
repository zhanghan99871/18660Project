# Optimizing Swarm Intelligence

**Generalizable adaptive local rules for collective navigation.** CMU 18-660 Optimization final project
(Fall 2026). Python ≥ 3.11 and JAX, float64 throughout.

A swarm of 30 drones must cross a cluttered map and reach a goal region without collisions. Instead of
planning every drone's trajectory (N × T × 2 variables, re-solved for each map), every drone runs the
same local Boids rule on what it senses, and we optimize only that rule's few weights. The rule is learned
once on random training maps and reused on unseen maps, unseen scenario types and larger swarms.

Contents:

1. [The project](#1-the-project): problem, rules, experiments, results
2. [Building the environment](#2-building-the-environment)
3. [Running the experiments](#3-running-the-experiments)
4. [Code walkthrough](#4-code-walkthrough)
5. [Documentation](#5-documentation)
6. [Repository layout](#6-repository-layout)
7. [Data conventions](#7-data-conventions)

---

## 1. The project

### The model

Agent $i$ has position $x_i$ and velocity $v_i$ in a $10\times10$ domain with circular obstacles. It
senses neighbors within $r = 1$, nearby obstacles and (if informed) the goal, and commands a weighted sum
of five behaviors (separation, alignment, cohesion, goal, obstacle avoidance):

$$\tilde u_i=\sum_{j=1}^{5} w_{ij}\,f_i^j,\qquad w_i=w_{\max}\,\sigma\big(A(z_i-\mu_z)+b\big),\qquad \theta=(A,b),$$

where $z_i=(\rho,o,\gamma,\kappa)$ are four local features: neighbor density, obstacle proximity, goal
distance and offset from the local flock. The dynamics are a damped semi-implicit Euler step with
acceleration and speed limits ($\Delta t = 0.05$ s, $T = 400$ steps):

$$u_i^t=\operatorname{clip}_{a_{\max}}(\tilde u_i^t),\quad v_i^{t+1}=\operatorname{clip}_{v_{\max}}\big(v_i^t+\Delta t\,(u_i^t-\beta v_i^t)\big),\quad x_i^{t+1}=x_i^t+\Delta t\,v_i^{t+1}.$$

The rule is trained by sample average approximation over $M$ training episodes $\xi_m$:

$$\min_{\theta\in[-4,4]^d}\ \frac1M\sum_{m=1}^{M} J(\theta;\xi_m)+\lambda_R\|A\|_F^2,\qquad J=\lambda_gJ_g+\lambda_tJ_t+\lambda_cJ_c+\lambda_oJ_o+\lambda_bJ_b+\lambda_eJ_e .$$

$J_g$ penalizes agents outside the goal at $T$ and $J_t$ rewards early arrival. $J_c$, $J_o$ and $J_b$
penalize agent, obstacle and wall contacts, measured on swept segments so no contact between samples is
missed. $J_e$ penalizes control effort. The exact forms are in `swarm/losses.py` and
[the user guide](docs/user_guide.md). The evaluation metric is the **success-and-collision-free rate**
(s&cf): at least 95% of the agents arrive and nothing touches anything during the whole episode.

### Rule families

| Rule | θ | Weights |
|---|---|---|
| Fixed-5 | $b\in\mathbb{R}^5$ | the same everywhere ($A = 0$) |
| Fixed-4 / Fixed-3 | 4 / 3 | Fixed-5 without alignment and/or cohesion (ablations) |
| Adaptive-25 | $(A,b)$, 25-D | react to the local features $z_i$ |
| Time-25 | 25-D | react to time $\omega(t)=[t/T,(t/T)^2,\sin 2\pi t/T,\cos 2\pi t/T]$ instead (capacity control) |
| Hand-tuned | — | $w = (1.5, 1, 0.3, 0.7, 3.9)$, chosen in 20 logged trials (`configs/hand_tuned.yaml`) |

### Experiments

| Experiment | Question | Optimizers | Script |
|---|---|---|---|
| Exp1 | Which black-box method finds the best fixed rule? Do all behaviors matter? | random search, GP-EI Bayesian optimization, CMA-ES, Diffusion Evolution (300 evaluations); Fixed-3 ablation | `phase1.sh` |
| Exp2 | Does a context-adaptive rule help, and which optimizer × smoothing finds it? | {CMA-ES, L-BFGS-B with exact reverse-mode gradients} × {hard, fixed soft, η-continuation}, 900 s per run, warm-started from the best Exp1 rule $b_F^*$; Time-25 and single-map (H3) controls | `phase2.sh` |
| Exp3 | How much does per-map tuning gain over one universal rule $\theta_U$? Can a learned warm start $g(\psi)$ help? | per-map proximal CMA-ES solves on 96 maps, ridge model $g(\psi)$ on map descriptors, anytime fine-tuning (200 / 800 / 3200 rollouts), 6400-rollout oracle | `phase3.sh` |
| Exp2-PI / Exp3-PI | What if only a fraction $p$ of the drones knows the goal? | Exp1–Exp3 retrained at $p$, fully informed controls, a test sweep over $p$ | `partially_informed.sh` |

Every choice (best seed, best checkpoint, $b_F^*$, $\theta_U$) uses validation data only. Test sets:
T-ID (100 new maps of the training mixture), T-OOD (100 maps of three unseen scenario types) and
T-Scale (N = 20, 50, 100 at fixed area and at fixed density).

![Scenario generators](results/figures/map_preview.png)

*Top: the four training scenarios. Middle: the three OOD scenarios and a 100-agent map. Bottom: larger
swarms at fixed area and fixed density. Red dots: informed agents when p < 1.*

### Results at a glance

The committed analyses are in [`results/analysis/`](results/analysis) (generalization gap, Figures 4 and 9,
loss and success curves, p-sweep), and the result figures are in [`results/figures/`](results/figures).
The main Exp1 and Exp2 invocations ran one seed per method and one start per cell, so small differences
between optimizers are single-run differences.

- **Optimizing the rule works.** The best fixed rule (found by BO) raises the T-ID s&cf rate from 0.43
  (hand-tuned) to 0.78, and from 0.43 to 0.67 on T-Scale. CMA-ES reached the lowest training loss but
  generalized worse (T-ID s&cf 0.57).
- **The warm start is hard to beat in 25-D.** Within 900 s, only CMA-ES on smoothed objectives improved
  the hard validation loss. L-BFGS-B's gradients of the smoothed objective did not carry over to the hard
  simulator. The lower-loss adaptive rule arrives faster but has more contacts.
- **OOD maps and density are the hard cases.** Every rule's s&cf falls to 0.32–0.45 on T-OOD. At fixed
  density it falls to about 0.3 at N = 100; at fixed area it barely changes.
- **Per-map fine-tuning** from $\theta_U$ or $g(\psi)$ matches the oracle's task loss within 3200 rollouts
  and is much faster than a cold start at small budgets, but it trades away collision-freedom.
- **Partial information changes the rule.** At p = 0.2, the rule trained at p = 0.2 brings 0.86 of the
  drones to the goal; the fully informed rule brings 0.29. Without cohesion, success is 0.90 at p = 1
  but zero at p ≤ 0.2.

![Success vs the training informed fraction p](results/analysis/20261201-153110_analysis/psweep/psweep.png)

---

## 2. Building the environment

Requirements: Python ≥ 3.11 and about 700 MB of disk for the virtual environment. A CPU is enough; the
run times quoted in the guides are for a 4-core CPU.

```bash
python3 -m venv .venv
```

```bash
.venv/bin/pip install -r requirements.txt
```

`requirements.txt` pins every package (JAX 0.12.1 CPU build, NumPy, SciPy, `cma`, scikit-learn,
Matplotlib, PyYAML, pytest). For an NVIDIA GPU, install `jax[cuda12]==0.12.1` instead of the `jax` line.
Consumer GeForce/RTX cards run float64 far slower than float32, which matters for the L-BFGS-B path.

All commands run from the repository root with `.venv/bin/python` (or `python` after
`source .venv/bin/activate`).

**Precision.** The project runs in float64 (`numerics.precision` in `configs/base.yaml`).
`jax_enable_x64` must be set before any JAX array exists, so every entry point first calls:

```python
from swarm.config import configure_jax
configure_jax("float64")
```

**Check the install** with the unit tests (fast), then the full suite (slower; it runs small end-to-end
experiments):

```bash
.venv/bin/python -m pytest tests/unit
```

```bash
.venv/bin/python -m pytest
```

**Build the datasets** once. Every split is written to `data/<split>.npz` + `.json` (about 13 s,
2.5 MB). These are the common random numbers that every optimizer shares. Each file carries a hash of the
settings that produced it; loading a split whose settings changed raises `StaleDatasetError`, and
`--force` rebuilds it.

```bash
.venv/bin/python -m experiments.build_datasets
```

`configs/frozen.yaml` (the hand-tuned rule and the feature centering $\mu_z$) is committed. Regenerate
it with `python -m experiments.hand_tuned` only if you change the model or the data configuration.

`data/` and `results/` are gitignored, except the committed analyses and result figures.

---

## 3. Running the experiments

Each script takes `--quick` for a smoke run with tiny budgets; run it once before a full run. The scripts
hand results to each other through files in `results/experiments/<tag>/`:

```text
phase1.sh               -> b_F_star.txt   the best Exp1 rule (validation s&cf)
phase2.sh --exp1-tag    -> theta_U.txt    the best adaptive rule; every 25-D run starts from b_F*
partially_informed.sh   <- FI_ADAPTIVE_RUN (theta_U) as the fully informed baseline; one invocation per p
phase3.sh --exp2-tag    <- theta_U, the start of the per-map solves
visualization.results   <- the tags above: every figure and animation of Exp1-Exp3
analyze.sh              <- the tags above: generalization gap, Figures 4 and 9, curves, p-sweep
```

A smoke run of everything:

```bash
./phase1.sh --quick --tag exp1_quick
```

```bash
./phase2.sh --quick --exp1-tag exp1_quick --tag exp2_quick
```

```bash
./partially_informed.sh --quick --tag pi_quick
```

```bash
./phase3.sh --quick --exp2-tag exp2_quick --tag exp3_quick
```

```bash
.venv/bin/python -m visualization.results --exp1-tag exp1_quick --exp2-tag exp2_quick --exp3-tag exp3_quick
```

```bash
./analyze.sh --quick --exp1-tag exp1_quick --exp2-tag exp2_quick --exp3-tag exp3_quick --pi-tag pi_quick
```

The full runs:

```bash
./phase1.sh --tag exp1_main
```

```bash
./phase2.sh --exp1-tag exp1_main --tag exp2_main
```

```bash
FI_ADAPTIVE_RUN=$(cat results/experiments/exp2_main/theta_U.txt) ./partially_informed.sh --p 0.2
```

```bash
./phase3.sh --exp2-tag exp2_main --tag exp3_main
```

```bash
./analyze.sh --exp1-tag exp1_main --exp2-tag exp2_main --exp3-tag exp3_main
```

Repeat `partially_informed.sh` with other `--p` values for the p-sweep. With the defaults, `phase1.sh`
(5 seeds) takes about 1.3 hours on a 4-core CPU; `phase2.sh` budgets 900 s per 25-D run. Budgets,
seeds, splits and stages are environment variables or options of each script: see
[Running the experiments](docs/experiments.md).

Single runs work too:

```bash
.venv/bin/python -m optimizer.run --method cmaes --seed 0
```

```bash
.venv/bin/python -m optimizer.run_adaptive --method lbfgsb --sim continuation --seconds 900
```

```bash
.venv/bin/python -m optimizer.eval --method cmaes --hand-tuned
```

```bash
.venv/bin/python -m optimizer.compare
```

```bash
.venv/bin/python -m visualization.animate --split val_id --index 0 --frozen
```

---

## 4. Code walkthrough

The code has four layers. Each layer only uses the ones above it:

```text
configs/*.yaml          model constants, loss weights, scenario generators, splits, frozen rule
   |
swarm/                  data + differentiable simulator (JAX)
   maps -> episodes -> datasets            cached splits in data/ (common random numbers)
   model.compute_control                    perception -> observation -> features -> controllers -> forces
   dynamics -> rollout (lax.scan)           trajectories, SAA loss, gradients, population losses
   losses / metrics                         training loss / evaluation (contacts, arrival, s&cf, timeline)
   |
optimizer/              Problem + Tracker, the optimizers, run commands that write results/ folders
   |
experiments/, *.sh      protocols (Exp1-Exp3, PI) built from the run commands
visualization/          figures and animations from the results/ folders
```

### 4.1 Configuration (`configs/`, `swarm/config.py`)

`configs/base.yaml` holds every static constant: agent radius and limits, sensing radii, force
parameters, $w_{\max}$, the search box, $\Delta t$ and $T$, the smoothing schedule and the loss weights.
`load_sim_params()` parses it into an immutable, hashable `SimParams`, which JAX treats as a static
argument (changing a value recompiles). `configs/data.yaml` defines the scenario generators, the mixtures
(training, OOD) and every split. `configs/frozen.yaml` stores what is fixed before any optimization: the
hand-tuned rule (`b_hand`) and the feature centerings `mu_z_fi` / `mu_z_pi` (`load_frozen()`).

### 4.2 Data (`swarm/maps.py` … `swarm/datasets.py`)

- `maps.py` draws a `MapSpec` per scenario: open, single obstacle, bottleneck wall, random obstacles, and
  the OOD types. `feasibility.py` rejects maps without a passage wide enough for the swarm.
- `episodes.py` places the start box and initial states and stores an *informed order*, so the informed
  masks are nested across $p$. `rng.py` gives each quantity its own random stream, so nothing leaks from
  the goal or obstacles into the starts.
- `datasets.py` builds, caches and hash-checks splits (`load_split`), and regenerates a split at another
  swarm size (`get_split`). `model.episodes_from_batch(batch, p)` turns a split into the padded JAX
  `Episode` batch the simulator uses.
- `descriptors.py` computes the Exp3 map descriptor $\psi$ (obstacle count, area fraction, maximin
  passage width, …).

### 4.3 The simulator (`swarm/`)

- `perception.py` computes neighbor sets (hard, or smooth with width $\eta$) and the separation,
  alignment and cohesion forces. `forces.py` gives the goal force and the obstacle force (normal plus
  tangential). `observation.py` masks the goal for uninformed agents, and `features.py` computes
  $z = (\rho, o, \gamma, \kappa)$.
- `controllers.py` maps a flat θ to behavior weights for the `fixed`, `adaptive` and `time` rules with
  behavior masks (`pack` / `unpack`, `bounds`, `warm_start`, `logits_from_weights`).
- `model.py` combines them in `compute_control`, the full control law. `SimSpec` holds everything static
  (rule, hard or soft, horizon), and `dynamics.py` integrates one step.
- `rollout.py` runs the episode with `jax.lax.scan` and per-step `jax.checkpoint`. It provides
  `simulate` (trajectories), `loss` and `population_loss` (the jitted SAA objective for one θ or a whole
  population, vectorized over episodes), `loss_and_grad` (reverse-mode gradients for L-BFGS-B), and
  `bind`, which fixes everything but θ for the optimizers.
- `losses.py` defines the six swept loss terms. `metrics.py` evaluates on the hard simulator: contact
  events, arrival, success, deadlock, completion time (`evaluate`, `summarize`), and `timeline`, the
  loss and success over simulation time.

Evaluating a rule takes a few lines. This prints the hand-tuned rule's s&cf rate and task loss on T-ID
(0.43 and 0.404):

```python
from swarm.config import configure_jax, load_frozen, load_sim_params
configure_jax("float64")

import jax.numpy as jnp
from swarm.controllers import MASKS, ControllerSpec
from swarm.datasets import load_split
from swarm.metrics import evaluate, summarize
from swarm.model import SimSpec, episodes_from_batch

sim, frozen = load_sim_params(), load_frozen()
batch, meta = load_split("test_id", sim)             # 100 cached T-ID episodes
episodes = episodes_from_batch(batch)                # every agent informed (p = 1)
spec = SimSpec(sim=sim, controller=ControllerSpec("fixed", MASKS["full"]), horizon=meta["horizon"])
theta = jnp.asarray(frozen["b_hand"])                # the hand-tuned Fixed-5 rule (logits b)
s = summarize(evaluate(theta, episodes, spec), spec)
print(s["success_and_collision_free"], round(s["task_loss"], 3))
```

### 4.4 Optimizers (`optimizer/`)

- `problem.py` defines `Problem`: a box and a batched objective, with analytic test functions for the
  unit tests. `swarm_problem.py` wraps the swarm SAA loss as a `Problem` for any rule, split, informed
  fraction and smoothing.
- `budget.py` provides `Tracker`, which counts evaluations, rollouts and wall-clock time. It pauses
  during compilation and validation checkpoints, enforces the budget exactly and records the history
  that the figures use. Every method returns an `OptimizeResult`.
- The methods: `random_search.py`, `bayesopt.py` (GP with expected improvement), `cmaes.py` (bounded
  CMA-ES with restarts, on the `cma` package), `diffevo.py` (Diffusion Evolution) and `lbfgsb.py`
  (SciPy L-BFGS-B with budget stops).
- `continuation.py` defines the smoothing schedules (hard, fixed soft, η-continuation 0.4 → 0.05) and
  runs any method through their stages on one shared budget.
- `amortized.py` is Exp3: proximal per-map solves, the ridge model $g(\psi)$, anytime fine-tuning, the
  oracle and the report quantities.
- The command-line entry points `run.py` (Exp1), `run_adaptive.py` (Exp2), `run_amortized.py` (Exp3),
  `eval.py` and `compare.py` each write a self-contained run folder under `results/`. A run folder holds
  a config snapshot, the git hash, the evaluation history, the result and its validation metrics.

### 4.5 Experiments and analysis (`experiments/`, `*.sh`, `visualization/`)

- The shell scripts (`phase1.sh`, `phase2.sh`, `phase3.sh`, `partially_informed.sh`) only call the run
  commands above and write `results/experiments/<tag>/` with `runs.txt`, a `summary.md` and the
  hand-over files.
- `experiments/` contains the one-off tools: dataset building, the map preview, the hand-tuning
  protocol, the baseline on benchmark maps, timing benchmarks (`benchmark.py`, which sizes budgets), the
  partially informed test sweep (`pi_evaluate.py`) and `analyze.py`, which `analyze.sh` drives.
- `visualization/collect.py` loads the results of an invocation and picks each method's rule.
  `figures.py` / `results.py` draw the per-phase figures and animations, and `analysis_figures.py`
  draws the analysis figures. Every evaluation is cached in the output folder, so a redraw does not
  simulate again.

### 4.6 Tests (`tests/`)

The tests mirror the layers: `tests/unit` (data and infrastructure), `tests/simulation` (forces,
dynamics, swept contacts, gradients against finite differences, metrics), `tests/optimizer/phase1–3`
(the optimizers on analytic functions and on tiny swarm problems, budgets, continuation, Exp3), and
`tests/scripts`, `tests/visualization` and `tests/analysis` (the shell scripts and the analysis end to
end on tiny datasets).

---

## 5. Documentation

| Guide | Covers |
|---|---|
| [User guide](docs/user_guide.md) | setup, configuration, datasets, the simulator API, evaluation, animation, hand-tuning, benchmark, tests, model notes |
| [Optimizer guide, phase 1](docs/optimizer_phase1.md) | the 5-D black-box optimizers, budgets, `optimizer.run` / `eval` / `compare` |
| [Optimizer guide, phase 2](docs/optimizer_phase2.md) | CMA-ES and L-BFGS-B on the 25-D rule, smoothing and continuation, `optimizer.run_adaptive` |
| [Optimizer guide, phase 3](docs/optimizer_phase3.md) | Exp3: per-map solves, $g(\psi)$, fine-tuning, the oracle, the report |
| [Running the experiments](docs/experiments.md) | `phase1.sh`, `phase2.sh`, `phase3.sh`: order, hand-overs, options, outputs, run times |
| [Partially informed swarm](docs/partially_informed.md) | `partially_informed.sh`, the test sweep over p, Exp3 at p |
| [Visualizing the results](docs/visualization.md) | `visualization.results`: convergence, wall-clock, test metrics, trajectories, animations |
| [Analysis](docs/analysis.md) | `analyze.sh`: generalization gap, Figures 4 and 9, loss and success curves, p-sweep |

---

## 6. Repository layout

```text
configs/
  base.yaml              static model constants and loss weights
  data.yaml              scenario generators, layout rules, dataset splits
  hand_tuned.yaml        logged hand-tuning trials (<= 20)
  frozen.yaml            generated: hand-tuned rule and feature centering mu_z
docs/                    the guides listed above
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
  collect.py             load the phase-script results, select the rules, evaluate and simulate them
  figures.py             convergence, wall-clock, test-metric, weight and trajectory figures
  results.py             command line: every figure and animation of Exp1-Exp3
  analysis_figures.py    figures of experiments.analyze: the gap, Figures 4 and 9, progress, timeline, p-sweep
results/
  analysis/              committed analyze.sh outputs (figures, tables, cached evaluations)
  figures/               committed result figures of visualization.results and the map preview
tests/unit/              data and infrastructure tests
tests/simulation/        simulator tests
tests/optimizer/phase1/  optimizer tests (5-D black-box)
tests/optimizer/phase2/  optimizer tests (25-D, gradients, continuation)
tests/optimizer/phase3/  Exp3 tests (amortized pipeline, phase3.sh)
tests/scripts/           phase1.sh and phase2.sh end to end
tests/visualization/     visualization.results end to end
tests/analysis/          experiments.analyze and analyze.sh end to end
```

---

## 7. Data conventions

These are choices the design document left open, made while implementing the datasets:

- **Layout.** The start box is on the left and the goal disk on the right of the domain. The start box
  area puts the agents at an area fraction of 0.20–0.35 with 0.25 minimum spacing. Large swarms get taller
  boxes (width ≤ 25% of the domain).
- **Walls.** Bottleneck walls are vertical chains of overlapping circles (radius 0.3, spacing 0.3) that end
  on the boundaries. The gap is measured surface to surface, and centered within ±1 of where the
  start→goal line crosses the wall (generator version 2). A gap anywhere along the wall acts as a trap for
  agents that sense only 1 unit around them.
- **Large obstacles (OOD).** Radius 1.3–2.0, above every training radius (max 1.2); 2–4 obstacles per map.
- **Fixed density.** The domain side and horizon scale by sqrt(N/30), and random-obstacle counts scale
  with area.
- **Scenario mixture.** Scenarios are assigned to maps in balanced proportions before rejection sampling,
  so rejections can't tilt the mixture.
- **Informed agents.** Datasets store an informed *order*. The mask for fraction p is its first
  max(1, floor(pN + 0.5)) agents, so masks are nested across p.
- **Leakage.** Initial positions, velocities and the informed order never read the goal or obstacles, and
  each comes from its own random stream.
- **Corridor gap.** The descriptor's "corridor gap" is the maximin passage width between the start box and
  the goal. A literal pairwise minimum gap breaks on overlapping wall chains.
