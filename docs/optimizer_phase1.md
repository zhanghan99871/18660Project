# Optimizer Guide — Phase 1: 5-D black-box optimizers

This phase implements the derivative-free optimizers for **Exp1** (doc §6.1–6.3,
§8.2):
- **Random search**, the sanity baseline.
- **CMA-ES.**
- **Bayesian optimization** (GP + expected improvement).
- **Diffusion Evolution**, an addition beyond the doc: a diffusion model's
  denoising run used as an evolutionary algorithm (Zhang et al., ICLR 2025).

`optimizer.compare` puts the latest run of every method side by side.
Both `optimizer.eval` and `optimizer.compare` also read the phase-2 (25-D)
runs; see [the phase-2 guide](optimizer_phase2.md), section 7.

They tune the 5 logits of the fixed controller
(w = w_max · sigmoid(b), behaviors: separation, alignment, cohesion, goal,
obstacle) on the swarm training loss. The same code works for any box-bounded
problem, including the 3-D masked ablation and, later, the 25-D adaptive rule.

Setup, datasets and the simulator are covered in [the user guide](user_guide.md).
Build the datasets before running anything here:

```bash
python -m experiments.build_datasets
```

Contents:
1. Layout
2. Concepts: problem, budget, tracker, result
3. The swarm objective
4. Methods
5. Command line
6. Evaluating and animating a run
7. Comparing methods
8. Python API
9. Measured Exp1 runs
10. Tests
11. Not in this phase

---

## 1. Layout

```text
optimizer/
  problem.py         Problem (box + batched objective) and analytic test functions
  budget.py          Budget, Tracker (evaluation / rollout / wall-clock accounting), OptimizeResult
  random_search.py   random_search(problem, budget, seed)
  cmaes.py           cmaes(problem, budget, seed, ...)
  bayesopt.py        bayesopt(problem, budget, seed, ...), expected_improvement
  diffevo.py         diffusion_evolution(problem, budget, seed, ...)
  swarm_problem.py   swarm_problem(...): the simulator's SAA loss as a Problem
  run.py             command line: one run, results folder, convergence plot, validation
  eval.py            command line: evaluate and animate the best rule of a run (latest by default)
  compare.py         command line: compare the latest runs of all methods (table + plot)
tests/optimizer/phase1/
```

Design rule: the optimizers (`random_search.py`, `cmaes.py`, `bayesopt.py`,
`diffevo.py`) never import the simulator. They only see a `Problem`, so each one is first
checked on functions with known minima, then used on the swarm unchanged.

## 2. Concepts: problem, budget, tracker, result

**`Problem`**: minimize f over the box `lower ≤ x ≤ upper`.
- `f_pop` is the batched objective: (P, d) → (P,).
- `rollouts_per_eval` is how many simulator episodes one evaluation runs (M).
- `warmup` is an optional hook that compiles the objective for given batch sizes.

**`Budget(max_evals=..., max_seconds=...)`**: either limit or both. Exp1 uses
`max_evals=300`; the 25-D runs later will use a wall-clock budget B_run.

**`Tracker`**: every optimizer evaluates only through it. It enforces the budget
and records the comparison quantities from §8.4:

| Quantity | Definition |
|---|---|
| evaluations | one per parameter vector evaluated (padding rows are not counted) |
| rollouts | evaluations × M, the simulator episodes actually run |
| wall-clock | seconds since `start()`, measured **after** the objective is compiled for the optimizer's batch sizes; GP fitting, acquisition search and CMA-ES updates count, JIT compilation does not (reported separately as `compile_seconds`) |
| timers | method internals, e.g. BO's `gp_fit` and `acquisition` seconds |
| history | every evaluated x, its value, the best-so-far value and its time |

A batch larger than the remaining evaluations, a point outside the box, or a
wrong dimension raises an error, so no method can overspend or cheat the box.

**`OptimizeResult`** holds the best x and f, the evaluation and rollout counts,
wall-clock and compile seconds, the history and method `info`. Use
`.save(dir)` / `OptimizeResult.load(dir)` to store and reload it as
`result.json` + `history.npz`.

## 3. The swarm objective

`swarm_problem(...)` turns the simulator's SAA loss (§5.4) into a `Problem`:

    F_M(θ) = (1/M) Σ_m J(θ; ξ_m)        (+ λ_R ‖A‖² for adaptive/time controllers)

| Argument | Default | Meaning |
|---|---|---|
| `split` | `exp1_train` | training episodes, M = 16 for Exp1; every evaluation uses the same episodes (common random numbers) |
| `controller` | `ControllerSpec("fixed")` | 5 logits; `ControllerSpec("fixed", MASKS["no_alignment_cohesion"])` gives the 3-D ablation; adaptive/time give 25-D |
| `hard`, `eta` | `True`, 0 | hard neighbor masks (Exp1); `hard=False` needs `eta > 0` |
| `p` | 1.0 | informed fraction (Exp2-PI) |
| `n_agents`, `size_setting` | split's own | other swarm sizes, as in `get_split` (user guide §3) |
| `horizon` | split's own | override T (quick tests only) |

Search box: [−4, 4] per logit (`configs/base.yaml`), shared by every method.
The weight of a logit at the box edge is 4·sigmoid(±4) ∈ {0.072, 3.928}.

Batches are evaluated in one compiled call. JAX compiles once per batch size,
so the tracker compiles the sizes an optimizer announces before starting the
clock: 8 for CMA-ES, 1 and `n_init` for BO, the population (40) for
Diffusion Evolution. Smaller batches, such as CMA-ES's
final partial generation, are padded up to a compiled size; the padding rows
are thrown away and not counted. `problem.info` carries `parameter_names`,
`spec`, `n_agents`, `horizon` and more.

## 4. Methods

All four take `(problem, budget, seed=0, ...)`, return an `OptimizeResult`,
and are reproducible for a given seed.

### 4.1 Random search

`random_search(problem, budget, seed, batch_size=8)` draws uniform points in
the box, in batches, until the budget is spent.

### 4.2 CMA-ES

`cmaes(problem, budget, seed, x0="random", sigma0=1.0, popsize=None, restarts=True, options=None)`
wraps the `cma` package, evaluating each generation as one batch.

| Setting | Value |
|---|---|
| Population λ | 4 + ⌊3 ln d⌋: 8 for d = 5, 7 for d = 3, 13 for d = 25 (override `popsize`) |
| Step size σ₀ | 1.0 from scratch (doc); use about 0.2 for fine-tuning |
| Start point | uniform in the box, seeded (`x0="center"` or a vector also work) |
| Bounds | `cma`'s BoundTransform: every sampled point lies in the box. Optima on the boundary are approached asymptotically. |
| Exact budget | when fewer than λ evaluations remain, the first ones of the next generation are evaluated (not told). 300 evaluations = 37 generations + 4 |
| Restarts | if CMA-ES stops early (e.g. a flat landscape), it restarts from a new random point with the same σ₀, so budgets are never left unused (`restarts=False` disables) |
| Seeding | `cma`'s own seed is drawn from `seed`, because `cma` treats seed 0 as "use the clock" |
| `info` | popsize, start points, generations, restarts, stop reasons, final σ and mean |

### 4.3 Bayesian optimization

`bayesopt(problem, budget, seed, n_init=10, n_candidates=10_000, n_refine=5, xi=0.0, log_y=False, gp_restarts=2)`

| Part | Choice |
|---|---|
| Inputs | the box mapped linearly to the unit cube |
| Outputs | standardized; `log_y=True` models log f instead (needs f > 0) |
| Surrogate | GP (scikit-learn): constant × Matérn-5/2 ARD + WhiteKernel (learned noise/nugget). The hard simulator is deterministic under CRN but piecewise constant, so the nugget matters. Hyperparameters are refit by maximum likelihood after every evaluation (`gp_restarts` random restarts), warm started from the previous fit. |
| Initial design | `n_init` = 10 scrambled-Sobol points, evaluated as one batch |
| Acquisition | expected improvement over the best observed value (`xi` adds exploration); score `n_candidates` Sobol points, refine the best `n_refine` with L-BFGS-B (central-difference gradient, all perturbed points in one GP call) |
| Steps | sequential, one new point per iteration; a point closer than 1e-6 to an evaluated one is replaced by the best fresh candidate |
| Wall-clock | GP fitting and acquisition count; see `info["timers"]` |
| `info` | final kernel, learned length scales (unit cube), noise level, fit warnings, duplicates avoided |

`expected_improvement(mu, sigma, best, xi)` is exported for reuse. Batch q-EI
(the doc's optional q = 8) is not implemented.

### 4.4 Diffusion Evolution

`diffusion_evolution(problem, budget, seed, popsize=40, rounds=None, schedule="cosine", noise=1.0, temperature=0.1, box_sigmas=2.0)`

Source: Zhang, Hartl, Hazan & Levin, *Diffusion Models are Evolutionary
Algorithms*, ICLR 2025. The update rules follow the authors' reference code
(github.com/Zhangyanbo/diffusion-evolution, package `diffevo`), because the
paper itself was not reachable from this environment.

The population plays the role of a diffusion model's noisy samples. The
fitness-weighted population stands in for the learned data distribution. Each
round t = R, …, 1, with α_t rising from about 0 to about 1:

1. **Evaluate** the population x_t and map losses to weights:
   g_j = exp(−(f_j − min f) / (temperature · spread(f))).
2. **Estimate each individual's denoised target** as a kernel- and
   fitness-weighted population average:
   x̂0_i = Σ_j w_ij x_j / Σ_j w_ij, with
   w_ij ∝ g_j · exp(−‖x_i − √α_t x_j‖² / 2(1 − α_t)).
3. **DDIM step** towards it, with noise σ_t = noise · √((1−α')/(1−α) · (1 − α/α')):
   x_i ← √α' x̂0_i + √(1 − α' − σ_t²) ε_i + σ_t z, where ε_i = (x_i − √α_t x̂0_i)/√(1 − α_t).

Early on the kernel is flat, so every individual moves towards the
fitness-weighted mean of the whole population (global selection). Late, the
kernel is narrow, so each one refines among its neighbors, which can keep
several good regions alive.

| Setting | Value |
|---|---|
| Population | 40 (`popsize`); rounds = budget // popsize, so 7 at 300 evaluations |
| Schedule | cosine α (as the reference `DDIMSchedulerCosine`), from 0.001 to 0.999; `"linear"` also available |
| Noise | multiplier 1.0 on the DDPM posterior σ_t |
| Fitness map | energy exp(−f/T) as in the reference, but with T relative to each round's fitness spread (interquartile range), because losses here vary over orders of magnitude; `temperature` = 0.1 |
| Search space | the diffusion runs in a normalized space with x_R ~ N(0, I); the box maps to \|z\| ≤ `box_sigmas` = 2, and evaluated points are clipped to the box (the population state is not) |
| Exact budget | leftover evaluations score the first members of the final population (300 = 7 × 40 + 20) |
| Wall-clock budget only | pass `rounds` explicitly |
| `info` | popsize, rounds (planned / done), schedule, α range, noise, temperature, final population spread |

**How the defaults were chosen.** A small sweep on the 5-D sphere, Rosenbrock
and step functions (5 seeds, 300 evaluations), never on the swarm problem.
The reference examples use 512 individuals × 100 steps, so 300 evaluations is
a hard regime for this algorithm. Its README's noise of 0.1 collapsed the
population before it found the optimum (worse than random search). Noise 1.0
with 40 individuals worked best: median 0.049 on the sphere and 13 on
Rosenbrock, against 0.005 and 4.1 for CMA-ES and 3.4 and 224 for random search.

## 5. Command line

```bash
python -m optimizer.run --method cmaes --seed 0
```

```bash
python -m optimizer.run --method bo --seed 0
```

```bash
python -m optimizer.run --method random --seed 0
```

```bash
python -m optimizer.run --method diffevo --seed 0
```

```bash
python -m optimizer.run --method cmaes --mask no_alignment_cohesion --seed 0
```

```bash
python -m optimizer.run --method bo --evals 60 --tag quick
```

```bash
python -m optimizer.run --method cmaes -N 50 --seed 0
```

The defaults are Exp1: fixed controller, hard simulator, `exp1_train`
(M = 16), 300 evaluations. When the run ends, the best rule and the hand-tuned
rule are both evaluated on `val_id`.

| Option | Meaning (default) |
|---|---|
| `--method random\|cmaes\|bo\|diffevo` | Optimizer (cmaes) |
| `--seed` | Seed (0) |
| `--evals` | Evaluation budget (300) |
| `--seconds` | Optional wall-clock limit, compile excluded |
| `--split` | Training split (`exp1_train`) |
| `--mask` | `full`, `no_alignment`, `no_cohesion`, `no_alignment_cohesion` (full) |
| `-N`, `--size-setting` | Agents per episode and domain rule (the split's own) |
| `--p` | Informed fraction (1.0) |
| `--validate` | Split for the final check, or `none` (`val_id`) |
| `--safety-weight` | Collision, obstacle and boundary loss weights for training (config: 100); validation metrics keep the config weights |
| `--sigma0`, `--popsize`, `--x0` | CMA-ES settings (1.0, 4+⌊3 ln d⌋, random) |
| `--n-init`, `--log-y` | BO settings (10, off) |
| `--batch-size` | Random-search batch (8) |
| `--popsize`, `--rounds`, `--noise`, `--temperature`, `--schedule` | Diffusion Evolution settings (40, evals // popsize, 1.0, 0.1, cosine) |
| `--horizon` | Override T, for quick looks only |
| `--tag` | Suffix for the results folder |

Output goes to `results/optimizer/<method>/<timestamp>_seed<S>[_tag]/`:

| File | Contents |
|---|---|
| `result.json` | best θ (`x_best`), `f_best`, evaluations, rollouts, `elapsed_s`, `compile_s`, and `info`: method details plus `weights` (all 5, masked = 0), `logits_all`, `parameter_names` |
| `history.npz` | `x` (evals × d), `f`, `best_f`, `time` |
| `convergence.png` | best-so-far training loss vs evaluations and vs wall-clock (two panels) |
| `validation.json` | `summarize` metrics (user guide §5) of the optimized and the hand-tuned rule on `--validate` |
| `config.yaml`, `meta.json` | exact options, git commit, versions |

To watch the result, use `optimizer.eval` (next section).

## 6. Evaluating and animating a run

`optimizer.eval` picks up a finished run, re-creates its settings from the
run's own `config.yaml` and `result.json`, evaluates the best rule (with its
behavior mask), and renders animations:

```bash
python -m optimizer.eval --method cmaes
```

This finds the latest finished CMA-ES run and evaluates it on the run's
validation split (`val_id` by default), using the run's N, size setting,
informed fraction and horizon. It renders one map per scenario type. To render
the hand-tuned rule on the same maps for side-by-side viewing:

```bash
python -m optimizer.eval --method bo --hand-tuned
```

```bash
python -m optimizer.eval --method cmaes --splits test_id,test_ood --per-scenario 2 --pick worst
```

```bash
python -m optimizer.eval --method cmaes --seed 0 --run-tag exp1_check
```

```bash
python -m optimizer.eval --run results/optimizer/bo/20261129-194321-758886_seed0_exp1_check
```

**Which run.** `--method` takes `random`, `cmaes`, `bo` or `diffevo` (also the
full names `random_search`, `bayesopt` and `diffusion_evolution`) and picks the newest folder under
`results/optimizer/<method>/` that has a `result.json`, so unfinished runs are
skipped. Narrow the choice with `--seed` and `--run-tag` (text in the folder
name), or give a folder with `--run`.

Without `--run-tag`, only runs in the standard Exp1 setting count: trained
fully informed (p = 1), with the full behavior mask, and with the config's
safety weight. So the newest 3-D ablation, a partially informed run or a
safety-weight sweep run is not "the latest CMA-ES run". Select those with
`--mask no_alignment_cohesion`, `--train-p 0.2` or `--safety-weight 300`, or
with their tag; `any` lifts a filter. Runs saved before `result.json`
recorded the training loss weights count as safety weight 10, the old
default. When nothing matches, the error names the newest run that was
skipped and its setting.

| Option | Meaning (default) |
|---|---|
| `--method` / `--run` | Latest run of a method, or one specific run folder (one of the two is required) |
| `--seed`, `--run-tag` | Filters for `--method`; a tag lifts the setting defaults below |
| `--train-p`, `--mask`, `--safety-weight`, `--train-split` | Training-setting filters for `--method` (defaults without a tag: 1, `full`, the config's; `--train-split` any); `any` lifts one |
| `--hand-tuned` | Also evaluate and animate the hand-tuned rule on the same episodes |
| `--splits` | Maps to evaluate (the run's validation split, or its training split if validation was off) |
| `-N`, `--size-setting`, `--p`, `--horizon` | Override the run's settings |
| `--per-scenario`, `--pick first\|worst`, `--indices` | Which episodes to render, as in `experiments.baseline` (1, first) |
| `--no-animate`, `--format gif\|mp4`, `--stride`, `--fps` | Animation output (gif, every 4th step, 15 fps) |
| `--tag` | Suffix for the eval folder |
| `--data-dir`, `--data-config` | Override where the run's data came from |

Output goes **inside the run folder**, at `<run>/eval/<timestamp>[_tag]/`:

| File | Contents |
|---|---|
| `summary.json` | method, seed, training loss, rendered episode indices, and per rule (weights, mask): overall and per-scenario metrics for each split |
| `episodes.csv` | one row per rule and episode (`rule` column: `cmaes` / `bo` / `random` / `diffevo`, `hand_tuned`) |
| `trajectories_<rule>.png` | static paths of the rendered episodes |
| `animations/` | `<rule>_<split>_N<N>_<index>_<scenario>.gif`; with `--hand-tuned`, both rules on the same episodes |
| `config.yaml`, `meta.json` | exact options and settings used |

It also prints the per-scenario table for each rule. For the measured CMA-ES
run (section 9) with `--hand-tuned`, the table shows where the optimized rule
loses on the primary metric. On single obstacles it arrives faster than the
hand-tuned rule (7.5 s vs 9.6 s) but is collision-free far less often (0.13 vs
0.50); open maps stay perfect for both.

The evaluation code is shared with `experiments.baseline`
(`experiments.baseline.run_rule`), so metrics, plots and animations are
identical in both.

## 7. Comparing methods

```bash
python -m optimizer.compare
```

This takes the latest finished run of every method (random, cmaes, bo,
diffevo) and writes one table and one plot. Methods without a run are skipped
with a note. Narrow the runs as in `optimizer.eval`, or pass folders:

```bash
python -m optimizer.compare --seed 0 --run-tag exp1_check
```

```bash
python -m optimizer.compare --methods cmaes,bo,diffevo
```

```bash
python -m optimizer.compare --seed 0 --eval-split test_id
```

```bash
python -m optimizer.compare --runs results/optimizer/cmaes/<run> results/optimizer/bo/<run>
```

| Column | Definition |
|---|---|
| Evals, wall-clock s, compile s | from each run's `result.json` (wall-clock excludes compilation) |
| Best train loss | best training-loss value found |
| Hand-tuned train loss | the hand-tuned rule's loss on the run's training split with the run's own training loss weights (from `result.json`; 10 for the safety terms of runs saved before the weights were recorded) |
| Evals / seconds to beat hand-tuned | first evaluation (and its wall-clock time) at which the best-so-far training loss is at or below that hand-tuned loss; "never" if not within the budget. Runs with different training splits or weights each get their own reference, and the table notes that their training losses are not comparable |
| Success & coll.-free, success, coll.-free, arrival, task loss, min clearance, completion s | the best rule's `summarize` metrics (user guide §5): read from each run's `validation.json`, or evaluated now on `--eval-split` |
| `hand_tuned` row | the same metrics for the hand-tuned rule, as a reference |

| Option | Meaning (default) |
|---|---|
| `--methods` | Comma-separated methods (all four) |
| `--runs` | Explicit run folders instead of the latest ones (e.g. every seed of a method; then the table adds the mean ± standard deviation per method) |
| `--seed`, `--run-tag`, `--train-p`, `--mask`, `--safety-weight`, `--train-split` | Filters, as in `optimizer.eval` (without a tag: the standard setting) |
| `--eval-split` | Re-evaluate every best rule and the hand-tuned rule on this split (e.g. the 100-episode `test_id`) |
| `--no-reference` | Skip the hand-tuned training-loss reference (saves one evaluation) |
| `--strict` | Fail instead of warn when the runs' settings differ |
| `--tag` | Suffix for the comparison folder |

**Fairness check.** Runs should share their training split, mask, N, horizon,
evaluation budget and validation split. Differences are printed as a warning
and recorded under `mismatched_settings`; `--strict` turns them into an error.

Output goes to `results/optimizer/compare/<timestamp>[_tag]/`:

| File | Contents |
|---|---|
| `comparison.md` | the table (Markdown), ready to paste; with several runs per method (or cell and training split) also the mean ± standard deviation per group. Ablation runs are labeled by their mask, e.g. `cmaes_no_alignment_cohesion`, and phase-1 rows show the weights found |
| `comparison_groups.csv` | the per-group means and standard deviations (only with repeated runs) |
| `comparison.csv` | the same table, one row per method plus `hand_tuned` |
| `comparison.json` | the table, the runs used, the settings, any mismatches, and where the quality columns came from |
| `convergence.png` | best-so-far training loss vs evaluations and vs wall-clock, one line per method, with the hand-tuned reference dashed; the y-axis is zoomed on the converged range |

## 8. Python API

```python
from swarm.config import configure_jax
configure_jax("float64")

from optimizer import Budget, bayesopt, cmaes, diffusion_evolution, random_search
from optimizer.problem import rosenbrock
from optimizer.swarm_problem import swarm_problem

# any box problem: check a method on a function with a known minimum
r = cmaes(rosenbrock(5), Budget(max_evals=300), seed=0)
r.f_best, r.x_best, r.n_evals, r.info["generations"]
d = diffusion_evolution(rosenbrock(5), Budget(max_evals=300), seed=0)
d.f_best, d.info["rounds_done"], d.info["final_spread"]

# the Exp1 swarm objective
problem = swarm_problem("exp1_train")            # 5-D, M = 16, hard simulator
result = bayesopt(problem, Budget(max_evals=300), seed=0)
result.history["best_f"]                         # convergence curve
result.save("results/my_bo_run")
```

## 9. Measured Exp1 runs

One run per method with the Exp1 settings (`exp1_train`, M = 16, 300
evaluations = 4,800 rollouts, seed 0), on the 4-core development container,
float64. The commands:

```bash
python -m optimizer.run --method random --seed 0 --tag exp1_check
```

```bash
python -m optimizer.run --method cmaes --seed 0 --tag exp1_check
```

```bash
python -m optimizer.run --method bo --seed 0 --tag exp1_check
```

```bash
python -m optimizer.run --method diffevo --seed 0 --tag exp1_check
```

```bash
python -m optimizer.compare --seed 0 --run-tag exp1_check --eval-split test_id
```

**Training loss over the run.** The hand-tuned rule scores 0.1865 on
`exp1_train`.

| Method | Best after 25 / 50 / 100 / 200 / 300 evals | Evals (seconds) to beat hand-tuned | Wall-clock (compile) |
|---|---|---|---|
| Random search | 0.428 / 0.248 / 0.229 / 0.208 / 0.196 | never | 95 s (3.2 s) |
| CMA-ES | 0.179 / 0.168 / 0.161 / 0.158 / **0.158** | **20** (7.6 s) | 93 s (3.1 s) |
| BO | 0.286 / 0.212 / 0.176 / 0.168 / 0.168 | 78 (57.6 s) | 441 s (4.8 s) |
| Diffusion Evolution | 0.242 / 0.174 / 0.174 / 0.174 / 0.174 | 42 (22.6 s) | **88 s** (13.7 s) |

- **BO:** its 441 s include 214 s of GP fitting and 53 s of acquisition
  search. It evaluates one point at a time, while the others evaluate 8 (or 40)
  per call.
- **Diffusion Evolution:** it compiles a 40-wide batch, hence the longer
  compile. Its best value stops improving after the third round, while its
  population contracts (final spread 0.75 logits).

**Quality of the best rule on `test_id`** (100 episodes, hard simulator), from
`optimizer.compare --eval-split test_id`:

| Rule | Weights (sep, ali, coh, goal, obs) | Success & coll.-free | Success | Coll.-free | Task loss | Completion s |
|---|---|---|---|---|---|---|
| Hand-tuned | 1.50, 1.00, 0.30, 0.70, 3.90 | 0.43 | 0.86 | 0.46 | 0.207 | 10.6 |
| Random search | 0.78, 3.86, 0.24, 0.51, 3.05 | **0.46** | 0.88 | 0.49 | 0.212 | 11.6 |
| CMA-ES | 1.15, 1.85, 0.08, 1.17, 3.93 | 0.40 | 0.86 | 0.40 | **0.191** | **8.8** |
| BO | 1.14, 3.93, 0.07, 0.88, 3.76 | 0.42 | 0.88 | 0.45 | **0.191** | 9.3 |
| Diffusion Evolution | 1.24, 2.67, 0.42, 0.86, 3.75 | 0.42 | 0.86 | 0.44 | 0.197 | 9.3 |

On the 32-episode `val_id` (each run's `validation.json`) the spread looks
larger: hand-tuned 0.53, random 0.50, BO and Diffusion Evolution 0.44, CMA-ES
0.41 success-and-collision-free.

What this single seed suggests (Exp1 needs 5 seeds before any conclusion):

- **All three real optimizers beat the baselines on the objective.** CMA-ES,
  BO and Diffusion Evolution all beat random search and the hand-tuned rule on
  training loss, and on task loss on unseen test episodes (0.191–0.197 vs
  0.207). Their rules also finish 1.2–1.8 s sooner.
- **Sample efficiency and wall-clock.** CMA-ES was best on both counts: 20
  evaluations to beat the hand-tuned loss, against 42 for Diffusion Evolution
  and 78 for BO. H1 expects BO to be the most sample-efficient in 5-D; this seed
  does not show that. BO was also about 5× slower in wall-clock, because its
  model fitting costs more than the simulator at M = 16.
- **Diffusion Evolution** gets a good rule fast, then stalls as its population
  contracts. With 7 rounds it is far below the budgets it was designed for.
- **The search box binds.** CMA-ES pushed the obstacle logit to +4 (weight
  3.928, the maximum). BO pushed alignment to +4 and cohesion to −4 (weight
  0.072, the minimum).
- **Lower loss is not a better primary metric.** On `test_id` the optimized
  rules are within ±0.03 of the hand-tuned rule on success-and-collision-free.
  On `val_id` they are 0.09–0.12 below it. Faster, lower-loss rules accept more
  contacts, because the safety weights (λ = 10, the default then; now 100) don't make contacts dominate the
  loss (user guide §11). Since the doc pre-declares success-and-collision-free as
  the primary metric (§8.3), keep this in mind when reading Exp1.

Each run's folder has `convergence.png`, the full history and both validation
summaries. The comparison folder has the plot of all four methods.

## 10. Tests

```bash
python -m pytest tests/optimizer
```

The suite takes about a minute. The swarm tests build a 4-map, 8-agent split in
a temporary folder, so they don't need `data/`.

| File | Covers |
|---|---|
| `test_problem_budget.py` | Analytic minima, unit-cube mapping, budget validation, evaluation and rollout counting, refusing over-budget / out-of-box / wrong-dimension batches, time budgets, warm-up excluded from wall-clock, timers, result save/load |
| `test_random_search_cmaes.py` | Exact budgets, bounds, seeding (including seed 0), population sizes 8/7/13, convergence on the 5-D sphere (< 0.05 in 300 evaluations, 3 seeds), boundary optima, start points, restarts on a flat function, time budgets |
| `test_bayesopt.py` | EI properties and a Monte Carlo check, Sobol initial design, BO beats random search at 30 evaluations (sphere and Rosenbrock, 3 seeds each), no duplicate points, seeding, learned noise on a discontinuous function, log transform, small budgets, 3-D |
| `test_diffevo.py` | α schedules, scale-free fitness weights, the x̂0 estimate's flat- and narrow-kernel limits, the DDIM step, exact budgets with a partial final population, seeding, beats random search at 300 evaluations (sphere, Rosenbrock, step; 5 seeds), contraction onto the optimum, invalid settings, time budgets, 3-D and the linear schedule |
| `test_swarm_problem_cli.py` | Swarm problem dimensions and names (5-D, 3-D ablation, 25-D adaptive), objective equals the simulator's population loss, padding gives identical values, `-N`, CMA-ES on the swarm, `optimizer.run` for all methods and ablation masks (with and without validation) |
| `test_eval.py` | `optimizer.eval`: latest finished run (unfinished ones skipped), seed / tag / method-alias filters, the run's own settings reused, validation numbers reproduced, animations and per-rule outputs, `--hand-tuned` on identical episodes, masked runs, overrides |
| `test_compare.py` | `optimizer.compare` over all four methods: values match each run's files, the hand-tuned reference equals a direct evaluation, `--methods`, `--eval-split`, `--no-reference`, skipped methods, setting mismatches and `--strict` |

## 11. Not in this phase

- **The Exp1 protocol runner** (Phase 4): random search, BO, CMA-ES (and
  Diffusion Evolution if you want it in Exp1) × 5 seeds plus the 3-D ablation,
  test-set evaluation, paired statistics, and Fig. 2 (best-so-far vs
  evaluations and vs wall-clock across seeds). `optimizer.run` and
  `optimizer.compare` are its building blocks; `compare` currently shows one
  run per method, not seed averages.
- **Batch q-EI** (q = 8) for BO.
- **Gradient methods** (next phase): L-BFGS-B on the differentiable simulator,
  η-continuation, and CMA-ES state hand-over between continuation stages.
