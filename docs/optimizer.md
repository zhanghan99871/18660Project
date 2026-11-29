# Optimizer Guide — Phase 1: 5-D black-box optimizers

This phase implements the derivative-free optimizers for **Exp1** (doc §6.1–6.3,
§8.2):
- **Random search**, the sanity baseline.
- **CMA-ES.**
- **Bayesian optimization** (GP + expected improvement).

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
7. Python API
8. Measured Exp1 runs
9. Tests
10. Not in this phase

---

## 1. Layout

```text
optimizer/
  problem.py         Problem (box + batched objective) and analytic test functions
  budget.py          Budget, Tracker (evaluation / rollout / wall-clock accounting), OptimizeResult
  random_search.py   random_search(problem, budget, seed)
  cmaes.py           cmaes(problem, budget, seed, ...)
  bayesopt.py        bayesopt(problem, budget, seed, ...), expected_improvement
  swarm_problem.py   swarm_problem(...): the simulator's SAA loss as a Problem
  run.py             command line: one run, results folder, convergence plot, validation
  eval.py            command line: evaluate and animate the best rule of a run (latest by default)
tests/optimizer/phase1/
```

Design rule: the optimizers (`random_search.py`, `cmaes.py`, `bayesopt.py`)
never import the simulator. They only see a `Problem`, so each one is first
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
clock: 8 for CMA-ES, 1 and `n_init` for BO. Smaller batches, such as CMA-ES's
final partial generation, are padded up to a compiled size; the padding rows
are thrown away and not counted. `problem.info` carries `parameter_names`,
`spec`, `n_agents`, `horizon` and more.

## 4. Methods

All three take `(problem, budget, seed=0, ...)`, return an `OptimizeResult`,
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
| `--method random\|cmaes\|bo` | Optimizer (cmaes) |
| `--seed` | Seed (0) |
| `--evals` | Evaluation budget (300) |
| `--seconds` | Optional wall-clock limit, compile excluded |
| `--split` | Training split (`exp1_train`) |
| `--mask` | `full`, `no_alignment`, `no_cohesion`, `no_alignment_cohesion` (full) |
| `-N`, `--size-setting` | Agents per episode and domain rule (the split's own) |
| `--p` | Informed fraction (1.0) |
| `--validate` | Split for the final check, or `none` (`val_id`) |
| `--sigma0`, `--popsize`, `--x0` | CMA-ES settings (1.0, 4+⌊3 ln d⌋, random) |
| `--n-init`, `--log-y` | BO settings (10, off) |
| `--batch-size` | Random-search batch (8) |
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

**Which run.** `--method` takes `random`, `cmaes` or `bo` (also the full names
`random_search` and `bayesopt`) and picks the newest folder under
`results/optimizer/<method>/` that has a `result.json`, so unfinished runs are
skipped. Narrow the choice with `--seed` and `--run-tag` (text in the folder
name), or give a folder with `--run`.

| Option | Meaning (default) |
|---|---|
| `--method` / `--run` | Latest run of a method, or one specific run folder (one of the two is required) |
| `--seed`, `--run-tag` | Filters for `--method` |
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
| `episodes.csv` | one row per rule and episode (`rule` column: `cmaes` / `bo` / `random`, `hand_tuned`) |
| `trajectories_<rule>.png` | static paths of the rendered episodes |
| `animations/` | `<rule>_<split>_N<N>_<index>_<scenario>.gif`; with `--hand-tuned`, both rules on the same episodes |
| `config.yaml`, `meta.json` | exact options and settings used |

It also prints the per-scenario table for each rule. For the measured CMA-ES
run (section 8) with `--hand-tuned`, the table shows where the optimized rule
loses on the primary metric. On single obstacles it arrives faster than the
hand-tuned rule (7.5 s vs 9.6 s) but is collision-free far less often (0.13 vs
0.50); open maps stay perfect for both.

The evaluation code is shared with `experiments.baseline`
(`experiments.baseline.run_rule`), so metrics, plots and animations are
identical in both.

## 7. Python API

```python
from swarm.config import configure_jax
configure_jax("float64")

from optimizer import Budget, bayesopt, cmaes, random_search
from optimizer.problem import rosenbrock
from optimizer.swarm_problem import swarm_problem

# any box problem: check a method on a function with a known minimum
r = cmaes(rosenbrock(5), Budget(max_evals=300), seed=0)
r.f_best, r.x_best, r.n_evals, r.info["generations"]

# the Exp1 swarm objective
problem = swarm_problem("exp1_train")            # 5-D, M = 16, hard simulator
result = bayesopt(problem, Budget(max_evals=300), seed=0)
result.history["best_f"]                         # convergence curve
result.save("results/my_bo_run")
```

## 8. Measured Exp1 runs

One run per method with the Exp1 settings (`exp1_train`, M = 16, 300
evaluations = 4,800 rollouts, seed 0), on the 4-core development container,
float64:

```bash
python -m optimizer.run --method random --seed 0
```

```bash
python -m optimizer.run --method cmaes --seed 0
```

```bash
python -m optimizer.run --method bo --seed 0
```

**Training loss** (the objective). The hand-tuned rule scores 0.1865 on
`exp1_train`.

| Method | Best after 25 / 50 / 100 / 200 / 300 evals | Evals to beat hand-tuned | Wall-clock (compile) |
|---|---|---|---|
| Random search | 0.428 / 0.248 / 0.229 / 0.208 / 0.196 | never | 95 s (3.2 s) |
| CMA-ES | 0.179 / 0.168 / 0.161 / 0.158 / **0.158** | **20** (7.6 s) | **93 s** (3.1 s) |
| BO | 0.286 / 0.212 / 0.176 / 0.168 / 0.168 | 78 (57.6 s) | 441 s (4.8 s) |

BO's 441 s include 214 s of GP fitting and 53 s of acquisition search. Its 300
evaluations run one at a time, while CMA-ES and random search evaluate 8 per
call.

**Validation** on `val_id` (32 episodes, hard simulator):

| Rule | Weights (sep, ali, coh, goal, obs) | Success & collision-free | Success | Task loss |
|---|---|---|---|---|
| Hand-tuned | 1.50, 1.00, 0.30, 0.70, 3.90 | **0.53** | 0.81 | 0.220 |
| Random search | 0.78, 3.86, 0.24, 0.51, 3.05 | 0.50 | 0.84 | 0.223 |
| CMA-ES | 1.15, 1.85, 0.08, 1.17, **3.93** | 0.41 | 0.84 | **0.189** |
| BO | 1.14, **3.93**, **0.07**, 0.88, 3.76 | 0.44 | 0.84 | 0.194 |

What this single seed suggests (Exp1 needs 5 seeds before any conclusion):

- **Both methods optimize.** CMA-ES and BO beat random search and the
  hand-tuned rule on training loss, and the gain carries over to validation
  task loss (0.189 / 0.194 vs 0.220).
- **Sample efficiency.** H1 expects BO to need fewer evaluations; here CMA-ES
  needed fewer (20 vs 78 to beat the hand-tuned loss). It was also about 4.7×
  faster in wall-clock, because BO's model fitting outweighs the simulator at
  M = 16.
- **The search box binds.** CMA-ES pushed the obstacle logit to +4 (weight
  3.928, the maximum). BO pushed alignment to +4 and cohesion to −4
  (weight 0.072, the minimum). Both drive cohesion as low as the box allows.
- **Lower loss is not a better primary metric.** Every optimized rule has a
  *lower* success-and-collision-free rate than the hand-tuned one (0.41–0.50 vs
  0.53), despite higher success and lower task loss. With the safety weights at
  λ = 10, the loss accepts a few contacts in exchange for faster arrival; see
  the λ check in the user guide, §11. Since the doc pre-declares
  success-and-collision-free as the primary metric (§8.3), keep this in mind
  when reading Exp1.

Each run's folder has `convergence.png`, the full history and both validation
summaries.

## 9. Tests

```bash
python -m pytest tests/optimizer
```

The suite takes about 40 s. The swarm tests build a 4-map, 8-agent split in a
temporary folder, so they don't need `data/`.

| File | Covers |
|---|---|
| `test_problem_budget.py` | Analytic minima, unit-cube mapping, budget validation, evaluation and rollout counting, refusing over-budget / out-of-box / wrong-dimension batches, time budgets, warm-up excluded from wall-clock, timers, result save/load |
| `test_random_search_cmaes.py` | Exact budgets, bounds, seeding (including seed 0), population sizes 8/7/13, convergence on the 5-D sphere (< 0.05 in 300 evaluations, 3 seeds), boundary optima, start points, restarts on a flat function, time budgets |
| `test_bayesopt.py` | EI properties and a Monte Carlo check, Sobol initial design, BO beats random search at 30 evaluations (sphere and Rosenbrock, 3 seeds each), no duplicate points, seeding, learned noise on a discontinuous function, log transform, small budgets, 3-D |
| `test_swarm_problem_cli.py` | Swarm problem dimensions and names (5-D, 3-D ablation, 25-D adaptive), objective equals the simulator's population loss, padding gives identical values, `-N`, CMA-ES on the swarm, `optimizer.run` for all three methods and ablation masks (with and without validation) |
| `test_eval.py` | `optimizer.eval`: latest finished run (unfinished ones skipped), seed / tag / method-alias filters, the run's own settings reused, validation numbers reproduced, animations and per-rule outputs, `--hand-tuned` on identical episodes, masked runs, overrides |

## 10. Not in this phase

- **The Exp1 protocol runner** (Phase 4): RS / BO / CMA-ES × 5 seeds plus the
  3-D ablation, test-set evaluation on `test_id`, paired statistics, and
  Fig. 2 (best-so-far vs evaluations and vs wall-clock across seeds).
  `optimizer.run` is its building block.
- **Batch q-EI** (q = 8) for BO.
- **Gradient methods** (next phase): L-BFGS-B on the differentiable simulator,
  η-continuation, and CMA-ES state hand-over between continuation stages.
