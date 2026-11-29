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
6. Python API
7. Measured Exp1 runs
8. Tests
9. Not in this phase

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

To watch the result, pass its weights to the baseline runner or the animation:

```bash
python -m experiments.baseline --weights W_sep W_ali W_coh W_goal W_obs --tag cmaes_seed0
```

## 6. Python API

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

## 7. Measured Exp1 runs

*Pending: one 300-evaluation run per method (seed 0) on `exp1_train`, with
validation on `val_id`, is being measured and will be added here.*

## 8. Tests

```bash
python -m pytest tests/optimizer
```

The suite takes about 20 s. The swarm tests build a 4-map, 8-agent split in a
temporary folder, so they don't need `data/`.

| File | Covers |
|---|---|
| `test_problem_budget.py` | Analytic minima, unit-cube mapping, budget validation, evaluation and rollout counting, refusing over-budget / out-of-box / wrong-dimension batches, time budgets, warm-up excluded from wall-clock, timers, result save/load |
| `test_random_search_cmaes.py` | Exact budgets, bounds, seeding (including seed 0), population sizes 8/7/13, convergence on the 5-D sphere (< 0.05 in 300 evaluations, 3 seeds), boundary optima, start points, restarts on a flat function, time budgets |
| `test_bayesopt.py` | EI properties and a Monte Carlo check, Sobol initial design, BO beats random search at 30 evaluations (sphere and Rosenbrock, 3 seeds each), no duplicate points, seeding, learned noise on a discontinuous function, log transform, small budgets, 3-D |
| `test_swarm_problem_cli.py` | Swarm problem dimensions and names (5-D, 3-D ablation, 25-D adaptive), objective equals the simulator's population loss, padding gives identical values, `-N`, CMA-ES on the swarm, `optimizer.run` for all three methods and the ablation mask |

## 9. Not in this phase

- **The Exp1 protocol runner** (Phase 4): RS / BO / CMA-ES × 5 seeds plus the
  3-D ablation, test-set evaluation on `test_id`, paired statistics, and
  Fig. 2 (best-so-far vs evaluations and vs wall-clock across seeds).
  `optimizer.run` is its building block.
- **Batch q-EI** (q = 8) for BO.
- **Gradient methods** (next phase): L-BFGS-B on the differentiable simulator,
  η-continuation, and CMA-ES state hand-over between continuation stages.
