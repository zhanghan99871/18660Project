# Optimizer Guide — Phase 2: the 25-D adaptive rule

This phase implements the two optimizers of **Exp2** (doc §6.3–6.5, §8.2) for
the context-adaptive controller:

- **CMA-ES** (derivative-free, population 13).
- **L-BFGS-B** on the differentiable simulator (`jax.value_and_grad` through
  the whole rollout).

Each runs on three simulator schedules: **hard** neighbors, **fixed soft**
neighbors (η = 0.05), and **η-continuation** (0.4 → 0.2 → 0.1 → 0.05). That is
the doc's 2×3 matrix:

| Optimizer | Hard | Fixed soft | Continuation |
|---|---|---|---|
| CMA-ES | A | B | C |
| L-BFGS-B | D | E | F |

Horizon continuation (T = 100 → 200 → 400) is available as a fourth schedule.
Runs share one wall-clock budget B_run. Their rules are compared by the
**hard-simulator validation loss at full horizon**, checked at preset intervals.

The phase-1 guide ([optimizer_phase1.md](optimizer_phase1.md)) covers the
shared infrastructure (`Problem`, `Budget`, `Tracker`) and the 5-D black-box
methods; this guide covers only what phase 2 adds. Build the datasets first:

```bash
python -m experiments.build_datasets
```

Contents:
1. Layout
2. The 25-D adaptive rule
3. Infrastructure added in this phase
4. Methods
5. Simulator schedules and continuation
6. Command line
7. Evaluating and comparing runs
8. Python API
9. Gradient diagnostics
10. Measured runs
11. Tests
12. Not in this phase

---

## 1. Layout

```text
optimizer/
  lbfgsb.py          lbfgsb(problem, budget, ...), lbfgsb_stage(tracker, x0, stop, ...)
  cmaes.py           CMAES runner (resumable across stages) + the phase-1 cmaes() function
  continuation.py    Stage, make_schedule(name), optimize_schedule(method, make_problem, stages, budget, ...)
  run_adaptive.py    command line: one Exp2 run (method x schedule x start point)
  budget.py          Tracker gains gradients, a pausable clock, stages and checkpoints
  problem.py         Problem gains f_and_grad / warmup_grad
  swarm_problem.py   the swarm objective now also provides its gradient; l2_reg overrides lambda_R
  eval.py            also evaluates and animates the selected rule of a phase-2 run (section 7)
  compare.py         also compares phase-2 cells (--phase 2, section 7)
tests/optimizer/phase2/
```

## 2. The 25-D adaptive rule

The controller (user guide §4.2) computes each agent's behavior weights from
its local features z = [ρ, o, γ, κ]:

    w_i = w_max · sigmoid(A (z_i − μ_z) + b),   A ∈ R^{5×4}, b ∈ R^5

- **Parameter order:** θ = [A row by row (separation, alignment, cohesion,
  goal, obstacle; each over ρ, o, γ, κ), then b]. The names are in
  `optimizer.swarm_problem.parameter_names(ControllerSpec("adaptive"))`, e.g.
  `A_separation_rho`, …, `b_obstacle`.
- **Search box:** [−4, 4]^25 for every method.
- **Regularization:** the training objective adds λ_R‖A‖², which pulls the
  context matrix towards 0, i.e. towards the fixed rule; b is not penalized.
  λ_R is set per run (`--l2-reg`). The default is **3·10⁻³ for CMA-ES**
  (`CMAES_L2_REG` in `optimizer/run_adaptive.py`, three times the config
  value, chosen on `val_id` in section 10.1) and the config value 10⁻³ for
  L-BFGS-B (`configs/base.yaml`). Validation always uses the unregularized
  task loss.
- **Feature centering:** μ_z is frozen in `configs/frozen.yaml` (`mu_z_fi`;
  `mu_z_pi` when p < 1), so b reads as "the weights in a typical
  environment".
- **Warm start:** with A = 0 the adaptive rule *is* the fixed rule with logits
  b. So every Exp2 run starts from θ₀ = (0, b_F*), the best Exp1 fixed rule,
  and can only add context dependence. Its validation loss is the reference
  every run must beat.
- **Time-25 control:** `--controller time` replaces z by the time basis
  ω(t) = [t/T, (t/T)², sin 2πt/T, cos 2πt/T]. Same 25 parameters, no local
  sensing (H2's capacity control).

## 3. Infrastructure added in this phase

| Addition | What it does |
|---|---|
| `Problem.f_and_grad` | value and gradient at one point. The swarm problem uses `rollout.loss_and_grad`: reverse-mode AD through the whole `lax.scan` rollout, float64, `jax.checkpoint` on each step |
| `Tracker.evaluate_with_grad` | one evaluation and one gradient call; L-BFGS-B's line-search trials all count |
| `Tracker.paused()` | the clock stops; used for compilation at stage switches and for validation checkpoints |
| `Tracker.new_stage(problem)` | switches the objective mid-run (continuation). The best point is tracked **per stage**, because stage objectives are not comparable; the history gets a `stage` column and its `best_f` restarts at each stage |
| `Tracker.set_checkpoints(fn, every)` | records `fn(best x)` every `every` seconds (time budgets) or evaluations, plus at the start and the end; the checkpoint with the lowest value is `info["selected"]`. `run_adaptive` passes the hard validation **task loss without regularization**, so runs with different λ_R are selected on the same scale |
| `swarm_problem(..., l2_reg=...)` | overrides λ_R for one problem; `l2_reg=0.0` gives the pure task loss |
| `swarm_problem(..., loss_weights={...})` | overrides task-loss weights by name (`goal`, `time`, `collision`, `obstacle`, `boundary`, `energy`) for one problem; `override_sim(sim, l2_reg, loss_weights)` does the same to a `SimParams` |
| Warm-up cache | a stage that rebuilds the objective with the same simulator spec and data shapes (e.g. only η changes) needs no warm-up call, so stage switches cost nothing |

Accounting reported per run:

| Quantity | Meaning |
|---|---|
| `n_evals` | objective evaluations (CMA-ES candidates; L-BFGS-B value+gradient calls) |
| `n_grad_calls` | gradient calls (L-BFGS-B only) |
| `n_rollouts` | evaluations × M forward rollouts (a gradient call also runs the backward pass, about 2.9× a forward evaluation; see `c_grad` in the user guide §9) |
| `elapsed_s` | wall-clock spent optimizing: compilation, stage-switch compilation and checkpoints excluded |
| `compile_s`, `stage_switch_seconds`, `checkpoint_seconds` | the excluded parts, reported separately (§6.5: "单列其评价成本") |

## 4. Methods

### 4.1 CMA-ES

The phase-1 implementation (`cma` package, BoundTransform, seeded,
restart on early stop), now also as a resumable runner, `CMAES`:

| Setting | Value |
|---|---|
| Population | 4 + ⌊3 ln 25⌋ = 13; one generation is 13 × M rollouts in one compiled call |
| Start | θ₀ (`run_adaptive` passes the warm start) |
| Step size σ₀ | 1.0 (`--sigma0`) |
| Regularization | λ_R = 3·10⁻³ by default (`CMAES_L2_REG`, three times the config's 10⁻³; section 10.1), `--l2-reg` to change |
| Stage switches | `cma_inherit="full"` (default): mean, step size, covariance and evolution paths carry over, and only the objective changes. `"mean"`: keep the mean, restart with σ₀/2 (the doc's sensitivity check) |
| Stage boundaries | at whole generations; only the final stage evaluates a partial generation |

### 4.2 L-BFGS-B

`lbfgsb(problem, budget, seed, x0="center", maxcor=10, ftol=2.2e-9, gtol=1e-5, restarts=False, restart_scale=0.5)`,
and `lbfgsb_stage(...)` for use inside schedules.

| Setting | Value |
|---|---|
| Solver | `scipy.optimize.minimize(method="L-BFGS-B", jac=True)` with the [−4, 4] box |
| Gradient | `rollout.loss_and_grad` in float64 (float32 noise breaks the Wolfe line search, §6.4) |
| Hard simulator | the AD gradient of the piecewise-smooth model; neighbor-mask jumps contribute nothing (doc cell D) |
| Budget stop | SciPy has no time limit: the objective wrapper raises a stop signal when the budget or the stage's share runs out, and the best evaluated point is kept |
| Termination | SciPy's message is recorded per stage: `CONVERGENCE: ...`, `ABNORMAL: ...` (line search failed), or `budget exhausted` |
| Early convergence | by default the run (or stage) ends and the remaining budget is reported as unused (`budget_left`, `seconds_left`). `restarts=True` (`--restarts`) instead restarts from the best point plus N(0, 0.5²) until the budget is spent |
| Stage switches | re-invoked per stage from the previous stage's best point; curvature memory resets |

## 5. Simulator schedules and continuation

`make_schedule(name, sim)` returns the stages, with η values from
`configs/base.yaml`:

| Schedule | Stages (η, horizon, share) | Matrix column |
|---|---|---|
| `hard` | (hard, full, 1) | A, D |
| `fixed_soft` | (0.05, full, 1) | B, E |
| `continuation` | (0.4, full, ¼) → (0.2, ¼) → (0.1, ¼) → (0.05, ¼) | C, F |
| `horizon` | (0.05, 100, ⅓) → (0.05, 200, ⅓) → (0.05, full, ⅓) | optional |

Stage horizons never exceed the full horizon (with `--horizon 150`, the stages
are 100, 150, 150). The Time-25 basis ω(t) = [t/T, (t/T)², sin 2πt/T, cos 2πt/T]
always uses the full T, in every stage and at evaluation (also at 2T or
another swarm size), so the time weights mean the same throughout; with the
stage's own T, the short stages would compress a whole sin/cos period into
100 steps.

`optimize_schedule(method, make_problem, stages, budget, seed, x0, checkpoint, checkpoint_every, cma_options, cma_inherit, lbfgsb_options)`
runs one method through the stages on one shared budget:

- **Cumulative stage limits.** Stage k ends once the run has used shares
  1…k of the total (seconds for time budgets, evaluations otherwise), so
  budget an early stage leaves unused carries forward.
- **One stage = one objective.** Stage training losses are not comparable
  across η. The doc's fair comparison is the hard validation loss at full
  horizon, which `checkpoint` provides at fixed fractions of the budget.
- **Selection.** The start point is checkpoint 0. The checkpoint with the
  lowest validation loss is the *selected* rule, so a run that never improves
  on its warm start selects the warm start. The checkpoint value is the hard
  validation **task loss without λ_R‖A‖²**. Including the penalty would bias
  selection against rules with context dependence (λ_R‖A‖² = 0.075 at
  ‖A‖ = 5 and λ_R = 3·10⁻³, more than a typical improvement) and make runs
  with different λ_R incomparable.
- **Final scoring** is always on the hard simulator at full horizon.

## 6. Command line

```bash
python -m optimizer.run_adaptive --method cmaes --sim hard --seconds 900
```

```bash
python -m optimizer.run_adaptive --method lbfgsb --sim continuation --seconds 900
```

```bash
python -m optimizer.run_adaptive --method cmaes --sim continuation --start 2 --seed 1
```

```bash
python -m optimizer.run_adaptive --method cmaes --sim hard --controller time
```

The whole matrix for one start point and seed:

```bash
for cell in "cmaes hard" "lbfgsb hard" "lbfgsb fixed_soft" "lbfgsb continuation" "cmaes fixed_soft" "cmaes continuation"; do set -- $cell; python -m optimizer.run_adaptive --method $1 --sim $2 --seconds 900; done
```

The defaults are Exp2: Adaptive-25, `exp2_train` (M = 32), B_run = 900 s,
start 1, seed 0, checkpoints every 10% of the budget on `val_id`.

**Start points** (§8.2: run i uses start i and seed i):

| `--start` | θ₀ |
|---|---|
| 1 | (A = 0, b_F*): exactly the Exp1 fixed rule |
| 2, 3 | start 1 plus a fixed N(0, 0.5²) perturbation (`--start-scale`), clipped to the box. It depends only on the start index, so every method and schedule gets the same start |

**b_F*** comes from `--init`:
- `auto` (default): the latest phase-1 CMA-ES run that used all five
  behaviors, else the hand-tuned rule (the run reports which).
- `phase1`: as `auto`, but fails if there is no such run.
- `hand`: the hand-tuned rule from `configs/frozen.yaml`.
- A phase-1 run folder.

| Option | Meaning (default) |
|---|---|
| `--method cmaes\|lbfgsb` | Optimizer (cmaes) |
| `--sim hard\|fixed_soft\|continuation\|horizon` | Simulator schedule (hard) |
| `--controller adaptive\|time` | Adaptive-25 or the Time-25 control (adaptive) |
| `--seconds` | Wall-clock budget B_run, compile and checkpoints excluded (900) |
| `--evals`, `--no-time-limit` | Evaluation budget, alone or in addition to the time limit |
| `--seed`, `--start`, `--start-scale`, `--init` | Seed (0), start point (1), perturbation scale (0.5), b_F* source (auto) |
| `--split` | Training split (`exp2_train`) |
| `--validate`, `--checkpoint-every` | Checkpoint / final validation split (`val_id`, or `none`) and interval as a fraction of the budget (0.1) |
| `--l2-reg` | λ_R on ‖A‖² in the training loss (CMA-ES: 3·10⁻³, `CMAES_L2_REG`; L-BFGS-B: the config's 10⁻³). Pass the same value to both methods for a matrix with identical objectives |
| `--safety-weight` | sets the collision, obstacle and boundary weights (λ_c = λ_o = λ_b; config 100, 10 before section 10.3) of this run's training loss and validation checkpoints. The metrics in `validation.json` (task loss included) keep the config weights, so they stay comparable across runs (section 10.3) |
| `--sigma0`, `--popsize`, `--cma-inherit` | CMA-ES: σ₀ (1.0), population (13), stage hand-over (full) |
| `--maxcor`, `--restarts`, `--restart-scale` | L-BFGS-B: memory (10), restart on early termination (off), restart noise (0.5) |
| `-N`, `--size-setting`, `--p` | Swarm size, domain rule, informed fraction (split's own, 1.0); `--p 0.2` is the Exp2-PI setting. `--init auto` takes the newest full-mask phase-1 CMA-ES run trained with the same p and the same safety weight (for p = 1, preferably on `exp1_train`); without one it falls back to the hand-tuned rule and says so |
| `--horizon` | Override the full horizon (quick looks only) |
| `--tag`, `--data-dir`, `--data-config`, `--results-root` | Output naming and locations |

Output goes to
`results/optimizer_phase2/<method>_<sim>[_time]/<timestamp>_seed<S>_start<i>[_tag]/`:

| File | Contents |
|---|---|
| `result.json` | `x_best` (best point of the final stage), `info.selected_theta` (best validation checkpoint), evaluations, gradient calls, rollouts, `elapsed_s`, `compile_s`; in `info`: stages, schedule with L-BFGS-B messages or CMA-ES σ per stage, checkpoints (time, evaluations, stage, value, θ), start point and its source, parameter names, `l2_reg`, `loss_weights` (the run's task-loss weights) and `context_norm` (‖A‖ of the selected rule) |
| `history.npz` | `x` (evals × 25), `f` (stage objective), `best_f` (per stage), `time`, `stage` |
| `convergence.png` | left: the stage objective vs wall-clock, with stage boundaries; right: hard validation loss at the checkpoints, with the start value dashed and the selected checkpoint circled |
| `validation.json` | `summarize` metrics (user guide §5) of the selected rule, the start rule and the hand-tuned rule on `--validate`, plus the selected rule's bias weights |
| `config.yaml`, `meta.json` | exact options, git commit, versions |

To watch or compare the results, use `optimizer.eval` and `optimizer.compare`
(next section).

## 7. Evaluating and comparing runs

The phase-1 commands also read phase-2 runs. A phase-2 run is named by its
**cell**: `<method>_<schedule>`, plus `_time` for Time-25. For example
`cmaes_hard`, `lbfgsb_continuation` or `cmaes_hard_time`, which is also the
folder name under `results/optimizer_phase2/`.

"The latest run of a cell" means the newest run in the standard Exp2 setting:
trained fully informed (p = 1) with the config's safety weight. Partially
informed runs and safety-weight sweep runs are skipped unless you ask for
them with `--train-p`, `--safety-weight` (a value or `any`) or their
`--run-tag` (as in phase 1).

**Animate and evaluate the selected rule of the latest run of a cell:**

```bash
python -m optimizer.eval --method cmaes_continuation --hand-tuned
```

```bash
python -m optimizer.eval --method lbfgsb_hard --rule final --splits test_id,test_ood --pick worst
```

- **Which rule.** `--rule selected` (default) evaluates the best validation
  checkpoint (`info.selected_theta`); `--rule final` evaluates the final
  stage's best (`x_best`).
- **Controller.** Adaptive or Time-25, with the frozen μ_z of the run's
  training data (`mu_z_pi` when the run was trained with p < 1), whatever
  `--p` it is evaluated at. The data, N, horizon and validation split come
  from the run, as in phase 1. `--gamma-missing 1` sets the goal-distance
  feature of uninformed agents to 1 instead of 0 (the FI→PI transfer check;
  [partially informed guide](partially_informed.md)).
- **Output.** Same folder layout as phase 1 (`<run>/eval/<timestamp>/`).
  `summary.json` additionally records `phase: 2`, the rule kind, the full θ,
  the context norm ‖A‖ and the bias weights (the "typical environment"
  weights).
- **Shared code.** Evaluation and animation go through
  `experiments.baseline.run_rule`, which now takes `mu_z`.

**Compare the latest run of every cell:**

```bash
python -m optimizer.compare --phase 2
```

```bash
python -m optimizer.compare --phase 2 --eval-split test_id
```

```bash
python -m optimizer.compare --methods cmaes_hard,cmaes_continuation,lbfgsb_continuation --seed 0
```

```bash
python -m optimizer.compare --runs results/optimizer_phase2/cmaes_hard/*_start0* results/optimizer_phase2/cmaes_hard/*_start1*
```

`--phase 2` makes the six base cells the default list. `--methods` accepts any
mix of phase-1 methods and phase-2 cells; missing cells are skipped with a
note. Phase-2 rows report the quantities that are comparable across
schedules:

| Column | Definition |
|---|---|
| Evals, Grad calls, Wall-clock s, Compile s | from `result.json` (wall-clock excludes compilation, stage switches and checkpoints) |
| λ_R, λ_safety, ‖A‖ | the run's regularization, its safety weight (λ_c = λ_o = λ_b) and the context norm of its selected rule |
| Val loss start / selected | hard validation task loss of the warm start and of the selected rule (`info.checkpoints`, `info.selected`), under the run's own loss weights |
| Seconds to beat start | first checkpoint below the start's validation loss; "never" if none |
| Success & coll.-free, Success, Coll.-free, Agent / Obstacle contacts per episode, Arrival, Task loss, Min clearance, Completion s | the selected rule's metrics, from `validation.json` (`selected`) or evaluated now on `--eval-split`; the task loss always uses the config weights |
| `warm_start` row | the same metrics for the start rule (A = 0) |
| `hand_tuned` row | the same metrics for the hand-tuned fixed rule |

Stage training losses are deliberately left out: different schedules optimize
different objectives. The fairness check compares the training split,
controller, N, horizon, budget (`seconds`, `evals`), validation split, start
point, warm-start source, the effective λ_R and the safety weight. A matrix run with the default
λ_R values therefore reports an `l2_reg` mismatch between CMA-ES and L-BFGS-B
cells. That is intended: the objectives differ unless you pass the same
`--l2-reg`.

Instead of the phase-1 `convergence.png`, the folder holds `checkpoints.png`:
the hard validation loss at each checkpoint over wall-clock, one line per cell.
Color shows the schedule, the line style the method (solid CMA-ES, dashed
L-BFGS-B), and circles mark the selected rules. When several runs of one cell
are compared (`--runs`, e.g. the three start points), color shows the run
instead, and each run is labeled by its folder name after the timestamp, e.g.
`cmaes_hard [seed0_start2]`. A mixed phase-1 / phase-2
comparison writes both plots.

## 8. Python API

```python
from swarm.config import configure_jax, load_frozen, load_sim_params
configure_jax("float64")

import numpy as np
from optimizer import Budget, lbfgsb, make_schedule, optimize_schedule
from optimizer.swarm_problem import swarm_problem
from swarm.controllers import ControllerSpec, warm_start

sim = load_sim_params()
adaptive = ControllerSpec("adaptive")
x0 = np.asarray(warm_start(load_frozen()["b_hand"], adaptive))       # (A = 0, b)

# the objective of one stage, with its gradient
problem = swarm_problem("exp2_train", adaptive, hard=False, eta=0.05)
f, g = problem.f_and_grad(x0)                                         # value and 25-D gradient

# L-BFGS-B on one fixed objective
r = lbfgsb(problem, Budget(max_seconds=120), x0=x0)
r.info["messages"], r.n_grad_calls

# a whole schedule, with hard validation checkpoints
validation = swarm_problem("val_id", adaptive, hard=True)
make = lambda st: swarm_problem("exp2_train", adaptive, sim, hard=st.hard, eta=st.eta or 0.0,
                                horizon=st.horizon)
run = optimize_schedule("cmaes", make, make_schedule("continuation", sim), Budget(max_seconds=300),
                        x0=x0, checkpoint=validation.f, checkpoint_every=0.1)
run.info["selected"]["value"], run.info["checkpoints"][0]["value"]   # selected vs start
```

## 9. Gradient diagnostics

The doc warns (§6.4) that gradients of long multi-agent rollouts can be
chaotic, with norms and cross-episode variance growing exponentially with the
horizon. On this simulator that is exactly what happens. Per-episode gradient
norms at the warm start (32 episodes of `exp2_train`):

| | T = 50 | T = 100 | T = 200 | T = 400 (full) |
|---|---|---|---|---|
| η = 0.4: median | 0.23 | 0.28 | 0.23 | 0.19 |
| η = 0.4: largest | 0.56 | 17 | 1.1×10⁶ | 1.4×10¹² |
| η = 0.05: median | 0.23 | 0.77 | 7.3 | 1.8×10³ |
| η = 0.05: largest | 6.1 | 177 | 7.4×10⁴ | 1.4×10¹⁵ |

- **A few episodes dominate.** The batch gradient is their mean, so at full
  horizon a handful of chaotic episodes set its direction and size.
- **Smoothing tames the typical episode, not the worst.** η = 0.4 keeps the
  median flat; η = 0.05 does not.
- **The gradient is still exact.** It matches central differences on short
  horizons in both modes (`tests/optimizer/phase2/test_adaptive_problem.py`).
  The problem is the landscape, not the code.
- **Consequence for L-BFGS-B.** Its line search often ends with
  `ABNORMAL: ...` after a few dozen calls at full horizon. That is why the doc
  keeps CMA-ES as the fallback and offers horizon continuation (`--sim horizon`).

**The hard loss itself is sensitive at rounding level.** The same θ (a
CMA-ES rule with ‖A‖ = 3.8) on the 32 `val_id` episodes gives three different
mean hard losses, depending only on how XLA batches the computation:

| Code path | Mean hard loss |
|---|---|
| Population call, as in the checkpoints (`swarm_problem(...).f`) | 0.182165 |
| Single rule (`rollout.batch_terms`) | 0.181976 |
| Metrics, as in `validation.json` and `optimizer.eval` (`metrics.evaluate`) | 0.182128 |

- **What changes.** 19 of the 32 episodes end differently, by up to 0.0056
  per episode. `jax.checkpoint` (remat) makes no difference.
- **Why.** The context term A(z − μ_z) is computed in a different order on
  each path, so it differs in the last bits. The discontinuous hard simulator
  amplifies that over 400 steps, the same mechanism as the exploding
  gradients above.
- **The warm start agrees exactly** on all three paths, because A = 0 makes
  the context term exactly zero.
- **In practice.** A checkpoint value and the selected rule's `validation.json`
  task loss can differ by about 2·10⁻⁴. Both are correct, and every path is
  deterministic, so a value always reproduces on the same path.

To reproduce, evaluate `jax.grad` of `rollout.episode_terms(...).total` per
episode with `jax.vmap` at several horizons (`SimSpec(..., horizon=T)`). The
full landscape study (1-D slices, gradient variance vs T) is the Exp2
diagnostic of Phase 4.

## 10. Measured runs

These are demonstration runs, much shorter than a real B_run: 180 s each,
seed 0, start 1 (warm start from the phase-1 CMA-ES rule), on the 4-core
development container. Unless a table says otherwise they used the safety
weights of that time, λ_c = λ_o = λ_b = 10; the default is now 100 (section
10.3). The warm start (A = 0) scores 0.189 hard validation
loss on `val_id` and 0.191 hard task loss on `test_id`.

> **Correction to the first version of this section.** The first matrix
> scored its validation checkpoints with the training regularizer included
> (task loss + λ_R‖A‖²). With ‖A‖ = 4–7 and λ_R = 10⁻³ the penalty adds
> 0.016–0.05, about as much as the improvement. So every CMA-ES checkpoint
> looked worse than the start, and the section concluded that CMA-ES overfit.
> Re-scored on the task loss alone, the same checkpoints of the CMA-ES hard and
> continuation cells beat the start (0.186 and 0.184 vs 0.189). Checkpoints now
> score the pure task loss (section 3), and the runs below use the corrected
> code.

### 10.1 Choosing λ_R for CMA-ES

The CMA-ES hard cell with four values of λ_R. λ_R was chosen on `val_id`;
the `test_id` columns (100 episodes) are a sanity check only and played no
part in the choice.

```bash
for lam in 0.001 0.003 0.01 0.03; do python -m optimizer.run_adaptive --method cmaes --sim hard --seconds 180 --l2-reg $lam --tag l2sweep_$lam; done
```

```bash
python -m optimizer.eval --run results/optimizer_phase2/cmaes_hard/<run> --splits test_id --no-animate
```

| λ_R | Evals (generations) | ‖A‖ selected | `val_id` loss: selected (when) | `val_id` succ. & coll.-free | `test_id` task loss | `test_id` succ. & coll.-free |
|---|---|---|---|---|---|---|
| — (warm start) | — | 0 | 0.1892 | 0.41 | 0.1906 | 0.40 |
| 10⁻³ (config) | 299 (23) | 6.41 | 0.1843 (180 s) | 0.34 | **0.1659** | 0.36 |
| **3·10⁻³ (default)** | 312 (24) | 3.79 | **0.1822** (90 s) | 0.44 | 0.1673 | **0.45** |
| 10⁻² | 338 (26) | 0 | 0.1892 (start) | 0.41 | 0.1906 | 0.40 |
| 3·10⁻² | 338 (26) | 1.79 | 0.1890 (108 s) | 0.41 | 0.1810 | 0.41 |

- **3·10⁻³ has the lowest validation loss**, so it is the CMA-ES default
  (`CMAES_L2_REG`). It keeps ‖A‖ at about 4 instead of 6.
- **10⁻² and above is too strong for this budget.** At ‖A‖ = 3 the penalty is
  0.09 or more, about a third of the training loss (0.26–0.31), so CMA-ES
  mostly shrinks A. At 10⁻² no checkpoint beat the start; at 3·10⁻² the best
  barely did.
- **There is no overfitting of the task loss.** On `test_id` every selected
  rule that moved off the start beats the warm start (0.191). The weakest
  regularization has the best test task loss (0.166) despite ‖A‖ = 6.4.
- **Stronger λ_R trades a little task loss for safety.** 3·10⁻³ keeps most of
  the task-loss gain (0.167) and raises success-and-collision-free from 0.36
  to 0.45 (warm start 0.40).
- **How sure is this?** One seed and 3 minutes per value. On 100 test
  episodes the standard error of a rate near 0.4 is about 0.05, so the safety
  difference is suggestive, not established. The validation loss also jumps
  by 0.01–0.04 between neighboring checkpoints, so the selected (lowest)
  checkpoint is optimistic. Exp2 should repeat this over its three start
  points at the real B_run.

### 10.2 The 2×3 matrix

All six cells with the default λ_R (CMA-ES 3·10⁻³, L-BFGS-B 10⁻³), then the
comparison with a fresh `test_id` evaluation:

```bash
for cell in "cmaes hard" "cmaes fixed_soft" "cmaes continuation" "lbfgsb hard" "lbfgsb fixed_soft" "lbfgsb continuation"; do set -- $cell; python -m optimizer.run_adaptive --method $1 --sim $2 --seconds 180 --tag matrix180; done
```

```bash
python -m optimizer.compare --phase 2 --run-tag matrix180 --eval-split test_id
```

"Hard train" is the hard training task loss (no λ_R) of the final stage's
best rule, re-evaluated so that the six cells are comparable. Validation is
the selected checkpoint on `val_id`; the test columns are from the
comparison (100 `test_id` episodes).

| Cell | Evals (gradient calls) | Wall-clock | Hard train: start → final best | ‖A‖ selected | `val_id` loss: selected (when) | `test_id` task loss | `test_id` succ. & coll.-free | L-BFGS-B termination per stage |
|---|---|---|---|---|---|---|---|---|
| A: CMA-ES, hard | 325 (25 gen.) | 182 s | 0.315 → 0.231 | 3.79 | 0.1822 (90 s) | 0.1673 | **0.45** | — |
| B: CMA-ES, fixed soft | 299 (23 gen.) | 187 s | 0.315 → **0.209** | 3.74 | 0.1853 (162 s) | **0.1616** | 0.39 | — |
| C: CMA-ES, continuation | 286 (22 gen.) | 188 s | 0.315 → 0.213 | 4.31 | **0.1801** (180 s, η = 0.05) | 0.1654 | 0.41 | — |
| D: L-BFGS-B, hard | 21 (21) | 45 s | 0.315 → 0.273 | 0 | 0.1892 (start) | 0.1906 | 0.40 | ABNORMAL |
| E: L-BFGS-B, fixed soft | 3 (3) | 7 s | 0.315 → 0.315 | 0 | 0.1892 (start) | 0.1906 | 0.40 | CONVERGENCE after 3 calls |
| F: L-BFGS-B, continuation | 83 (83) | 181 s | 0.315 → 0.315 | 0.0002 | 0.1887 (90 s, η = 0.1) | 0.1902 | 0.40 | CONVERGENCE, ABNORMAL, ABNORMAL, budget |
| Warm start (A = 0) | — | — | 0.315 | 0 | 0.1892 | 0.1906 | 0.40 | — |
| Hand-tuned fixed rule | — | — | — | — | 0.2203 | 0.2066 | 0.43 | — |

What this demonstration shows (one seed, one start, 3 minutes per cell; Exp2
needs the real B_run × 3 starts):

- **CMA-ES improves on the warm start in every schedule.** The hard training
  loss falls by 27–34%, the validation loss by 2–5%, and the `test_id` task
  loss by 12–15% (0.191 → 0.162–0.167). Continuation has the best validation
  loss and fixed soft the best test task loss. The differences between the
  three CMA-ES schedules are within the noise described in section 10.1.
- **Task loss and safety disagree.** Every CMA-ES rule beats the hand-tuned
  rule on test task loss (0.207), but not clearly on success-and-collision-free
  (0.39–0.45 vs 0.43). Failures are mostly collisions: success is 0.88–0.89,
  collision-free only 0.39–0.46. The task loss weighs a collision less than
  the binary metric does.
- **L-BFGS-B is limited by the exploding gradients (section 9).**
  - Hard: the line search aborts after 21 calls, leaving 136 s unused. The
    training loss falls 13% (‖A‖ = 2.0), but the validation loss rises to
    0.231, so the start is selected. The gradient step fits the 32 training
    episodes in a way that does not transfer; CMA-ES's steps do.
  - Fixed soft (η = 0.05): the full-horizon gradient is about 10¹², and SciPy
    reports convergence after 3 calls without moving.
  - Continuation: ‖A‖ stays at 2·10⁻⁴. The selected checkpoint (0.1887) is
    only about 2.5 times the rounding noise of section 9 below the start, so
    the rule is effectively the warm start (test 0.1902 vs 0.1906).
  `--restarts` would spend the unused budget, but restarts don't fix the
  gradient.
- **Throughput.** CMA-ES evaluates 1.5–1.8 rules/s (a 13 × 32-rollout
  generation takes about 6.5 s). L-BFGS-B makes about 0.46 gradient calls/s
  (about 2.2 s each). A CMA-ES run can overrun its budget by up to one
  generation (here up to 8 s), because time is checked between generations.
- **Stage switches cost nothing** (0.0 s, thanks to the warm-up cache).
  Checkpoints cost about 0.85 s each and are excluded from the budget.

The run folders are under `results/optimizer_phase2/<cell>/*_matrix180/`, and
the comparison (table and `checkpoints.png`) under
`results/optimizer/compare/*_matrix180_test/`. The CMA-ES curves in
`checkpoints.png` show how noisy the validation loss is along a run: they rise
above the start in the first minute, then come back below it.

### 10.3 Collisions and the safety weight

Success is 0.86–0.89 for every rule above, but collision-free only
0.39–0.46: collisions decide success-and-collision-free. A diagnosis of the
hand-tuned, warm-start and CMA-ES rules on `test_id` (100 episodes, every
contact logged):

- **Collisions happen only around obstacles.** Open maps are collision-free
  for every rule. Collision-free is 0–0.20 on single-obstacle maps, 0–0.08 at
  bottlenecks and 0.40–0.64 among random obstacles. There are no wall
  contacts, none in the first 20 steps and at most 4% in the goal disk.
- **Agent–agent contacts are squeezes, not crashes.** 88–99% happen within
  0.5 m of an obstacle, in a crowd of 18–23 neighbors within 1 m. They close
  at 0.4–0.6 m/s (median), last about 5 steps and overlap by 1.5–2.5 cm.
- **The obstacle weight is at its cap** (3.9 of 4) at contact; separation is
  0.75–1.5.
- **The default loss prices collisions low.** The time term is 73–83% of the
  task loss; all safety terms together are 10–21%.

A scan of fixed rules (obstacle weight 3.99, alignment 1.85, cohesion 0.08)
shows that the weights can avoid most collisions at a cost in time, and that
the default task loss prefers the colliding rule:

| Goal weight | Separation weight | `test_id` succ. & coll.-free | Contacts per episode (agent / obstacle) | Completion | Task loss (config weights) |
|---|---|---|---|---|---|
| 1.17 (warm start) | 1.15 | 0.40 | 2.02 / 1.13 | 8.7 s | **0.190** |
| 1.17 | 3.99 | 0.41 | 0.17 / 3.30 | 9.6 s | 0.339 |
| 0.4 | 3.0 | **0.74** | 0.08 / 0.39 | 14.2 s | 0.250 |

Raising separation alone moves the contacts into the obstacles; lowering the
goal drive removes them. By these numbers the task loss prefers the safe rule
only once the safety weights are about 25 or more (config at the time: 10).

**The sweep.** CMA-ES hard cell, 180 s, seed 0, start 1, λ_R = 3·10⁻³, with
λ_c = λ_o = λ_b ∈ {10 (the `matrix180` run of section 10.2), 30, 100, 300}.
Each run selects its checkpoint by its own task loss; the table compares them
on success-and-collision-free.

```bash
for lam in 30 100 300; do python -m optimizer.run_adaptive --method cmaes --sim hard --seconds 180 --safety-weight $lam --tag safety_$lam; done
```

```bash
python -m optimizer.compare --runs results/optimizer_phase2/cmaes_hard/*_matrix180 results/optimizer_phase2/cmaes_hard/*_safety_{30,100,300} --eval-split test_id
```

| Safety weight | ‖A‖ | `val_id` succ. & coll.-free | `test_id` succ. & coll.-free | Success | Coll.-free | Contacts per episode (agent / obstacle) | Completion | Task loss (config weights) |
|---|---|---|---|---|---|---|---|---|
| 10 (config) | 3.79 | 0.44 | 0.45 | 0.88 | 0.46 | 1.37 / 0.65 | 10.1 s | **0.167** |
| 30 | 3.35 | 0.63 | 0.55 | 0.86 | 0.55 | 1.94 / 0.19 | 10.4 s | 0.191 |
| 100 | 5.05 | 0.66 | **0.77** | 0.87 | **0.84** | 0.18 / 0.18 | 13.8 s | 0.208 |
| 300 | 4.74 | **0.69** | 0.75 | 0.88 | 0.79 | 0.23 / 0.23 | 10.3 s | 0.205 |
| Warm start | 0 | 0.41 | 0.40 | 0.86 | 0.40 | 1.88 / 1.27 | 8.8 s | 0.191 |
| Hand-tuned | — | 0.53 | 0.43 | 0.86 | 0.46 | 1.38 / 0.62 | 10.6 s | 0.207 |
| Best fixed rule of the scan | 0 | — | 0.74 | 0.85 | 0.83 | 0.08 / 0.39 | 14.2 s | 0.250 |

Collision-free / completion time per scenario on `test_id`
(`python -m optimizer.eval --run <run> --splits test_id --no-animate`):

| Safety weight | Open | Single obstacle | Random obstacles | Bottleneck (success) |
|---|---|---|---|---|
| 10 | 1.00 / 6.4 s | 0.20 / 9.9 s | 0.64 / 9.8 s | 0.00 / 14.3 s (0.60) |
| 30 | 1.00 / 6.8 s | 0.64 / 9.8 s | 0.56 / 10.3 s | 0.00 / 14.8 s (0.56) |
| 100 | 1.00 / 8.9 s | 0.92 / 15.6 s | 0.84 / 13.9 s | 0.60 / 16.6 s (0.56) |
| 300 | 1.00 / 7.1 s | 0.84 / 10.5 s | 0.80 / 9.6 s | 0.52 / 13.9 s (0.60) |

- **A safety weight of 100–300 removes most collisions without losing
  success.** Collision-free rises from 0.46 to 0.79–0.84 and contacts per
  episode fall from 2.0 to 0.36–0.46, while success stays at 0.87–0.88.
  Both runs match the best fixed rule of the scan (0.74), and bottlenecks go
  from 0.00 to 0.52–0.60 collision-free.
- **At 300 the rule stays fast.** Its completion time (10.3 s) is about the
  λ = 10 rule's (10.1 s), close to it in every scenario type, and 27% shorter
  than the best fixed rule's at the same safety (14.2 s). That is the context adaptation
  Exp2 is about: cautious near obstacles, fast in the open. The λ = 100 rule
  is slower everywhere, open maps included (8.9 vs 6.4 s); with one seed it
  is open whether 300 is reliably faster.
- **30 is not enough.** It removes most obstacle contacts (0.65 → 0.19), but
  agent contacts rise (1.37 → 1.94). Obstacle contacts last longer and go
  deeper, so they cost more per event and go first.
- **The task loss with config weights gets worse** (0.167 → 0.205–0.208, the
  hand-tuned level), because it barely values safety. With a higher safety
  weight, report success-and-collision-free and the contacts per episode, or
  the task loss under the run's own weights.
- **Still open.** Bottleneck success stays at 0.56–0.60 for every weight, and
  the smallest clearance is still −0.10 to −0.14 m, so a few deep contacts
  remain. The λ = 300 run improved at its last checkpoint, so a longer budget
  may help. This is one seed, one start and 3 minutes per run; on 100 test
  episodes the standard error of a rate near 0.75 is about 0.04.

After this sweep the config default was raised from 10 to 100
(`configs/base.yaml`: `loss.weights.collision`, `obstacle`, `boundary`). Every
run reported in this section used 10; `--safety-weight` sets another value per
run. Runs saved before `result.json` recorded `loss_weights` count as 10 in
`optimizer.compare`.

## 11. Tests

```bash
python -m pytest tests/optimizer/phase2
```

The suite takes about 70 s. The swarm tests build a 4-map, 8-agent split in a
temporary folder with T = 30, so they don't need `data/`.

| File | Covers |
|---|---|
| `test_tracker_phase2.py` | Gradient calls, bad gradient shapes, paused clock (nested, frozen while paused), stages (per-stage best, history `stage` and `best_f`, same-box rule, untimed stage-switch compile), checkpoints by evaluations and by time (paused, selected), the start point as a candidate, save/load with gradients and stages |
| `test_lbfgsb_continuation.py` | L-BFGS-B solves Rosenbrock exactly, box optima, exact evaluation budgets, time budgets, restarts, start options; the resumable CMA-ES runner; named schedules from the config; CMA-ES stages on whole generations with state carried over or mean-only; L-BFGS-B stages restarting from the previous best; time shares; checkpoints including the start; invalid settings |
| `test_adaptive_problem.py` | 25-D names (adaptive and Time-25), value and gradient equal the simulator's, **AD vs central differences** on the swarm objective (soft η = 0.4, 0.05 and hard), the warm start equals the fixed rule exactly, the warm-up cache |
| `test_run_adaptive.py` | `optimizer.run_adaptive` end to end: CMA-ES on hard (checkpoints at start / ½ / end, validation of selected / start / hand-tuned), L-BFGS-B with continuation (4 stages, messages), start points shared across cells, warm start from a phase-1 run (and refusing masked runs or a missing run), Time-25 |
| `test_regularization.py` | `l2_reg` changes only the penalty (value and gradient; b is not penalized), negative values refused; the per-method defaults (`CMAES_L2_REG` for CMA-ES, the config value for L-BFGS-B) and `--l2-reg`; validation checkpoints score the task loss without the penalty (start 2, where A ≠ 0) |
| `test_run_selection.py` | the latest run is the newest one in the standard setting (p = 1, full mask, config safety weight); `--mask`, `--train-p`, `--safety-weight`, `--train-split` and tags select others, legacy runs count as weight 10, the error names skipped runs; `--init auto` matches the safety weight; `optimizer.compare` scores each phase-1 run against the hand-tuned loss under its own training weights |
| `test_time_clock.py` | the Time-25 clock: `swarm_problem(clock_horizon=...)`, horizon continuation capped at the full T with one clock in every stage, and the training clock kept by `pi_evaluate` at 2T and by `optimizer.eval --horizon` |
| `test_safety_weight.py` | `override_sim` (named weights, unknown or negative ones refused); the weights enter the objective linearly and exactly; `--safety-weight` sets λ_c = λ_o = λ_b, checkpoints use the run's weights while `validation.json` keeps the config's; `optimizer.compare` reports the safety-weight mismatch and the contact columns |
| `test_eval_compare_phase2.py` | `optimizer.eval` on cells: finding the latest run of a cell, the selected and final rules, metrics equal to the run's `validation.json` (selected and hand-tuned), animation names, `--rule final`; `optimizer.compare --phase 2`: rows per cell plus `warm_start` and `hand_tuned`, start / selected validation values, the λ_R mismatch, `checkpoints.png`, a fresh `--eval-split` evaluation matching `validation.json`, phase-1 and phase-2 runs in one comparison, unknown cells refused |

## 12. Not in this phase

- **The Exp2 protocol runner** (Phase 4): the 2×3 matrix × 3 start points at a
  real B_run, Time-25 and the H3 single-map run with the winning protocol,
  test-set evaluation (T-ID / T-OOD / T-Scale), the landscape diagnostics
  figure, and the weight heatmaps (Fig. 7). `optimizer.run_adaptive` is its
  building block.
- **Exp2-PI** at full budget. `experiments/partially_informed.sh` runs it
  (phase 1, FI controls, phase 2 and the test sweep over p); see the
  [partially informed guide](partially_informed.md).
