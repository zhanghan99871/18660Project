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
7. Python API
8. Gradient diagnostics
9. Measured 2×3 matrix
10. Tests
11. Not in this phase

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
  swarm_problem.py   the swarm objective now also provides its gradient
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
- **Regularization:** the objective adds λ_R‖A‖² (λ_R = 10⁻³,
  `configs/base.yaml`).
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
| `Tracker.set_checkpoints(fn, every)` | records `fn(best x)` every `every` seconds (time budgets) or evaluations, plus at the start and the end; the checkpoint with the lowest value is `info["selected"]` |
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
  on its warm start selects the warm start.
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
| `--sigma0`, `--popsize`, `--cma-inherit` | CMA-ES: σ₀ (1.0), population (13), stage hand-over (full) |
| `--maxcor`, `--restarts`, `--restart-scale` | L-BFGS-B: memory (10), restart on early termination (off), restart noise (0.5) |
| `-N`, `--size-setting`, `--p` | Swarm size, domain rule, informed fraction (split's own, 1.0); `--p 0.2` is the Exp2-PI setting |
| `--horizon` | Override the full horizon (quick looks only) |
| `--tag`, `--data-dir`, `--data-config`, `--results-root` | Output naming and locations |

Output goes to
`results/optimizer_phase2/<method>_<sim>[_time]/<timestamp>_seed<S>_start<i>[_tag]/`:

| File | Contents |
|---|---|
| `result.json` | `x_best` (best point of the final stage), `info.selected_theta` (best validation checkpoint), evaluations, gradient calls, rollouts, `elapsed_s`, `compile_s`; in `info`: stages, schedule with L-BFGS-B messages or CMA-ES σ per stage, checkpoints (time, evaluations, stage, value, θ), start point and its source, parameter names |
| `history.npz` | `x` (evals × 25), `f` (stage objective), `best_f` (per stage), `time`, `stage` |
| `convergence.png` | left: the stage objective vs wall-clock, with stage boundaries; right: hard validation loss at the checkpoints, with the start value dashed and the selected checkpoint circled |
| `validation.json` | `summarize` metrics (user guide §5) of the selected rule, the start rule and the hand-tuned rule on `--validate`, plus the selected rule's bias weights |
| `config.yaml`, `meta.json` | exact options, git commit, versions |

The phase-1 commands `optimizer.eval` and `optimizer.compare` read fixed-rule
runs only (`results/optimizer/`); they don't cover these runs yet.

## 7. Python API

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

## 8. Gradient diagnostics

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

To reproduce, evaluate `jax.grad` of `rollout.episode_terms(...).total` per
episode with `jax.vmap` at several horizons (`SimSpec(..., horizon=T)`). The
full landscape study (1-D slices, gradient variance vs T) is the Exp2
diagnostic of Phase 4.

## 9. Measured 2×3 matrix

A demonstration run of all six cells, much shorter than a real B_run:
180 s each, seed 0, start 1 (warm start from the phase-1 CMA-ES rule), on the
4-core development container. The commands:

```bash
for cell in "cmaes hard" "lbfgsb hard" "lbfgsb fixed_soft" "lbfgsb continuation" "cmaes fixed_soft" "cmaes continuation"; do set -- $cell; python -m optimizer.run_adaptive --method $1 --sim $2 --seconds 180 --tag demo180; done
```

The warm start (A = 0) scores 0.315 hard training loss on `exp2_train` and
0.189 hard validation loss on `val_id`. "Hard train" below is the final
stage's best rule re-evaluated on the hard training objective, so the six
cells are comparable.

| Cell | Evals (gradient calls) | Wall-clock | Hard train: start → final best | Validation: best checkpoint after start | Selected | L-BFGS-B termination per stage |
|---|---|---|---|---|---|---|
| A: CMA-ES, hard | 312 (24 gen.) | 181 s | 0.315 → 0.253 | 0.218 | start | — |
| B: CMA-ES, fixed soft | 286 (22 gen.) | 186 s | 0.315 → 0.258 | 0.218 | start | — |
| C: CMA-ES, continuation | 312 (24 gen.) | 188 s | 0.315 → **0.244** | 0.202 | start | — |
| D: L-BFGS-B, hard | 21 (21) | 44 s | 0.315 → 0.277 | 0.235 | start | ABNORMAL |
| E: L-BFGS-B, fixed soft | 3 (3) | 7 s | 0.315 → 0.315 | 0.189 | start | CONVERGENCE after 3 calls |
| F: L-BFGS-B, continuation | 75 (75) | 180 s | 0.315 → 0.315 | **0.1865** | checkpoint at 36 s (η = 0.2) | CONVERGENCE, ABNORMAL, ABNORMAL, budget |

On `val_id`, cell F's selected rule matches the start on
success-and-collision-free (0.41) and lowers task loss from 0.189 to 0.187.
Every other cell selected the start rule.

What this demonstration shows (one seed, one start, 3 minutes per cell; Exp2
needs the real B_run × 3 starts):

- **CMA-ES optimizes the training objective but overfits.** Within 3 minutes
  it cuts the hard training loss by 18–23% in every schedule. Yet every
  validation checkpoint after the start is *worse* than the start (0.20–0.24
  vs 0.189), as the context matrix grows (‖A‖ = 4–7). Twenty-five parameters
  fit 32 training episodes too well. Checkpoint selection catches it and keeps
  the warm start. Worth deciding before the real Exp2 runs: a stronger λ_R on A
  (now 10⁻³), more training episodes, or a smaller σ₀ (now 1.0, the doc's
  from-scratch value) for a warm-started search.
- **L-BFGS-B is limited by the exploding gradients (section 8).**
  - Hard: the line search aborts after 21 calls, leaving 136 s unused.
  - Fixed soft (η = 0.05): the full-horizon gradient is about 10¹², and SciPy
    reports convergence after 3 calls without moving.
  - Continuation: the smooth η = 0.4 stage converges normally, and the only
    validation improvement in the matrix comes from the η = 0.2 stage. It is
    small (−1.4%).
  `--restarts` would spend the unused budget, but restarts don't fix the
  gradient.
- **Throughput.** CMA-ES evaluates about 1.7 rules/s (a 13 × 32-rollout
  generation takes about 6.5 s). L-BFGS-B makes about 0.4 gradient calls/s
  (about 2.4 s each). A CMA-ES run can overrun its budget by up to one
  generation (here up to 8 s), because time is checked between generations.
- **Stage switches cost nothing** (0.0 s, thanks to the warm-up cache).
  Checkpoints cost about 0.85 s each and are excluded from the budget.

The run folders are under `results/optimizer_phase2/<cell>/*_demo180/`; their
`convergence.png` shows the overfitting directly (training loss falling,
validation checkpoints rising above the start).

## 10. Tests

```bash
python -m pytest tests/optimizer/phase2
```

The suite takes about 20 s. The swarm tests build a 4-map, 8-agent split in a
temporary folder with T = 30, so they don't need `data/`.

| File | Covers |
|---|---|
| `test_tracker_phase2.py` | Gradient calls, bad gradient shapes, paused clock (nested, frozen while paused), stages (per-stage best, history `stage` and `best_f`, same-box rule, untimed stage-switch compile), checkpoints by evaluations and by time (paused, selected), the start point as a candidate, save/load with gradients and stages |
| `test_lbfgsb_continuation.py` | L-BFGS-B solves Rosenbrock exactly, box optima, exact evaluation budgets, time budgets, restarts, start options; the resumable CMA-ES runner; named schedules from the config; CMA-ES stages on whole generations with state carried over or mean-only; L-BFGS-B stages restarting from the previous best; time shares; checkpoints including the start; invalid settings |
| `test_adaptive_problem.py` | 25-D names (adaptive and Time-25), value and gradient equal the simulator's, **AD vs central differences** on the swarm objective (soft η = 0.4, 0.05 and hard), the warm start equals the fixed rule exactly, the warm-up cache |
| `test_run_adaptive.py` | `optimizer.run_adaptive` end to end: CMA-ES on hard (checkpoints at start / ½ / end, validation of selected / start / hand-tuned), L-BFGS-B with continuation (4 stages, messages), start points shared across cells, warm start from a phase-1 run (and refusing masked runs or a missing run), Time-25 |

## 11. Not in this phase

- **The Exp2 protocol runner** (Phase 4): the 2×3 matrix × 3 start points at a
  real B_run, Time-25 and the H3 single-map run with the winning protocol,
  test-set evaluation (T-ID / T-OOD / T-Scale), the landscape diagnostics
  figure, and the weight heatmaps (Fig. 7). `optimizer.run_adaptive` is its
  building block.
- **Phase-2 support in `optimizer.eval` / `optimizer.compare`** (animating and
  tabulating adaptive runs, which also needs μ_z passed through
  `experiments.baseline.run_rule`).
- **Exp2-PI** runs (`--p 0.2`) are supported by the command but not yet
  measured.
