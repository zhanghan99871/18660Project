"""Simulator schedules for Exp2 and the continuation driver (doc §6.5, §8.2).

A schedule is a list of stages, each with a simulator setting and a share of
the run's budget:

    hard          one stage, hard neighbor masks (the original objective)
    fixed_soft    one stage, soft neighbors at eta = 0.05 (the final smoothing target)
    continuation  eta = 0.4 -> 0.2 -> 0.1 -> 0.05, equal shares (eta-continuation)
    horizon       eta = 0.05 with T = 100 -> 200 -> full, equal shares (optional)

The eta values come from configs/base.yaml (smoothing.eta_schedule,
smoothing.fixed_soft_eta).

Stage switches (§8.2):
* CMA-ES keeps its full search state (mean, step size, covariance, paths);
  only the objective changes. cma_inherit="mean" instead keeps only the mean
  and restarts with sigma0 / 2 (the sensitivity check).
* L-BFGS-B is re-invoked per stage from the previous stage's best point, so its
  curvature memory resets.

Budgets are cumulative: stage k ends when the run has used
(share_1 + ... + share_k) of the total (time if the budget has a time limit,
evaluations otherwise), so time left over by an early stage carries forward.
Compilation at stage switches is not timed. The best point is tracked per
stage, because the stage objectives are not comparable. Pass `checkpoint`
(e.g. the hard validation loss at full horizon) to record comparable numbers at
preset intervals.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Callable

import numpy as np

from optimizer.budget import Budget, OptimizeResult, Tracker
from optimizer.cmaes import CMAES
from optimizer.lbfgsb import lbfgsb_stage
from optimizer.problem import Problem

METHODS = ("cmaes", "lbfgsb")
SCHEDULE_NAMES = ("hard", "fixed_soft", "continuation", "horizon")


@dataclasses.dataclass(frozen=True)
class Stage:
    eta: float | None        # None: hard neighbors
    horizon: int | None      # None: the split's full horizon
    share: float             # fraction of the run's budget

    @property
    def hard(self) -> bool:
        return self.eta is None

    @property
    def label(self) -> str:
        sim = "hard" if self.eta is None else f"eta={self.eta:g}"
        return sim if self.horizon is None else f"{sim},T={self.horizon}"


def make_schedule(name: str, sim=None) -> tuple[Stage, ...]:
    """Named schedule; eta values from `sim` (SimParams) when given."""
    etas = tuple(sim.smoothing.eta_schedule) if sim is not None else (0.4, 0.2, 0.1, 0.05)
    soft = sim.smoothing.fixed_soft_eta if sim is not None else 0.05
    if name == "hard":
        return (Stage(None, None, 1.0),)
    if name == "fixed_soft":
        return (Stage(soft, None, 1.0),)
    if name == "continuation":
        return tuple(Stage(e, None, 1.0 / len(etas)) for e in etas)
    if name == "horizon":
        return tuple(Stage(soft, T, 1.0 / 3) for T in (100, 200, None))
    raise ValueError(f"schedule must be one of {SCHEDULE_NAMES}, got {name!r}")


def optimize_schedule(
    method: str,
    make_problem: Callable[[Stage], Problem],
    stages: tuple[Stage, ...],
    budget: Budget,
    seed: int = 0,
    x0: str | np.ndarray = "center",
    checkpoint: Callable[[np.ndarray], float] | None = None,
    checkpoint_every: float | None = None,
    cma_options: dict | None = None,
    cma_inherit: str = "full",
    lbfgsb_options: dict | None = None,
) -> OptimizeResult:
    """Run `method` through the stages of a schedule on one shared budget.

    make_problem(stage) builds the objective of a stage (same box for all).
    checkpoint_every is a fraction of the total budget (e.g. 0.1).
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    if not stages:
        raise ValueError("a schedule needs at least one stage")
    shares = np.array([s.share for s in stages], dtype=np.float64)
    if np.any(shares <= 0):
        raise ValueError("stage shares must be positive")
    if cma_inherit not in ("full", "mean"):
        raise ValueError("cma_inherit must be 'full' or 'mean'")
    by_time = budget.max_seconds is not None
    total = budget.max_seconds if by_time else budget.max_evals
    limits = np.cumsum(shares) / shares.sum() * total

    problem = make_problem(stages[0])
    lb_opts = dict(lbfgsb_options or {})
    restarts = lb_opts.pop("restarts", False)
    restart_scale = lb_opts.pop("restart_scale", 0.5)
    rng = np.random.default_rng(seed + 7919)
    if method == "cmaes":
        runner = CMAES(problem, seed, x0, **(cma_options or {}))
        batch, grad = [runner.popsize], False
    else:
        if problem.f_and_grad is None:
            raise ValueError("L-BFGS-B needs problems with f_and_grad")
        if isinstance(x0, str):
            x = 0.5 * (problem.lower + problem.upper) if x0 == "center" else rng.uniform(problem.lower, problem.upper)
        else:
            x = np.asarray(x0, dtype=np.float64)
        batch, grad = [1], True
    tracker = Tracker(problem, budget).start(batch_sizes=batch, grad=grad)
    if checkpoint is not None:
        start = runner.starts[0] if method == "cmaes" else x
        with tracker.paused():                         # the start point is a selection candidate too
            tracker.add_checkpoint(start, checkpoint(np.asarray(start)), at="start")
        tracker.set_checkpoints(checkpoint, (checkpoint_every or 0.1) * total)

    stage_info = []
    last = len(stages) - 1
    for k, stage in enumerate(stages):
        if k:
            tracker.new_stage(make_problem(stage), batch, grad, label=stage.label)
        limit = math.inf if k == last else float(limits[k])
        eval_limit = limit if not by_time else math.inf
        time_limit = limit if by_time else math.inf
        record = {"stage": k, "label": stage.label, "eta": stage.eta, "horizon": stage.horizon,
                  "share": float(shares[k] / shares.sum()), "limit": None if math.isinf(limit) else limit}
        if method == "cmaes":
            if k and cma_inherit == "mean":
                runner.reset(runner.mean, runner.sigma0 / 2)
            runner.run(tracker, eval_limit, time_limit, final=(k == last))
            record["sigma_end"] = float(runner.es.sigma)
        else:
            def stop(el=eval_limit, tl=time_limit):
                return not tracker.can_evaluate(1) or tracker.n_evals >= el or tracker.elapsed >= tl

            messages = []
            while True:
                x, msg, _ = lbfgsb_stage(tracker, x, stop, **lb_opts)
                messages.append(msg)
                if msg == "budget exhausted" or not restarts or stop():
                    break
                x = np.clip(tracker.best_x + restart_scale * rng.standard_normal(problem.dim),
                            problem.lower, problem.upper)
            if tracker.best_x is not None:
                x = tracker.best_x.copy()          # next stage starts from this stage's best
            record["messages"] = messages
        record["evals_used"] = tracker.n_evals
        stage_info.append(record)

    tracker.finish()
    info = {"schedule": stage_info, "budget_by": "seconds" if by_time else "evaluations"}
    if method == "cmaes":
        info |= runner.info() | {"inherit": cma_inherit}
    else:
        info |= {"lbfgsb_options": lb_opts, "restarts": restarts}
    return tracker.result(method, seed, info)
