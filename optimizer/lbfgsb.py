"""L-BFGS-B on the differentiable simulator (doc §6.4).

SciPy's L-BFGS-B with box bounds, driven by value-and-gradient calls through
the Tracker. Every call SciPy makes, line-search trials included, counts as one
evaluation and one gradient call.

SciPy has no wall-clock limit, so the objective wrapper raises a stop signal
once the budget (or the current stage's share of it) is used up. The run then
keeps the best point evaluated so far. SciPy's own termination message
(CONVERGENCE..., ABNORMAL_TERMINATION_IN_LNSRCH, ...) is recorded; an abnormal
line-search termination is the usual sign of float32 noise or a rough
objective (doc §6.4).

By default L-BFGS-B stops when SciPy declares convergence, even if budget
remains (reported as unused). `restarts=True` instead restarts from the best
point plus Gaussian noise of scale `restart_scale` until the budget is spent.
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np
from scipy.optimize import minimize

from optimizer.budget import Budget, OptimizeResult, Tracker
from optimizer.problem import Problem


class _Stop(Exception):
    """Raised inside the objective when the budget or stage limit is reached."""


def lbfgsb_stage(
    tracker: Tracker,
    x0: np.ndarray,
    stop: Callable[[], bool],
    maxcor: int = 10,
    ftol: float = 2.2e-9,
    gtol: float = 1e-5,
) -> tuple[np.ndarray, str, int]:
    """One L-BFGS-B run from x0 until convergence or stop() is true.

    Returns (final iterate or best point, termination message, iterations).
    """
    lo, hi = tracker.problem.lower, tracker.problem.upper

    def fun(x):
        if stop():
            raise _Stop
        return tracker.evaluate_with_grad(np.clip(x, lo, hi))

    x0 = np.clip(np.asarray(x0, dtype=np.float64), lo, hi)
    try:
        res = minimize(fun, x0, jac=True, method="L-BFGS-B", bounds=list(zip(lo, hi)),
                       options={"maxcor": maxcor, "ftol": ftol, "gtol": gtol,
                                "maxiter": 10**9, "maxfun": 10**9})
        message = str(res.message)
        x = np.clip(res.x, lo, hi)
        iterations = int(res.nit)
    except _Stop:
        message = "budget exhausted"
        x = tracker.best_x if tracker.best_x is not None else x0
        iterations = -1
    return x, message, iterations


def lbfgsb(
    problem: Problem,
    budget: Budget,
    seed: int = 0,
    x0: str | np.ndarray = "center",
    maxcor: int = 10,
    ftol: float = 2.2e-9,
    gtol: float = 1e-5,
    restarts: bool = False,
    restart_scale: float = 0.5,
) -> OptimizeResult:
    """Minimize `problem` (which must provide f_and_grad) with L-BFGS-B within `budget`."""
    if problem.f_and_grad is None:
        raise ValueError(f"problem {problem.name!r} has no gradient (f_and_grad)")
    rng = np.random.default_rng(seed)
    if isinstance(x0, str):
        if x0 == "center":
            start = 0.5 * (problem.lower + problem.upper)
        elif x0 == "random":
            start = rng.uniform(problem.lower, problem.upper)
        else:
            raise ValueError(f"x0 must be 'center', 'random' or a vector, got {x0!r}")
    else:
        start = np.asarray(x0, dtype=np.float64)
        if start.shape != (problem.dim,) or not problem.contains(start):
            raise ValueError("x0 must be a point inside the box")

    tracker = Tracker(problem, budget).start(batch_sizes=[1], grad=True)
    messages, iterations, starts = [], [], [start.tolist()]
    out_of_budget = lambda: not tracker.can_evaluate(1)
    x = start
    while True:
        x, msg, nit = lbfgsb_stage(tracker, x, out_of_budget, maxcor, ftol, gtol)
        messages.append(msg)
        iterations.append(nit)
        if msg == "budget exhausted" or not restarts or out_of_budget():
            break
        x = np.clip(tracker.best_x + restart_scale * rng.standard_normal(problem.dim), problem.lower, problem.upper)
        starts.append(x.tolist())
    info = {"maxcor": maxcor, "ftol": ftol, "gtol": gtol, "start_points": starts, "messages": messages,
            "iterations": iterations, "restarts": len(starts) - 1,
            "budget_left": None if math.isinf(tracker.remaining_evals) else int(tracker.remaining_evals),
            "seconds_left": None if budget.max_seconds is None else max(0.0, budget.max_seconds - tracker.elapsed)}
    return tracker.result("lbfgsb", seed, info)
