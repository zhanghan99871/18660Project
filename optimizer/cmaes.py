"""CMA-ES (doc §6.3) on the `cma` package, with whole generations evaluated in one batch.

    theta_j ~ N(m_k, sigma_k^2 C_k),   j = 1..lambda

* Population lambda = 4 + floor(3 ln d): 8 for d = 5, 7 for d = 3, 13 for d = 25.
* Bounds via cma's BoundTransform: every sampled point lies in the box.
* sigma0 = 1.0 from scratch (doc); smaller (e.g. 0.2) for fine-tuning.
* The start point is uniform in the box (seeded) by default, "center" or an
  explicit vector otherwise.
* Exact budgets: when fewer than lambda evaluations remain, the first ones of
  the next generation are evaluated (but not told), so every method spends
  exactly the same number of evaluations.
* Restarts: if CMA-ES stops early (e.g. a flat landscape), it restarts from a new
  uniform point with the same sigma0, so the budget is never left unused.
* Reproducible: cma's own seed is drawn from `seed` (cma treats seed 0 as "use
  the clock", which this avoids).
"""

from __future__ import annotations

import math

import cma
import numpy as np

from optimizer.budget import Budget, OptimizeResult, Tracker
from optimizer.problem import Problem


def default_popsize(dim: int) -> int:
    return 4 + int(3 * math.log(dim))


class CMAES:
    """A CMA-ES run that can be continued across objectives (continuation stages).

    `run(tracker, ...)` evaluates whole generations through the tracker until the
    budget, a stage evaluation limit or a stage time limit is reached. The
    search state (mean, step size, covariance, evolution paths) persists between
    calls, so a stage switch only changes the objective. `reset(mean, sigma)`
    starts a fresh state at a given mean, which is the "inherit the mean only"
    stage switch.
    """

    def __init__(self, problem: Problem, seed: int = 0, x0: str | np.ndarray = "random", sigma0: float = 1.0,
                 popsize: int | None = None, restarts: bool = True, options: dict | None = None):
        self.lo, self.hi = problem.lower, problem.upper
        self.dim = problem.dim
        self.rng = np.random.default_rng(seed)
        self.popsize = popsize or default_popsize(problem.dim)
        self.sigma0 = sigma0
        self.restarts = restarts
        self.options = options or {}
        self.x0_mode = x0 if isinstance(x0, str) else "given"
        self.starts = [self._start_point(x0, problem)]
        self.es = self._new_es(self.starts[0], sigma0)
        self.generations = 0
        self.stops: list[dict] = []
        self.resets = 0

    def _start_point(self, x0, problem: Problem) -> np.ndarray:
        if isinstance(x0, str):
            if x0 == "random":
                return self.rng.uniform(self.lo, self.hi)
            if x0 == "center":
                return 0.5 * (self.lo + self.hi)
            raise ValueError(f"x0 must be 'random', 'center' or a vector, got {x0!r}")
        point = np.asarray(x0, dtype=np.float64)
        if point.shape != (self.dim,) or not problem.contains(point):
            raise ValueError("x0 must be a point inside the box")
        return point

    def _new_es(self, start: np.ndarray, sigma: float) -> cma.CMAEvolutionStrategy:
        opts = {
            "bounds": [self.lo.tolist(), self.hi.tolist()],
            "BoundaryHandler": "BoundTransform",
            "popsize": self.popsize,
            "seed": int(self.rng.integers(1, 2**31 - 1)),
            "verbose": -9,
            "verb_log": 0,
            "verb_disp": 0,
        }
        opts.update(self.options)
        return cma.CMAEvolutionStrategy(start.tolist(), sigma, opts)

    def reset(self, mean: np.ndarray, sigma: float) -> None:
        """Fresh search state centered at `mean` (covariance and paths reset)."""
        self.es = self._new_es(np.clip(np.asarray(mean, dtype=np.float64), self.lo, self.hi), sigma)
        self.resets += 1

    @property
    def mean(self) -> np.ndarray:
        return np.asarray(self.es.mean, dtype=np.float64)

    def run(self, tracker: Tracker, eval_limit: float = math.inf, time_limit: float = math.inf,
            final: bool = True) -> None:
        """Run generations until the budget, n_evals >= eval_limit or elapsed >= time_limit.

        With final=True, a last generation that doesn't fit the remaining budget is
        partly evaluated (not told), so the budget is spent exactly.
        """
        lam = self.popsize
        while tracker.can_evaluate(1) and tracker.elapsed < time_limit:
            room = min(tracker.remaining_evals, eval_limit - tracker.n_evals)
            if room < lam:
                if final and 0 < room == tracker.remaining_evals:
                    X = np.clip(np.asarray(self.es.ask()), self.lo, self.hi)
                    tracker.evaluate(X[: int(room)])
                break
            X = np.clip(np.asarray(self.es.ask()), self.lo, self.hi)
            y = tracker.evaluate(X)
            self.es.tell(list(X), y.tolist())
            self.generations += 1
            stop = self.es.stop()
            if stop:
                self.stops.append({k: str(v) for k, v in dict(stop).items()})
                if not self.restarts:
                    break
                self.starts.append(self.rng.uniform(self.lo, self.hi))
                self.es = self._new_es(self.starts[-1], self.sigma0)

    def info(self) -> dict:
        return {
            "popsize": self.popsize,
            "sigma0": self.sigma0,
            "x0": self.x0_mode,
            "start_points": [st.tolist() for st in self.starts],
            "generations": self.generations,
            "restarts": len(self.starts) - 1,
            "stop_reasons": self.stops,
            "final_sigma": float(self.es.sigma),
            "final_mean": self.mean.tolist(),
        }


def cmaes(
    problem: Problem,
    budget: Budget,
    seed: int = 0,
    x0: str | np.ndarray = "random",
    sigma0: float = 1.0,
    popsize: int | None = None,
    restarts: bool = True,
    options: dict | None = None,
) -> OptimizeResult:
    """Minimize `problem` with CMA-ES within `budget`."""
    runner = CMAES(problem, seed, x0, sigma0, popsize, restarts, options)
    tracker = Tracker(problem, budget).start(batch_sizes=[runner.popsize])
    runner.run(tracker)
    return tracker.result("cmaes", seed, runner.info())
