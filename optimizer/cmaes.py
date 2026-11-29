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
    rng = np.random.default_rng(seed)
    lo, hi = problem.lower, problem.upper
    lam = popsize or default_popsize(problem.dim)

    def start_point() -> np.ndarray:
        if isinstance(x0, str):
            if x0 == "random":
                return rng.uniform(lo, hi)
            if x0 == "center":
                return 0.5 * (lo + hi)
            raise ValueError(f"x0 must be 'random', 'center' or a vector, got {x0!r}")
        point = np.asarray(x0, dtype=np.float64)
        if point.shape != (problem.dim,) or not problem.contains(point):
            raise ValueError("x0 must be a point inside the box")
        return point

    def new_es(start: np.ndarray) -> cma.CMAEvolutionStrategy:
        opts = {
            "bounds": [lo.tolist(), hi.tolist()],
            "BoundaryHandler": "BoundTransform",
            "popsize": lam,
            "seed": int(rng.integers(1, 2**31 - 1)),
            "verbose": -9,
            "verb_log": 0,
            "verb_disp": 0,
        }
        opts.update(options or {})
        return cma.CMAEvolutionStrategy(start.tolist(), sigma0, opts)

    tracker = Tracker(problem, budget).start(batch_sizes=[lam])
    starts = [start_point()]
    es = new_es(starts[0])
    generations, stops = 0, []
    while tracker.can_evaluate(1):
        X = np.clip(np.asarray(es.ask()), lo, hi)
        if tracker.remaining_evals < lam:              # final partial generation
            tracker.evaluate(X[: int(tracker.remaining_evals)])
            break
        y = tracker.evaluate(X)
        es.tell(list(X), y.tolist())
        generations += 1
        stop = es.stop()
        if stop:
            stops.append({k: str(v) for k, v in dict(stop).items()})
            if not restarts:
                break
            starts.append(rng.uniform(lo, hi))
            es = new_es(starts[-1])

    info = {
        "popsize": lam,
        "sigma0": sigma0,
        "x0": x0 if isinstance(x0, str) else "given",
        "start_points": [s.tolist() for s in starts],
        "generations": generations,
        "restarts": len(starts) - 1,
        "stop_reasons": stops,
        "final_sigma": float(es.sigma),
        "final_mean": np.asarray(es.mean).tolist(),
    }
    return tracker.result("cmaes", seed, info)
