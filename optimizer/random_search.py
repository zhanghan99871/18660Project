"""Random search (doc §6.1): uniform samples in the box, same budget as the others.

The sanity baseline: an optimizer that can't beat it isn't optimizing.
"""

from __future__ import annotations

import numpy as np

from optimizer.budget import Budget, OptimizeResult, Tracker
from optimizer.problem import Problem


def random_search(problem: Problem, budget: Budget, seed: int = 0, batch_size: int = 8) -> OptimizeResult:
    """Evaluate uniform random points in batches of `batch_size` until the budget is spent."""
    rng = np.random.default_rng(seed)
    tracker = Tracker(problem, budget).start(batch_sizes=[batch_size])
    while tracker.can_evaluate(1):
        n = int(min(batch_size, tracker.remaining_evals))
        tracker.evaluate(rng.uniform(problem.lower, problem.upper, size=(n, problem.dim)))
    return tracker.result("random_search", seed, {"batch_size": batch_size})
