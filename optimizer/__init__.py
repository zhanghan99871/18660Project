"""Black-box optimizers for the swarm controller parameters (Phase 1: 5-D fixed rule).

Optimizers see only a `Problem` (box + batched objective) and spend a `Budget`
through a `Tracker`; see docs/optimizer.md.
"""

from optimizer.bayesopt import bayesopt, expected_improvement
from optimizer.budget import Budget, OptimizeResult, Tracker
from optimizer.cmaes import cmaes, default_popsize
from optimizer.diffevo import diffusion_evolution
from optimizer.problem import Problem
from optimizer.random_search import random_search

__all__ = [
    "Budget", "OptimizeResult", "Problem", "Tracker",
    "bayesopt", "cmaes", "default_popsize", "diffusion_evolution", "expected_improvement", "random_search",
]
