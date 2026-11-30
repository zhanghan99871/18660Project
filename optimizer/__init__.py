"""Optimizers for the swarm controller parameters.

Phase 1 (5-D fixed rule, black-box): random search, CMA-ES, Bayesian
optimization, Diffusion Evolution. Phase 2 (25-D adaptive rule): CMA-ES and
L-BFGS-B on the differentiable simulator, with hard / fixed-soft / continuation
schedules. Optimizers see only a `Problem` (box + objective, optionally its
gradient) and spend a `Budget` through a `Tracker`; see docs/optimizer_phase1.md
and docs/optimizer_phase2.md.
"""

from optimizer.bayesopt import bayesopt, expected_improvement
from optimizer.budget import Budget, OptimizeResult, Tracker
from optimizer.cmaes import CMAES, cmaes, default_popsize
from optimizer.continuation import Stage, make_schedule, optimize_schedule
from optimizer.diffevo import diffusion_evolution
from optimizer.lbfgsb import lbfgsb
from optimizer.problem import Problem
from optimizer.random_search import random_search

__all__ = [
    "Budget", "CMAES", "OptimizeResult", "Problem", "Stage", "Tracker",
    "bayesopt", "cmaes", "default_popsize", "diffusion_evolution", "expected_improvement", "lbfgsb",
    "make_schedule", "optimize_schedule", "random_search",
]
