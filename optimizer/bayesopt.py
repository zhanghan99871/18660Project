"""Bayesian optimization with a GP and expected improvement (doc §6.2).

* Inputs: the search box mapped linearly to the unit cube [0, 1]^d.
* Outputs: standardized (optionally log-transformed first, for positive losses).
* Surrogate: GP with a Matern-5/2 ARD kernel times a constant, plus a learned
  noise / nugget term (WhiteKernel). The hard simulator is deterministic under
  common random numbers but piecewise constant, so a nugget is needed.
  Hyperparameters are refit by maximum likelihood after every evaluation, warm
  started from the previous fit.
* Acquisition: expected improvement over the best observed (transformed) value,
  maximized by scoring `n_candidates` scrambled-Sobol points and refining the
  best `n_refine` of them with L-BFGS-B (gradient by central differences, all
  perturbed points scored in one GP call).
* Initial design: `n_init` scrambled-Sobol points (10 by default).
* Sequential (q = 1). GP fitting and acquisition time count toward wall-clock;
  the tracker reports them separately as timers["gp_fit"] and
  timers["acquisition"].
"""

from __future__ import annotations

import math
import warnings

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm, qmc
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

from optimizer.budget import Budget, OptimizeResult, Tracker
from optimizer.problem import Problem


def expected_improvement(mu, sigma, best, xi: float = 0.0):
    """EI for minimization: E[max(best - xi - Y, 0)], Y ~ N(mu, sigma^2)."""
    sigma = np.maximum(np.asarray(sigma, dtype=np.float64), 1e-12)
    improvement = best - np.asarray(mu, dtype=np.float64) - xi
    z = improvement / sigma
    return improvement * norm.cdf(z) + sigma * norm.pdf(z)


def default_kernel(dim: int):
    return (ConstantKernel(1.0, (1e-3, 1e3))
            * Matern(length_scale=np.full(dim, 0.5), length_scale_bounds=(1e-2, 1e2), nu=2.5)
            + WhiteKernel(noise_level=1e-3, noise_level_bounds=(1e-8, 1.0)))


def _sobol(dim: int, n: int, rng: np.random.Generator) -> np.ndarray:
    """n scrambled Sobol points (balance warning for non-powers of two silenced)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return qmc.Sobol(dim, scramble=True, seed=rng).random(n)


def _standardize(y: np.ndarray, log_y: bool) -> np.ndarray:
    if log_y:
        if np.any(y <= 0):
            raise ValueError("log_y=True needs strictly positive objective values")
        y = np.log(y)
    sd = y.std()
    return (y - y.mean()) / (sd if sd > 1e-12 else 1.0)


def bayesopt(
    problem: Problem,
    budget: Budget,
    seed: int = 0,
    n_init: int = 10,
    n_candidates: int = 10_000,
    n_refine: int = 5,
    xi: float = 0.0,
    log_y: bool = False,
    gp_restarts: int = 2,
) -> OptimizeResult:
    """Minimize `problem` with GP-EI Bayesian optimization within `budget`."""
    rng = np.random.default_rng(seed)
    d = problem.dim
    n0 = max(1, int(min(n_init, budget.max_evals or n_init)))
    tracker = Tracker(problem, budget).start(batch_sizes=[1, n0])

    # initial design: one batch of scrambled Sobol points
    U = _sobol(d, n0, rng)
    y = tracker.evaluate(problem.from_unit(U))
    kernel = default_kernel(d)
    gp, n_fit_warnings, n_dedup = None, 0, 0

    while tracker.can_evaluate(1):
        z = _standardize(y, log_y)
        with tracker.time_it("gp_fit"):
            gp = GaussianProcessRegressor(kernel=kernel, normalize_y=False, n_restarts_optimizer=gp_restarts,
                                          random_state=int(rng.integers(2**31 - 1)))
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                gp.fit(U, z)
            n_fit_warnings += sum(issubclass(w.category, ConvergenceWarning) for w in caught)
            kernel = gp.kernel_                      # warm start the next fit
        with tracker.time_it("acquisition"):
            u_next, deduped = _maximize_ei(gp, U, z.min(), xi, n_candidates, n_refine, rng)
            n_dedup += deduped
        y_new = tracker.evaluate(problem.from_unit(u_next[None]))
        U = np.vstack([U, u_next])
        y = np.concatenate([y, y_new])

    info = {
        "n_init": n0,
        "n_candidates": n_candidates,
        "n_refine": n_refine,
        "xi": xi,
        "log_y": log_y,
        "gp_restarts": gp_restarts,
        "final_kernel": str(kernel),
        "fit_warnings": n_fit_warnings,
        "duplicates_avoided": n_dedup,
    }
    if gp is not None:
        params = gp.kernel_.get_params()
        info["length_scales_unit_cube"] = np.atleast_1d(params["k1__k2__length_scale"]).tolist()
        info["noise_level"] = float(params["k2__noise_level"])
    return tracker.result("bayesopt", seed, info)


def _maximize_ei(gp, U, best, xi, n_candidates, n_refine, rng):
    """Return (next point in the unit cube, whether a duplicate had to be replaced)."""
    d = U.shape[1]
    cand = _sobol(d, n_candidates, rng)
    mu, sd = gp.predict(cand, return_std=True)
    ei = expected_improvement(mu, sd, best, xi)
    order = np.argsort(-ei)
    h = 1e-6

    def neg_ei_and_grad(u):
        pts = np.vstack([u, u + h * np.eye(d), u - h * np.eye(d)])
        m, s = gp.predict(pts, return_std=True)
        e = expected_improvement(m, s, best, xi)
        return -e[0], -(e[1 : d + 1] - e[d + 1 :]) / (2 * h)

    best_u, best_val = cand[order[0]], -ei[order[0]]
    for u0 in cand[order[:n_refine]]:
        res = minimize(neg_ei_and_grad, u0, jac=True, method="L-BFGS-B",
                       bounds=[(h, 1 - h)] * d, options={"maxiter": 30})
        if res.fun < best_val:
            best_u, best_val = np.clip(res.x, 0.0, 1.0), res.fun

    def is_new(u):
        return np.min(np.linalg.norm(U - u, axis=1)) > 1e-6

    if is_new(best_u):
        return best_u, False
    for i in order:                                  # fall back to the best fresh candidate
        if is_new(cand[i]):
            return cand[i], True
    return rng.uniform(size=d), True
