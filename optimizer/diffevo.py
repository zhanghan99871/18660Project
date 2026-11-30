"""Diffusion Evolution: a diffusion model's denoising run as an evolutionary algorithm.

Zhang, Hartl, Hazan & Levin, "Diffusion Models are Evolutionary Algorithms",
ICLR 2025. This implementation follows the authors' reference code
(github.com/Zhangyanbo/diffusion-evolution, package `diffevo`:
BayesianGenerator + DDIM step + DDIMSchedulerCosine).

Each round t = R, ..., 1 (alpha_t rising from ~0 to ~1):

  1. evaluate the population x_t (fitness f_j), map it to weights
     g_j = exp(-(f_j - min f) / (temperature * spread(f)))     (minimization)
  2. estimate each individual's "clean" target, a fitness-weighted kernel
     average over the population:
        w_ij  ~ g_j * exp(-|x_i - sqrt(alpha_t) x_j|^2 / (2 (1 - alpha_t)))
        x0_i  = sum_j w_ij x_j / sum_j w_ij
  3. DDIM step towards it:
        eps_i   = (x_i - sqrt(alpha_t) x0_i) / sqrt(1 - alpha_t)
        sigma_t = noise * sqrt((1 - a') / (1 - a) * (1 - a / a')),  a = alpha_t, a' = alpha_{t-1}
        x_i    <- sqrt(a') x0_i + sqrt(1 - a' - sigma_t^2) eps_i + sigma_t z,   z ~ N(0, I)

Early on (alpha ~ 0) the kernel is flat, so every target is the fitness-weighted
mean of the whole population (global selection). Late (alpha ~ 1) it is
narrow, so each individual moves towards good neighbors only (local
refinement, which keeps several modes alive).

Choices beyond the reference code, needed for small budgets and arbitrary
losses:
* Scale-free fitness mapping. The reference Energy mapping exp(-f/T) uses a
  fixed temperature. Losses here span orders of magnitude, so the temperature is
  relative to each round's fitness spread (the interquartile range, std as a
  fallback).
* Search space. The diffusion runs in a normalized space z with x_0 ~ N(0, I).
  The box maps to |z| <= `box_sigmas` (2: 95% of the initial population lands in
  the box), and evaluated points are clipped to the box. The population state
  itself is not clipped, so the dynamics are undistorted.
* Exact budgets. Rounds = budget // popsize; leftover evaluations score the
  first members of the final population, as CMA-ES does with a partial
  generation.

Defaults (population 40, temperature 0.1, noise 1.0, cosine schedule) come from
a small sweep on the 5-D sphere, Rosenbrock and step functions (5 seeds, 300
evaluations), not from the swarm problem. The reference code's noise of 0.1
collapsed the population too early at this budget. The algorithm was designed
for far larger budgets (the reference examples use 512 individuals x 100 steps),
so 300 evaluations is a hard regime for it.
"""

from __future__ import annotations

import math

import numpy as np

from optimizer.budget import Budget, OptimizeResult, Tracker
from optimizer.problem import Problem

SCHEDULES = ("cosine", "linear")


def alpha_schedule(rounds: int, kind: str = "cosine", eps: float = 1e-3) -> np.ndarray:
    """alpha_0 (cleanest, ~1) ... alpha_rounds (noisiest, ~0); length rounds + 1.

    cosine: the reference DDIMSchedulerCosine, (cos(pi s) + 1) / 2 for s in [0, 1],
            squeezed into [eps, 1 - eps]
    linear: linear in alpha from 1 - eps down to eps
    """
    if rounds < 1:
        raise ValueError("need at least one round")
    s = np.linspace(0.0, 1.0, rounds + 1)
    if kind == "cosine":
        a = (np.cos(np.pi * s) + 1.0) / 2.0
    elif kind == "linear":
        a = 1.0 - s
    else:
        raise ValueError(f"schedule must be one of {SCHEDULES}")
    return eps + (1.0 - 2.0 * eps) * a


def fitness_weights(f: np.ndarray, temperature: float) -> np.ndarray:
    """g_j = exp(-(f_j - min f) / (temperature * spread)), spread = IQR (std, 1 fallback)."""
    f = np.asarray(f, dtype=np.float64)
    q75, q25 = np.percentile(f, [75, 25])
    spread = q75 - q25
    if not spread > 1e-12:
        spread = f.std()
    if not spread > 1e-12:
        spread = 1.0
    return np.exp(-(f - f.min()) / (temperature * spread))


def estimate_x0(z: np.ndarray, g: np.ndarray, alpha: float) -> np.ndarray:
    """Fitness-weighted kernel estimate of each individual's denoised target, (P, d) -> (P, d)."""
    d2 = np.sum((z[:, None, :] - math.sqrt(alpha) * z[None, :, :]) ** 2, axis=-1)
    logw = np.log(np.maximum(g, 1e-300))[None, :] - d2 / (2.0 * (1.0 - alpha))
    logw -= logw.max(axis=1, keepdims=True)
    w = np.exp(logw)
    return (w @ z) / w.sum(axis=1, keepdims=True)


def ddim_step(z: np.ndarray, x0: np.ndarray, alpha: float, alpha_next: float, noise: float,
              rng: np.random.Generator) -> np.ndarray:
    """One DDIM update from alpha_t to alpha_{t-1} (alpha_next > alpha)."""
    eps = (z - math.sqrt(alpha) * x0) / math.sqrt(1.0 - alpha)
    sigma = noise * math.sqrt(max((1.0 - alpha_next) / (1.0 - alpha) * (1.0 - alpha / alpha_next), 0.0))
    sigma = min(sigma, math.sqrt(1.0 - alpha_next))
    keep = math.sqrt(max(1.0 - alpha_next - sigma**2, 0.0))
    return math.sqrt(alpha_next) * x0 + keep * eps + sigma * rng.standard_normal(z.shape)


def diffusion_evolution(
    problem: Problem,
    budget: Budget,
    seed: int = 0,
    popsize: int = 40,
    rounds: int | None = None,
    schedule: str = "cosine",
    noise: float = 1.0,
    temperature: float = 0.1,
    box_sigmas: float = 2.0,
) -> OptimizeResult:
    """Minimize `problem` with Diffusion Evolution within `budget`.

    rounds defaults to budget.max_evals // popsize; it must be given when the
    budget is wall-clock only.
    """
    if popsize < 2:
        raise ValueError("popsize must be at least 2")
    if rounds is None:
        if budget.max_evals is None:
            raise ValueError("give `rounds` when the budget has no evaluation limit")
        rounds = budget.max_evals // popsize
    if rounds < 1:
        raise ValueError(f"budget too small for one round of {popsize} evaluations")
    rng = np.random.default_rng(seed)
    alphas = alpha_schedule(rounds, schedule)
    center, half = 0.5 * (problem.lower + problem.upper), 0.5 * problem.span
    to_box = lambda z: np.clip(center + half * z / box_sigmas, problem.lower, problem.upper)

    tracker = Tracker(problem, budget).start(batch_sizes=[popsize])
    z = rng.standard_normal((popsize, problem.dim))
    done = 0
    for t in range(rounds, 0, -1):                     # alpha_t: noisiest -> cleanest
        if not tracker.can_evaluate(popsize):
            break
        f = tracker.evaluate(to_box(z))
        x0 = estimate_x0(z, fitness_weights(f, temperature), alphas[t])
        z = ddim_step(z, x0, alphas[t], alphas[t - 1], noise, rng)
        done += 1
    leftover = int(min(tracker.remaining_evals, popsize)) if tracker.can_evaluate(1) else 0
    if leftover > 0:                                   # score part of the final population
        tracker.evaluate(to_box(z[:leftover]))

    info = {
        "popsize": popsize,
        "rounds": rounds,
        "rounds_done": done,
        "final_population_evaluated": leftover,
        "schedule": schedule,
        "alpha_range": [float(alphas[-1]), float(alphas[0])],
        "noise": noise,
        "temperature": temperature,
        "box_sigmas": box_sigmas,
        "final_spread": float(np.mean(np.std(to_box(z), axis=0))),
    }
    return tracker.result("diffusion_evolution", seed, info)
