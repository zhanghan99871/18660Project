"""The interface every black-box optimizer sees: a box-constrained objective.

Optimizers never import the simulator. They get a `Problem` holding the box
[lower, upper] and a batched objective f_pop: (P, d) -> (P,). The swarm problem
(optimizer.swarm_problem) and the analytic test functions below both satisfy it,
so every optimizer can be checked on functions with known minima first.
"""

from __future__ import annotations

import dataclasses
from typing import Callable, Sequence

import numpy as np


@dataclasses.dataclass
class Problem:
    """Minimize f over the box lower <= x <= upper.

    f_pop             batched objective, (P, d) float64 -> (P,) float64
    rollouts_per_eval simulator rollouts behind one evaluation (M episodes), 1 otherwise
    warmup            optional hook that compiles the objective for the given batch
                      sizes, so compile time is kept out of measured wall-clock
    f_and_grad        optional value and gradient at one point, d -> (float, (d,)),
                      for gradient methods (L-BFGS-B)
    warmup_grad       optional hook that compiles f_and_grad
    """

    name: str
    lower: np.ndarray
    upper: np.ndarray
    f_pop: Callable[[np.ndarray], np.ndarray]
    rollouts_per_eval: int = 1
    warmup: Callable[[Sequence[int]], None] | None = None
    info: dict = dataclasses.field(default_factory=dict)
    f_and_grad: Callable[[np.ndarray], tuple[float, np.ndarray]] | None = None
    warmup_grad: Callable[[], None] | None = None

    def __post_init__(self):
        self.lower = np.asarray(self.lower, dtype=np.float64).reshape(-1)
        self.upper = np.asarray(self.upper, dtype=np.float64).reshape(-1)
        if self.lower.shape != self.upper.shape or np.any(self.upper <= self.lower):
            raise ValueError("need lower < upper with matching shapes")

    @property
    def dim(self) -> int:
        return self.lower.size

    @property
    def span(self) -> np.ndarray:
        return self.upper - self.lower

    def f(self, x) -> float:
        return float(self.f_pop(np.asarray(x, dtype=np.float64)[None])[0])

    def contains(self, X, atol: float = 1e-12) -> bool:
        X = np.atleast_2d(X)
        return bool(np.all(X >= self.lower - atol) and np.all(X <= self.upper + atol))

    def to_unit(self, X):
        return (np.asarray(X) - self.lower) / self.span

    def from_unit(self, U):
        return self.lower + np.asarray(U) * self.span

    def prepare(self, batch_sizes: Sequence[int], grad: bool = False) -> None:
        if self.warmup is not None:
            self.warmup(sorted(set(int(b) for b in batch_sizes)))
        if grad and self.warmup_grad is not None:
            self.warmup_grad()


# --------------------------------------------------------------------------- #
# Analytic test problems (known minima) for checking optimizers
# --------------------------------------------------------------------------- #
def _box(dim: int, low: float, high: float):
    return np.full(dim, low), np.full(dim, high)


def sphere(dim: int = 5, center=None, low: float = -4.0, high: float = 4.0) -> Problem:
    """f(x) = |x - c|^2. Minimum 0 at c, which may lie outside the box (then on its boundary)."""
    c = np.full(dim, 1.0) if center is None else np.asarray(center, dtype=np.float64)

    def f_pop(X):
        return np.sum((np.asarray(X) - c) ** 2, axis=1)

    def f_and_grad(x):
        r = np.asarray(x) - c
        return float(r @ r), 2.0 * r

    lo, hi = _box(dim, low, high)
    return Problem(f"sphere{dim}", lo, hi, f_pop, info={"x_opt": np.clip(c, lo, hi)}, f_and_grad=f_and_grad)


def rosenbrock(dim: int = 5, low: float = -4.0, high: float = 4.0) -> Problem:
    """Curved valley, minimum 0 at (1, ..., 1)."""

    def f_pop(X):
        X = np.asarray(X)
        return np.sum(100.0 * (X[:, 1:] - X[:, :-1] ** 2) ** 2 + (1.0 - X[:, :-1]) ** 2, axis=1)

    def f_and_grad(x):
        x = np.asarray(x, dtype=np.float64)
        a, b = x[:-1], x[1:]
        g = np.zeros_like(x)
        g[:-1] += -400.0 * a * (b - a**2) - 2.0 * (1.0 - a)
        g[1:] += 200.0 * (b - a**2)
        return float(f_pop(x[None])[0]), g

    lo, hi = _box(dim, low, high)
    return Problem(f"rosenbrock{dim}", lo, hi, f_pop, info={"x_opt": np.ones(dim)}, f_and_grad=f_and_grad)


def step_sphere(dim: int = 5, step: float = 0.25, low: float = -4.0, high: float = 4.0) -> Problem:
    """Piecewise-constant sphere: deterministic but discontinuous, like the hard simulator."""

    def f_pop(X):
        Q = np.floor((np.asarray(X) - 1.0) / step) * step
        return np.sum(Q**2, axis=1)

    lo, hi = _box(dim, low, high)
    return Problem(f"step_sphere{dim}", lo, hi, f_pop, info={"x_opt": np.ones(dim)})


def flat(dim: int = 5, low: float = -4.0, high: float = 4.0) -> Problem:
    """Constant function: no signal at all (stresses stopping and restart logic)."""
    lo, hi = _box(dim, low, high)
    return Problem(f"flat{dim}", lo, hi, lambda X: np.zeros(len(X)))


TEST_PROBLEMS = {"sphere": sphere, "rosenbrock": rosenbrock, "step_sphere": step_sphere, "flat": flat}
