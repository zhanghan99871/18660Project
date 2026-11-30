"""Budget accounting and run results (doc §8.4 fair comparison protocol).

Every optimizer evaluates the objective only through a `Tracker`, which counts:

  evaluations   objective evaluations (one per parameter vector)
  rollouts      evaluations x rollouts_per_eval (simulator episodes)
  wall-clock    seconds since `start()`, *after* the objective was compiled for
                the batch sizes the optimizer will use; GP fitting, acquisition
                search and CMA-ES updates count, JIT compilation does not

and stops a run when its evaluation or time budget is used up. The full
history (every evaluated point, its value, the best-so-far value, the time) is
kept for convergence plots.
"""

from __future__ import annotations

import dataclasses
import json
import math
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from optimizer.problem import Problem


@dataclasses.dataclass(frozen=True)
class Budget:
    """Stop after max_evals evaluations and/or max_seconds of wall-clock (None = no limit)."""

    max_evals: int | None = None
    max_seconds: float | None = None

    def __post_init__(self):
        if self.max_evals is None and self.max_seconds is None:
            raise ValueError("a budget needs max_evals and/or max_seconds")
        if self.max_evals is not None and self.max_evals < 1:
            raise ValueError("max_evals must be >= 1")
        if self.max_seconds is not None and self.max_seconds <= 0:
            raise ValueError("max_seconds must be > 0")


class Tracker:
    def __init__(self, problem: Problem, budget: Budget):
        self.problem = problem
        self.budget = budget
        self._t0: float | None = None
        self.compile_seconds = 0.0
        self._x: list[np.ndarray] = []
        self._f: list[float] = []
        self._t: list[float] = []
        self.best_x: np.ndarray | None = None
        self.best_f = math.inf
        self.timers: dict[str, float] = {}

    # ---- clock ------------------------------------------------------------ #
    def start(self, batch_sizes: Sequence[int] = (1,)) -> "Tracker":
        """Compile for the batch sizes the optimizer will use, then start the clock."""
        t = time.perf_counter()
        self.problem.prepare(batch_sizes)
        self.compile_seconds = time.perf_counter() - t
        self._t0 = time.perf_counter()
        return self

    @property
    def elapsed(self) -> float:
        if self._t0 is None:
            raise RuntimeError("call start() before evaluating")
        return time.perf_counter() - self._t0

    def time_it(self, name: str):
        """Context manager adding elapsed seconds to timers[name] (e.g. GP fitting)."""
        tracker = self

        class _Timer:
            def __enter__(self):
                self.t = time.perf_counter()

            def __exit__(self, *exc):
                tracker.timers[name] = tracker.timers.get(name, 0.0) + time.perf_counter() - self.t

        return _Timer()

    # ---- budget ----------------------------------------------------------- #
    @property
    def n_evals(self) -> int:
        return len(self._f)

    @property
    def remaining_evals(self) -> float:
        return math.inf if self.budget.max_evals is None else self.budget.max_evals - self.n_evals

    @property
    def out_of_time(self) -> bool:
        return self.budget.max_seconds is not None and self.elapsed >= self.budget.max_seconds

    @property
    def exhausted(self) -> bool:
        return self.remaining_evals <= 0 or self.out_of_time

    def can_evaluate(self, n: int = 1) -> bool:
        return not self.out_of_time and self.remaining_evals >= n

    # ---- evaluation --------------------------------------------------------- #
    def evaluate(self, X) -> np.ndarray:
        """Evaluate a batch (P, d); P may not exceed the remaining evaluations."""
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        if X.shape[1] != self.problem.dim:
            raise ValueError(f"expected points of dimension {self.problem.dim}, got {X.shape[1]}")
        if len(X) > self.remaining_evals:
            raise ValueError(f"batch of {len(X)} exceeds the {self.remaining_evals} remaining evaluations")
        if not self.problem.contains(X):
            raise ValueError("points outside the search box")
        y = np.asarray(self.problem.f_pop(X), dtype=np.float64).reshape(-1)
        if y.shape != (len(X),):
            raise ValueError(f"objective returned shape {y.shape} for {len(X)} points")
        now = self.elapsed
        for x, v in zip(X, y):
            self._x.append(x.copy())
            self._f.append(float(v))
            self._t.append(now)
            if v < self.best_f:
                self.best_f, self.best_x = float(v), x.copy()
        return y

    # ---- results ---------------------------------------------------------- #
    def history(self) -> dict[str, np.ndarray]:
        f = np.asarray(self._f)
        return {
            "x": np.asarray(self._x).reshape(-1, self.problem.dim),
            "f": f,
            "best_f": np.minimum.accumulate(f) if f.size else f,
            "time": np.asarray(self._t),
        }

    def result(self, method: str, seed: int | None, info: dict | None = None) -> "OptimizeResult":
        if self.best_x is None:
            raise RuntimeError("no evaluations were made")
        info = dict(info or {})
        info["timers"] = {k: round(v, 4) for k, v in self.timers.items()}
        return OptimizeResult(
            method=method,
            problem=self.problem.name,
            seed=seed,
            x_best=self.best_x,
            f_best=self.best_f,
            n_evals=self.n_evals,
            n_rollouts=self.n_evals * self.problem.rollouts_per_eval,
            elapsed=self.elapsed,
            compile_seconds=self.compile_seconds,
            history=self.history(),
            info=info,
        )


@dataclasses.dataclass
class OptimizeResult:
    method: str
    problem: str
    seed: int | None
    x_best: np.ndarray
    f_best: float
    n_evals: int
    n_rollouts: int
    elapsed: float              # wall-clock seconds, compile excluded
    compile_seconds: float
    history: dict[str, np.ndarray]
    info: dict[str, Any]

    def summary(self) -> dict[str, Any]:
        """JSON-friendly summary (no history arrays)."""
        return {
            "method": self.method,
            "problem": self.problem,
            "seed": self.seed,
            "x_best": [float(v) for v in self.x_best],
            "f_best": self.f_best,
            "n_evals": self.n_evals,
            "n_rollouts": self.n_rollouts,
            "elapsed_s": round(self.elapsed, 3),
            "compile_s": round(self.compile_seconds, 3),
            "info": _jsonable(self.info),
        }

    def save(self, directory: str | Path) -> Path:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(d / "history.npz", **self.history)
        with open(d / "result.json", "w") as fh:
            json.dump(self.summary(), fh, indent=2)
        return d

    @classmethod
    def load(cls, directory: str | Path) -> "OptimizeResult":
        d = Path(directory)
        with open(d / "result.json") as fh:
            s = json.load(fh)
        with np.load(d / "history.npz") as h:
            history = {k: h[k] for k in h.files}
        return cls(method=s["method"], problem=s["problem"], seed=s["seed"], x_best=np.asarray(s["x_best"]),
                   f_best=s["f_best"], n_evals=s["n_evals"], n_rollouts=s["n_rollouts"], elapsed=s["elapsed_s"],
                   compile_seconds=s["compile_s"], history=history, info=s["info"])


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return obj
