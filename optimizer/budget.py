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
    """Budget enforcement and bookkeeping for one optimization run.

    Phase 2 additions (no effect on single-stage, value-only runs):
      * evaluate_with_grad: value and gradient at one point (counted as one
        evaluation and one gradient call);
      * paused(): clock pauses, used for compilation at stage switches and for
        validation checkpoints, which are reported separately;
      * new_stage(problem): switch the objective (continuation); the best point
        is tracked per stage, because objectives of different stages are not
        comparable;
      * set_checkpoints(fn, every): call fn(best x) every `every` seconds (time
        budgets) or evaluations (evaluation budgets), and once at the end.
    """

    def __init__(self, problem: Problem, budget: Budget):
        self.problem = problem
        self.budget = budget
        self._t0: float | None = None
        self._paused_total = 0.0
        self._pause_depth = 0
        self._pause_start = 0.0
        self.compile_seconds = 0.0
        self.stage_switch_seconds = 0.0
        self.checkpoint_seconds = 0.0
        self._x: list[np.ndarray] = []
        self._f: list[float] = []
        self._t: list[float] = []
        self._s: list[int] = []
        self.n_grads = 0
        self.best_x: np.ndarray | None = None
        self.best_f = math.inf
        self.stage = 0
        self.stages: list[dict] = [{"index": 0, "problem": problem.name, "start_eval": 0, "start_time": 0.0}]
        self.timers: dict[str, float] = {}
        self.checkpoints: list[dict] = []
        self._ckpt_fn = None
        self._ckpt_every: float | None = None
        self._ckpt_next: float | None = None

    # ---- clock ------------------------------------------------------------ #
    def start(self, batch_sizes: Sequence[int] = (1,), grad: bool = False) -> "Tracker":
        """Compile for the batch sizes (and the gradient) the optimizer will use, then start the clock."""
        t = time.perf_counter()
        self.problem.prepare(batch_sizes, grad=grad)
        self.compile_seconds = time.perf_counter() - t
        self._t0 = time.perf_counter()
        return self

    @property
    def elapsed(self) -> float:
        """Seconds since start(), minus paused time."""
        if self._t0 is None:
            raise RuntimeError("call start() before evaluating")
        now = self._pause_start if self._pause_depth else time.perf_counter()
        return now - self._t0 - self._paused_total

    def paused(self):
        """Context manager: time spent inside does not count towards the budget."""
        tracker = self

        class _Pause:
            def __enter__(self):
                if tracker._pause_depth == 0:
                    tracker._pause_start = time.perf_counter()
                tracker._pause_depth += 1

            def __exit__(self, *exc):
                tracker._pause_depth -= 1
                if tracker._pause_depth == 0:
                    tracker._paused_total += time.perf_counter() - tracker._pause_start

        return _Pause()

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

    # ---- stages ----------------------------------------------------------- #
    def new_stage(self, problem: Problem, batch_sizes: Sequence[int] = (1,), grad: bool = False,
                  label: str | None = None) -> None:
        """Switch to another objective over the same box (compilation is not timed)."""
        if problem.dim != self.problem.dim or not (
                np.array_equal(problem.lower, self.problem.lower) and np.array_equal(problem.upper, self.problem.upper)):
            raise ValueError("a new stage must keep the search box")
        self._close_stage()
        with self.paused():
            t = time.perf_counter()
            problem.prepare(batch_sizes, grad=grad)
            self.stage_switch_seconds += time.perf_counter() - t
        self.problem = problem
        self.stage += 1
        self.best_x, self.best_f = None, math.inf
        self.stages.append({"index": self.stage, "problem": problem.name, "label": label,
                            "start_eval": self.n_evals, "start_time": self.elapsed})

    def _close_stage(self) -> None:
        st = self.stages[-1]
        st.update({"end_eval": self.n_evals, "end_time": self.elapsed, "best_f": self.best_f,
                   "best_x": None if self.best_x is None else self.best_x.tolist()})

    # ---- checkpoints ------------------------------------------------------ #
    def set_checkpoints(self, fn, every: float) -> None:
        """Record fn(best x) every `every` budget units (seconds if the budget has a time
        limit, evaluations otherwise) and once at the end (see finish())."""
        if every <= 0:
            raise ValueError("checkpoint interval must be positive")
        self._ckpt_fn, self._ckpt_every, self._ckpt_next = fn, float(every), float(every)

    @property
    def _progress(self) -> float:
        return self.elapsed if self.budget.max_seconds is not None else float(self.n_evals)

    def _after_eval(self) -> None:
        while self._ckpt_fn is not None and self._progress >= self._ckpt_next:
            self._record_checkpoint(self._ckpt_next)
            self._ckpt_next += self._ckpt_every

    def _record_checkpoint(self, at) -> None:
        if self.best_x is None:
            return
        with self.paused():
            t = time.perf_counter()
            value = float(self._ckpt_fn(self.best_x.copy()))
            cost = time.perf_counter() - t
        self.checkpoint_seconds += cost
        self.checkpoints.append({"at": at, "elapsed": self.elapsed, "n_evals": self.n_evals, "stage": self.stage,
                                 "train_best": self.best_f, "value": value, "cost_s": cost,
                                 "x": self.best_x.tolist()})

    def add_checkpoint(self, x, value: float, at="start") -> None:
        """Record an externally computed checkpoint (e.g. the start point, before any evaluation)."""
        self.checkpoints.append({"at": at, "elapsed": self.elapsed if self._t0 is not None else 0.0,
                                 "n_evals": self.n_evals, "stage": self.stage, "train_best": None,
                                 "value": float(value), "cost_s": 0.0,
                                 "x": np.asarray(x, dtype=np.float64).tolist()})

    def finish(self) -> None:
        """Final checkpoint (if checkpoints are on and the last one is stale)."""
        if self._ckpt_fn is not None and self.n_evals and (
                not self.checkpoints or self.checkpoints[-1]["n_evals"] != self.n_evals
                or self.checkpoints[-1]["stage"] != self.stage):
            self._record_checkpoint("final")

    # ---- evaluation --------------------------------------------------------- #
    def _record(self, x: np.ndarray, v: float, now: float) -> None:
        self._x.append(x.copy())
        self._f.append(float(v))
        self._t.append(now)
        self._s.append(self.stage)
        if v < self.best_f:
            self.best_f, self.best_x = float(v), x.copy()

    def _check_points(self, X: np.ndarray) -> None:
        if X.shape[1] != self.problem.dim:
            raise ValueError(f"expected points of dimension {self.problem.dim}, got {X.shape[1]}")
        if len(X) > self.remaining_evals:
            raise ValueError(f"batch of {len(X)} exceeds the {self.remaining_evals} remaining evaluations")
        if not self.problem.contains(X):
            raise ValueError("points outside the search box")

    def evaluate(self, X) -> np.ndarray:
        """Evaluate a batch (P, d); P may not exceed the remaining evaluations."""
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        self._check_points(X)
        y = np.asarray(self.problem.f_pop(X), dtype=np.float64).reshape(-1)
        if y.shape != (len(X),):
            raise ValueError(f"objective returned shape {y.shape} for {len(X)} points")
        now = self.elapsed
        for x, v in zip(X, y):
            self._record(x, v, now)
        self._after_eval()
        return y

    def evaluate_with_grad(self, x) -> tuple[float, np.ndarray]:
        """Value and gradient at one point: one evaluation and one gradient call."""
        if self.problem.f_and_grad is None:
            raise ValueError(f"problem {self.problem.name!r} has no gradient")
        x = np.asarray(x, dtype=np.float64).reshape(-1)
        self._check_points(x[None])
        f, g = self.problem.f_and_grad(x)
        g = np.asarray(g, dtype=np.float64).reshape(-1)
        if g.shape != x.shape:
            raise ValueError(f"gradient of shape {g.shape} for a point of shape {x.shape}")
        self.n_grads += 1
        self._record(x, float(f), self.elapsed)
        self._after_eval()
        return float(f), g

    # ---- results ---------------------------------------------------------- #
    def history(self) -> dict[str, np.ndarray]:
        """x, f, best_f (running minimum, restarted at every stage), time, stage."""
        f = np.asarray(self._f)
        stage = np.asarray(self._s, dtype=np.int64)
        best = f.copy()
        for k in range(1, len(f)):
            if stage[k] == stage[k - 1]:
                best[k] = min(best[k - 1], f[k])
        return {"x": np.asarray(self._x).reshape(-1, self.problem.dim), "f": f, "best_f": best,
                "time": np.asarray(self._t), "stage": stage}

    def result(self, method: str, seed: int | None, info: dict | None = None) -> "OptimizeResult":
        if self.best_x is None:
            raise RuntimeError("no evaluations were made")
        info = dict(info or {})
        info["timers"] = {k: round(v, 4) for k, v in self.timers.items()}
        if self.stage > 0:
            self._close_stage()
            info["stages"] = self.stages
            info["stage_switch_seconds"] = round(self.stage_switch_seconds, 3)
        if self.checkpoints:
            best = min(self.checkpoints, key=lambda c: c["value"])
            info["checkpoints"] = self.checkpoints
            info["checkpoint_seconds"] = round(self.checkpoint_seconds, 3)
            info["selected"] = {"x": best["x"], "value": best["value"], "at": best["at"], "stage": best["stage"],
                                "n_evals": best["n_evals"]}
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
            n_grad_calls=self.n_grads,
        )


@dataclasses.dataclass
class OptimizeResult:
    method: str
    problem: str
    seed: int | None
    x_best: np.ndarray          # best point of the final stage
    f_best: float
    n_evals: int
    n_rollouts: int
    elapsed: float              # wall-clock seconds, compile and checkpoints excluded
    compile_seconds: float
    history: dict[str, np.ndarray]
    info: dict[str, Any]
    n_grad_calls: int = 0

    def summary(self) -> dict[str, Any]:
        """JSON-friendly summary (no history arrays)."""
        return {
            "method": self.method,
            "problem": self.problem,
            "seed": self.seed,
            "x_best": [float(v) for v in self.x_best],
            "f_best": self.f_best,
            "n_evals": self.n_evals,
            "n_grad_calls": self.n_grad_calls,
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
                   compile_seconds=s["compile_s"], history=history, info=s["info"],
                   n_grad_calls=s.get("n_grad_calls", 0))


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
