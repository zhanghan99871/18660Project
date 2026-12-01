"""Exp3: amortized warm starts vs the zero-shot adaptive rule (doc §5.5, §6.6, §8.2).

Every Exp3 map has adaptation episodes (for solving and fine-tuning) and
held-out evaluation episodes (only for scoring). The pipeline:

  per-map solve    theta*_m = argmin F_Em(theta) + mu ||theta - theta_U||^2 on the
                   adaptation episodes of each training map: CMA-ES from theta_U
                   (sigma0 = 0.2), B_map rollouts
  amortized model  g(psi) = theta_U + W psi~ (+ b): ridge regression of the residuals
                   theta*_m - theta_U on the standardized map descriptor psi~, each
                   coordinate weighted by 1 / its spread (the doc's ||.||_D);
                   lambda_W chosen on validation maps
  fine-tuning      from theta_U (FT-U), g(psi(E)) (FT-A) or (0, b_hand) (FT-cold): CMA-ES
                   on the adaptation episodes; the best rule within each budget B is
                   scored on the evaluation episodes. U-0 and A-0 are the starts, B = 0
  oracle           mu = 0, three starts x B_oracle rollouts, the best on the adaptation
                   episodes, scored on the evaluation episodes
  report           anytime curves, Delta_U / Delta_A, budget-to-target, amortization break-even

Budgets are in rollouts (one evaluation on a map = its number of adaptation
episodes). Every step takes the informed fraction p (default 1): with p < 1 only
the episodes' informed agents see the goal, and the adaptive features are
centered with the frozen PI centering mu_z_pi, as in Exp2-PI (doc §4.5), so
theta_U must then be a rule trained at that p. Every search evaluates its start point first, and that evaluation
counts towards the budget, so "the best rule within budget B" is never worse
than the start on the adaptation episodes, and B = 0 is the start itself.
"""

from __future__ import annotations

import dataclasses
import functools
import time
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from optimizer.budget import Budget
from optimizer.cmaes import cmaes
from optimizer.problem import Problem
from optimizer.swarm_problem import swarm_problem
from swarm.config import load_frozen
from swarm.controllers import ControllerSpec, bounds, warm_start
from swarm.datasets import get_split
from swarm.descriptors import DESCRIPTOR_NAMES, DescriptorScaler, map_descriptor, map_spec_from_batch
from swarm.maps import SCENARIOS
from swarm.metrics import evaluate, summarize
from swarm.model import SimSpec, episodes_from_batch

ADAPTIVE = ControllerSpec("adaptive")
METHODS = ("U-0", "A-0", "FT-cold", "FT-U", "FT-A")
START_OF = {"U-0": "U", "A-0": "A", "FT-cold": "cold", "FT-U": "U", "FT-A": "A"}
FINE_TUNED = ("FT-cold", "FT-U", "FT-A")
EVAL_KEYS = ("task_loss", "success_and_collision_free", "success_rate", "collision_free_rate", "arrival",
             "pair_events", "obstacle_events", "completion_time_s")


# --------------------------------------------------------------------------- #
# Maps and their episodes
# --------------------------------------------------------------------------- #
@dataclasses.dataclass(frozen=True)
class MapEpisodes:
    """One Exp3 map: its adaptation and evaluation episodes (indices into the split) and psi(E)."""

    split: str
    map_id: int
    scenario: str
    adapt: tuple[int, ...]
    eval: tuple[int, ...]
    psi: tuple[float, ...]


@functools.lru_cache(maxsize=8)
def _split(split: str, sim, cfg, data_dir: str):
    return get_split(split, sim, cfg, Path(data_dir))


def split_maps(split: str, sim, cfg, data_dir, map_ids=None) -> list[MapEpisodes]:
    """The maps of an Exp3 split (roles adapt / eval), optionally only the given map ids."""
    batch, meta = _split(split, sim, cfg, str(data_dir))
    roles = list(meta.get("role_names", ()))
    if "adapt" not in roles or "eval" not in roles:
        raise ValueError(f"split {split!r} has roles {roles}; Exp3 needs 'adapt' and 'eval' episodes per map")
    r_adapt, r_eval = roles.index("adapt"), roles.index("eval")
    wanted = None if map_ids is None else set(int(m) for m in map_ids)
    out = []
    for m in sorted(set(int(v) for v in batch.map_index)):
        if wanted is not None and m not in wanted:
            continue
        idx = np.flatnonzero(batch.map_index == m)
        spec = map_spec_from_batch(batch, int(idx[0]))
        psi = map_descriptor(spec, sim, cfg.descriptor_resolution, cfg.gap_cap)
        out.append(MapEpisodes(split, m, SCENARIOS[int(batch.scenario_id[idx[0]])],
                               tuple(int(i) for i in idx[batch.role[idx] == r_adapt]),
                               tuple(int(i) for i in idx[batch.role[idx] == r_eval]),
                               tuple(float(v) for v in psi)))
    if wanted is not None and len(out) < len(wanted):
        missing = sorted(wanted - {m.map_id for m in out})
        raise ValueError(f"split {split!r} has no maps {missing}")
    return out


# --------------------------------------------------------------------------- #
# Problems
# --------------------------------------------------------------------------- #
def with_proximal(problem: Problem, center, mu: float) -> Problem:
    """problem + mu ||theta - center||^2 (value and gradient)."""
    if not mu:
        return problem
    c = np.asarray(center, dtype=np.float64)

    def f_pop(X):
        X = np.asarray(X, dtype=np.float64)
        return problem.f_pop(X) + mu * np.sum((X - c) ** 2, axis=1)

    def f_and_grad(x):
        v, g = problem.f_and_grad(x)
        d = np.asarray(x, dtype=np.float64) - c
        return float(v) + mu * float(d @ d), np.asarray(g) + 2.0 * mu * d

    return dataclasses.replace(problem, name=f"{problem.name}+{mu:g}|theta-c|^2", f_pop=f_pop,
                               f_and_grad=f_and_grad if problem.f_and_grad is not None else None,
                               info={**problem.info, "proximal": {"mu": mu, "center": c.tolist()}})


def map_problem(m: MapEpisodes, sim, cfg, data_dir, role: str = "adapt", center=None, mu: float = 0.0,
                horizon: int | None = None, loss_weights: dict | None = None, p: float = 1.0) -> Problem:
    """The hard task loss of the adaptive rule on one map's adaptation (or evaluation) episodes.

    No lambda_R: the per-map objective's regularizer is the proximal term mu ||theta - center||^2.
    With p < 1 only the informed agents see the goal, and the features use the PI centering.
    """
    idx = m.adapt if role == "adapt" else m.eval
    base = swarm_problem(m.split, ADAPTIVE, sim, cfg, data_dir, hard=True, p=p, horizon=horizon, l2_reg=0.0,
                         loss_weights=loss_weights, episode_indices=idx)
    return with_proximal(base, center, mu) if mu else base


def cold_start(sim) -> np.ndarray:
    """(A = 0, b_hand): the hand-tuned fixed rule as an adaptive parameter vector."""
    return np.asarray(warm_start(jnp.asarray(load_frozen()["b_hand"]), ADAPTIVE), dtype=np.float64)


def box(sim) -> tuple[np.ndarray, np.ndarray]:
    lo, hi = bounds(ADAPTIVE, sim)
    return np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64)


# --------------------------------------------------------------------------- #
# Local search with anytime budgets
# --------------------------------------------------------------------------- #
@dataclasses.dataclass
class SearchResult:
    """Every point a search evaluated, the start first, and their objective values."""

    xs: np.ndarray            # (n, d)
    fs: np.ndarray            # (n,)
    rollouts_per_eval: int
    seconds: float            # wall-clock of the whole search, compilation included
    ts: np.ndarray | None = None   # (n,) seconds since the search started at each evaluation, compilation excluded

    @property
    def start(self) -> np.ndarray:
        return self.xs[0]

    @property
    def rollouts(self) -> int:
        return len(self.fs) * self.rollouts_per_eval

    def best_within(self, rollouts: int) -> tuple[np.ndarray, float | None, int]:
        """(theta, its objective, evaluations used) of the best point within a rollout budget.

        Budget 0 is the start, not yet evaluated (objective None). A run with a
        larger budget contains every smaller budget's run as a prefix, so one
        run serves every budget.
        """
        n = min(int(rollouts) // self.rollouts_per_eval, len(self.fs))
        if n < 1:
            return self.start.copy(), None, 0
        k = int(np.argmin(self.fs[:n]))
        return self.xs[k].copy(), float(self.fs[k]), n

    def trace(self) -> dict:
        """The objective and elapsed time of every evaluation, for convergence and wall-clock plots."""
        ts = self.ts if self.ts is not None else np.full(len(self.fs), np.nan)
        return {"f": [float(f"{v:.6g}") for v in self.fs], "t": [round(float(v), 3) for v in ts],
                "rollouts_per_eval": self.rollouts_per_eval}


def local_search(problem: Problem, x0, rollouts: int, sigma0: float, seed: int,
                 popsize: int | None = None) -> SearchResult:
    """Evaluate x0, then CMA-ES from x0 on the rest of the budget (no restarts: a local search)."""
    rpe = problem.rollouts_per_eval
    x0 = np.clip(np.asarray(x0, dtype=np.float64), problem.lower, problem.upper)
    n_total = int(rollouts) // rpe
    if n_total < 1:                                   # budget 0: the start, not evaluated
        return SearchResult(x0[None, :], np.zeros(0), rpe, 0.0, np.zeros(0))
    t0 = time.perf_counter()
    if problem.warmup is not None:                    # compile the single-point call outside the timed trace
        problem.warmup([1])
    t1 = time.perf_counter()
    xs, fs = [x0], [problem.f(x0)]
    ts = [time.perf_counter() - t1]
    if n_total > 1:
        result = cmaes(problem, Budget(max_evals=n_total - 1), seed=seed, x0=x0, sigma0=sigma0, popsize=popsize,
                       restarts=False)
        xs += list(result.history["x"])
        fs += list(result.history["f"])
        ts += list(ts[0] + np.asarray(result.history["time"]))
    return SearchResult(np.asarray(xs), np.asarray(fs, dtype=np.float64), rpe, time.perf_counter() - t0,
                        np.asarray(ts, dtype=np.float64))


# --------------------------------------------------------------------------- #
# Evaluation on held-out episodes
# --------------------------------------------------------------------------- #
def evaluate_on(m: MapEpisodes, theta, sim, cfg, data_dir, role: str = "eval",
                horizon: int | None = None, p: float = 1.0) -> dict:
    """summarize() metrics of an adaptive rule on one map's evaluation (or adaptation) episodes, at p."""
    batch, meta = _split(m.split, sim, cfg, str(data_dir))
    idx = np.asarray(m.eval if role == "eval" else m.adapt, dtype=np.int64)
    eps = episodes_from_batch(batch.select(idx), p=p)
    spec = SimSpec(sim, ADAPTIVE, hard=True, horizon=horizon or meta["horizon"])
    mu = jnp.asarray(load_frozen()["mu_z_pi" if p < 1 else "mu_z_fi"])
    s = summarize(evaluate(jnp.asarray(theta), eps, spec, 0.0, mu), spec)
    return {k: s[k] for k in EVAL_KEYS}


# --------------------------------------------------------------------------- #
# Per-map solves (training maps)
# --------------------------------------------------------------------------- #
def solve_map(m: MapEpisodes, theta_u, mu: float, rollouts: int, sigma0: float, seed: int, sim, cfg, data_dir,
              popsize: int | None = None, horizon: int | None = None, loss_weights: dict | None = None,
              p: float = 1.0) -> dict:
    """theta*_m: CMA-ES from theta_U on F_E + mu ||theta - theta_U||^2 over the map's adaptation episodes."""
    problem = map_problem(m, sim, cfg, data_dir, "adapt", theta_u, mu, horizon, loss_weights, p)
    search = local_search(problem, theta_u, rollouts, sigma0, seed + m.map_id, popsize)
    theta, value, n = search.best_within(rollouts)
    return {"split": m.split, "map_id": m.map_id, "scenario": m.scenario, "psi": list(m.psi),
            "theta_star": theta.tolist(), "objective_start": float(search.fs[0]) if len(search.fs) else None,
            "objective_best": value, "distance_from_theta_u": float(np.linalg.norm(theta - np.asarray(theta_u))),
            "evals": n, "rollouts": n * problem.rollouts_per_eval, "seconds": round(search.seconds, 2),
            "trace": search.trace()}


# --------------------------------------------------------------------------- #
# The amortized model g(psi) = theta_U + b + W psi~
# --------------------------------------------------------------------------- #
@dataclasses.dataclass
class AmortizedModel:
    theta_u: np.ndarray           # (d,)
    W: np.ndarray                 # (d, k)
    b: np.ndarray                 # (d,), zero unless fitted with an intercept
    scaler: DescriptorScaler
    lam: float
    lower: np.ndarray
    upper: np.ndarray

    def predict(self, psi) -> np.ndarray:
        """theta(E) for one raw descriptor (k,) or a batch (M, k), clipped to the search box."""
        z = self.scaler.transform(np.asarray(psi, dtype=np.float64))
        theta = self.theta_u + self.b + z @ self.W.T
        return np.clip(theta, self.lower, self.upper)

    def to_dict(self) -> dict:
        return {"theta_u": self.theta_u.tolist(), "W": self.W.tolist(), "b": self.b.tolist(),
                "scaler": self.scaler.to_dict(), "lam": self.lam, "lower": self.lower.tolist(),
                "upper": self.upper.tolist(), "descriptor_names": list(DESCRIPTOR_NAMES)}

    @classmethod
    def from_dict(cls, d: dict) -> "AmortizedModel":
        return cls(np.asarray(d["theta_u"]), np.asarray(d["W"]), np.asarray(d["b"]),
                   DescriptorScaler.from_dict(d["scaler"]), float(d["lam"]), np.asarray(d["lower"]),
                   np.asarray(d["upper"]))


def fit_ridge(psi, theta_star, theta_u, lam: float, lower, upper, intercept: bool = False,
              min_scale: float = 1e-8) -> AmortizedModel:
    """Closed-form ridge regression of theta*_m - theta_U on the standardized descriptors.

    Coordinate j minimizes sum_m ((psi~_m . w_j - y_mj) / s_j)^2 + lam ||w_j||^2, with
    s_j the spread of the residuals y_.j over the training maps (the doc's per-coordinate
    standardization D), so w_j = (Z'Z + lam s_j^2 I)^-1 Z' y_j. The descriptors are
    centered on the training maps, so an intercept (the mean residual) does not change W.
    """
    psi = np.asarray(psi, dtype=np.float64)
    Y = np.asarray(theta_star, dtype=np.float64) - np.asarray(theta_u, dtype=np.float64)
    if psi.ndim != 2 or Y.shape[0] != psi.shape[0]:
        raise ValueError("need one descriptor row per per-map solution")
    if lam < 0:
        raise ValueError("lambda_W must be non-negative")
    scaler = DescriptorScaler.fit(psi)
    Z = scaler.transform(psi)
    b = Y.mean(axis=0) if intercept else np.zeros(Y.shape[1])
    s = Y.std(axis=0)
    s = np.where(s > min_scale, s, 1.0)
    G, ZY = Z.T @ Z, Z.T @ (Y - b)
    W = np.stack([np.linalg.lstsq(G + lam * s[j] ** 2 * np.eye(Z.shape[1]), ZY[:, j], rcond=None)[0]
                  for j in range(Y.shape[1])])
    return AmortizedModel(np.asarray(theta_u, dtype=np.float64), W, b, scaler, float(lam),
                          np.asarray(lower, dtype=np.float64), np.asarray(upper, dtype=np.float64))


# --------------------------------------------------------------------------- #
# Fine-tuning and the oracle on test maps
# --------------------------------------------------------------------------- #
def starts_for(m: MapEpisodes, model: AmortizedModel, sim) -> dict[str, np.ndarray]:
    return {"U": model.theta_u.copy(), "A": model.predict(np.asarray(m.psi)), "cold": cold_start(sim)}


def finetune_map(m: MapEpisodes, model: AmortizedModel, methods, budgets, sigma0: float, seed: int, sim, cfg,
                 data_dir, ft_mu: float = 0.0, popsize: int | None = None, horizon: int | None = None,
                 loss_weights: dict | None = None, traces: dict | None = None, p: float = 1.0) -> list[dict]:
    """One row per method and budget: the best rule within the budget, scored on the evaluation episodes.

    U-0 and A-0 are zero-shot (one row, budget 0). The fine-tuned methods run one
    CMA-ES search of the largest budget, whose prefixes give the smaller budgets.
    With `traces` (a dict), each fine-tuned method's search trace is stored in it.
    """
    budgets = sorted(set(int(b) for b in budgets))
    starts = starts_for(m, model, sim)
    rows, scored = [], {}

    def score(theta):
        key = np.asarray(theta).tobytes()
        if key not in scored:
            scored[key] = evaluate_on(m, theta, sim, cfg, data_dir, horizon=horizon, p=p)
        return scored[key]

    for method in methods:
        x0 = starts[START_OF[method]]
        if method not in FINE_TUNED:
            rows.append({"map_id": m.map_id, "split": m.split, "scenario": m.scenario, "method": method, "budget": 0,
                         "rollouts_used": 0, "objective_adapt": None, "theta": x0.tolist(), **score(x0)})
            continue
        problem = map_problem(m, sim, cfg, data_dir, "adapt", x0, ft_mu, horizon, loss_weights, p)
        search = local_search(problem, x0, max(budgets), sigma0, seed + m.map_id, popsize)
        if traces is not None:
            traces[method] = search.trace() | {"seconds": round(search.seconds, 2)}
        for B in budgets:
            theta, value, n = search.best_within(B)
            rows.append({"map_id": m.map_id, "split": m.split, "scenario": m.scenario, "method": method, "budget": B,
                         "rollouts_used": n * problem.rollouts_per_eval, "objective_adapt": value,
                         "theta": theta.tolist(), **score(theta)})
    return rows


def oracle_map(m: MapEpisodes, model: AmortizedModel, rollouts: int, sigma0: float, seed: int, sim, cfg, data_dir,
               popsize: int | None = None, horizon: int | None = None, loss_weights: dict | None = None,
               p: float = 1.0) -> dict:
    """theta_oracle: mu = 0 searches from theta_U, g(psi) and (0, b_hand); the best on the adaptation episodes."""
    problem = map_problem(m, sim, cfg, data_dir, "adapt", horizon=horizon, loss_weights=loss_weights, p=p)
    runs = {}
    t0 = time.perf_counter()
    for name, x0 in starts_for(m, model, sim).items():
        search = local_search(problem, x0, rollouts, sigma0, seed + m.map_id, popsize)
        theta, value, n = search.best_within(rollouts)
        runs[name] = {"theta": theta, "objective_adapt": value, "rollouts": n * problem.rollouts_per_eval}
    best = min(runs, key=lambda k: runs[k]["objective_adapt"])
    return {"map_id": m.map_id, "split": m.split, "scenario": m.scenario, "best_start": best,
            "theta": runs[best]["theta"].tolist(), "objective_adapt": runs[best]["objective_adapt"],
            "objective_adapt_by_start": {k: v["objective_adapt"] for k, v in runs.items()},
            "rollouts": sum(v["rollouts"] for v in runs.values()), "budget_per_start": int(rollouts),
            "seconds": round(time.perf_counter() - t0, 2),
            **evaluate_on(m, runs[best]["theta"], sim, cfg, data_dir, horizon=horizon, p=p)}


# --------------------------------------------------------------------------- #
# Report quantities
# --------------------------------------------------------------------------- #
def quantiles(values) -> dict:
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=np.float64)
    if v.size == 0:
        return {"median": None, "q25": None, "q75": None, "n": 0}
    q25, med, q75 = np.percentile(v, [25, 50, 75])
    return {"median": float(med), "q25": float(q25), "q75": float(q75), "n": int(v.size)}


def budget_to_target(rows: list[dict], target: float) -> float:
    """Smallest budget whose evaluation task loss is <= target (inf if never; zero-shot rows have budget 0)."""
    hits = [r["budget"] for r in rows if r["task_loss"] <= target]
    return float(min(hits)) if hits else float("inf")


def map_report(rows: list[dict], oracle: dict | None, target_factor: float) -> dict:
    """Per-map gaps and budgets-to-target for the rows of one map."""
    by_method = {}
    for r in rows:
        by_method.setdefault(r["method"], []).append(r)
    out = {"map_id": rows[0]["map_id"], "split": rows[0]["split"], "scenario": rows[0]["scenario"]}
    if oracle is None:
        return out
    target = target_factor * oracle["task_loss"]
    out |= {"oracle_task_loss": oracle["task_loss"], "target": target}
    for method, rs in by_method.items():
        out[f"budget_to_target:{method}"] = budget_to_target(rs, target)
    zero = {r["method"]: r for r in rows if r["budget"] == 0}
    if "U-0" in zero:
        out["delta_U"] = zero["U-0"]["task_loss"] - oracle["task_loss"]
    if "A-0" in zero:
        out["delta_A"] = zero["A-0"]["task_loss"] - oracle["task_loss"]
    return out


def break_even(offline_rollouts: float | None, b_u: float, b_a: float) -> float | None:
    """Maps after which the offline per-map solves pay off: C_off / (B_FT-U - B_FT-A), if FT-A is cheaper."""
    if offline_rollouts is None or not (np.isfinite(b_u) and np.isfinite(b_a)) or b_u <= b_a:
        return None
    return float(offline_rollouts / (b_u - b_a))
