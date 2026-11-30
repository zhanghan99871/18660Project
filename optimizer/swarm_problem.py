"""The swarm SAA objective as a black-box `Problem` (doc §5.4, Exp1).

    F_M(theta) = (1/M) sum_m J(theta; xi_m)   (+ lambda_R ||A||^2 for matrix controllers)

over a fixed training split (common random numbers: every optimizer and every
evaluation sees the same M episodes). By default it's the Exp1 setting: the
5-D fixed controller, the hard simulator and `exp1_train` (M = 16).

Batches are evaluated in one compiled call (rollout.population_loss). JAX
compiles once per batch size, so `warmup` compiles the sizes an optimizer
announces, and smaller batches (e.g. CMA-ES's final partial generation) are
padded up to an already-compiled size instead of triggering a compile inside
the timed run. Padded rows are discarded and not counted as evaluations.

The problem also carries f_and_grad (rollout.loss_and_grad: value and
gradient of the same SAA loss through the whole rollout) for gradient methods
such as L-BFGS-B, compiled by `warmup_grad` before the clock starts. On the hard
simulator the gradient ignores the neighbor-mask jumps (piecewise-smooth
model, doc §8.2 cell D); the soft simulator (hard=False, eta > 0) is smooth.

Needs float64: call swarm.config.configure_jax("float64") before using it.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Sequence

import jax.numpy as jnp
import numpy as np

from optimizer.problem import Problem
from swarm import rollout
from swarm.config import BEHAVIORS, DATA_ROOT, SimParams, load_frozen, load_sim_params
from swarm.controllers import ControllerSpec, bounds
from swarm.datasets import DataConfig, get_split, load_data_config
from swarm.model import SimSpec, episodes_from_batch

# Compiled (and already run once) objectives, shared across Problem instances: a
# continuation stage that rebuilds a problem with an identical simulator spec and
# data shapes needs no warm-up call.
_WARMED: set = set()


def parameter_names(controller: ControllerSpec) -> list[str]:
    """Names of the entries of theta, in order (see swarm.controllers)."""
    active = [BEHAVIORS[i] for i in controller.active]
    if not controller.has_matrix:
        return [f"b_{b}" for b in active]
    inputs = (["rho", "o", "gamma", "kappa"] if controller.kind == "adaptive"
              else ["t", "t2", "sin", "cos"])
    return [f"A_{b}_{z}" for b in active for z in inputs] + [f"b_{b}" for b in active]


# result.json records the training loss weights since the --safety-weight option;
# runs saved before that were trained with the config of that time.
LEGACY_LOSS_WEIGHTS = {"goal": 1.0, "time": 1.0, "collision": 10.0, "obstacle": 10.0, "boundary": 10.0,
                       "energy": 0.05}


def trained_loss_weights(info: dict) -> dict[str, float]:
    """The task-loss weights a run was trained with, from its result.json `info`."""
    return dict(info.get("loss_weights") or LEGACY_LOSS_WEIGHTS)


def override_sim(sim: SimParams, l2_reg: float | None = None,
                 loss_weights: dict[str, float] | None = None) -> SimParams:
    """SimParams with lambda_R and / or some task-loss weights replaced (None keeps the config value)."""
    if l2_reg is not None:
        if l2_reg < 0:
            raise ValueError("l2_reg must be non-negative")
        sim = dataclasses.replace(sim, controller=dataclasses.replace(sim.controller, l2_reg=float(l2_reg)))
    if loss_weights:
        names = {f.name for f in dataclasses.fields(sim.loss.weights)}
        unknown = sorted(set(loss_weights) - names)
        if unknown:
            raise ValueError(f"unknown loss weights {unknown}; known: {sorted(names)}")
        if any(v < 0 for v in loss_weights.values()):
            raise ValueError("loss weights must be non-negative")
        weights = dataclasses.replace(sim.loss.weights, **{k: float(v) for k, v in loss_weights.items()})
        sim = dataclasses.replace(sim, loss=dataclasses.replace(sim.loss, weights=weights))
    return sim


def swarm_problem(
    split: str = "exp1_train",
    controller: ControllerSpec | None = None,
    sim: SimParams | None = None,
    cfg: DataConfig | None = None,
    data_dir: str | Path = DATA_ROOT,
    hard: bool = True,
    eta: float = 0.0,
    mu_z=None,
    p: float = 1.0,
    n_agents: int | None = None,
    size_setting: str | None = None,
    horizon: int | None = None,
    l2_reg: float | None = None,
    loss_weights: dict[str, float] | None = None,
    clock_horizon: int | None = None,
    episode_indices=None,
) -> Problem:
    """Problem over theta for one controller on one training split.

    l2_reg overrides lambda_R, the weight of ||A||_F^2 for adaptive / time
    controllers (configs/base.yaml: controller.l2_reg). Use 0.0 for the pure
    task loss, e.g. for validation checkpoints.
    loss_weights overrides task-loss weights by name (goal, time, collision,
    obstacle, boundary, energy; configs/base.yaml: loss.weights), e.g.
    {"collision": 100, "obstacle": 100, "boundary": 100}.
    clock_horizon is the T of the Time-25 basis omega(t) = [t/T, ...]. Pass
    the full horizon when `horizon` is a shorter continuation stage, so the
    basis means the same in every stage (default: `horizon`). Only the time
    controller reads it.
    episode_indices restricts the problem to these episodes of the split.
    """
    controller = controller or ControllerSpec("fixed")
    sim = override_sim(sim or load_sim_params(), l2_reg, loss_weights)
    cfg = cfg or load_data_config()
    batch, meta = get_split(split, sim, cfg, data_dir, n_agents, size_setting)
    if episode_indices is not None:            # a subset, e.g. one map's adaptation episodes (Exp3)
        batch = batch.select(np.asarray(episode_indices, dtype=np.int64))
    episodes = episodes_from_batch(batch, p=p)
    T = horizon or meta["horizon"]
    spec = SimSpec(sim, controller, hard=hard, horizon=T,
                   clock_horizon=clock_horizon if controller.kind == "time" else None)
    if controller.kind == "adaptive" and mu_z is None:
        mu_z = load_frozen()["mu_z_pi" if p < 1 else "mu_z_fi"]
    mu = None if mu_z is None else jnp.asarray(mu_z, dtype=episodes.x0.dtype)
    if not hard and eta <= 0:
        raise ValueError("the soft simulator needs eta > 0")
    lo, hi = bounds(controller, sim)
    center = 0.5 * (lo + hi)
    compiled: set[int] = set()

    def run(X: np.ndarray) -> np.ndarray:
        vals = rollout.population_loss(jnp.asarray(X, dtype=episodes.x0.dtype), episodes, spec, eta, mu)
        return np.asarray(vals, dtype=np.float64)

    def f_pop(X) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        n = len(X)
        size = min((s for s in compiled if s >= n), default=n)
        if size > n:
            X = np.vstack([X, np.repeat(X[:1], size - n, axis=0)])
        compiled.add(size)
        return run(X)[:n]

    shape_key = (spec, tuple(episodes.x0.shape), tuple(episodes.centers.shape), str(episodes.x0.dtype))

    def warmup(sizes: Sequence[int]) -> None:
        for s in sizes:
            if s not in compiled and (shape_key, "pop", s) not in _WARMED:
                run(np.tile(center, (s, 1)))
                _WARMED.add((shape_key, "pop", s))
            compiled.add(s)

    def f_and_grad(x) -> tuple[float, np.ndarray]:
        val, grad = rollout.loss_and_grad(jnp.asarray(x, dtype=episodes.x0.dtype), episodes, spec, eta, mu)
        return float(val), np.asarray(grad, dtype=np.float64)

    def warmup_grad() -> None:
        if (shape_key, "grad") not in _WARMED:
            f_and_grad(center)
            _WARMED.add((shape_key, "grad"))

    sim_name = "hard" if hard else f"soft(eta={eta})"
    subset = "" if episode_indices is None else f"[{batch.n_episodes} episodes]"
    name = f"swarm:{split}{subset}:{controller.kind}{list(controller.mask)}:N{batch.n_agents}:{sim_name}"
    info = {
        "split": split,
        "n_episodes": batch.n_episodes,
        "n_agents": batch.n_agents,
        "horizon": T,
        "clock_horizon": spec.T_clock,
        "controller": controller,
        "spec": spec,
        "eta": eta,
        "mu_z": mu,
        "p": p,
        "parameter_names": parameter_names(controller),
        "regenerated": bool(meta.get("regenerated", False)),
        "l2_reg": sim.controller.l2_reg,
        "loss_weights": dataclasses.asdict(sim.loss.weights),
    }
    return Problem(name, lo, hi, f_pop, rollouts_per_eval=batch.n_episodes, warmup=warmup, info=info,
                   f_and_grad=f_and_grad, warmup_grad=warmup_grad)
