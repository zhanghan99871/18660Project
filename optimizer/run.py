"""Run one black-box optimizer on the swarm objective (Exp1 setting by default).

    python -m optimizer.run --method cmaes --seed 0
    python -m optimizer.run --method bo --seed 0
    python -m optimizer.run --method random --seed 0
    python -m optimizer.run --method diffevo --seed 0
    python -m optimizer.run --method cmaes --mask no_alignment_cohesion     # 3-D ablation
    python -m optimizer.run --method bo --evals 60 --tag quick
    python -m optimizer.run --method cmaes -N 50 --validate val_id

Defaults follow Exp1 (doc §8.2): fixed controller, hard simulator, the
`exp1_train` split (M = 16 episodes, common random numbers), 300 evaluations.
After the run the best parameters are evaluated on `--validate` (val_id) next
to the hand-tuned rule.

Output in results/optimizer/<method>/<timestamp>_seed<S>[_tag]/:
    result.json       best theta, weights, loss, evaluations, rollouts, wall-clock, method info
    history.npz       every evaluated theta, its loss, best-so-far, time
    convergence.png   best-so-far loss vs evaluations and vs wall-clock
    validation.json   metrics of the best rule and the hand-tuned rule on --validate
    config.yaml, meta.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from swarm.config import DATA_ROOT, RESULTS_ROOT, configure_jax, load_frozen, load_sim_params

configure_jax("float64")

import jax.numpy as jnp  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from experiments.common import make_run_dir  # noqa: E402
from optimizer.bayesopt import bayesopt  # noqa: E402
from optimizer.budget import Budget, OptimizeResult  # noqa: E402
from optimizer.cmaes import cmaes  # noqa: E402
from optimizer.diffevo import diffusion_evolution  # noqa: E402
from optimizer.random_search import random_search  # noqa: E402
from optimizer.swarm_problem import swarm_problem  # noqa: E402
from swarm.controllers import MASKS, ControllerSpec, unpack, weights_from_logits  # noqa: E402
from swarm.datasets import get_split, load_data_config  # noqa: E402
from swarm.metrics import evaluate, summarize  # noqa: E402
from swarm.model import SimSpec, episodes_from_batch  # noqa: E402

METHODS = {"random": random_search, "cmaes": cmaes, "bo": bayesopt, "diffevo": diffusion_evolution}

# reference palette (dataviz skill): series slot 1, text inks, recessive grid
SERIES = "#257de0"
TEXT, TEXT_2, GRID, POINTS = "#191919", "#666666", "#e6e6e6", "#b3b3b3"


def _parse(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", choices=sorted(METHODS), default="cmaes")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--evals", type=int, default=300, help="objective evaluations (Exp1: 300)")
    ap.add_argument("--seconds", type=float, help="optional wall-clock limit (compile excluded)")
    ap.add_argument("--split", default="exp1_train", help="training split (Exp1: exp1_train, M = 16)")
    ap.add_argument("--mask", choices=sorted(MASKS), default="full",
                    help="behavior mask; no_alignment_cohesion is the 3-D Exp1 ablation")
    ap.add_argument("-N", "--n-agents", type=int, help="agents per episode (default: the split's own N)")
    ap.add_argument("--size-setting", choices=["fixed_area", "fixed_density"])
    ap.add_argument("--p", type=float, default=1.0, help="informed fraction")
    ap.add_argument("--horizon", type=int, help="override the split horizon (quick looks only)")
    ap.add_argument("--validate", default="val_id", help="split for the final check, or 'none'")
    ap.add_argument("--safety-weight", type=float,
                    help="collision, obstacle and boundary loss weights for training (default: configs/base.yaml, 10); "
                         "validation metrics keep the config weights")
    # method options
    ap.add_argument("--sigma0", type=float, default=1.0, help="CMA-ES initial step size")
    ap.add_argument("--popsize", type=int,
                    help="CMA-ES population (default 4 + floor(3 ln d)); diffusion evolution population (40)")
    ap.add_argument("--x0", default="random", choices=["random", "center"], help="CMA-ES start point")
    ap.add_argument("--n-init", type=int, default=10, help="BO initial Sobol points")
    ap.add_argument("--log-y", action="store_true", help="BO: model log(loss)")
    ap.add_argument("--batch-size", type=int, default=8, help="random search batch size")
    ap.add_argument("--rounds", type=int, help="diffusion evolution rounds (default evals // popsize)")
    ap.add_argument("--noise", type=float, default=1.0, help="diffusion evolution DDIM noise multiplier")
    ap.add_argument("--temperature", type=float, default=0.1, help="diffusion evolution fitness temperature")
    ap.add_argument("--schedule", choices=["cosine", "linear"], default="cosine",
                    help="diffusion evolution alpha schedule")
    ap.add_argument("--tag")
    ap.add_argument("--data-dir", type=Path, default=DATA_ROOT)
    ap.add_argument("--data-config", type=Path)
    ap.add_argument("--results-root", type=Path, default=RESULTS_ROOT)
    return ap.parse_args(argv)


def _method_kwargs(args) -> dict:
    if args.method == "cmaes":
        return {"sigma0": args.sigma0, "popsize": args.popsize, "x0": args.x0}
    if args.method == "bo":
        return {"n_init": args.n_init, "log_y": args.log_y}
    if args.method == "diffevo":
        kw = {"rounds": args.rounds, "noise": args.noise, "temperature": args.temperature,
              "schedule": args.schedule}
        return kw | ({"popsize": args.popsize} if args.popsize else {})
    return {"batch_size": args.batch_size}


def full_logits(theta, controller: ControllerSpec) -> np.ndarray:
    """All 5 behavior logits from a fixed-controller theta (masked entries are 0)."""
    _, b = unpack(jnp.asarray(theta), controller)
    return np.asarray(b)


def main(argv: list[str] | None = None) -> Path:
    args = _parse(argv)
    sim = load_sim_params()
    cfg = load_data_config(args.data_config)
    controller = ControllerSpec("fixed", MASKS[args.mask])
    loss_weights = None
    if args.safety_weight is not None:
        loss_weights = {k: args.safety_weight for k in ("collision", "obstacle", "boundary")}
    problem = swarm_problem(args.split, controller, sim, cfg, args.data_dir, p=args.p,
                            n_agents=args.n_agents, size_setting=args.size_setting, horizon=args.horizon,
                            loss_weights=loss_weights)
    budget = Budget(max_evals=args.evals, max_seconds=args.seconds)

    tag = f"seed{args.seed}" + (f"_{args.tag}" if args.tag else "")
    run_cfg = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    run_dir = make_run_dir(f"optimizer/{args.method}", run_cfg, args.results_root, tag)
    print(f"{args.method} on {problem.name}: d={problem.dim}, M={problem.rollouts_per_eval}, "
          f"budget={args.evals} evals" + (f" / {args.seconds}s" if args.seconds else ""))

    result = METHODS[args.method](problem, budget, seed=args.seed, **_method_kwargs(args))
    b = full_logits(result.x_best, controller)
    weights = weights_from_logits(b, sim.controller.w_max, controller.mask)
    result.info["parameter_names"] = problem.info["parameter_names"]
    result.info["logits_all"] = b.tolist()
    result.info["weights"] = weights.tolist()
    result.info["mask"] = list(controller.mask)
    result.info["loss_weights"] = problem.info["loss_weights"]
    result.save(run_dir)
    plot_convergence(result, run_dir / "convergence.png")

    print(f"best loss {result.f_best:.5f} after {result.n_evals} evals ({result.n_rollouts} rollouts), "
          f"{result.elapsed:.1f}s (+{result.compile_seconds:.1f}s compile)")
    print(f"best weights (sep ali coh goal obs): {np.round(weights, 3).tolist()}")

    if args.validate and args.validate.lower() != "none":
        report = validate(result.x_best, controller, args, sim, cfg)
        with open(run_dir / "validation.json", "w") as fh:
            json.dump(report, fh, indent=2)
        keys = ("success_and_collision_free", "success_rate", "collision_free_rate", "arrival", "task_loss")
        print(f"\nvalidation on {args.validate} ({report['episodes']} episodes):")
        print(f"  {'rule':12s} " + " ".join(f"{k.replace('success_and_collision_free', 'succ&cf'):>20s}" for k in keys))
        for name in ("optimized", "hand_tuned"):
            print(f"  {name:12s} " + " ".join(f"{report[name][k]:20.4f}" for k in keys))
    print(f"\nresults: {run_dir}")
    return run_dir


def validate(theta: np.ndarray, controller: ControllerSpec, args, sim, cfg) -> dict:
    """Evaluate the optimized rule (theta under its own mask) and the hand-tuned rule."""
    batch, meta = get_split(args.validate, sim, cfg, args.data_dir, args.n_agents, args.size_setting)
    eps = episodes_from_batch(batch, p=args.p)
    spec = SimSpec(sim, controller, horizon=args.horizon or meta["horizon"])
    hand = load_frozen()["b_hand"]
    return {
        "split": args.validate,
        "episodes": batch.n_episodes,
        "optimized": summarize(evaluate(jnp.asarray(theta), eps, spec), spec),
        "hand_tuned": summarize(evaluate(jnp.asarray(hand), eps, spec.replace(
            controller=ControllerSpec("fixed"))), spec),
    }


def plot_convergence(result: OptimizeResult, path: Path) -> Path:
    """Best-so-far loss against evaluations and against wall-clock (two panels, one axis each)."""
    h = result.history
    evals = np.arange(1, len(h["f"]) + 1)
    log = bool(np.all(h["f"] > 0))
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))
    for ax, x, label in ((axes[0], evals, "evaluations"), (axes[1], h["time"], "wall-clock seconds (compile excluded)")):
        ax.scatter(x, h["f"], s=9, color=POINTS, linewidths=0, label="evaluated", zorder=1)
        ax.plot(x, h["best_f"], color=SERIES, lw=2, drawstyle="steps-post", label="best so far", zorder=2)
        ax.set_xlabel(label, color=TEXT_2)
        if log:
            ax.set_yscale("log")
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=TEXT_2, labelsize=8)
    axes[0].set_ylabel("training loss", color=TEXT_2)
    axes[0].legend(frameon=False, fontsize=8, labelcolor=TEXT)
    fig.suptitle(f"{result.method}, seed {result.seed}: best {result.f_best:.4f} after {result.n_evals} evaluations",
                 color=TEXT, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


if __name__ == "__main__":
    main()
