"""Run CMA-ES or L-BFGS-B on the 25-D adaptive rule: one cell of the Exp2 2x3 matrix.

    python -m optimizer.run_adaptive --method cmaes  --sim hard --seconds 900
    python -m optimizer.run_adaptive --method lbfgsb --sim hard --seconds 900
    python -m optimizer.run_adaptive --method lbfgsb --sim fixed_soft --seconds 900
    python -m optimizer.run_adaptive --method lbfgsb --sim continuation --seconds 900
    python -m optimizer.run_adaptive --method cmaes  --sim continuation --start 2 --seed 1
    python -m optimizer.run_adaptive --method cmaes  --sim hard --controller time       # Time-25 control
    python -m optimizer.run_adaptive --method cmaes  --sim hard --safety-weight 100     # lambda_c = lambda_o = lambda_b

Exp2 (doc §8.2): controller Adaptive-25 (or Time-25), training split exp2_train
(M = 32), the same wall-clock budget B_run for every run (--seconds), start
point i with seed i:
  start 1  (0, b_F*): A = 0 and the best Exp1 fixed rule, so the adaptive rule
           starts exactly at it
  start 2/3 that point plus a fixed perturbation (N(0, 0.5^2), clipped), the
           same for every method and schedule

b_F* comes from --init: auto (default: the latest full-mask phase-1 CMA-ES run
trained with the same --p and safety weight, preferring the Exp1 split for
p = 1; else the hand-tuned rule), hand, phase1, or the path of a phase-1 run
folder.

During the run, the hard-simulator validation loss at full horizon is checked
every --checkpoint-every of the budget. The clock is paused meanwhile, and the
cost is reported separately. The checkpoint loss is the run's own task loss
(its --safety-weight included) without lambda_R. The checkpoint with the lowest
validation loss is the *selected* rule. At the end, the selected rule, the
start rule and the hand-tuned rule are evaluated on --validate; these metrics,
task_loss included, always use the config's loss weights.

Output in results/optimizer_phase2/<method>_<sim>[_time]/<timestamp>_seed<S>_start<i>[_tag]/:
    result.json       final-stage best theta, selected theta, evaluations, gradient calls, rollouts,
                      wall-clock, compile / stage-switch / checkpoint seconds, stages, checkpoints
    history.npz       every evaluated theta, its stage objective, best-so-far per stage, time, stage
    convergence.png   stage objective vs wall-clock (stage boundaries marked) and validation checkpoints
    validation.json   metrics of the selected, start and hand-tuned rules on --validate
    config.yaml, meta.json
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
from pathlib import Path

import yaml

from swarm.config import DATA_ROOT, RESULTS_ROOT, configure_jax, load_frozen, load_sim_params

configure_jax("float64")

import jax.numpy as jnp  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from experiments.common import make_run_dir  # noqa: E402
from optimizer.budget import Budget, OptimizeResult  # noqa: E402
from optimizer.continuation import SCHEDULE_NAMES, make_schedule, optimize_schedule  # noqa: E402
from optimizer.swarm_problem import override_sim, parameter_names, swarm_problem, trained_loss_weights  # noqa: E402
from swarm.controllers import ControllerSpec, unpack, warm_start, weights_from_logits  # noqa: E402
from swarm.datasets import get_split, load_data_config  # noqa: E402
from swarm.metrics import evaluate, summarize  # noqa: E402
from swarm.model import SimSpec, episodes_from_batch  # noqa: E402

SERIES, VALID = "#257de0", "#f47230"

# lambda_R on ||A||_F^2 for CMA-ES runs unless --l2-reg is given: 3x the
# config value (1e-3). In a sweep over {1e-3, 3e-3, 1e-2, 3e-2} on the hard cell
# it gave the lowest validation loss and kept ||A|| at about 4 instead of 6
# (docs/optimizer_phase2.md, section 10.1). L-BFGS-B keeps the config value.
CMAES_L2_REG = 0.003
TEXT, TEXT_2, GRID, REF = "#191919", "#666666", "#e6e6e6", "#404040"


def _parse(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", choices=["cmaes", "lbfgsb"], default="cmaes")
    ap.add_argument("--sim", choices=SCHEDULE_NAMES, default="hard", help="simulator schedule")
    ap.add_argument("--controller", choices=["adaptive", "time"], default="adaptive")
    ap.add_argument("--seconds", type=float, default=900.0, help="wall-clock budget B_run (compile excluded)")
    ap.add_argument("--evals", type=int, help="evaluation budget (instead of / in addition to --seconds)")
    ap.add_argument("--no-time-limit", action="store_true", help="use only --evals")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--start", type=int, choices=[1, 2, 3], default=1, help="start point (1 = warm start)")
    ap.add_argument("--start-scale", type=float, default=0.5, help="perturbation std for starts 2 and 3")
    ap.add_argument("--init", default="auto", help="b_F*: auto, hand, phase1, or a phase-1 run folder")
    ap.add_argument("--split", default="exp2_train")
    ap.add_argument("--validate", default="val_id", help="validation split for checkpoints and the final check, or 'none'")
    ap.add_argument("--checkpoint-every", type=float, default=0.1, help="fraction of the budget between checkpoints")
    ap.add_argument("--l2-reg", type=float,
                    help=f"lambda_R on ||A||^2 in the training loss (default: {CMAES_L2_REG} for CMA-ES, "
                         "configs/base.yaml for L-BFGS-B)")
    ap.add_argument("--safety-weight", type=float,
                    help="set the collision, obstacle and boundary loss weights (lambda_c, lambda_o, lambda_b) "
                         "for this run's training and checkpoints (default: configs/base.yaml)")
    ap.add_argument("--sigma0", type=float, default=1.0, help="CMA-ES initial step size")
    ap.add_argument("--popsize", type=int, help="CMA-ES population (default 13 for 25-D)")
    ap.add_argument("--cma-inherit", choices=["full", "mean"], default="full", help="CMA-ES state at stage switches")
    ap.add_argument("--maxcor", type=int, default=10, help="L-BFGS-B memory")
    ap.add_argument("--restarts", action="store_true", help="L-BFGS-B: restart near the best point on early termination")
    ap.add_argument("--restart-scale", type=float, default=0.5)
    ap.add_argument("-N", "--n-agents", type=int)
    ap.add_argument("--size-setting", choices=["fixed_area", "fixed_density"])
    ap.add_argument("--p", type=float, default=1.0, help="informed fraction")
    ap.add_argument("--horizon", type=int, help="override the full horizon T (quick looks only)")
    ap.add_argument("--tag")
    ap.add_argument("--data-dir", type=Path, default=DATA_ROOT)
    ap.add_argument("--data-config", type=Path)
    ap.add_argument("--results-root", type=Path, default=RESULTS_ROOT)
    return ap.parse_args(argv)


# --------------------------------------------------------------------------- #
# Start point
# --------------------------------------------------------------------------- #
def find_phase1_logits(results_root: Path, p: float = 1.0,
                       safety_weight: float | None = None) -> tuple[np.ndarray, str] | None:
    """5 logits of the latest full-mask phase-1 CMA-ES run trained with informed fraction p.

    With safety_weight, only runs trained with that collision / obstacle /
    boundary weight count, so the warm start was optimized for the same loss.
    For p = 1 a run on the Exp1 split (exp1_train) wins, because b_F* is the
    best Exp1 rule; other fully informed runs are only the fallback.
    """
    base = Path(results_root) / "optimizer" / "cmaes"
    fallback = None
    for d in sorted(base.glob("*"), reverse=True):
        path = d / "result.json"
        if not path.exists():
            continue
        info = json.loads(path.read_text())["info"]
        if info.get("mask") != [1, 1, 1, 1, 1] or "logits_all" not in info:
            continue
        config = yaml.safe_load((d / "config.yaml").read_text()) if (d / "config.yaml").exists() else {}
        if not math.isclose(float(config.get("p") or 1.0), p):
            continue
        if safety_weight is not None and not math.isclose(trained_loss_weights(info)["collision"], safety_weight):
            continue
        found = (np.asarray(info["logits_all"], dtype=np.float64), str(d))
        if p < 1 or config.get("split", "exp1_train") == "exp1_train":
            return found
        fallback = fallback or found
    return fallback


def initial_logits(init: str, results_root: Path, p: float = 1.0,
                   safety_weight: float | None = None) -> tuple[np.ndarray, str]:
    if init == "hand":
        return load_frozen()["b_hand"], "hand-tuned (configs/frozen.yaml)"
    if init in ("auto", "phase1"):
        found = find_phase1_logits(results_root, p, safety_weight)
        if found is not None:
            return found[0], f"phase-1 CMA-ES run {found[1]}"
        setting = f"p = {p:g}" + (f" and safety weight {safety_weight:g}" if safety_weight is not None else "")
        if init == "phase1":
            raise SystemExit(f"no full-mask phase-1 CMA-ES run with {setting} under {results_root}/optimizer/cmaes")
        return load_frozen()["b_hand"], f"hand-tuned (no phase-1 CMA-ES run with {setting} found)"
    path = Path(init)
    if not (path / "result.json").exists():
        raise SystemExit(f"--init: {init!r} is not auto, hand, phase1 or a phase-1 run folder")
    info = json.loads((path / "result.json").read_text())["info"]
    if info.get("mask") != [1, 1, 1, 1, 1]:
        raise SystemExit(f"{path} used mask {info.get('mask')}; a warm start needs all 5 behaviors")
    return np.asarray(info["logits_all"], dtype=np.float64), f"phase-1 run {path}"


def start_point(b: np.ndarray, controller: ControllerSpec, index: int, scale: float, lo, hi) -> np.ndarray:
    """Start 1 = (A = 0, b); starts 2, 3 add a fixed N(0, scale^2) perturbation (same for every cell)."""
    theta = np.asarray(warm_start(jnp.asarray(b), controller), dtype=np.float64)
    if index > 1:
        theta = theta + scale * np.random.default_rng(10_000 + index).standard_normal(theta.size)
    return np.clip(theta, lo, hi)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> Path:
    args = _parse(argv)
    sim = load_sim_params()
    cfg = load_data_config(args.data_config)
    controller = ControllerSpec(args.controller)
    stages = make_schedule(args.sim, sim)
    if args.no_time_limit and args.evals is None:
        raise SystemExit("--no-time-limit needs --evals")
    budget = Budget(max_evals=args.evals, max_seconds=None if args.no_time_limit else args.seconds)

    l2_reg = args.l2_reg if args.l2_reg is not None else (
        CMAES_L2_REG if args.method == "cmaes" else sim.controller.l2_reg)
    loss_weights = None
    if args.safety_weight is not None:
        loss_weights = {k: args.safety_weight for k in ("collision", "obstacle", "boundary")}
    run_weights = dataclasses.asdict(override_sim(sim, loss_weights=loss_weights).loss.weights)

    # The full horizon: stage horizons (horizon continuation) never exceed it, and it is
    # the clock of the Time-25 basis in every stage, so omega(t) means the same throughout.
    full_T = args.horizon or get_split(args.split, sim, cfg, args.data_dir, args.n_agents,
                                       args.size_setting)[1]["horizon"]

    def make_problem(stage):
        horizon = min(stage.horizon, full_T) if stage.horizon is not None else args.horizon
        return swarm_problem(args.split, controller, sim, cfg, args.data_dir, hard=stage.hard,
                             eta=stage.eta or 0.0, p=args.p, n_agents=args.n_agents,
                             size_setting=args.size_setting, horizon=horizon, l2_reg=l2_reg,
                             loss_weights=loss_weights, clock_horizon=full_T)

    first = make_problem(stages[0])
    b, init_source = initial_logits(args.init, args.results_root, args.p, run_weights["collision"])
    x0 = start_point(b, controller, args.start, args.start_scale, first.lower, first.upper)

    validate = args.validate and args.validate.lower() != "none"
    checkpoint = None
    if validate:
        val_problem = swarm_problem(args.validate, controller, sim, cfg, args.data_dir, hard=True, p=args.p,
                                    n_agents=args.n_agents, size_setting=args.size_setting, horizon=args.horizon,
                                    l2_reg=0.0, loss_weights=loss_weights, clock_horizon=full_T)
        checkpoint = val_problem.f     # hard validation task loss (the run's weights) at full horizon, no lambda_R

    suffix = "" if args.controller == "adaptive" else f"_{args.controller}"
    tag = f"seed{args.seed}_start{args.start}" + (f"_{args.tag}" if args.tag else "")
    run_cfg = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    run_dir = make_run_dir(f"optimizer_phase2/{args.method}_{args.sim}{suffix}", run_cfg, args.results_root, tag)
    print(f"{args.method} / {args.sim} on {first.name} (d={first.dim}, M={first.rollouts_per_eval}); "
          f"budget {budget}; lambda_R = {l2_reg:g}; safety weight "
          f"{run_weights['collision']:g}; start {args.start} from {init_source}")

    options = {}
    if args.method == "cmaes":
        options["cma_options"] = {"sigma0": args.sigma0, "popsize": args.popsize}
        options["cma_inherit"] = args.cma_inherit
    else:
        options["lbfgsb_options"] = {"maxcor": args.maxcor, "restarts": args.restarts,
                                     "restart_scale": args.restart_scale}
    result = optimize_schedule(args.method, make_problem, stages, budget, seed=args.seed, x0=x0,
                               checkpoint=checkpoint, checkpoint_every=args.checkpoint_every, **options)

    selected = np.asarray(result.info["selected"]["x"]) if "selected" in result.info else result.x_best
    start_val = result.info["checkpoints"][0]["value"] if validate else None
    result.info |= {
        "controller": args.controller,
        "parameter_names": parameter_names(controller),
        "schedule_name": args.sim,
        "l2_reg": l2_reg,
        "loss_weights": run_weights,
        "context_norm": float(np.linalg.norm(np.asarray(unpack(jnp.asarray(selected), controller)[0]))),
        "start": {"index": args.start, "init": init_source, "b_fixed": b.tolist(), "theta": x0.tolist(),
                  "validation_loss": start_val},
        "selected_theta": selected.tolist(),
    }
    result.save(run_dir)
    plot_run(result, start_val, run_dir / "convergence.png")

    print(f"{result.n_evals} evaluations ({result.n_grad_calls} gradient calls, {result.n_rollouts} rollouts) "
          f"in {result.elapsed:.1f}s (+{result.compile_seconds:.1f}s compile, "
          f"{result.info.get('stage_switch_seconds', 0):.1f}s stage switches, "
          f"{result.info.get('checkpoint_seconds', 0):.1f}s checkpoints)")
    if args.method == "lbfgsb":
        print("L-BFGS-B termination per stage:", [s.get("messages") for s in result.info["schedule"]])
    if validate:
        sel = result.info["selected"]
        where = "the start point (no checkpoint improved on it)" if sel["at"] == "start" else \
            f"checkpoint at {sel['at']}, stage {sel['stage']}"
        print(f"hard validation loss: start {start_val:.5f} -> selected {sel['value']:.5f} ({where})")
        report = final_validation(selected, x0, controller, args, sim, cfg, full_T)
        with open(run_dir / "validation.json", "w") as fh:
            json.dump(report, fh, indent=2)
        keys = ("success_and_collision_free", "success_rate", "collision_free_rate", "arrival", "task_loss")
        print(f"\nvalidation on {args.validate} ({report['episodes']} episodes):")
        print(f"  {'rule':12s} " + " ".join(f"{k.replace('success_and_collision_free', 'succ&cf'):>20s}" for k in keys))
        for name in ("selected", "start", "hand_tuned"):
            print(f"  {name:12s} " + " ".join(f"{report[name][k]:20.4f}" for k in keys))
    print(f"\nresults: {run_dir}")
    return run_dir


def final_validation(selected, start, controller: ControllerSpec, args, sim, cfg, clock: int | None = None) -> dict:
    """summarize() metrics of the selected, start and hand-tuned rules on the validation split."""
    batch, meta = get_split(args.validate, sim, cfg, args.data_dir, args.n_agents, args.size_setting)
    eps = episodes_from_batch(batch, p=args.p)
    spec = SimSpec(sim, controller, horizon=args.horizon or meta["horizon"],
                   clock_horizon=clock if controller.kind == "time" else None)
    mu = None
    if controller.kind == "adaptive":
        mu = jnp.asarray(load_frozen()["mu_z_pi" if args.p < 1 else "mu_z_fi"])
    fixed = spec.replace(controller=ControllerSpec("fixed"))
    _, b_sel = unpack(jnp.asarray(selected), controller)
    return {
        "split": args.validate,
        "episodes": batch.n_episodes,
        "selected": summarize(evaluate(jnp.asarray(selected), eps, spec, 0.0, mu), spec),
        "start": summarize(evaluate(jnp.asarray(start), eps, spec, 0.0, mu), spec),
        "hand_tuned": summarize(evaluate(jnp.asarray(load_frozen()["b_hand"]), eps, fixed), spec),
        "selected_bias_weights": weights_from_logits(np.asarray(b_sel), sim.controller.w_max).tolist(),
    }


def plot_run(result: OptimizeResult, start_val: float | None, path: Path) -> Path:
    """Stage objective (best so far, per stage) and hard validation checkpoints vs wall-clock."""
    h = result.history
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    ax = axes[0]
    stages = result.info.get("schedule", [])
    for k in np.unique(h["stage"]):
        m = h["stage"] == k
        ax.plot(h["time"][m], h["best_f"][m], color=SERIES, lw=2, drawstyle="steps-post")
        label = stages[k]["label"] if k < len(stages) else f"stage {k}"
        t0 = h["time"][m][0]
        if k:
            ax.axvline(t0, color=GRID, lw=1.5)
        ax.text(t0, 1.0 - 0.07 * (k % 2), " " + label, transform=ax.get_xaxis_transform(), fontsize=8,
                color=TEXT_2, ha="left", va="top")          # staggered so short stages don't collide
    ax.set_xlabel("wall-clock seconds (compile and checkpoints excluded)", color=TEXT_2)
    ax.set_ylabel("stage objective, best so far", color=TEXT_2)
    ax.set_title("training objective (not comparable across stages)", fontsize=9, color=TEXT)
    ax = axes[1]
    cps = result.info.get("checkpoints", [])
    if cps:
        t = [c["elapsed"] for c in cps]
        v = [c["value"] for c in cps]
        ax.plot(t, v, color=VALID, lw=2, marker="o", ms=5)
        sel = result.info["selected"]
        sel_t = next(c["elapsed"] for c in cps if c["value"] == sel["value"])
        ax.plot([sel_t], [sel["value"]], marker="o", ms=10, mfc="none", mec=TEXT, mew=1.5)
        ax.annotate("selected", (sel_t, sel["value"]), xytext=(8, 8), textcoords="offset points",
                    fontsize=8, color=TEXT, ha="left", va="bottom")
        if start_val is not None:
            ax.axhline(start_val, color=REF, lw=1, ls=(0, (4, 3)))
            ax.annotate("start", (1.0, start_val), xytext=(0, 3), textcoords="offset points", fontsize=8,
                        color=TEXT_2, ha="right", va="bottom", xycoords=("axes fraction", "data"))
    ax.set_xlabel("wall-clock seconds (compile and checkpoints excluded)", color=TEXT_2)
    ax.set_ylabel("hard validation loss, full horizon", color=TEXT_2)
    ax.set_title("validation checkpoints (comparable across methods)", fontsize=9, color=TEXT)
    for a in axes:
        a.grid(True, color=GRID, lw=0.8)
        a.set_axisbelow(True)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            a.spines[side].set_color(GRID)
        a.tick_params(colors=TEXT_2, labelsize=8)
    fig.suptitle(f"{result.method} / {result.info.get('schedule_name', '')}, seed {result.seed}: "
                 f"{result.n_evals} evaluations in {result.elapsed:.0f}s", color=TEXT, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


if __name__ == "__main__":
    main()
