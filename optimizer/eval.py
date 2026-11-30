"""Evaluate and animate the best rule of an optimizer run (by default the latest one).

    python -m optimizer.eval --method cmaes                  # latest CMA-ES run, its own settings
    python -m optimizer.eval --method bo --hand-tuned        # also render the hand-tuned rule on the same maps
    python -m optimizer.eval --method cmaes --splits test_id,test_ood --per-scenario 2 --pick worst
    python -m optimizer.eval --method cmaes --seed 0 --run-tag exp1_check
    python -m optimizer.eval --run results/optimizer/bo/20261129-194321-758886_seed0_exp1_check
    python -m optimizer.eval --method random --no-animate    # metrics and trajectory plots only

The run is found under results/optimizer/<method>/ as the newest complete
folder (one with result.json), optionally filtered by --seed and --run-tag, or
given directly with --run. Its config.yaml and result.json supply the rule (best
theta and behavior mask) and the settings: the maps default to the run's
validation split (its training split if validation was off), with its N, size
setting, informed fraction, horizon and data location. Any of these can be
overridden on the command line.

Output goes inside the run folder, run/eval/<timestamp>[_tag]/:
    summary.json       per rule and split: overall and per-scenario metrics
    episodes.csv       one row per rule and episode
    trajectories_<rule>.png
    animations/<rule>_<split>_N<N>_<index>_<scenario>.gif
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import yaml

from swarm.config import RESULTS_ROOT, configure_jax, load_frozen, load_sim_params

configure_jax("float64")

import numpy as np  # noqa: E402

from experiments.baseline import print_table, run_rule, write_outputs  # noqa: E402
from experiments.common import make_run_dir  # noqa: E402
from swarm.config import DATA_ROOT  # noqa: E402
from swarm.controllers import ControllerSpec, unpack, weights_from_logits  # noqa: E402
from swarm.datasets import load_data_config  # noqa: E402

METHOD_DIRS = {"random": "random", "random_search": "random", "cmaes": "cmaes", "bo": "bo", "bayesopt": "bo",
               "diffevo": "diffevo", "diffusion_evolution": "diffevo"}
SHORT = {"random_search": "random", "cmaes": "cmaes", "bayesopt": "bo", "diffusion_evolution": "diffevo"}


def _parse(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    which = ap.add_mutually_exclusive_group(required=True)
    which.add_argument("--method", choices=sorted(METHOD_DIRS), help="use the latest run of this method")
    which.add_argument("--run", type=Path, help="a specific run folder")
    ap.add_argument("--seed", type=int, help="only runs with this seed")
    ap.add_argument("--run-tag", help="only runs whose folder name contains this text")
    ap.add_argument("--hand-tuned", action="store_true", help="also render the hand-tuned rule on the same maps")
    ap.add_argument("--splits", help="comma-separated splits (default: the run's validation split)")
    ap.add_argument("-N", "--n-agents", type=int, help="agents per episode (default: the run's)")
    ap.add_argument("--size-setting", choices=["fixed_area", "fixed_density"])
    ap.add_argument("--p", type=float, help="informed fraction (default: the run's)")
    ap.add_argument("--horizon", type=int, help="override T (default: the run's)")
    ap.add_argument("--per-scenario", type=int, default=1, help="maps to render per scenario type")
    ap.add_argument("--pick", choices=["first", "worst"], default="first")
    ap.add_argument("--indices", help="comma-separated episode indices to render")
    ap.add_argument("--no-animate", action="store_true")
    ap.add_argument("--format", choices=["gif", "mp4"], default="gif")
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--tag", help="suffix for the eval folder")
    ap.add_argument("--results-root", type=Path, default=RESULTS_ROOT)
    ap.add_argument("--data-dir", type=Path, help="default: the run's data folder")
    ap.add_argument("--data-config", type=Path, help="default: the run's data config")
    return ap.parse_args(argv)


def find_run(results_root: Path, method: str, seed: int | None = None, tag: str | None = None) -> Path:
    """Newest complete run folder of `method` (folder names start with a sortable timestamp)."""
    base = Path(results_root) / "optimizer" / METHOD_DIRS[method]
    runs = [d for d in sorted(base.glob("*")) if (d / "result.json").exists() and (d / "config.yaml").exists()]
    if seed is not None:                              # folder names: <timestamp>_seed<S>[_tag]
        runs = [d for d in runs if re.search(rf"_seed{seed}(_|$)", d.name)]
    if tag:
        runs = [d for d in runs if tag in d.name]
    if not runs:
        filters = ", ".join(f for f in (f"seed {seed}" if seed is not None else "", f"tag {tag!r}" if tag else "") if f)
        raise SystemExit(f"no complete {method} run in {base}" + (f" matching {filters}" if filters else ""))
    return runs[-1]


def load_run(run_dir: Path) -> tuple[dict, dict, ControllerSpec, np.ndarray]:
    """(run config, result summary, controller, best theta) of an optimizer.run folder."""
    run_dir = Path(run_dir)
    if not (run_dir / "result.json").exists():
        raise SystemExit(f"{run_dir} has no result.json (not a finished optimizer run)")
    with open(run_dir / "config.yaml") as fh:
        config = yaml.safe_load(fh)
    with open(run_dir / "result.json") as fh:
        result = json.load(fh)
    controller = ControllerSpec("fixed", tuple(result["info"]["mask"]))
    theta = np.asarray(result["x_best"], dtype=np.float64)
    if theta.shape != (controller.n_params,):
        raise SystemExit(f"x_best has {theta.size} entries, the mask expects {controller.n_params}")
    return config, result, controller, theta


def main(argv: list[str] | None = None) -> Path:
    args = _parse(argv)
    run_dir = args.run or find_run(args.results_root, args.method, args.seed, args.run_tag)
    config, result, controller, theta = load_run(run_dir)
    sim = load_sim_params()

    pick = lambda override, key: override if override is not None else config.get(key)
    data_config = args.data_config or config.get("data_config")
    data_dir = Path(args.data_dir or config.get("data_dir") or DATA_ROOT)
    cfg = load_data_config(data_config)
    if args.splits:
        splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    else:
        validate = config.get("validate") or "none"
        splits = [config["split"] if validate.lower() == "none" else validate]
    settings = {
        "n_agents": pick(args.n_agents, "n_agents"),
        "size_setting": pick(args.size_setting, "size_setting"),
        "p": pick(args.p, "p") if pick(args.p, "p") is not None else 1.0,
        "horizon": pick(args.horizon, "horizon"),
    }
    indices = [int(i) for i in args.indices.split(",")] if args.indices else None

    method = result["method"]
    label = SHORT.get(method, method)
    _, b_full = unpack(theta, controller)
    weights = weights_from_logits(np.asarray(b_full), sim.controller.w_max, controller.mask)
    eval_cfg = {"run": str(run_dir), "splits": splits, **settings,
                **{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}}
    out_dir = make_run_dir("eval", eval_cfg, run_dir, args.tag)
    print(f"{method} run {Path(run_dir).name}: training loss {result['f_best']:.5f}, "
          f"weights {np.round(weights, 3).tolist()} (sep ali coh goal obs)")

    common = dict(data_dir=data_dir, **settings, animate_on=not args.no_animate,
                  fmt=args.format, stride=args.stride, fps=args.fps)
    opt_splits, opt_rows, chosen = run_rule(
        theta, controller, sim, cfg, splits, out_dir, per_scenario=args.per_scenario, pick=args.pick,
        indices=indices, label=label, rule_name=f"{label} seed {result['seed']}", **common)
    rules = {label: {"weights": weights.tolist(), "mask": list(controller.mask), "splits": opt_splits}}
    rows = [{"rule": label, **r} for r in opt_rows]

    if args.hand_tuned:
        b_hand = load_frozen()["b_hand"]
        hand_splits, hand_rows, _ = run_rule(
            b_hand, ControllerSpec("fixed"), sim, cfg, splits, out_dir, chosen_by_split=chosen,
            label="hand_tuned", rule_name="hand-tuned", **common)
        rules["hand_tuned"] = {"weights": weights_from_logits(b_hand, sim.controller.w_max).tolist(),
                               "mask": [1] * 5, "splits": hand_splits}
        rows += [{"rule": "hand_tuned", **r} for r in hand_rows]

    summary = {"run": str(run_dir), "method": method, "seed": result["seed"],
               "training_loss": result["f_best"], "rendered": chosen, "rules": rules}
    write_outputs(out_dir, summary, rows)
    for name, block in rules.items():
        print_table(block["splits"], title=f"rule: {name}")
    print(f"\nresults: {out_dir}")
    return out_dir


if __name__ == "__main__":
    main()
