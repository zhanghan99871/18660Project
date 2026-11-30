"""Evaluate and animate the best rule of an optimizer run (by default the latest one).

    python -m optimizer.eval --method cmaes                  # latest CMA-ES run, its own settings
    python -m optimizer.eval --method bo --hand-tuned        # also render the hand-tuned rule on the same maps
    python -m optimizer.eval --method cmaes --splits test_id,test_ood --per-scenario 2 --pick worst
    python -m optimizer.eval --method cmaes --seed 0 --run-tag exp1_check
    python -m optimizer.eval --run results/optimizer/bo/20261129-194321-758886_seed0_exp1_check
    python -m optimizer.eval --method random --no-animate    # metrics and trajectory plots only

    # phase 2 (25-D adaptive rule): name the cell, <method>_<schedule>[_time]
    python -m optimizer.eval --method cmaes_continuation --hand-tuned
    python -m optimizer.eval --method lbfgsb_hard --rule final

The run is found as the newest complete folder (one with result.json) under
results/optimizer/<method>/ (phase 1) or results/optimizer_phase2/<cell>/
(phase 2), optionally filtered by --seed and --run-tag, or given directly with
--run. Without --run-tag only runs in the standard fully informed setting are
considered: trained with p = 1, the full behavior mask (phase 1) and the
config's safety weight. --train-p, --mask, --safety-weight and --train-split
select other runs ('any' lifts a filter); a --run-tag lifts the defaults. Its config.yaml and result.json supply the rule and the settings:
  phase 1  the best theta under its behavior mask (fixed controller)
  phase 2  the selected rule (best validation checkpoint; --rule final for the
           final stage's best) of the adaptive or Time-25 controller, with the
           frozen feature centering mu_z of its training data (mu_z_pi if the
           run was trained with p < 1), whatever p it is evaluated at
The maps default to the run's validation split (its training split if
validation was off), with its N, size setting, informed fraction, horizon and
data location. Any of these can be overridden on the command line.
--gamma-missing 1 sets the goal-distance feature of uninformed agents to 1
("still en route") instead of 0, the FI->PI transfer check of doc §4.5.

Output goes inside the run folder, run/eval/<timestamp>[_tag]/:
    summary.json       per rule and split: overall and per-scenario metrics
    episodes.csv       one row per rule and episode
    trajectories_<rule>.png
    animations/<rule>_<split>_N<N>_<index>_<scenario>.gif
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import yaml

from swarm.config import RESULTS_ROOT, configure_jax, load_frozen, load_sim_params

configure_jax("float64")

import numpy as np  # noqa: E402

from experiments.baseline import print_table, run_rule, write_outputs  # noqa: E402
from experiments.common import make_run_dir  # noqa: E402
from swarm.config import DATA_ROOT  # noqa: E402
from optimizer.continuation import SCHEDULE_NAMES  # noqa: E402
from optimizer.swarm_problem import trained_loss_weights  # noqa: E402
from swarm.controllers import MASKS, ControllerSpec, unpack, weights_from_logits  # noqa: E402
from swarm.datasets import get_split, load_data_config  # noqa: E402

METHOD_DIRS = {"random": "random", "random_search": "random", "cmaes": "cmaes", "bo": "bo", "bayesopt": "bo",
               "diffevo": "diffevo", "diffusion_evolution": "diffevo"}
SHORT = {"random_search": "random", "cmaes": "cmaes", "bayesopt": "bo", "diffusion_evolution": "diffevo"}
PHASE2_CELLS = tuple(f"{m}_{s}{t}" for m in ("cmaes", "lbfgsb") for s in SCHEDULE_NAMES for t in ("", "_time"))


def run_base(results_root: Path, method: str) -> Path:
    """Folder holding the runs of a phase-1 method or a phase-2 cell."""
    if method in PHASE2_CELLS:
        return Path(results_root) / "optimizer_phase2" / method
    return Path(results_root) / "optimizer" / METHOD_DIRS[method]


def is_phase2(result: dict) -> bool:
    return "selected_theta" in result.get("info", {}) or "controller" in result.get("info", {})


def run_label(run_dir: Path, result: dict) -> str:
    """Short name: the method, plus the mask for ablations (phase 1, e.g. cmaes_no_alignment_cohesion),
    or the cell folder name (phase 2, e.g. cmaes_hard)."""
    if is_phase2(result):
        return Path(run_dir).parent.name
    name = SHORT.get(result["method"], result["method"])
    mask = tuple(result.get("info", {}).get("mask", MASKS["full"]))
    mask_name = next((k for k, v in MASKS.items() if v == mask), None)
    if mask != MASKS["full"]:
        name += f"_{mask_name}" if mask_name else "_masked"
    return name


def feature_centering(controller: ControllerSpec, p: float):
    """Frozen mu_z for the adaptive controller, else None.

    p is the informed fraction the rule was *trained* with (PI centering when
    p < 1); the centering is frozen with the rule, so evaluating a rule at
    another p keeps it (doc §4.5).
    """
    if controller.kind != "adaptive":
        return None
    return np.asarray(load_frozen()["mu_z_pi" if p < 1 else "mu_z_fi"])


def training_clock(controller: ControllerSpec, config: dict, sim, cfg, data_dir) -> int | None:
    """T of the Time-25 basis omega(t) a rule was trained with: its training horizon (None for other controllers).

    Evaluating at another horizon (2T, other swarm sizes) keeps this clock, so
    the rule's time weights mean what they meant in training.
    """
    if controller.kind != "time":
        return None
    if config.get("horizon"):
        return int(config["horizon"])
    _, meta = get_split(config["split"], sim, cfg, data_dir, config.get("n_agents"), config.get("size_setting"))
    return int(meta["horizon"])


def describe_rule(theta, controller: ControllerSpec, sim) -> dict:
    """Weights (fixed) or bias weights + context norm (adaptive / time) of a parameter vector."""
    A, b = unpack(np.asarray(theta), controller)
    out = {"controller": controller.kind, "mask": list(controller.mask),
           "weights": weights_from_logits(np.asarray(b), sim.controller.w_max, controller.mask).tolist()}
    if controller.has_matrix:
        out["context_norm"] = float(np.linalg.norm(np.asarray(A)))
        out["theta"] = [float(v) for v in theta]
    return out


def add_selection_args(ap) -> None:
    """Training-setting filters for finding the latest run (shared with optimizer.compare)."""
    ap.add_argument("--train-p", help="informed fraction the run was trained with (default without --run-tag: 1; "
                                      "'any')")
    ap.add_argument("--mask", choices=sorted(MASKS) + [ANY], help="phase-1 behavior mask (default without "
                                                                 "--run-tag: full)")
    ap.add_argument("--safety-weight", help="training safety weight (default without --run-tag: the config's; "
                                            "'any')")
    ap.add_argument("--train-split", help="training split (default: any)")


def selection(args) -> dict:
    return {"train_p": args.train_p, "mask": args.mask, "safety_weight": args.safety_weight,
            "split": args.train_split}


def _parse(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    which = ap.add_mutually_exclusive_group(required=True)
    which.add_argument("--method", choices=sorted(METHOD_DIRS) + list(PHASE2_CELLS),
                       help="latest run of a phase-1 method or a phase-2 cell (<method>_<schedule>[_time])")
    which.add_argument("--run", type=Path, help="a specific run folder")
    ap.add_argument("--seed", type=int, help="only runs with this seed")
    ap.add_argument("--run-tag", help="only runs whose folder name contains this text (lifts the setting defaults)")
    add_selection_args(ap)
    ap.add_argument("--rule", choices=["selected", "final"], default="selected",
                    help="phase 2: the selected rule (best validation checkpoint) or the final stage's best")
    ap.add_argument("--hand-tuned", action="store_true", help="also render the hand-tuned rule on the same maps")
    ap.add_argument("--splits", help="comma-separated splits (default: the run's validation split)")
    ap.add_argument("-N", "--n-agents", type=int, help="agents per episode (default: the run's)")
    ap.add_argument("--size-setting", choices=["fixed_area", "fixed_density"])
    ap.add_argument("--p", type=float, help="informed fraction (default: the run's)")
    ap.add_argument("--horizon", type=int, help="override T (default: the run's)")
    ap.add_argument("--gamma-missing", type=float, choices=[0.0, 1.0], default=0.0,
                    help="goal-distance feature of uninformed agents (adaptive rules; doc §4.5)")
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


ANY = "any"


def run_settings(run_dir: Path) -> dict:
    """The training setting of a run folder: informed fraction p, behavior mask (phase 1), safety weight, split."""
    with open(Path(run_dir) / "config.yaml") as fh:
        config = yaml.safe_load(fh) or {}
    with open(Path(run_dir) / "result.json") as fh:
        info = json.load(fh).get("info", {})
    return {"p": float(config.get("p") or 1.0), "mask": tuple(info["mask"]) if "mask" in info else None,
            "safety_weight": trained_loss_weights(info)["collision"], "split": config.get("split")}


def resolve_filters(method: str, tag: str | None, train_p=None, mask=None, safety_weight=None, split=None) -> dict:
    """Setting filters for find_run; None = no filter.

    Without a run tag, unset filters select the standard fully informed setting
    of Exp1 / Exp2: p = 1, the full behavior mask (phase-1 methods) and the
    config's safety weight. A tag names the experiment and lifts these defaults.
    An explicit value always applies; "any" disables the filter.
    """
    standard = tag is None

    def pick(value, default, convert):
        if value is None:
            return default if standard else None
        return None if value == ANY else convert(value)

    phase1 = method not in PHASE2_CELLS
    return {
        "p": pick(train_p, 1.0, float),
        "mask": pick(mask, MASKS["full"], lambda m: MASKS[m]) if phase1 else None,
        "safety_weight": pick(safety_weight, load_sim_params().loss.weights.collision, float),
        "split": None if split in (None, ANY) else split,
    }


def _matches(settings: dict, filters: dict) -> bool:
    for key, want in filters.items():
        if want is None:
            continue
        have = settings[key]
        if isinstance(want, float) and (have is None or not math.isclose(have, want)):
            return False
        if not isinstance(want, float) and have != want:
            return False
    return True


def _describe(filters: dict) -> str:
    parts = []
    for key, want in filters.items():
        if want is not None:
            shown = next((n for n, m in MASKS.items() if m == want), want) if key == "mask" else want
            parts.append(f"{key.replace('_', ' ')} {shown:g}" if isinstance(shown, float) else f"{key} {shown}")
    return ", ".join(parts)


def find_run(results_root: Path, method: str, seed: int | None = None, tag: str | None = None,
             train_p=None, mask=None, safety_weight=None, split=None) -> Path:
    """Newest complete run folder of a method or cell in the requested training setting.

    Folder names start with a sortable timestamp. The setting filters follow
    resolve_filters: without a tag, only standard Exp1 / Exp2 runs are found.
    """
    base = run_base(results_root, method)
    runs = [d for d in sorted(base.glob("*")) if (d / "result.json").exists() and (d / "config.yaml").exists()]
    if seed is not None:                              # folder names: <timestamp>_seed<S>[_start<i>][_tag]
        runs = [d for d in runs if re.search(rf"_seed{seed}(_|$)", d.name)]
    if tag:
        runs = [d for d in runs if tag in d.name]
    filters = resolve_filters(method, tag, train_p, mask, safety_weight, split)
    matching = [d for d in runs if _matches(run_settings(d), filters)]
    if not matching:
        named = ", ".join(f for f in (f"seed {seed}" if seed is not None else "", f"tag {tag!r}" if tag else "",
                                      _describe(filters)) if f)
        msg = f"no complete {method} run in {base}" + (f" matching {named}" if named else "")
        if runs:
            newest = run_settings(runs[-1])
            msg += (f"; {len(runs)} run(s) have other settings (newest {runs[-1].name}: p {newest['p']:g}, "
                    f"safety weight {newest['safety_weight']:g}"
                    + (f", mask {list(newest['mask'])}" if newest["mask"] else "") + "). Pass --run-tag, or "
                    "--train-p / --mask / --safety-weight with a value or 'any'")
        raise SystemExit(msg)
    return matching[-1]


def load_run(run_dir: Path, rule: str = "selected") -> tuple[dict, dict, ControllerSpec, np.ndarray]:
    """(run config, result summary, controller, theta) of an optimizer.run or run_adaptive folder.

    Phase 1: the best theta under the run's mask. Phase 2: the selected rule
    (rule="selected") or the final stage's best (rule="final").
    """
    run_dir = Path(run_dir)
    if not (run_dir / "result.json").exists():
        raise SystemExit(f"{run_dir} has no result.json (not a finished optimizer run)")
    with open(run_dir / "config.yaml") as fh:
        config = yaml.safe_load(fh)
    with open(run_dir / "result.json") as fh:
        result = json.load(fh)
    info = result["info"]
    if is_phase2(result):
        controller = ControllerSpec(info["controller"])
        theta = np.asarray(info["selected_theta"] if rule == "selected" else result["x_best"], dtype=np.float64)
    else:
        controller = ControllerSpec("fixed", tuple(info["mask"]))
        theta = np.asarray(result["x_best"], dtype=np.float64)
    if theta.shape != (controller.n_params,):
        raise SystemExit(f"theta has {theta.size} entries, the {controller.kind} controller with mask "
                         f"{list(controller.mask)} expects {controller.n_params}")
    return config, result, controller, theta


def main(argv: list[str] | None = None) -> Path:
    args = _parse(argv)
    run_dir = args.run or find_run(args.results_root, args.method, args.seed, args.run_tag, **selection(args))
    config, result, controller, theta = load_run(run_dir, args.rule)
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
    label = run_label(run_dir, result)
    phase2 = is_phase2(result)
    rule_info = describe_rule(theta, controller, sim)
    eval_cfg = {"run": str(run_dir), "splits": splits, **settings,
                **{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}}
    out_dir = make_run_dir("eval", eval_cfg, run_dir, args.tag)
    which = f"{args.rule} rule, " if phase2 else ""
    extra = f", context norm |A| = {rule_info['context_norm']:.2f}" if "context_norm" in rule_info else ""
    print(f"{label} run {Path(run_dir).name}: {which}{controller.kind} controller, "
          f"weights {np.round(rule_info['weights'], 3).tolist()} (sep ali coh goal obs){extra}")

    common = dict(data_dir=data_dir, **settings, animate_on=not args.no_animate,
                  fmt=args.format, stride=args.stride, fps=args.fps)
    opt_splits, opt_rows, chosen = run_rule(
        theta, controller, sim, cfg, splits, out_dir, per_scenario=args.per_scenario, pick=args.pick,
        indices=indices, label=label, rule_name=f"{label} seed {result['seed']}",
        mu_z=feature_centering(controller, config.get("p") or 1.0), gamma_missing=args.gamma_missing,
        clock_horizon=training_clock(controller, config, sim, cfg, data_dir), **common)
    rules = {label: {**rule_info, "splits": opt_splits}}
    rows = [{"rule": label, **r} for r in opt_rows]

    if args.hand_tuned:
        b_hand = load_frozen()["b_hand"]
        hand_splits, hand_rows, _ = run_rule(
            b_hand, ControllerSpec("fixed"), sim, cfg, splits, out_dir, chosen_by_split=chosen,
            label="hand_tuned", rule_name="hand-tuned", **common)
        rules["hand_tuned"] = {**describe_rule(b_hand, ControllerSpec("fixed"), sim), "splits": hand_splits}
        rows += [{"rule": "hand_tuned", **r} for r in hand_rows]

    summary = {"run": str(run_dir), "method": method, "label": label, "phase": 2 if phase2 else 1,
               "rule": args.rule if phase2 else "best", "seed": result["seed"],
               "p": settings["p"], "train_p": config.get("p") or 1.0, "gamma_missing": args.gamma_missing,
               "training_loss": result["f_best"], "rendered": chosen, "rules": rules}
    write_outputs(out_dir, summary, rows)
    for name, block in rules.items():
        print_table(block["splits"], title=f"rule: {name}")
    print(f"\nresults: {out_dir}")
    return out_dir


if __name__ == "__main__":
    main()
