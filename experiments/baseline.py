"""Baseline benchmark: run a fixed 5-parameter rule on benchmark maps and animate them.

    python -m experiments.baseline                          # hand-tuned rule on test_id + test_ood
    python -m experiments.baseline --splits test_id,test_ood,test_scale_n100_fixed_density
    python -m experiments.baseline --per-scenario 2 --pick worst
    python -m experiments.baseline --splits pi_test_id --p 0.2
    python -m experiments.baseline --weights 2 1 1 3 3 --tag literature_default
    python -m experiments.baseline --splits test_id --indices 0,7,42
    python -m experiments.baseline -N 50                    # 50 drones per episode
    python -m experiments.baseline -N 200 --size-setting fixed_density
    python -m experiments.baseline --no-animate             # metrics and trajectory plots only

By default the rule is the frozen hand-tuned one (configs/frozen.yaml, fixed
controller, 5 logits). Every episode of every split is evaluated on the hard
simulator. A few maps per split are then rendered: `--per-scenario` per scenario
type, picked as the first or the worst episodes of that type, or exactly the
`--indices` given.

`-N` sets the total number of agents (drones) per episode. Cached splits have a
fixed N, so another N regenerates the split's maps in memory with the same
seeds and scenario mix (start box and goal radius grow with N). The cache is
not touched, and the split's own N gives exactly the cached episodes. Large
swarms don't fit the 10 x 10 domain: use `--size-setting fixed_density`, which
scales the domain side and horizon by sqrt(N / 30).

Output in results/baseline/<timestamp>[_tag]/:
    summary.json       metrics per split, overall and per scenario type
    episodes.csv       one row per episode (and which ones were animated)
    trajectories.png   static paths of every selected episode
    animations/        <split>_<index>_<scenario>.gif (or .mp4)
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from swarm.config import RESULTS_ROOT, configure_jax, load_frozen, load_sim_params

configure_jax("float64")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from experiments.common import make_run_dir  # noqa: E402
from swarm.config import DATA_ROOT  # noqa: E402
from swarm.controllers import ControllerSpec, logits_from_weights, weights_from_logits  # noqa: E402
from swarm.datasets import get_split, load_data_config  # noqa: E402
from swarm.metrics import EpisodeMetrics, evaluate, summarize  # noqa: E402
from swarm.model import SimSpec, episodes_from_batch, take  # noqa: E402
from swarm.rollout import simulate  # noqa: E402
from visualization.animate import animate  # noqa: E402
from visualization.plots import draw_trajectory  # noqa: E402

TABLE_KEYS = ("success_and_collision_free", "success_rate", "collision_free_rate", "arrival",
              "min_clearance", "deadlock", "completion_time_s")


def _parse(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", default="test_id,test_ood", help="comma-separated split names")
    ap.add_argument("--weights", type=float, nargs=5, metavar="W",
                    help="behavior weights (sep ali coh goal obs); default: frozen hand-tuned rule")
    ap.add_argument("-N", "--n-agents", type=int,
                    help="total number of agents (drones) per episode; default: the split's own N")
    ap.add_argument("--size-setting", choices=["fixed_area", "fixed_density"],
                    help="domain size rule for -N: keep 10x10 or scale with sqrt(N/30) (default: the split's own)")
    ap.add_argument("--p", type=float, default=1.0, help="informed fraction")
    ap.add_argument("--per-scenario", type=int, default=1, help="maps to render per scenario type")
    ap.add_argument("--pick", choices=["first", "worst"], default="first",
                    help="which episodes of each scenario type to render")
    ap.add_argument("--indices", help="comma-separated episode indices to render (overrides --pick)")
    ap.add_argument("--no-animate", action="store_true", help="skip GIF/MP4 rendering")
    ap.add_argument("--format", choices=["gif", "mp4"], default="gif")
    ap.add_argument("--stride", type=int, default=4, help="animate every stride-th step")
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--horizon", type=int, help="override the split horizon (quick looks only)")
    ap.add_argument("--tag")
    ap.add_argument("--data-dir", type=Path, default=DATA_ROOT)
    ap.add_argument("--data-config", type=Path)
    ap.add_argument("--results-root", type=Path, default=RESULTS_ROOT)
    return ap.parse_args(argv)


def subset(m: EpisodeMetrics, mask) -> EpisodeMetrics:
    mask = np.asarray(mask, dtype=bool)
    return jax.tree.map(lambda a: np.asarray(a)[mask], m)


def pick_episodes(m: EpisodeMetrics, scenarios: list[str], per_scenario: int, how: str) -> list[int]:
    """Indices to render: `per_scenario` per scenario type, first or worst first."""
    good = np.asarray(m.success) & np.asarray(m.collision_free)
    loss = np.asarray(m.loss.total)
    chosen = []
    for name in dict.fromkeys(scenarios):            # scenario types in order of appearance
        idx = [i for i, s in enumerate(scenarios) if s == name]
        if how == "worst":                            # failures first, then by task loss
            idx = sorted(idx, key=lambda i: (bool(good[i]), -loss[i]))
        chosen += idx[:per_scenario]
    return sorted(chosen)


def run_rule(
    theta,
    controller: ControllerSpec,
    sim,
    cfg,
    splits: list[str],
    out_dir: Path,
    *,
    data_dir: Path = DATA_ROOT,
    n_agents: int | None = None,
    size_setting: str | None = None,
    p: float = 1.0,
    horizon: int | None = None,
    per_scenario: int = 1,
    pick: str = "first",
    indices: list[int] | None = None,
    chosen_by_split: dict[str, list[int]] | None = None,
    animate_on: bool = True,
    fmt: str = "gif",
    stride: int = 4,
    fps: int = 15,
    label: str = "",
    rule_name: str = "fixed rule",
    mu_z=None,
    gamma_missing: float = 0.0,
    clock_horizon: int | None = None,
) -> tuple[dict, list[dict], dict[str, list[int]]]:
    """Evaluate one rule on every episode of `splits`, then plot and animate a selection.

    theta / controller: any parameter vector and its controller spec (fixed with
    any mask, adaptive or time). The adaptive controller needs its frozen
    feature centering `mu_z`. gamma_missing is the goal-distance feature of
    uninformed agents (0, or 1 for the FI->PI transfer check; doc §4.5).
    clock_horizon: the Time-25 rule's training horizon (default: the split's T).
    Episodes to render: `chosen_by_split` if given, else `indices`, else
    `per_scenario` per scenario type picked by `pick`. Animations go to
    out_dir/animations/[label_]<split>_N<N>_<index>_<scenario>.<fmt> and the
    trajectory panels to out_dir/trajectories[_label].png.

    Returns (per-split summaries, per-episode rows, rendered indices per split).
    """
    theta = jnp.asarray(theta)
    if n_agents is not None and n_agents < 1:
        raise SystemExit("-N must be at least 1")
    prefix = f"{label}_" if label else ""
    anim_dir = out_dir / "animations"
    splits_summary, rows, panels, chosen_all = {}, [], [], {}
    for split in splits:
        try:
            batch, meta = get_split(split, sim, cfg, data_dir, n_agents, size_setting)
        except RuntimeError as err:
            raise SystemExit(f"{split}: cannot generate maps for N={n_agents} ({err}). "
                             "Try --size-setting fixed_density for large swarms.") from err
        n = batch.n_agents
        if meta.get("regenerated"):
            print(f"{split}: regenerated {meta['n_maps']} maps for N={n} "
                  f"({meta['spec']['size_setting']}, domain {meta['world_size'][0]:.1f}, T={meta['horizon']})")
        eps = episodes_from_batch(batch, p=p)
        T = horizon or meta["horizon"]
        spec = SimSpec(sim, controller, hard=True, horizon=T, gamma_missing=float(gamma_missing),
                       clock_horizon=clock_horizon)
        m = evaluate(theta, eps, spec, 0.0, mu_z)
        scenarios = [meta["map_scenarios"][int(i)] for i in batch.map_index]

        by_scenario = {s: summarize(subset(m, [x == s for x in scenarios]), spec) for s in dict.fromkeys(scenarios)}
        splits_summary[split] = {"n_agents": n, "horizon": T,
                                 "size_setting": meta["spec"]["size_setting"],
                                 "world_size": meta["world_size"],
                                 "regenerated": bool(meta.get("regenerated", False)),
                                 "overall": summarize(m, spec), "by_scenario": by_scenario}

        if chosen_by_split is not None:
            chosen = list(chosen_by_split.get(split, []))
        elif indices is not None:
            chosen = list(indices)
        else:
            chosen = pick_episodes(m, scenarios, per_scenario, pick)
        bad = [i for i in chosen if not 0 <= i < batch.n_episodes]
        if bad:
            raise SystemExit(f"{split}: indices {bad} out of range (0..{batch.n_episodes - 1})")
        chosen_all[split] = chosen

        animated = {}
        for i in chosen:
            ep = take(eps, i)
            traj = simulate(theta, ep, spec, 0.0, mu_z)
            panels.append((split, i, scenarios[i], ep, traj, m))
            if animate_on:
                out = anim_dir / f"{prefix}{split}_N{n}_{i:03d}_{scenarios[i]}.{fmt}"
                title = f"{split} #{i} ({scenarios[i]}), N={n}, {rule_name}, p={p}"
                animate(traj, ep, sim, out, stride=stride, fps=fps, title=title)
                animated[i] = str(out.relative_to(out_dir))
                print(f"  rendered {out.relative_to(out_dir)}")

        dt = sim.simulation.dt
        for i in range(batch.n_episodes):
            rows.append({
                "split": split, "n_agents": n, "index": i, "map_index": int(batch.map_index[i]),
                "episode_index": int(batch.episode_index[i]), "scenario": scenarios[i],
                "success": bool(m.success[i]), "collision_free": bool(m.collision_free[i]),
                "success_and_collision_free": bool(m.success[i]) and bool(m.collision_free[i]),
                "arrival": round(float(m.arrival[i]), 4),
                "arrival_uninformed": round(float(m.arrival_uninformed[i]), 4),
                "pair_events": int(m.pair_events[i]), "obstacle_events": int(m.obstacle_events[i]),
                "wall_events": int(m.wall_events[i]), "min_clearance": round(float(m.min_clearance[i]), 4),
                "deadlock": round(float(m.deadlock[i]), 4), "completed": bool(m.completed[i]),
                "completion_time_s": round(float(m.completion_step[i]) * dt, 3),
                "energy": round(float(m.energy[i]), 4), "task_loss": round(float(m.loss.total[i]), 6),
                "animation": animated.get(i, ""),
            })
    if panels:
        _trajectory_grid(panels, out_dir / f"trajectories{'_' + label if label else ''}.png")
    return splits_summary, rows, chosen_all


def write_outputs(out_dir: Path, summary: dict, rows: list[dict]) -> None:
    with open(out_dir / "summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    with open(out_dir / "episodes.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> Path:
    args = _parse(argv)
    sim = load_sim_params()
    cfg = load_data_config(args.data_config)
    w_max = sim.controller.w_max
    if args.weights is not None:
        b = logits_from_weights(args.weights, w_max)
        source = "command line"
    else:
        b = load_frozen()["b_hand"]
        source = "configs/frozen.yaml"
    lo, hi = sim.controller.search_box
    if np.any(b < lo) or np.any(b > hi):
        raise SystemExit(f"logits {b.round(2)} leave the search box [{lo}, {hi}]")
    weights = weights_from_logits(b, w_max)
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    indices = [int(i) for i in args.indices.split(",")] if args.indices else None

    run_cfg = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    run_cfg |= {"weights": [float(v) for v in weights], "logits": [float(v) for v in b], "rule_source": source}
    run_dir = make_run_dir("baseline", run_cfg, args.results_root, args.tag)

    print(f"rule ({source}): weights {np.round(weights, 3).tolist()}  (sep ali coh goal obs)")
    splits_summary, rows, _ = run_rule(
        b, ControllerSpec("fixed"), sim, cfg, splits, run_dir, data_dir=args.data_dir,
        n_agents=args.n_agents, size_setting=args.size_setting, p=args.p, horizon=args.horizon,
        per_scenario=args.per_scenario, pick=args.pick, indices=indices, animate_on=not args.no_animate,
        fmt=args.format, stride=args.stride, fps=args.fps)
    summary = {"weights": [float(v) for v in weights], "logits": [float(v) for v in b],
               "rule_source": source, "p": args.p, "splits": splits_summary}
    write_outputs(run_dir, summary, rows)
    print_table(splits_summary)
    print(f"\nresults: {run_dir}")
    return run_dir


def _trajectory_grid(panels, path: Path) -> None:
    cols = min(4, len(panels))
    rows = -(-len(panels) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 3.7 * rows), squeeze=False)
    for ax in axes.flat[len(panels):]:
        ax.axis("off")
    for ax, (split, i, scenario, ep, traj, m) in zip(axes.flat, panels):
        title = (f"{split} #{i} {scenario} N={ep.x0.shape[0]}\narrival={float(m.arrival[i]):.2f} "
                 f"success={'Y' if bool(m.success[i]) else 'N'} "
                 f"coll-free={'Y' if bool(m.collision_free[i]) else 'N'}")
        draw_trajectory(ax, ep, traj, title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def print_table(splits_summary: dict, title: str | None = None) -> None:
    head = f"\n{'split':28s} {'N':>4s} {'scenario':18s} {'eps':>4s} " + " ".join(
        f"{k.replace('success_and_collision_free', 'succ&cf').replace('_rate', '').replace('completion_time_s', 'compl_s'):>11s}"
        for k in TABLE_KEYS)
    if title:
        print(f"\n{title}")
    print(head)
    print("-" * len(head))
    for split, s in splits_summary.items():
        for name, block in [("ALL", s["overall"]), *s["by_scenario"].items()]:
            vals = " ".join(f"{block[k]:11.3f}" for k in TABLE_KEYS)
            print(f"{split:28s} {s['n_agents']:4d} {name:18s} {block['episodes']:4d} {vals}")


if __name__ == "__main__":
    main()
