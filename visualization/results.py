"""Figures and animations of the Exp1 / Exp2 / Exp3 results, fully informed (p = 1).

    python -m visualization.results --exp1-tag exp1_main --exp2-tag exp2_main --exp3-tag exp3_main
    python -m visualization.results                          # the newest exp1_* / exp2_* / exp3_* invocations
    python -m visualization.results --phases 1,2 --no-animate
    python -m visualization.results --splits test_id,test_ood --pick hardest

The inputs are the invocations of phase1.sh, phase2.sh and phase3.sh, named by
their tags (results/experiments/<tag>/). For every phase it draws:

  convergence     best-so-far objective vs evaluations (Exp1, Exp2) or rollouts (Exp3)
  wallclock       the same vs wall-clock seconds, plus the time each method / cell / step took
  test_metrics    success-and-collision-free, success, collision-free and task loss on the test
                  splits (Exp1, Exp2: every seed / start evaluated now; Exp3: the anytime curves
                  on the held-out evaluation episodes)
  weights         Exp1: the weights each method found; Exp2: theta_U's weights over the local
                  context (doc Figure 7); Exp3: the per-map gaps Delta_U vs Delta_A (doc Figure 6)
  trajectories    every method's best rule on the same test episodes, one per scenario type
  animations      the same episodes as side-by-side GIFs, one panel per method

plus demo/: the doc's four-panel demo (hand-tuned, Exp1 b_F*, theta_U, Exp3 FT-A) on Exp3
test maps. "Best rule" is the run (seed / start) with the best validation
success-and-collision-free rate, as the phase scripts select. Everything is
evaluated with every agent informed (p = 1); partially informed runs are left out.

Output in results/figures/<timestamp>[_tag]/: phase1/, phase2/, phase3/, demo/,
metrics.json (every test evaluation) and index.md (every figure, and which run
each rule came from).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from swarm.config import DATA_ROOT, RESULTS_ROOT, configure_jax, load_frozen, load_sim_params

configure_jax("float64")

import numpy as np  # noqa: E402

from experiments.common import make_run_dir  # noqa: E402
from optimizer import amortized as am  # noqa: E402
from optimizer.compare import hand_tuned_training_loss  # noqa: E402
from optimizer.eval import load_run  # noqa: E402
from optimizer.swarm_problem import trained_loss_weights  # noqa: E402
from swarm.controllers import ControllerSpec  # noqa: E402
from swarm.datasets import load_data_config  # noqa: E402
from visualization import figures as F  # noqa: E402
from visualization.animate import animate_grid  # noqa: E402
from visualization.collect import (PHASE1_STYLE, BASELINE, Rule, episode, evaluate_rule,  # noqa: E402
                                   hand_tuned_rule, load_phase1, load_phase2, load_phase3, load_split,
                                   newest_tag, pick_episodes, simulate_rule)


def _parse(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp1-tag", help="phase1.sh invocation (default: the newest exp1_*)")
    ap.add_argument("--exp2-tag", help="phase2.sh invocation (default: the newest exp2_*)")
    ap.add_argument("--exp3-tag", help="phase3.sh invocation (default: the newest exp3_*)")
    ap.add_argument("--phases", default="1,2,3", help="phases to draw (missing invocations are skipped)")
    ap.add_argument("--splits", default="test_id,test_ood", help="test splits for the Exp1 / Exp2 metrics")
    ap.add_argument("--anim-split", default="test_id", help="split of the Exp1 / Exp2 episodes shown")
    ap.add_argument("--per-scenario", type=int, default=1, help="episodes (Exp3: maps) shown per scenario type")
    ap.add_argument("--pick", choices=["first", "hardest", "median"], default="first",
                    help="which episodes of a scenario type: by index, or by the mean task loss of the rules shown")
    ap.add_argument("--no-animate", action="store_true", help="figures only")
    ap.add_argument("--format", choices=["gif", "mp4"], default="gif")
    ap.add_argument("--stride", type=int, default=5, help="simulation steps per animation frame")
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--horizon", type=int, help="override every split's T (quick looks only)")
    ap.add_argument("--tag", help="suffix for the output folder")
    ap.add_argument("--results-root", type=Path, default=RESULTS_ROOT)
    ap.add_argument("--data-dir", type=Path, help="default: the runs' data folder")
    ap.add_argument("--data-config", type=Path, help="default: the runs' data config")
    return ap.parse_args(argv)


class Report:
    """Collects the figures written and the notes for index.md."""

    def __init__(self, out_dir: Path):
        self.out_dir = out_dir
        self.sections: list[tuple[str, list[str]]] = []

    def section(self, title: str) -> list[str]:
        lines: list[str] = []
        self.sections.append((title, lines))
        return lines

    def figure(self, lines: list[str], path: Path | None, what: str) -> None:
        if path is not None:
            lines.append(f"- [`{path.relative_to(self.out_dir)}`]({path.relative_to(self.out_dir)}): {what}")

    def write(self, header: list[str]) -> Path:
        text = "\n".join(header) + "\n"
        for title, lines in self.sections:
            text += f"\n## {title}\n\n" + "\n".join(lines) + "\n"
        path = self.out_dir / "index.md"
        path.write_text(text)
        return path


def rules_table(lines: list[str], rules: list[Rule]) -> None:
    lines += ["", "| Rule | Run | Selection |", "|---|---|---|"]
    lines += [f"| {r.name} | `{r.run or '—'}` | {r.note} |" for r in rules]
    lines.append("")


def show_episodes(rules: list[Rule], split, losses, args, sim, folder: Path, title: str, report_lines,
                  ncols: int) -> None:
    """Trajectory grid and side-by-side animations of the rules on the chosen episodes of a split."""
    chosen = pick_episodes(split, losses, args.per_scenario, args.pick)
    panels = []
    for i in chosen:
        ep = episode(split, i)
        trajs = [simulate_rule(r, ep, sim, split.horizon) for r in rules]
        panels.append((f"{split.name} #{i}\n{split.scenarios[i]}", ep, list(zip(rules, trajs))))
        if not args.no_animate:
            path = folder / "animations" / f"{split.name}_{i:03d}_{split.scenarios[i]}.{args.format}"
            animate_grid(trajs, [r.name for r in rules], ep, sim, path, stride=args.stride, fps=args.fps,
                         ncols=ncols, suptitle=f"{title}: {split.name} #{i} ({split.scenarios[i]})")
            print(f"  animation {path.relative_to(folder.parent)}", flush=True)
    path = F.trajectory_grid(panels, sim, folder / "trajectories.png", f"{title}: final trajectories")
    report_lines.append(f"- [`{path.relative_to(folder.parent)}`]({path.relative_to(folder.parent)}): every rule's "
                        f"trajectories on {len(chosen)} {split.name} episodes ({args.per_scenario} per scenario type, "
                        f"pick: {args.pick})")
    if not args.no_animate:
        report_lines.append(f"- `{folder.name}/animations/`: the same episodes as side-by-side animations")


# --------------------------------------------------------------------------- #
# Phase 1 and 2
# --------------------------------------------------------------------------- #
def evaluate_groups(groups: dict, rule_of, splits, sim, metrics: dict, prefix: str) -> list[dict]:
    """{split: overall} for every run of every group, cached into metrics."""
    out = {}
    for key, runs in groups.items():
        out[key] = []
        for r in runs:
            rule = rule_of(key, r)
            res = {s.name: evaluate_rule(rule, s, sim)["overall"] for s in splits}
            metrics[f"{prefix}:{r['dir']}"] = res
            out[key].append(res)
    return out


def phase1(p1, splits, anim_split, args, sim, cfg, data_dir, report: Report, metrics: dict) -> None:
    folder = report.out_dir / "phase1"
    lines = report.section(f"Exp1: the 5-D fixed rule (tag `{p1.tag}`)")
    first = next(iter(p1.groups.values()))[0]
    reference = hand_tuned_training_loss(first["config"], sim, trained_loss_weights(first["result"]["info"]))
    style_of = lambda key: PHASE1_STYLE.get(key, (key, BASELINE, "-"))
    report.figure(lines, F.p1_convergence(p1, style_of, reference, folder / "convergence.png"),
                  "best-so-far training loss vs evaluations, median over seeds, with the hand-tuned rule's loss")
    report.figure(lines, F.p1_wallclock(p1, style_of, reference, folder / "wallclock.png"),
                  "the same vs wall-clock seconds, and the optimization and compile time per run")
    rule_of = lambda key, r: Rule(key, style_of(key)[0], r["controller"], r["theta"], style_of(key)[1])
    print("Exp1: evaluating every run on " + ", ".join(s.name for s in splits), flush=True)
    per_run = evaluate_groups(p1.groups, rule_of, splits, sim, metrics, "exp1")
    hand = hand_tuned_rule()
    hand_res = {s.name: evaluate_rule(hand, s, sim)["overall"] for s in splits}
    metrics["hand_tuned"] = hand_res
    groups = [(style_of(k)[0], style_of(k)[1], per_run[k]) for k in p1.groups]
    report.figure(lines, F.metric_dots(groups, [("hand-tuned", F.REFERENCE, hand_res)], [s.name for s in splits],
                                       folder / "test_metrics.png", "Exp1 on the test splits: every seed's best rule"),
                  "test metrics of every seed (dots) and the median (large dot); dashed: hand-tuned")
    report.figure(lines, F.p1_weights(p1, style_of, load_frozen()["hand_weights"], folder / "weights.png"),
                  "the behavior weights each method found, per seed; ringed: the selected seed")
    rules = [hand] + p1.rules()
    losses = np.asarray([evaluate_rule(r, anim_split, sim)["task_loss"] for r in rules])
    print("Exp1: trajectories" + ("" if args.no_animate else " and animations"), flush=True)
    show_episodes(rules, anim_split, losses, args, sim, folder, "Exp1", lines, ncols=3)
    rules_table(lines, rules)


def phase2(p2, splits, anim_split, args, sim, cfg, data_dir, report: Report, metrics: dict) -> None:
    folder = report.out_dir / "phase2"
    lines = report.section(f"Exp2: the 25-D adaptive rule (tag `{p2.tag}`)")
    report.figure(lines, F.p2_convergence(p2, folder / "convergence.png"),
                  "each cell's own training objective vs evaluations, one line per start (stage switches dotted)")
    report.figure(lines, F.p2_wallclock(p2, folder / "wallclock.png"),
                  "hard validation loss at the checkpoints vs wall-clock (the comparable curve), and the time per run")
    rules = p2.rules(sim, cfg, data_dir)
    by_key = {r.key: r for r in rules}
    rule_of = lambda key, r: Rule(key, by_key[key].name, r["controller"], r["theta"], by_key[key].color,
                                  train_p=r["train_p"], clock=by_key[key].clock)
    print("Exp2: evaluating every run on " + ", ".join(s.name for s in splits), flush=True)
    per_run = evaluate_groups(p2.groups, rule_of, splits, sim, metrics, "exp2")
    hand = hand_tuned_rule()
    refs = [("hand-tuned", F.REFERENCE, {s.name: evaluate_rule(hand, s, sim)["overall"] for s in splits})]
    fixed = p2.fixed_rule()
    if fixed is not None:
        refs.append(("Fixed-5 b_F* (Exp1)", BASELINE, {s.name: evaluate_rule(fixed, s, sim)["overall"]
                                                       for s in splits}))
    groups = [(by_key[k].name, by_key[k].color, per_run[k]) for k in p2.groups]
    report.figure(lines, F.metric_dots(groups, refs, [s.name for s in splits], folder / "test_metrics.png",
                                       "Exp2 on the test splits: every start's selected rule"),
                  "test metrics of every start (dots) and the median; dashed: hand-tuned and the Exp1 rule b_F*")
    if p2.theta_u_dir is not None:
        _, _, controller, theta = load_run(p2.theta_u_dir)
        if controller.kind == "adaptive":
            report.figure(lines, F.p2_weights_heatmap(theta, load_frozen()["mu_z_fi"], sim.controller.w_max,
                                                      folder / "weights_heatmap.png"),
                          "theta_U's behavior weights over density and obstacle distance, gamma = 0 and 1")
    shown = [hand] + ([fixed] if fixed is not None else []) + rules
    losses = np.asarray([evaluate_rule(r, anim_split, sim)["task_loss"] for r in shown])
    print("Exp2: trajectories" + ("" if args.no_animate else " and animations"), flush=True)
    show_episodes(shown, anim_split, losses, args, sim, folder, "Exp2", lines, ncols=4)
    rules_table(lines, shown)


# --------------------------------------------------------------------------- #
# Phase 3 and the demo
# --------------------------------------------------------------------------- #
def exp3_maps(p3, args) -> list[tuple[str, int]]:
    """(split, map id) shown: per split and scenario type, the first map or the one hardest for theta_U."""
    out = []
    for split, recs in p3.finetune.items():
        by_scenario = {}
        for rec in recs:
            u0 = next((r["task_loss"] for r in rec["rows"] if r["method"] == "U-0"), 0.0)
            by_scenario.setdefault(rec["rows"][0]["scenario"], []).append((u0, rec["map_id"]))
        for maps in by_scenario.values():
            if args.pick == "hardest":
                maps = sorted(maps, reverse=True)
            elif args.pick == "median":
                maps = sorted(maps)
                maps = maps[len(maps) // 2:] + maps[:len(maps) // 2]
            out += [(split, m) for _, m in maps[: args.per_scenario]]
    return out


def phase3(p3, args, sim, cfg, data_dir, report: Report) -> list[tuple[str, int, object, list[Rule]]]:
    folder = report.out_dir / "phase3"
    lines = report.section(f"Exp3: amortized warm starts (tag `{p3.tag}`)")
    m = p3.model
    lines += [f"Model: mu = {m['mu']:g}, lambda_W = {m['lambda_W']:g}, {m['train_maps']} training maps, "
              f"offline cost {m['offline_rollouts']} rollouts; theta_U = {m['theta_u_source']}.", ""]
    report.figure(lines, F.p3_traces(p3, "rollouts", folder / "convergence.png"),
                  "per-map solves and fine-tuning: best-so-far adaptation objective vs rollouts (relative to theta_U)")
    report.figure(lines, F.p3_traces(p3, "time", folder / "wallclock.png", cost=True),
                  "the same vs wall-clock seconds, and the minutes each step took")
    report.figure(lines, F.p3_anytime(p3, folder / "test_metrics.png"),
                  "evaluation-episode task loss and success-and-collision-free vs fine-tuning budget (Figure 5)")
    report.figure(lines, F.p3_gaps(p3, folder / "gaps.png"), "Delta_U vs Delta_A per test map (Figure 6)")
    shown = []
    panels = []
    print("Exp3: trajectories" + ("" if args.no_animate else " and animations"), flush=True)
    for split, map_id in exp3_maps(p3, args):
        mp = am.split_maps(split, sim, cfg, data_dir, [map_id])[0]
        data = load_split(split, sim, cfg, data_dir, args.horizon)
        idx = mp.eval[0]
        ep = episode(data, idx)
        rules = p3.map_rules(split, map_id)
        trajs = [simulate_rule(r, ep, sim, data.horizon) for r in rules]
        panels.append((f"{split} map {map_id}\n{mp.scenario}", ep, list(zip(rules, trajs))))
        shown.append((split, map_id, ep, data.horizon))
        if not args.no_animate:
            path = folder / "animations" / f"{split}_map{map_id:03d}_{mp.scenario}.{args.format}"
            animate_grid(trajs, [r.name for r in rules], ep, sim, path, stride=args.stride, fps=args.fps, ncols=3,
                         suptitle=f"Exp3: {split} map {map_id} ({mp.scenario}), an evaluation episode")
            print(f"  animation {path.relative_to(report.out_dir)}", flush=True)
    if panels:
        path = F.trajectory_grid(panels, sim, folder / "trajectories.png",
                                 "Exp3: zero-shot, fine-tuned and oracle rules on an evaluation episode of each map")
        report.figure(lines, path, f"every rule on {len(panels)} test maps (one evaluation episode each)")
        if not args.no_animate:
            lines.append("- `phase3/animations/`: the same maps as side-by-side animations")
    return shown


def demo(p1, p2, p3, shown, args, sim, report: Report) -> None:
    """The doc's main demo: hand-tuned, Exp1 b_F*, theta_U and Exp3 FT-A on the same Exp3 test episode."""
    lines = report.section("Demo: the four stages side by side")
    fixed = p2.fixed_rule() if p2 is not None else None
    if fixed is None and p1 is not None and "cmaes" in p1.best:
        run = p1.best["cmaes"]
        fixed = Rule("b_F*", "Exp1 fixed rule", run["controller"], run["theta"], BASELINE)
    seen_splits = set()
    for split, map_id, ep, horizon in shown:
        if split in seen_splits:
            continue                                         # one demo map per split
        seen_splits.add(split)
        rules = [hand_tuned_rule()] + ([fixed] if fixed is not None else [])
        rules.append(Rule("theta_U", "theta_U (Exp2, zero-shot)", ControllerSpec("adaptive"),
                          np.asarray(p3.model["model"]["theta_u"]), F.REFERENCE))
        ft = [r for r in p3.map_rules(split, map_id) if r.key == "FT-A"]
        rules += [Rule("FT-A", f"Exp3 {ft[0].name}", ft[0].controller, ft[0].theta, ft[0].color)] if ft else []
        trajs = [simulate_rule(r, ep, sim, horizon) for r in rules]
        path = report.out_dir / "demo" / f"demo_{split}_map{map_id:03d}.{args.format}"
        animate_grid(trajs, [r.name for r in rules], ep, sim, path, stride=args.stride, fps=args.fps, ncols=len(rules),
                     suptitle=f"Hand-tuned -> Exp1 -> Exp2 -> Exp3: {split} map {map_id}")
        lines.append(f"- [`{path.relative_to(report.out_dir)}`]({path.relative_to(report.out_dir)}): "
                     + ", ".join(r.name for r in rules))
        print(f"  demo {path.relative_to(report.out_dir)}", flush=True)


# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> Path:
    args = _parse(argv)
    t0 = time.time()
    phases = {int(p) for p in args.phases.replace(" ", "").split(",") if p}
    tags = {1: args.exp1_tag or (newest_tag(args.results_root, "exp1_", "runs.txt") if 1 in phases else None),
            2: args.exp2_tag or (newest_tag(args.results_root, "exp2_", "runs.txt") if 2 in phases else None),
            3: args.exp3_tag or (newest_tag(args.results_root, "exp3_", "model.txt") if 3 in phases else None)}
    p1 = load_phase1(args.results_root, tags[1]) if 1 in phases and tags[1] else None
    p2 = load_phase2(args.results_root, tags[2]) if 2 in phases and tags[2] else None
    p3 = load_phase3(args.results_root, tags[3]) if 3 in phases and tags[3] else None
    if not (p1 or p2 or p3):
        raise SystemExit("no phase results found: pass --exp1-tag / --exp2-tag / --exp3-tag")
    for k, p in ((1, p1), (2, p2), (3, p3)):
        if k in phases and p is None:
            print(f"Exp{k}: no invocation found, skipped")

    sim = load_sim_params()
    first_run = next(iter((p1 or p2).groups.values()))[0]["config"] if (p1 or p2) else {}
    data_dir = Path(args.data_dir or first_run.get("data_dir") or DATA_ROOT)
    cfg = load_data_config(args.data_config or first_run.get("data_config"))
    out_dir = make_run_dir("figures", {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
                           | {"tags": tags}, args.results_root, args.tag)
    report = Report(out_dir)
    metrics: dict = {}
    split_names = [s.strip() for s in args.splits.split(",") if s.strip()]
    splits = [load_split(s, sim, cfg, data_dir, args.horizon) for s in split_names] if (p1 or p2) else []
    anim_split = load_split(args.anim_split, sim, cfg, data_dir, args.horizon) if (p1 or p2) else None

    if p1:
        phase1(p1, splits, anim_split, args, sim, cfg, data_dir, report, metrics)
    if p2:
        phase2(p2, splits, anim_split, args, sim, cfg, data_dir, report, metrics)
    shown = phase3(p3, args, sim, cfg, data_dir, report) if p3 else []
    if p3 and not args.no_animate and shown:
        demo(p1, p2, p3, shown, args, sim, report)

    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=1, default=float))
    index = report.write([
        "# Results: Exp1 / Exp2 / Exp3 (p = 1)", "",
        "Tags: " + ", ".join(f"Exp{k} `{v}`" for k, v in tags.items() if v) + f". Test splits: {split_names}; "
        f"episodes shown from `{args.anim_split}` ({args.per_scenario} per scenario type, pick: {args.pick}).",
        "Selected rules are the runs with the best validation success-and-collision-free rate (ties: task loss).",
        "Agent colours in the animations: the dominant behavior (separation, alignment, cohesion, goal, obstacle).",
    ])
    print(f"\n{index.relative_to(args.results_root)} written in {time.time() - t0:.0f}s")
    print(f"results: {out_dir}")
    return out_dir


if __name__ == "__main__":
    main()
