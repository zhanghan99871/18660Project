"""Figures and animations of the Exp1 / Exp2 / Exp3 results, fully informed (p = 1) or partially informed.

    python -m visualization.results --exp1-tag exp1_main --exp2-tag exp2_main --exp3-tag exp3_main
    python -m visualization.results                          # the newest exp1_* / exp2_* / exp3_* invocations
    python -m visualization.results --phases 1,2 --no-animate
    python -m visualization.results --splits test_id,test_ood --pick hardest
    python -m visualization.results --pi-tag pi0.2_20261201-120000     # a partially_informed.sh invocation
    python -m visualization.results --pi-tag newest --long             # ... tested and animated at 2T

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

--pi-tag draws one partially_informed.sh invocation instead, at its informed
fraction p (only the informed agents see the goal; they are outlined in the
animations): Exp1-PI (the four masks trained at p, and the FI controls trained
at p = 1 in their own panel), Exp2-PI (the adaptive rule at p, with the FI
theta_U as transfer baseline at gamma = 0 and 1), Exp3-PI and the demo
(hand-tuned, PI b_F*, theta_U^PI, Exp3-PI FT-A), with the same figures. Its
test splits default to pi_test_id, pi_test_ood; --long tests and animates
Exp1-PI / Exp2-PI at 2T.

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
from visualization.collect import (PHASE1_STYLE, BASELINE, Phase1, Rule, cell_style, episode,  # noqa: E402
                                   evaluate_rule, hand_tuned_rule, load_phase1, load_phase2, load_phase3, load_pi,
                                   load_split, newest_pi_tag, newest_tag, pi_style, pick_episodes, simulate_rule)

PI_METRICS = (("success_and_collision_free", "success & collision-free"), ("arrival", "arrival"),
              ("arrival_uninformed", "uninformed arrival"), ("collision_free_rate", "collision-free"),
              ("task_loss", "task loss"))


def _parse(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp1-tag", help="phase1.sh invocation (default: the newest exp1_*)")
    ap.add_argument("--exp2-tag", help="phase2.sh invocation (default: the newest exp2_*)")
    ap.add_argument("--exp3-tag", help="phase3.sh invocation (default: the newest exp3_*)")
    ap.add_argument("--pi-tag", help="a partially_informed.sh invocation (or 'newest'): draw it at its p instead")
    ap.add_argument("--phases", default="1,2,3", help="phases to draw (missing invocations are skipped)")
    ap.add_argument("--splits", help="test splits for the Exp1 / Exp2 metrics (default test_id,test_ood; "
                                     "with --pi-tag pi_test_id,pi_test_ood)")
    ap.add_argument("--anim-split", help="split of the Exp1 / Exp2 episodes shown (default test_id; with --pi-tag "
                                         "pi_test_id)")
    ap.add_argument("--long", action="store_true", help="with --pi-tag: test and animate Exp1-PI / Exp2-PI at 2T")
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


def phase3(p3, args, sim, cfg, data_dir, report: Report, label: str = "Exp3") -> list[tuple[str, int, object, int]]:
    folder = report.out_dir / "phase3"
    lines = report.section(f"{label}: amortized warm starts (tag `{p3.tag}`)")
    m = p3.model
    lines += [f"Model: mu = {m['mu']:g}, lambda_W = {m['lambda_W']:g}, {m['train_maps']} training maps, "
              f"offline cost {m['offline_rollouts']} rollouts; theta_U = {m['theta_u_source']}"
              + (f"; every step at p = {p3.p:g}." if p3.p < 1 else "."), ""]
    if not (any("trace" in r for r in p3.solves)
            and any("traces" in rec for recs in p3.finetune.values() for rec in recs)):
        note = ("the Exp3 folders were made before per-evaluation traces were recorded (phase3.sh before the eval "
                "branch), so the convergence and wall-clock curves are empty: rerun phase3.sh on this branch with a "
                "new --tag (the same tag resumes and skips the finished maps)")
        print(f"{label}: note: {note}", flush=True)
        lines += [f"> Note: {note}.", ""]
    report.figure(lines, F.p3_traces(p3, "rollouts", folder / "convergence.png", label=label),
                  "per-map solves and fine-tuning: best-so-far adaptation objective vs rollouts (relative to theta_U)")
    report.figure(lines, F.p3_traces(p3, "time", folder / "wallclock.png", cost=True, label=label),
                  "the same vs wall-clock seconds, and the minutes each step took")
    report.figure(lines, F.p3_anytime(p3, folder / "test_metrics.png", label=label),
                  "evaluation-episode task loss and success-and-collision-free vs fine-tuning budget (Figure 5)")
    report.figure(lines, F.p3_gaps(p3, folder / "gaps.png", label=label if p3.p < 1 else ""),
                  "Delta_U vs Delta_A per test map (Figure 6)")
    shown = []
    panels = []
    print(f"{label}: trajectories" + ("" if args.no_animate else " and animations"), flush=True)
    for split, map_id in exp3_maps(p3, args):
        mp = am.split_maps(split, sim, cfg, data_dir, [map_id])[0]
        data = load_split(split, sim, cfg, data_dir, args.horizon, p=p3.p)
        idx = mp.eval[0]
        ep = episode(data, idx)
        rules = p3.map_rules(split, map_id)
        trajs = [simulate_rule(r, ep, sim, data.horizon) for r in rules]
        panels.append((f"{split} map {map_id}\n{mp.scenario}", ep, list(zip(rules, trajs))))
        shown.append((split, map_id, ep, data.horizon))
        if not args.no_animate:
            path = folder / "animations" / f"{split}_map{map_id:03d}_{mp.scenario}.{args.format}"
            animate_grid(trajs, [r.name for r in rules], ep, sim, path, stride=args.stride, fps=args.fps, ncols=3,
                         suptitle=f"{label}: {split} map {map_id} ({mp.scenario}), an evaluation episode")
            print(f"  animation {path.relative_to(report.out_dir)}", flush=True)
    if panels:
        path = F.trajectory_grid(panels, sim, folder / "trajectories.png",
                                 f"{label}: zero-shot, fine-tuned and oracle rules on an evaluation episode "
                                 "of each map")
        report.figure(lines, path, f"every rule on {len(panels)} test maps (one evaluation episode each)")
        if not args.no_animate:
            lines.append("- `phase3/animations/`: the same maps as side-by-side animations")
    return shown


def demo(fixed: Rule | None, p3, shown, args, sim, report: Report, names=("Exp1", "Exp2", "Exp3")) -> None:
    """The doc's main demo: hand-tuned, the fixed rule b_F*, theta_U and Exp3's FT-A on the same Exp3 test episode."""
    lines = report.section("Demo: the four stages side by side" + (f", p = {p3.p:g}" if p3.p < 1 else ""))
    seen_splits = set()
    for split, map_id, ep, horizon in shown:
        if split in seen_splits:
            continue                                         # one demo map per split
        seen_splits.add(split)
        rules = [hand_tuned_rule()] + ([fixed] if fixed is not None else [])
        rules.append(Rule("theta_U", f"theta_U ({names[1]}, zero-shot)", ControllerSpec("adaptive"),
                          np.asarray(p3.model["model"]["theta_u"]), F.REFERENCE, train_p=p3.p))
        ft = [r for r in p3.map_rules(split, map_id) if r.key == "FT-A"]
        rules += [Rule("FT-A", f"{names[2]} {ft[0].name}", ft[0].controller, ft[0].theta, ft[0].color,
                       train_p=p3.p)] if ft else []
        trajs = [simulate_rule(r, ep, sim, horizon) for r in rules]
        path = report.out_dir / "demo" / f"demo_{split}_map{map_id:03d}.{args.format}"
        animate_grid(trajs, [r.name for r in rules], ep, sim, path, stride=args.stride, fps=args.fps, ncols=len(rules),
                     suptitle=f"Hand-tuned -> {names[0]} -> {names[1]} -> {names[2]}: {split} map {map_id}"
                     + (f", p = {p3.p:g} (informed agents outlined)" if p3.p < 1 else ""))
        lines.append(f"- [`{path.relative_to(report.out_dir)}`]({path.relative_to(report.out_dir)}): "
                     + ", ".join(r.name for r in rules))
        print(f"  demo {path.relative_to(report.out_dir)}", flush=True)


# --------------------------------------------------------------------------- #
# A partially informed invocation (--pi-tag)
# --------------------------------------------------------------------------- #
def pi_phase1(pi, splits, anim_split, args, sim, report: Report, metrics: dict) -> None:
    """Exp1-PI: the four masks trained at p (and the FI controls) at p on the test splits."""
    folder, p = report.out_dir / "phase1", pi.p
    lines = report.section(f"Exp1-PI: the 5-D fixed rule at p = {p:g} (tag `{pi.tag}`)")
    ph1, ctl = pi.phase1, pi.controls

    def reference(phase):
        first = next(iter(phase.groups.values()))[0]
        return (hand_tuned_training_loss(first["config"], sim, trained_loss_weights(first["result"]["info"])),
                first["config"]["split"])

    ref, split_pi = reference(ph1)
    ctl_ref, split_fi = reference(ctl) if ctl else (None, "")
    titles = (f"Trained at p = {p:g} on {split_pi} (median over seeds)", f"FI controls, trained at p = 1 on {split_fi}")
    report.figure(lines, F.p1_convergence(ph1, pi_style, ref, folder / "convergence.png", ctl, ctl_ref, titles),
                  "best-so-far training loss vs evaluations, median over seeds; the FI controls (trained at p = 1, "
                  "another objective) in their own panel; dashed: the hand-tuned rule's loss on each objective")
    report.figure(lines, F.p1_wallclock(ph1, pi_style, ref, folder / "wallclock.png", ctl, ctl_ref, titles),
                  "the same vs wall-clock seconds, and the optimization and compile time per run")
    groups = {**ph1.groups, **(ctl.groups if ctl else {})}
    rule_of = lambda key, r: Rule(key, pi_style(key)[0], r["controller"], r["theta"], pi_style(key)[1],
                                  train_p=r["train_p"])
    print(f"Exp1-PI: evaluating every run at p = {p:g} on " + ", ".join(s.name for s in splits), flush=True)
    per_run = evaluate_groups(groups, rule_of, splits, sim, metrics, "exp1pi")
    hand = hand_tuned_rule()
    hand_res = {s.name: evaluate_rule(hand, s, sim)["overall"] for s in splits}
    metrics["hand_tuned"] = hand_res
    report.figure(lines, F.metric_dots([(pi_style(k)[0], pi_style(k)[1], per_run[k]) for k in groups],
                                       [("hand-tuned", F.REFERENCE, hand_res)], [s.name for s in splits],
                                       folder / "test_metrics.png",
                                       f"Exp1-PI tested at p = {p:g}: every seed's rule (the FI controls too)",
                                       metrics=PI_METRICS),
                  f"test metrics at p = {p:g} of every seed (dots) and the median, uninformed arrival included; "
                  "dashed: hand-tuned")
    report.figure(lines, F.p1_weights(Phase1(pi.tag, groups), pi_style, load_frozen()["hand_weights"],
                                      folder / "weights.png",
                                      f"Exp1-PI: behavior weights trained at p = {p:g} and at p = 1 (FI controls)"),
                  "the behavior weights of every mask at p and at p = 1, per seed; ringed: the selected seed")
    rules = [hand]
    for phase, where in ((ph1, f"p = {p:g}"), (ctl, "p = 1")):
        if phase is None:
            continue
        for key, run in phase.best.items():
            if key.startswith("fi_") and key != "fi_full":
                continue                                     # of the controls, only Fixed-5 is shown
            name, color, ls = pi_style(key)
            rules.append(Rule(key, name, run["controller"], run["theta"], color, ls, str(run["dir"]),
                              f"best of {len(phase.groups[key])} seed(s) by validation at {where}, seed {run['seed']}",
                              run["train_p"]))
    losses = np.asarray([evaluate_rule(r, anim_split, sim)["task_loss"] for r in rules])
    print("Exp1-PI: trajectories" + ("" if args.no_animate else " and animations"), flush=True)
    show_episodes(rules, anim_split, losses, args, sim, report.out_dir / "phase1", f"Exp1-PI (p = {p:g})", lines,
                  ncols=3)
    rules_table(lines, rules)


def pi_fixed_rule(pi) -> Rule | None:
    """The PI Fixed-5 warm start b_F* (the best PI Fixed-5 run on validation)."""
    if pi.b_f_star_dir is None or not (pi.b_f_star_dir / "result.json").exists():
        return None
    _, _, controller, theta = load_run(pi.b_f_star_dir)
    return Rule("b_F*", "PI Fixed-5 b_F*", controller, theta, BASELINE, run=str(pi.b_f_star_dir),
                note=f"the warm start: best PI Fixed-5 seed by validation at p = {pi.p:g}", train_p=pi.p)


def pi_phase2(pi, splits, anim_split, args, sim, cfg, data_dir, report: Report, metrics: dict) -> None:
    """Exp2-PI: the adaptive rule at p, with the FI theta_U as transfer baseline (gamma = 0 and 1)."""
    folder, p, ph2 = report.out_dir / "phase2", pi.p, pi.phase2
    lines = report.section(f"Exp2-PI: the 25-D adaptive rule at p = {p:g} (tag `{pi.tag}`)")
    report.figure(lines, F.p2_convergence(ph2, folder / "convergence.png",
                                          f"Exp2-PI convergence at p = {p:g}: each start's training objective "
                                          "(dotted lines: stage switches)"),
                  "the training objective at p vs evaluations, one line per start")
    report.figure(lines, F.p2_wallclock(ph2, folder / "wallclock.png", f"Exp2-PI at p = {p:g} (validation at p)"),
                  "hard validation loss at p at the checkpoints vs wall-clock, and the time per run")
    name_of = lambda key: f"PI Adaptive-25 ({cell_style(key)[0]})"
    rule_of = lambda key, r: Rule(key, name_of(key), r["controller"], r["theta"], cell_style(key)[1],
                                  train_p=r["train_p"])
    print(f"Exp2-PI: evaluating every run at p = {p:g} on " + ", ".join(s.name for s in splits), flush=True)
    per_run = evaluate_groups(ph2.groups, rule_of, splits, sim, metrics, "exp2pi")
    groups = [(name_of(k), cell_style(k)[1], per_run[k]) for k in ph2.groups]
    transfer = []
    if pi.fi_adaptive_dir is not None and (pi.fi_adaptive_dir / "result.json").exists():
        _, _, controller, theta = load_run(pi.fi_adaptive_dir)
        for g in (0.0, 1.0):
            transfer.append(Rule(f"fi_gamma{g:g}", f"FI theta_U, gamma = {g:g} (transfer)", controller, theta,
                                 BASELINE, ":", str(pi.fi_adaptive_dir),
                                 "the FI adaptive transfer baseline (uninformed goal distance gamma)", 1.0,
                                 gamma_missing=g))
    for r in transfer:
        res = {s.name: evaluate_rule(r, s, sim)["overall"] for s in splits}
        metrics[f"exp2pi:{r.key}:{r.run}"] = res
        groups.append((r.name, r.color, [res]))
    hand = hand_tuned_rule()
    refs = [("hand-tuned", F.REFERENCE, {s.name: evaluate_rule(hand, s, sim)["overall"] for s in splits})]
    fixed = pi_fixed_rule(pi)
    if fixed is not None:
        refs.append((fixed.name, BASELINE, {s.name: evaluate_rule(fixed, s, sim)["overall"] for s in splits}))
    report.figure(lines, F.metric_dots(groups, refs, [s.name for s in splits], folder / "test_metrics.png",
                                       f"Exp2-PI tested at p = {p:g}: every start's rule and the FI transfer baseline",
                                       metrics=PI_METRICS),
                  f"test metrics at p = {p:g} of every start (dots) and the median, and the FI theta_U at gamma = 0 "
                  "and 1; dashed: hand-tuned and the PI warm start b_F*")
    if ph2.theta_u_dir is not None:
        _, _, controller, theta = load_run(ph2.theta_u_dir)
        report.figure(lines, F.p2_weights_heatmap(theta, load_frozen()["mu_z_pi"], sim.controller.w_max,
                                                  folder / "weights_heatmap.png",
                                                  title=f"theta_U^PI (p = {p:g}): behavior weights over the local "
                                                        "context (gamma = 0: at the goal or uninformed, 1: far; "
                                                        "kappa at its mean)"),
                      "theta_U^PI's behavior weights over density and obstacle distance, gamma = 0 and 1 "
                      "(PI centering)")
    rules = []
    for key, run in ph2.best.items():
        u = " = theta_U" if ph2.theta_u_dir and Path(run["dir"]) == ph2.theta_u_dir else ""
        rules.append(Rule(key, name_of(key) + u, run["controller"], run["theta"], cell_style(key)[1], "-",
                          str(run["dir"]), f"best of {len(ph2.groups[key])} start(s) by validation at p = {p:g}, "
                          f"start {run['start']}", run["train_p"]))
    shown = [hand] + ([fixed] if fixed is not None else []) + rules + transfer
    losses = np.asarray([evaluate_rule(r, anim_split, sim)["task_loss"] for r in shown])
    print("Exp2-PI: trajectories" + ("" if args.no_animate else " and animations"), flush=True)
    show_episodes(shown, anim_split, losses, args, sim, folder, f"Exp2-PI (p = {p:g})", lines, ncols=3)
    rules_table(lines, shown)


def pi_main(args, phases: set[int], t0: float) -> Path:
    tag = newest_pi_tag(args.results_root) if args.pi_tag == "newest" else args.pi_tag
    if tag is None:
        raise SystemExit("no partially_informed.sh invocation in results/partially_informed/")
    pi = load_pi(args.results_root, tag)
    sim = load_sim_params()
    runs = [r for ph in (pi.phase1, pi.controls, pi.phase2) if ph for g in ph.groups.values() for r in g]
    first = runs[0]["config"] if runs else {}
    data_dir = Path(args.data_dir or first.get("data_dir") or DATA_ROOT)
    cfg = load_data_config(args.data_config or first.get("data_config"))
    out_dir = make_run_dir("figures", {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
                           | {"pi_tag": tag, "p": pi.p}, args.results_root, args.tag or f"pi_{tag}")
    report = Report(out_dir)
    metrics: dict = {}
    factor = 2 if args.long else 1
    split_names = [s.strip() for s in (args.splits or "pi_test_id,pi_test_ood").split(",") if s.strip()]
    anim_name = args.anim_split or "pi_test_id"
    need = (1 in phases and pi.phase1) or (2 in phases and pi.phase2)
    splits = [load_split(s, sim, cfg, data_dir, args.horizon, pi.p, factor) for s in split_names] if need else []
    anim_split = load_split(anim_name, sim, cfg, data_dir, args.horizon, pi.p, factor) if need else None
    missing = [f"Exp{k}-PI" for k, ph in ((1, pi.phase1), (2, pi.phase2), (3, pi.phase3)) if k in phases and ph is None]
    if missing:
        print(f"{', '.join(missing)}: no runs in {pi.root}, skipped")
    if 1 in phases and pi.phase1:
        pi_phase1(pi, splits, anim_split, args, sim, report, metrics)
    if 2 in phases and pi.phase2:
        pi_phase2(pi, splits, anim_split, args, sim, cfg, data_dir, report, metrics)
    shown = []
    if 3 in phases and pi.phase3:
        shown = phase3(pi.phase3, args, sim, cfg, data_dir, report, label=f"Exp3-PI (p = {pi.p:g})")
        if not args.no_animate and shown:
            demo(pi_fixed_rule(pi), pi.phase3, shown, args, sim, report, names=("Exp1-PI", "Exp2-PI", "Exp3-PI"))
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=1, default=float))
    horizon = "2T" if args.long else "T"
    index = report.write([
        f"# Results: partially informed, p = {pi.p:g} (tag `{tag}`)", "",
        f"Runs in `{pi.root}`. Every rule is tested at p = {pi.p:g} (only the informed agents see the goal) at "
        f"{horizon}: test splits {split_names}; episodes shown from `{anim_name}` ({args.per_scenario} per scenario "
        f"type, pick: {args.pick}).",
        "Selected rules are the runs with the best validation success-and-collision-free rate at their training p "
        "(ties: task loss).",
        "Agent colours in the animations: the dominant behavior; informed agents are outlined in black "
        "(trajectories: informed paths in the contrasting colour).",
    ])
    print(f"\n{index.relative_to(args.results_root)} written in {time.time() - t0:.0f}s")
    print(f"results: {out_dir}")
    return out_dir


# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> Path:
    args = _parse(argv)
    t0 = time.time()
    phases = {int(p) for p in args.phases.replace(" ", "").split(",") if p}
    if args.pi_tag:
        return pi_main(args, phases, t0)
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
    split_names = [s.strip() for s in (args.splits or "test_id,test_ood").split(",") if s.strip()]
    args.anim_split = args.anim_split or "test_id"
    splits = [load_split(s, sim, cfg, data_dir, args.horizon) for s in split_names] if (p1 or p2) else []
    anim_split = load_split(args.anim_split, sim, cfg, data_dir, args.horizon) if (p1 or p2) else None

    if p1:
        phase1(p1, splits, anim_split, args, sim, cfg, data_dir, report, metrics)
    if p2:
        phase2(p2, splits, anim_split, args, sim, cfg, data_dir, report, metrics)
    shown = phase3(p3, args, sim, cfg, data_dir, report) if p3 else []
    if p3 and not args.no_animate and shown:
        fixed = p2.fixed_rule() if p2 is not None else None
        if fixed is None and p1 is not None and "cmaes" in p1.best:
            run = p1.best["cmaes"]
            fixed = Rule("b_F*", "Exp1 fixed rule", run["controller"], run["theta"], BASELINE)
        demo(fixed, p3, shown, args, sim, report)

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
