"""Analysis of finished experiments: generalization gap, Figure 4 (with T-Scale) and Figure 9 (design doc §8.2, §8.3).

    python -m experiments.analyze generalization --exp1-tag exp1_main --exp2-tag exp2_main --out <dir>
    python -m experiments.analyze generalization --out <dir>            # the newest exp1_* / exp2_* invocations
    python -m experiments.analyze pi --pi-tag pi0.2_20261201-120000 --out <dir>
    python -m experiments.analyze pi --out <dir>                        # the newest partially informed test sweep

analyze.sh at the project root runs both into results/analysis/<timestamp>_<tag>/.

  generalization  every run of the phase1.sh / phase2.sh invocations (each seed and start; --scope selected:
                  only each group's selected run) is evaluated with the hard simulator on its own training
                  split and on the test splits: T-ID, T-OOD and T-Scale (N = 20 / 50 / 100 x fixed area /
                  fixed density). The generalization gap (doc §8.3) is test minus train for the task loss
                  and train minus test for the success-and-collision-free rate, per test set; for T-Scale
                  also their mean over the scale splits. Writes gap.csv, gap.md, gap.png (every group),
                  h3.md (multi-map theta_U cell vs the single-map H3 runs) and fig4_tests.png (doc Figure 4:
                  Fixed-5, Adaptive-25 and Time-25 on T-ID, T-OOD and T-Scale, the hand-tuned rule dashed).
                  Every evaluation is cached in evaluations.json: rerunning into the same --out evaluates
                  only what is missing, so an interrupted run resumes and a redraw costs no simulation.
  pi              doc Figure 9 from a partially_informed.sh test sweep (experiments.pi_evaluate's
                  results.csv): overall and uninformed arrival vs the tested informed fraction p, for every
                  rule (median over seeds / starts, whiskers: the spread), at T and, hollow, at 2T. One
                  figure per test split: rules trained at p on the left, rules trained at p = 1 (the FI
                  transfer baselines and controls) on the right. Writes fig9_<split>.png, fig9.csv, pi.md.

  progress        loss and success of the best-so-far rule along each optimization run, per method: Phase 1
                  (every method x seed: the best rule after k evaluations, k on a geometric grid of --points),
                  Phase 2 (every cell x start: the rule the run would return at each validation checkpoint) and
                  Phase 3 (every fine-tuning method at each budget, on the maps' evaluation episodes). Phases 1
                  and 2 are tested on --split (test_id) with the hard simulator. x: evaluations (rollouts for
                  Phase 3) and wall-clock seconds. Writes progress_phase<k>.png, progress.csv.
  timeline        loss, success rate and collision-free rate over simulation time t within an episode, for
                  each method's selected rule (and the hand-tuned rule): Phases 1 and 2 on --split, Phase 3 on
                  the test maps' evaluation episodes. Writes timeline.png, timeline.csv.
  psweep          success vs the training informed fraction p across partially_informed.sh invocations (each
                  tag is one training p; their FI controls and FI adaptive baseline give p = 1): every rule type
                  (the four masks, Adaptive-25, Phase 3 zero-shot and fine-tuned, hand-tuned) tested at its
                  own training p, median over seeds / starts / maps. Writes psweep.png, psweep.csv.

Every stage writes its section of <out>/index.md.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

from swarm.config import DATA_ROOT, RESULTS_ROOT, configure_jax, load_sim_params

configure_jax("float64")

import numpy as np  # noqa: E402

from optimizer.eval import training_clock  # noqa: E402
from swarm.datasets import load_data_config  # noqa: E402
from visualization import analysis_figures as AF  # noqa: E402
from visualization.collect import (BLUE, ORANGE, PHASE1_STYLE, PHASE3_STYLE, PI_MASK_STYLE, REFERENCE,  # noqa: E402
                                   VIOLET, BASELINE, Rule, cell_style, evaluate_rule, hand_tuned_rule,
                                   load_phase1, load_phase2, load_phase3, load_pi, load_split, newest_tag,
                                   timeline_rule)

SCALE_SPLITS = tuple(f"test_scale_n{n}_{s}" for s in ("fixed_area", "fixed_density") for n in (20, 50, 100))
KEYS = ("task_loss", "success_and_collision_free", "success_rate", "collision_free_rate", "arrival")
FIG4_STYLE = {"fixed5": ("Fixed-5 (Exp1 CMA-ES)", BLUE), "adaptive": ("Adaptive-25", ORANGE),
              "time": ("Time-25", VIOLET)}


def _names(text: str | None, default) -> list[str]:
    if text is None:
        return list(default)
    return [s for s in str(text).replace(",", " ").split() if s]


def _parse(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("generalization", help="generalization gap per T-ID / T-OOD / T-Scale, and Figure 4")
    p.add_argument("--exp1-tag", help="phase1.sh invocation (default: the newest exp1_*)")
    p.add_argument("--exp2-tag", help="phase2.sh invocation (default: the newest exp2_*)")
    p.add_argument("--id-splits", help="in-distribution test splits (default test_id)")
    p.add_argument("--ood-splits", help="out-of-distribution test splits (default test_ood)")
    p.add_argument("--scale-splits", help="scale test splits (default the six test_scale_n{20,50,100}_*)")
    p.add_argument("--scope", choices=["all", "selected"], default="all",
                   help="every seed / start, or only each group's selected run")
    p.add_argument("--horizon", type=int, help="override every split's T (quick looks only)")
    p.set_defaults(func=cmd_generalization)

    p = sub.add_parser("pi", help="Figure 9 from a partially_informed.sh test sweep")
    p.add_argument("--pi-tag", help="partially_informed.sh invocation (default: the newest test sweep)")
    p.add_argument("--sweep", type=Path, help="the test sweep folder itself (results/partially_informed/<ts>_<tag>)")
    p.set_defaults(func=cmd_pi)

    p = sub.add_parser("progress", help="loss and success of the best-so-far rule along each optimization run")
    p.add_argument("--split", default="test_id", help="test split of Phases 1 and 2 (test_id)")
    p.add_argument("--points", type=int, default=10, help="checkpoints per Phase 1 / Phase 2 run (10)")
    p.add_argument("--horizon", type=int, help="override T (quick looks only)")
    p.set_defaults(func=cmd_progress)

    p = sub.add_parser("timeline", help="loss, success and collision-free rate over simulation time")
    p.add_argument("--split", default="test_id", help="test split of Phases 1 and 2 (test_id)")
    p.add_argument("--horizon", type=int, help="override T (quick looks only)")
    p.set_defaults(func=cmd_timeline)

    p = sub.add_parser("psweep", help="success vs the training informed fraction p across PI invocations")
    p.add_argument("--pi-tags", help="partially_informed.sh invocations, one per training p (default: all)")
    p.add_argument("--splits", default="pi_test_id,pi_test_ood", help="test splits (pi_test_id,pi_test_ood)")
    p.add_argument("--horizon", type=int, help="override T (quick looks only)")
    p.set_defaults(func=cmd_psweep)

    for name in ("progress", "timeline"):
        sub.choices[name].add_argument("--exp1-tag", help="phase1.sh invocation (default: the newest exp1_*)")
        sub.choices[name].add_argument("--exp2-tag", help="phase2.sh invocation (default: the newest exp2_*)")
    for name in ("progress", "timeline", "psweep"):
        sub.choices[name].add_argument("--exp3-tag", help="phase3.sh invocation, fully informed (default: the "
                                                          "newest exp3_*)")

    for p in sub.choices.values():
        p.add_argument("--out", type=Path, required=True, help="analysis folder (created if missing)")
        p.add_argument("--results-root", type=Path, default=RESULTS_ROOT)
        p.add_argument("--data-dir", type=Path, help="default: the runs' data folder")
        p.add_argument("--data-config", type=Path, help="default: the runs' data config")
    return ap.parse_args(argv)


# --------------------------------------------------------------------------- #
# The index
# --------------------------------------------------------------------------- #
SECTIONS = (("generalization", "generalization/summary.md"), ("progress", "progress/summary.md"),
            ("timeline", "timeline/summary.md"), ("pi", "pi/summary.md"), ("psweep", "psweep/summary.md"))


def write_index(out: Path) -> Path:
    """index.md: every stage's section that exists, in a fixed order."""
    parts = ["# Analysis", "", f"Folder `{out}`. Sections, as far as they were run: generalization gap and "
             "Figure 4 (`generalization/`), loss and success along optimization (`progress/`), over simulation "
             "time (`timeline/`), Figure 9 (`pi/`), success vs the training p (`psweep/`).", ""]
    for _, rel in SECTIONS:
        if (out / rel).exists():
            text = (out / rel).read_text()
            base = rel.split("/")[0] + "/"
            parts.append(text.replace("](", "](" + base).replace("](" + base + "http", "](http"))
    path = out / "index.md"
    path.write_text("\n".join(parts) + "\n")
    return path


# --------------------------------------------------------------------------- #
# generalization
# --------------------------------------------------------------------------- #
class Cache:
    """Overall metrics per (run, split, horizon), saved after every evaluation (resumable)."""

    def __init__(self, path: Path):
        self.path = path
        self.data = json.loads(path.read_text()) if path.exists() else {}
        self.new = 0

    def get(self, rule: Rule, split, sim) -> dict:
        key = f"{rule.run}|{rule.key}|{split.name}|{split.horizon}" + (f"|p{split.p:g}" if split.p < 1 else "")
        if key not in self.data:
            overall = evaluate_rule(rule, split, sim)["overall"]
            self.data[key] = {k: float(overall[k]) for k in KEYS}
            self.new += 1
            self.path.write_text(json.dumps(self.data, indent=1))
        return self.data[key]


def _scale_info(names: list[str], cfg) -> list[tuple[str, int, str]]:
    """(split, N, size setting) of the scale splits, from the data config."""
    out = []
    for name in names:
        spec = cfg.split(name)
        out.append((name, int(spec.n_agents), spec.size_setting))
    return out


def _runs(args):
    tags = {1: args.exp1_tag or newest_tag(args.results_root, "exp1_", "runs.txt"),
            2: args.exp2_tag or newest_tag(args.results_root, "exp2_", "runs.txt")}
    p1 = load_phase1(args.results_root, tags[1]) if tags[1] else None
    p2 = load_phase2(args.results_root, tags[2]) if tags[2] else None
    return tags, p1, p2


def protocol_cell(results_root: Path, tag: str | None, p2) -> str | None:
    """The Exp2 protocol cell (<method>_<schedule>) that Time-25 and H3 were trained with.

    From phase2.sh's protocol.txt; else from the Time-25 / H3 group names; else theta_U's cell. Figure 4
    and H3 compare runs of this one cell, so the controllers or training sets differ but not the optimizer.
    """
    if p2 is None:
        return None
    path = Path(results_root) / "experiments" / str(tag) / "protocol.txt"
    if path.exists() and ":" in path.read_text():
        method, _, sim = path.read_text().strip().partition(":")
        return f"{method}_{sim}"
    for key in p2.groups:
        for suffix in ("_time", "_h3"):
            if key.endswith(suffix):
                return key[: -len(suffix)]
    return p2.theta_u_dir.parent.name if p2.theta_u_dir else None


def _group_rules(p1, p2, scope: str, sim, cfg, data_dir) -> list[dict]:
    """Every group (Exp1 method / ablation, Exp2 cell / Time-25 / H3) with its runs as rules."""
    groups = []
    if p1 is not None:
        best = p1.best
        for key, runs in p1.groups.items():
            name, color, _ = PHASE1_STYLE.get(key, (key, BASELINE, "-"))
            chosen = [best[key]] if scope == "selected" else runs
            groups.append({"key": f"exp1:{key}", "name": f"Exp1 {name}", "color": color, "runs": [
                (r, Rule(key, name, r["controller"], r["theta"], color, run=str(r["dir"]))) for r in chosen]})
    if p2 is not None:
        best = p2.best
        for key, runs in p2.groups.items():
            name, color, _ = cell_style(key)
            u = " = theta_U" if p2.theta_u_dir and any(Path(r["dir"]) == p2.theta_u_dir for r in runs) else ""
            chosen = [best[key]] if scope == "selected" else runs
            rules = []
            for r in chosen:
                clock = training_clock(r["controller"], r["config"], sim, cfg, data_dir) \
                    if r["controller"].kind == "time" else None
                rules.append((r, Rule(key, name, r["controller"], r["theta"], color, run=str(r["dir"]),
                                      train_p=r["train_p"], clock=clock)))
            groups.append({"key": f"exp2:{key}", "name": f"Exp2 {name}{u}", "color": color, "runs": rules})
    return groups


def _gaps(train: dict, test: dict) -> dict:
    return {"task_loss_gap": test["task_loss"] - train["task_loss"],
            "scf_drop": train["success_and_collision_free"] - test["success_and_collision_free"]}


def _spread(vals) -> str:
    v = np.asarray([x for x in vals if x is not None and np.isfinite(x)], dtype=np.float64)
    if v.size == 0:
        return "—"
    if v.size == 1:
        return f"{v[0]:+.3f}"
    return f"{np.median(v):+.3f} [{v.min():+.3f}, {v.max():+.3f}]"


def _value(vals) -> str:
    v = np.asarray([x for x in vals if x is not None and np.isfinite(x)], dtype=np.float64)
    if v.size == 0:
        return "—"
    return f"{np.median(v):.3f}" if v.size == 1 else f"{np.median(v):.3f} [{v.min():.3f}, {v.max():.3f}]"


def cmd_generalization(args) -> Path | None:
    t0 = time.time()
    tags, p1, p2 = _runs(args)
    if p1 is None and p2 is None:
        print("generalization: no phase1.sh / phase2.sh invocation found (results/experiments/exp1_*, exp2_*); "
              "skipped. Pass --exp1-tag / --exp2-tag")
        return None
    out = Path(args.out) / "generalization"
    out.mkdir(parents=True, exist_ok=True)
    sim = load_sim_params()
    first = next(iter((p1 or p2).groups.values()))[0]["config"]
    data_dir = Path(args.data_dir or first.get("data_dir") or DATA_ROOT)
    cfg = load_data_config(args.data_config or first.get("data_config"))
    id_names, ood_names = _names(args.id_splits, ["test_id"]), _names(args.ood_splits, ["test_ood"])
    scale = _scale_info(_names(args.scale_splits, SCALE_SPLITS), cfg)
    tests = {s: load_split(s, sim, cfg, data_dir, args.horizon) for s in id_names + ood_names + [x[0] for x in scale]}
    kind = {**{s: "T-ID" for s in id_names}, **{s: "T-OOD" for s in ood_names}, **{x[0]: "T-Scale" for x in scale}}
    groups = _group_rules(p1, p2, args.scope, sim, cfg, data_dir)
    cache = Cache(out / "evaluations.json")
    n_runs = sum(len(g["runs"]) for g in groups)
    print(f"generalization: {n_runs} runs in {len(groups)} groups (scope {args.scope}) on their training split "
          f"and {len(tests)} test splits: {', '.join(tests)}", flush=True)

    train_splits = {}
    rows = []
    done = 0
    for g in groups:
        for r, rule in g["runs"]:
            config = r["config"]
            tname = config["split"]
            tkey = (tname, config.get("n_agents"), config.get("size_setting"), args.horizon or config.get("horizon"))
            if tkey not in train_splits:
                train_splits[tkey] = load_split(tname, sim, cfg, data_dir, tkey[3])
            train = cache.get(rule, train_splits[tkey], sim)
            base = {"group": g["name"], "run": str(r["dir"]), "seed": r["seed"], "start": r["start"],
                    "train_split": tname}
            rows.append(base | {"split": tname, "set": "train", "n": None, "setting": None} | train
                        | {"task_loss_gap": None, "scf_drop": None})
            for sname, split in tests.items():
                m = cache.get(rule, split, sim)
                n, setting = next(((x[1], x[2]) for x in scale if x[0] == sname), (None, None))
                rows.append(base | {"split": sname, "set": kind[sname], "n": n, "setting": setting} | m
                            | _gaps(train, m))
            done += 1
            print(f"  [{done}/{n_runs}] {g['name']}, seed {r['seed']}" + (f" start {r['start']}" if r["start"] else "")
                  + f": train task loss {train['task_loss']:.3f}, {time.time() - t0:.0f}s", flush=True)
    hand = hand_tuned_rule()
    hand.run = "configs/frozen.yaml"
    hand_res = {s: cache.get(hand, split, sim) for s, split in tests.items()}

    with open(out / "gap.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    # per run: the gap per test set (T-Scale: mean over the scale splits)
    sets = [s for s in ("T-ID", "T-OOD", "T-Scale") if s in kind.values()]
    per_run = {}
    for row in rows:
        if row["set"] == "train":
            continue
        entry = per_run.setdefault((row["group"], row["run"]), {})
        entry.setdefault(row["set"], []).append(row)
    gap_groups = []
    for g in groups:
        runs = []
        for r, _ in g["runs"]:
            entry = per_run[(g["name"], str(r["dir"]))]
            runs.append({s: {k: float(np.mean([x[k] for x in entry[s]])) for k in ("task_loss_gap", "scf_drop")}
                         for s in sets})
        gap_groups.append((g["name"], g["color"], runs))
    AF.gap_figure(gap_groups, sets, out / "gap.png")

    # Figure 4: Fixed-5 (Exp1 CMA-ES seeds), Adaptive-25 and Time-25 of the same protocol cell
    by_key = {g["key"]: g for g in groups}
    cell = protocol_cell(args.results_root, tags[2], p2)
    chosen = [("fixed5", by_key.get("exp1:cmaes")), ("adaptive", by_key.get(f"exp2:{cell}") if cell else None),
              ("time", by_key.get(f"exp2:{cell}_time") if cell else None)]
    controllers = []
    for style, g in chosen:
        if g is None:
            continue
        name, color = FIG4_STYLE[style]
        if style != "fixed5":
            name += f" ({cell_style(cell)[0]})"
        controllers.append((name, color, [{s: cache.data[f"{rule.run}|{rule.key}|{s}|{tests[s].horizon}"]
                                           for s in tests} for _, rule in g["runs"]]))
    id_n = int(cfg.split(id_names[0]).n_agents) if id_names else None
    AF.fig4_tests(controllers, hand_res, id_names[0] if id_names else None, ood_names[0] if ood_names else None,
                  scale, id_n, out / "fig4_tests.png")

    md = _gap_markdown(groups, rows, sets, tags, args.scope)
    (out / "gap.md").write_text(md)
    h3 = _h3_markdown(groups, rows, sets, cell)
    (out / "h3.md").write_text(h3)
    summary = ["## Generalization gap and Figure 4", "",
               f"Tags: Exp1 `{tags[1]}`, Exp2 `{tags[2]}`; scope {args.scope}; test splits "
               + ", ".join(f"`{s}` ({kind[s]})" for s in tests) + ".", "",
               "- [`gap.png`](gap.png): the generalization gap per run (dots) and its median, per test set: "
               "task loss test − train (positive: worse on the test set) and success-and-collision-free "
               "train − test (positive: a drop); T-Scale is the mean over the scale splits",
               "- [`fig4_tests.png`](fig4_tests.png): Figure 4, Fixed-5 (the Exp1 CMA-ES seeds) and Adaptive-25 / "
               f"Time-25 of the protocol cell `{cell}` on T-ID, T-OOD and T-Scale (N at fixed area and at fixed "
               "density; N = " + (f"{id_n}" if id_n else "?") + " is T-ID), median over runs with the spread; "
               "dashed: hand-tuned",
               "- [`gap.csv`](gap.csv): every run on its training split and every test split, with the gaps",
               "- [`evaluations.json`](evaluations.json): the cached evaluations", "", md, "", h3]
    (out / "summary.md").write_text("\n".join(summary) + "\n")
    index = write_index(Path(args.out))
    print(f"generalization: {cache.new} new evaluations, {time.time() - t0:.0f}s; {index}")
    print(f"results: {out}")
    return out


def _gap_markdown(groups, rows, sets, tags, scope) -> str:
    lines = ["### Generalization gap per group", "",
             "Median over the group's runs [min, max]. Task loss: test − train; success-and-collision-free "
             "(s&cf): train − test. T-Scale: mean over the scale splits.", "",
             "| Group | Runs | Training split | Train task loss | Train s&cf | "
             + " | ".join(f"{s} task-loss gap | {s} s&cf drop" for s in sets) + " |",
             "|---|---|---|---|---|" + "---|---|" * len(sets)]
    for g in groups:
        rs = [r for r in rows if r["group"] == g["name"]]
        train = [r for r in rs if r["set"] == "train"]
        cells = []
        for s in sets:
            by_run = {}
            for r in rs:
                if r["set"] == s:
                    by_run.setdefault(r["run"], []).append(r)
            cells.append(_spread([np.mean([x["task_loss_gap"] for x in v]) for v in by_run.values()]))
            cells.append(_spread([np.mean([x["scf_drop"] for x in v]) for v in by_run.values()]))
        lines.append(f"| {g['name']} | {len(train)} | `{train[0]['split']}` "
                     f"| {_value([r['task_loss'] for r in train])} "
                     f"| {_value([r['success_and_collision_free'] for r in train])} | " + " | ".join(cells) + " |")
    lines += ["", "### Every test split (median over runs: task loss / s&cf)", "",
              "| Group | " + " | ".join(dict.fromkeys(r["split"] for r in rows if r["set"] != "train")) + " |",
              "|---|" + "---|" * len(dict.fromkeys(r["split"] for r in rows if r["set"] != "train"))]
    splits = list(dict.fromkeys(r["split"] for r in rows if r["set"] != "train"))
    for g in groups:
        cells = []
        for s in splits:
            rs = [r for r in rows if r["group"] == g["name"] and r["split"] == s]
            cells.append(f"{np.median([r['task_loss'] for r in rs]):.3f} / "
                         f"{np.median([r['success_and_collision_free'] for r in rs]):.2f}")
        lines.append(f"| {g['name']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _h3_markdown(groups, rows, sets, cell) -> str:
    """H3: the multi-map runs of the protocol cell vs the single-map (H3) runs of the same cell."""
    multi = next((g for g in groups if cell and g["key"] == f"exp2:{cell}"), None)
    single = next((g for g in groups if cell and g["key"] == f"exp2:{cell}_h3"), None)
    if multi is None or single is None:
        return ("### H3 (multi-map vs single-map training)\n\nNo H3 runs, or no multi-map runs of the same protocol "
                "cell, in the Exp2 invocation.")

    def per_run(g, s, key):
        by_run = {}
        for r in rows:
            if r["group"] == g["name"] and r["set"] == s:
                by_run.setdefault(r["run"], []).append(r[key])
        return [float(np.mean(v)) for v in by_run.values()]

    lines = ["### H3 (multi-map vs single-map training)", "",
             f"The same protocol cell `{cell}`: multi-map on `{multi['runs'][0][0]['config']['split']}`, single-map on "
             f"`{single['runs'][0][0]['config']['split']}`. H3 expects the smaller gap for multi-map training. The "
             "single map is one scenario (a bottleneck), easier or harder than the test mixture, so its gap also "
             "reflects that difference: compare the test values too.", "",
             "| Test set | Task-loss gap, multi | single | Test task loss, multi | single | s&cf drop, multi | single "
             "| Test s&cf, multi | single |", "|---|---|---|---|---|---|---|---|---|"]
    for s in sets:
        cells = []
        for key, fmt in (("task_loss_gap", _spread), ("task_loss", _value), ("scf_drop", _spread),
                         ("success_and_collision_free", _value)):
            cells += [fmt(per_run(multi, s, key)), fmt(per_run(single, s, key))]
        lines.append(f"| {s} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# pi: Figure 9
# --------------------------------------------------------------------------- #
VARIANT_COLORS = {"Fixed-5": BLUE, "Fixed-4 no-ali": ORANGE, "Fixed-4 no-coh": "#00b894", "Fixed-3": "#f2a600",
                  "Adaptive-25": VIOLET, "Time-25": "#ee7fac"}
VARIANT_NAMES = {"Fixed-4 no-ali": "Fixed-4, no alignment", "Fixed-4 no-coh": "Fixed-4, no cohesion"}


def find_sweep(results_root: Path, tag: str | None) -> Path | None:
    """The newest test sweep folder (results/partially_informed/<timestamp>_<tag>) with a results.csv."""
    base = Path(results_root) / "partially_informed"
    if not base.is_dir():
        return None
    found = sorted(d for d in base.iterdir() if (d / "results.csv").exists() and "_" in d.name
                   and (tag is None or sweep_tag(d) == tag))
    return found[-1] if found else None


def sweep_tag(folder: Path) -> str:
    """The tag of a sweep folder <timestamp>_<tag> (the timestamp has no underscore)."""
    return Path(folder).name.split("_", 1)[1]


def _float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return math.nan


def read_sweep(folder: Path) -> list[dict]:
    with open(Path(folder) / "results.csv") as fh:
        rows = list(csv.DictReader(fh))
    out = []
    for r in rows:
        out.append({"rule": r["rule"], "info": r["info"], "train_p": _float(r["train_p"]), "split": r["split"],
                    "p": _float(r["p"]), "long": str(r["long"]).lower() == "true", "gamma": _float(r["gamma_missing"]),
                    "run": r["run"], "arrival": _float(r["arrival"]),
                    "arrival_uninformed": _float(r["arrival_uninformed"]),
                    "success_and_collision_free": _float(r["success_and_collision_free"])})
    return out


def rule_style(rule: str, gamma: float, has_gamma: bool) -> tuple[str, str, str, str]:
    """(display name, colour, line style, column) of a sweep rule: hue = controller, solid = trained at p."""
    if rule == "hand-tuned":
        return "hand-tuned", REFERENCE, "--", "ref"
    info, _, variant = rule.partition(" ")
    name = f"{info} {VARIANT_NAMES.get(variant, variant)}"
    color = VARIANT_COLORS.get(variant, BASELINE)
    if info == "PI":
        return name, color, "-", "pi"
    if has_gamma:
        return f"{name}, gamma = {gamma:g} (transfer)", color, "--" if gamma == 0 else ":", "fi"
    return name + (" (transfer)" if variant == "Fixed-5" else " (control)"), color, "--", "fi"


def aggregate(rows: list[dict]) -> list[dict]:
    """Median and spread over runs per rule (and gamma), split, p and horizon."""
    has_gamma = {r["rule"] for r in rows if r["gamma"] and r["gamma"] > 0}
    gammas = {rule: sorted({r["gamma"] for r in rows if r["rule"] == rule}) for rule in has_gamma}
    order = list(dict.fromkeys(r["rule"] for r in rows))
    groups = {}
    for r in rows:
        if r["rule"] in has_gamma:
            # at p = 1 nobody is uninformed and gamma is never read: the point belongs to every gamma's line
            for g in (gammas[r["rule"]] if r["p"] >= 1 else [r["gamma"]]):
                groups.setdefault((r["rule"], g, r["split"], r["p"], r["long"]), []).append(r)
        else:
            groups.setdefault((r["rule"], 0.0, r["split"], r["p"], r["long"]), []).append(r)
    out = []
    for (rule, gamma, split, p, long), rs in sorted(groups.items(), key=lambda kv: (order.index(kv[0][0]), kv[0][1:])):
        name, color, ls, column = rule_style(rule, gamma, rule in has_gamma)
        entry = {"rule": name, "column": column, "color": color, "ls": ls, "split": split, "p": p, "long": long,
                 "runs": len(rs)}
        for key in ("arrival", "arrival_uninformed", "success_and_collision_free"):
            v = np.asarray([x[key] for x in rs], dtype=np.float64)
            v = v[np.isfinite(v)]
            if v.size:
                lo, hi = (np.percentile(v, [25, 75]) if v.size >= 3 else (v.min(), v.max()))
                entry |= {f"{key}_median": float(np.median(v)), f"{key}_lo": float(lo), f"{key}_hi": float(hi)}
            else:
                entry |= {f"{key}_median": math.nan, f"{key}_lo": math.nan, f"{key}_hi": math.nan}
        out.append(entry)
    return out


def cmd_pi(args) -> Path | None:
    sweep = Path(args.sweep) if args.sweep else find_sweep(args.results_root, args.pi_tag)
    if sweep is None and args.pi_tag is None:
        print("pi: no partially informed test sweep found (results/partially_informed/<timestamp>_<tag>/); skipped")
        return None
    if sweep is None or not (sweep / "results.csv").exists():
        which = f"tag {args.pi_tag}" if args.pi_tag else "any tag"
        raise SystemExit(f"no partially informed test sweep (results/partially_informed/<timestamp>_<tag>/results.csv) "
                         f"for {which}: run partially_informed.sh's test stage first")
    out = Path(args.out) / "pi"
    out.mkdir(parents=True, exist_ok=True)
    rows = read_sweep(sweep)
    stats = aggregate(rows)
    pi_train = sorted({r["train_p"] for r in rows if r["info"] == "PI"})
    train_p = pi_train[0] if pi_train else None
    with open(out / "fig9.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(stats[0]))
        writer.writeheader()
        writer.writerows(stats)
    splits = list(dict.fromkeys(r["split"] for r in rows))
    paths = [AF.fig9(stats, split, train_p, out / f"fig9_{split}.png") for split in splits]
    tag = sweep_tag(sweep)
    lines = ["## Figure 9: partially informed swarm across p", "",
             f"Test sweep `{sweep}`" + (f" (rules trained at p = {train_p:g})." if train_p is not None else "."),
             "", "Median over seeds / starts; whiskers: IQR (three runs or more) or min–max. Filled markers at T, "
             "hollow at 2T (evaluated for small p only). Uninformed arrival is undefined at p = 1.", ""]
    lines += [f"- [`{p.name}`]({p.name}): {split}: overall (top) and uninformed (bottom) arrival vs the tested p; "
              "left: rules trained at p, right: rules trained at p = 1 and the hand-tuned rule"
              for p, split in zip(paths, splits)]
    lines += [f"- [`fig9.csv`](fig9.csv): the medians and spreads behind the figures; the sweep's own "
              f"`summary.md` and `arrival_curves.png` (arrival over time, 2T) are in `{sweep}`", ""]
    lines += _pi_table(stats, splits[0])
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    index = write_index(Path(args.out))
    print(f"pi: tag {tag}, {len(rows)} sweep rows, {len(splits)} splits; {index}")
    print(f"results: {out}")
    return out


def _pi_table(stats: list[dict], split: str) -> list[str]:
    ps = sorted({s["p"] for s in stats if s["split"] == split})
    lines = [f"### {split}: arrival / uninformed arrival at T (median over runs)", "",
             "| Rule | " + " | ".join(f"p = {p:g}" for p in ps) + " |", "|---|" + "---|" * len(ps)]
    for name in dict.fromkeys(s["rule"] for s in stats):
        cells = []
        for p in ps:
            e = next((s for s in stats if s["rule"] == name and s["split"] == split and s["p"] == p and not s["long"]),
                     None)
            if e is None:
                cells.append("—")
                continue
            un = e["arrival_uninformed_median"]
            cells.append(f"{e['arrival_median']:.2f} / " + ("—" if not np.isfinite(un) else f"{un:.2f}"))
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return lines


# --------------------------------------------------------------------------- #
# Shared by progress, timeline and psweep
# --------------------------------------------------------------------------- #
def _phases(args, need: tuple = (1, 2, 3)):
    """The Exp1 / Exp2 / Exp3 invocations named (or the newest ones), loaded; missing ones are None."""
    root = args.results_root
    tags = {1: getattr(args, "exp1_tag", None) or (newest_tag(root, "exp1_", "runs.txt") if 1 in need else None),
            2: getattr(args, "exp2_tag", None) or (newest_tag(root, "exp2_", "runs.txt") if 2 in need else None),
            3: getattr(args, "exp3_tag", None) or (newest_tag(root, "exp3_", "model.txt") if 3 in need else None)}
    p1 = load_phase1(root, tags[1]) if tags[1] and 1 in need else None
    p2 = load_phase2(root, tags[2]) if tags[2] and 2 in need else None
    p3 = load_phase3(root, tags[3]) if tags[3] and 3 in need else None
    return tags, p1, p2, p3


def _data(args, configs: list[dict]):
    first = next((c for c in configs if c), {})
    return Path(args.data_dir or first.get("data_dir") or DATA_ROOT), load_data_config(args.data_config or
                                                                                       first.get("data_config"))


def _p1_style(key: str):
    return PHASE1_STYLE.get(key, (key, BASELINE, "-"))


def _clock(r: dict, sim, cfg, data_dir):
    return training_clock(r["controller"], r["config"], sim, cfg, data_dir) if r["controller"].kind == "time" else None


def _top(rec: dict) -> int:
    return max(r["budget"] for r in rec["rows"])


# --------------------------------------------------------------------------- #
# progress: loss and success along each optimization run
# --------------------------------------------------------------------------- #
PROGRESS_KEYS = ("task_loss", "success_rate", "success_and_collision_free")


def checkpoints(n: int, points: int) -> list[int]:
    """Evaluation counts in 1..n where the best-so-far rule is tested: geometric spacing, always including n
    (every count when n <= points)."""
    if n < 1:
        return []
    if n <= points:
        return list(range(1, n + 1))
    return [int(k) for k in np.unique(np.round(np.geomspace(1, n, max(points, 2))).astype(int))]


def phase1_points(run: dict, points: int) -> list[dict]:
    """The best rule after k evaluations (what the optimizer returns if stopped there), for k in checkpoints.

    `best` is the index of that rule's evaluation: checkpoints with the same best rule share it (and its cached
    evaluation)."""
    h = run["history"]
    f, x, t = np.asarray(h["f"]), np.asarray(h["x"]), np.asarray(h["time"])
    out = []
    for k in checkpoints(len(f), points):
        best = int(np.argmin(f[:k]))
        out.append({"evals": k, "seconds": float(t[k - 1]), "theta": x[best], "best": best})
    return out


def phase2_points(run: dict, points: int) -> list[dict]:
    """At each validation checkpoint: the rule the run would return then (the best validation checkpoint so far).

    `best` is the index of that checkpoint (in n_evals order)."""
    cps = sorted(run["result"]["info"].get("checkpoints", []), key=lambda c: c["n_evals"])
    if not cps:
        return []
    out = []
    for i in sorted({int(i) for i in np.round(np.linspace(0, len(cps) - 1, min(points, len(cps))))}):
        best = min(range(i + 1), key=lambda j: cps[j]["value"])
        out.append({"evals": int(cps[i]["n_evals"]), "seconds": float(cps[i]["elapsed"]),
                    "theta": np.asarray(cps[best]["x"], dtype=np.float64), "best": best})
    return out


def cmd_progress(args) -> Path | None:
    t0 = time.time()
    tags, p1, p2, p3 = _phases(args)
    if not (p1 or p2 or p3):
        print("progress: no phase1.sh / phase2.sh / phase3.sh invocation found; skipped")
        return None
    out = Path(args.out) / "progress"
    out.mkdir(parents=True, exist_ok=True)
    sim = load_sim_params()
    configs = [next(iter(ph.groups.values()))[0]["config"] for ph in (p1, p2) if ph]
    data_dir, cfg = _data(args, configs)
    split = load_split(args.split, sim, cfg, data_dir, args.horizon) if (p1 or p2) else None
    cache = Cache(out / "evaluations.json")
    rows, lines = [], ["## Loss and success along optimization", ""]
    hand = None
    if split is not None:
        hand_rule = hand_tuned_rule()
        hand_rule.run = "configs/frozen.yaml"
        hand = cache.get(hand_rule, split, sim)
    for phase, ph, style_of, points_of in ((1, p1, _p1_style, phase1_points), (2, p2, cell_style, phase2_points)):
        if ph is None:
            continue
        groups = []
        for key, runs in ph.groups.items():
            name, color, ls = style_of(key)
            curves = []
            for r in runs:
                clock = _clock(r, sim, cfg, data_dir)
                curve = {"evals": [], "seconds": [], **{k: [] for k in PROGRESS_KEYS}}
                for pt in points_of(r, args.points):
                    rule = Rule(f"{key}@best{pt['best']}", name, r["controller"], pt["theta"], color, run=str(r["dir"]),
                                train_p=r["train_p"], clock=clock)
                    m = cache.get(rule, split, sim)
                    curve["evals"].append(pt["evals"])
                    curve["seconds"].append(pt["seconds"])
                    for k in PROGRESS_KEYS:
                        curve[k].append(m[k])
                    rows.append({"phase": phase, "group": name, "run": str(r["dir"]), "split": split.name,
                                 "evals": pt["evals"], "seconds": round(pt["seconds"], 3),
                                 **{k: m[k] for k in PROGRESS_KEYS}})
                if curve["evals"]:
                    curves.append(curve)
            if curves:
                groups.append((name, color, ls, curves))
            print(f"  phase {phase}: {name}, {len(curves)} run(s), {time.time() - t0:.0f}s", flush=True)
        what = "evaluations" if phase == 1 else "evaluations (validation checkpoints)"
        path = AF.progress_figure(groups, [("hand-tuned", REFERENCE, "--", hand)], out / f"progress_phase{phase}.png",
                                  f"Phase {phase} ({'Exp1' if phase == 1 else 'Exp2'} `{tags[phase]}`): the best-so-far "
                                  f"rule on {split.name}, median over runs", what)
        lines.append(f"- [`{path.name}`]({path.name}): Phase {phase}, every method's best-so-far rule tested on "
                     f"`{split.name}` along the run, vs {what} and wall-clock seconds (median over "
                     f"{'seeds' if phase == 1 else 'starts'}, band: spread)")
    if p3 is not None:
        for sname, recs in p3.finetune.items():
            groups, refs = [], []
            for method in ("FT-cold", "FT-U", "FT-A", "U-0", "A-0"):
                name, color, ls = PHASE3_STYLE[method]
                curves, zero = [], []
                for rec in recs:
                    mine = sorted((r for r in rec["rows"] if r["method"] == method), key=lambda r: r["budget"])
                    if not mine:
                        continue
                    if method.endswith("-0"):
                        zero.append({k: mine[0][k] for k in PROGRESS_KEYS})
                        continue
                    tr = rec.get("traces", {}).get(method, {})
                    rpe, ts = tr.get("rollouts_per_eval", 1), tr.get("t", [])
                    secs = [0.0 if r["budget"] < rpe or not ts else float(ts[min(r["budget"] // rpe, len(ts)) - 1])
                            for r in mine]
                    curves.append({"evals": [r["budget"] for r in mine], "seconds": secs,
                                   **{k: [r[k] for r in mine] for k in PROGRESS_KEYS}})
                    rows += [{"phase": 3, "group": name, "run": f"map {rec['map_id']}", "split": sname,
                              "evals": r["budget"], "seconds": round(sec, 3), **{k: r[k] for k in PROGRESS_KEYS}}
                             for r, sec in zip(mine, secs, strict=True)]
                if curves:
                    groups.append((name, color, ls, curves))
                if zero:
                    refs.append((name, color, ls, {k: float(np.median([z[k] for z in zero])) for k in PROGRESS_KEYS}))
            path = AF.progress_figure(groups, refs, out / f"progress_phase3_{sname}.png",
                                      f"Phase 3 (Exp3 `{tags[3]}`) on {sname}: fine-tuning, evaluation episodes, "
                                      "median over maps", "fine-tuning budget (rollouts)", steps=False)
            lines.append(f"- [`{path.name}`]({path.name}): Phase 3 on `{sname}`: each fine-tuning method's rule "
                         "at every budget, on the maps' held-out evaluation episodes, vs rollouts and wall-clock "
                         "seconds (median over maps); dashed: the zero-shot starts")
    with open(out / "progress.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["phase", "group", "run", "split", "evals", "seconds", *PROGRESS_KEYS])
        writer.writeheader()
        writer.writerows(rows)
    lines += ["- [`progress.csv`](progress.csv): every point behind the figures", "",
              "Phase 1: the best rule after k evaluations (on the training loss), k on a geometric grid. Phase 2: "
              "the rule each run would return at a validation checkpoint (the best checkpoint so far). Both tested "
              "on the hard simulator, every agent informed. Wall-clock excludes compilation (and, Phase 2, the "
              "validation checkpoints)."]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    index = write_index(Path(args.out))
    print(f"progress: {cache.new} new evaluations, {time.time() - t0:.0f}s; {index}")
    print(f"results: {out}")
    return out


# --------------------------------------------------------------------------- #
# timeline: loss, success and collision-free rate over simulation time
# --------------------------------------------------------------------------- #
TIMELINE_KEYS = ("loss", "success", "collision_free", "arrival")


class CurveCache:
    """Timeline curves per key, saved after every new one (resumable)."""

    def __init__(self, path: Path):
        self.path = path
        self.data = json.loads(path.read_text()) if path.exists() else {}
        self.new = 0

    def get(self, key: str, compute) -> dict:
        if key not in self.data:
            c = compute()
            self.data[key] = {"t": [round(float(v), 4) for v in c["t"]], "episodes": c["episodes"],
                              **{k: [float(f"{v:.6g}") for v in c[k]] for k in TIMELINE_KEYS}}
            self.new += 1
            self.path.write_text(json.dumps(self.data))
        return self.data[key]


def _pool(curves: list[dict]) -> dict:
    """Episode-weighted mean of curves on the same time grid."""
    w = np.asarray([c["episodes"] for c in curves], dtype=np.float64)
    return {"t": curves[0]["t"], "episodes": int(w.sum()),
            **{k: list(np.average(np.asarray([c[k] for c in curves]), axis=0, weights=w)) for k in TIMELINE_KEYS}}


def cmd_timeline(args) -> Path | None:
    t0 = time.time()
    tags, p1, p2, p3 = _phases(args)
    if not (p1 or p2 or p3):
        print("timeline: no phase1.sh / phase2.sh / phase3.sh invocation found; skipped")
        return None
    out = Path(args.out) / "timeline"
    out.mkdir(parents=True, exist_ok=True)
    sim = load_sim_params()
    configs = [next(iter(ph.groups.values()))[0]["config"] for ph in (p1, p2) if ph]
    data_dir, cfg = _data(args, configs)
    cache = CurveCache(out / "curves.json")
    hand = hand_tuned_rule()
    hand.run = "configs/frozen.yaml"
    columns = []
    if p1 or p2:
        split = load_split(args.split, sim, cfg, data_dir, args.horizon)
        def tl(rule):
            return cache.get(f"{rule.run}|{rule.key}|{split.name}|{split.horizon}",
                             lambda: timeline_rule(rule, split, sim))
        for phase, ph in ((1, p1), (2, p2)):
            if ph is None:
                continue
            entries = [("hand-tuned", REFERENCE, "--", tl(hand))]
            for key, r in ph.best.items():
                name, color, ls = (_p1_style if phase == 1 else cell_style)(key)
                rule = Rule(key, name, r["controller"], r["theta"], color, run=str(r["dir"]), train_p=r["train_p"],
                            clock=_clock(r, sim, cfg, data_dir))
                entries.append((name, color, ls, tl(rule)))
                print(f"  phase {phase}: {name}, {time.time() - t0:.0f}s", flush=True)
            columns.append((f"Phase {phase}: selected rules on {split.name}", entries))
    if p3 is not None:
        from optimizer import amortized as am
        per_method: dict[str, list] = {}
        styles = {}
        for sname, recs in p3.finetune.items():
            data = load_split(sname, sim, cfg, data_dir, args.horizon, p=p3.p)
            for rec in recs:
                mp = am.split_maps(sname, sim, cfg, data_dir, [rec["map_id"]])[0]
                for rule in [hand] + p3.map_rules(sname, rec["map_id"]):
                    key = f"{rule.run or rule.key}|{rule.key}|{sname}|map{rec['map_id']}|{data.horizon}|p{p3.p:g}"
                    c = cache.get(key, lambda r=rule, d=data, m=mp: timeline_rule(r, d, sim, m.eval))
                    if rule.key in ("hand_tuned", "U-0", "A-0", "oracle"):
                        label = "oracle" if rule.key == "oracle" else rule.name
                    else:
                        label = f"{PHASE3_STYLE[rule.key][0]} @ {_top(rec)}"
                    per_method.setdefault(label, []).append(c)
                    styles[label] = (rule.color, rule.ls)
        entries = [(label, *styles[label], _pool(curves)) for label, curves in per_method.items()]
        columns.append((f"Phase 3: test maps' evaluation episodes ({sum(len(r) for r in p3.finetune.values())} "
                        "maps)", entries))
        print(f"  phase 3: {len(entries)} rules, {time.time() - t0:.0f}s", flush=True)
    path = AF.timeline_figure(columns, out / "timeline.png")
    with open(out / "timeline.csv", "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["column", "rule", "t", *TIMELINE_KEYS])
        for title, entries in columns:
            for name, _, _, c in entries:
                for k, t in enumerate(c["t"]):
                    writer.writerow([title, name, t, *(round(c[key][k], 6) for key in TIMELINE_KEYS)])
    lines = ["## Loss and success over simulation time", "",
             f"- [`{path.name}`]({path.name}): each method's selected rule over the episode: the task loss of the "
             "episode cut at t, the success rate at t (arrival of at least the success threshold), and the share "
             "of episodes without any contact so far. Phases 1 and 2 on `" + (args.split if (p1 or p2) else "—")
             + "`, Phase 3 on the test maps' held-out evaluation episodes; the hand-tuned rule dashed",
             "- [`timeline.csv`](timeline.csv): the curves", ""]
    lines += _timeline_table(columns)
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    index = write_index(Path(args.out))
    print(f"timeline: {cache.new} new rules simulated, {time.time() - t0:.0f}s; {index}")
    print(f"results: {out}")
    return out


def _reach(s: np.ndarray, t: np.ndarray, q: float) -> str:
    """The first time the success curve reaches q x its final value."""
    return f"{t[np.argmax(s >= q * s[-1])]:.1f}" if s[-1] > 0 else "—"


def _timeline_table(columns) -> list[str]:
    """When each rule first reaches half and 90 % of its final success rate."""
    lines = ["| Column | Rule | Final success | Final collision-free | t to 50 % of final success (s) | "
             "t to 90 % (s) |", "|---|---|---|---|---|---|"]
    for title, entries in columns:
        for name, _, _, c in entries:
            s, t = np.asarray(c["success"]), np.asarray(c["t"])
            lines.append(f"| {title.split(':')[0]} | {name} | {s[-1]:.2f} | {c['collision_free'][-1]:.2f} | "
                         f"{_reach(s, t, 0.5)} | {_reach(s, t, 0.9)} |")
    return lines


# --------------------------------------------------------------------------- #
# psweep: success vs the training informed fraction p
# --------------------------------------------------------------------------- #
PSWEEP_KEYS = ("success_rate", "success_and_collision_free")
TYPE_STYLE = {name: (color, "-") for _, (name, color) in PI_MASK_STYLE.items()} | {"Adaptive-25": (VIOLET, "-")}


def all_pi_tags(results_root: Path) -> list[str]:
    """Every partially_informed.sh invocation: tag folders with runs, or the tags of the runs' logs."""
    base = Path(results_root) / "partially_informed"
    if not base.is_dir():
        return []
    tags = {d.name for d in base.iterdir() if d.is_dir() and any(d.glob("optimizer*"))}
    tags |= {f.stem for f in base.glob("*.log")}
    return sorted(tags)


def cmd_psweep(args) -> Path | None:
    t0 = time.time()
    tags = _names(args.pi_tags, all_pi_tags(args.results_root))
    pis = []
    for tag in tags:
        try:
            pis.append(load_pi(args.results_root, tag))
        except SystemExit as e:
            print(f"psweep: {tag} skipped ({e})")
    if not pis:
        print("psweep: no partially_informed.sh invocation with runs found; skipped")
        return None
    out = Path(args.out) / "psweep"
    out.mkdir(parents=True, exist_ok=True)
    sim = load_sim_params()
    configs = [next(iter(ph.groups.values()))[0]["config"] for pi in pis for ph in (pi.phase1, pi.phase2) if ph]
    data_dir, cfg = _data(args, configs)
    split_names = _names(args.splits, ["pi_test_id", "pi_test_ood"])
    cache = Cache(out / "evaluations.json")
    points, seen = [], set()

    def add(kind: str, rule: Rule, p: float, source: str):
        if (rule.run, rule.key, p) in seen:                  # FI runs shared by several invocations
            return
        seen.add((rule.run, rule.key, p))
        for s in split_names:
            m = cache.get(rule, load_split(s, sim, cfg, data_dir, args.horizon, p=p), sim)
            points.append({"type": kind, "p": p, "split": s, "run": rule.run, "source": source,
                           **{k: m[k] for k in PSWEEP_KEYS}})

    fi_adaptive = set()
    for pi in pis:
        print(f"psweep: {pi.tag} (p = {pi.p:g}), {time.time() - t0:.0f}s", flush=True)
        for ph, p in ((pi.phase1, pi.p), (pi.controls, 1.0)):
            for key, runs in (ph.groups.items() if ph else []):
                kind = PI_MASK_STYLE.get(key.partition("_")[2], (key, BASELINE))[0]
                for r in runs:
                    add(kind, Rule(key, kind, r["controller"], r["theta"], "k", run=str(r["dir"]), train_p=r["train_p"]),
                        p, pi.tag)
        for key, runs in (pi.phase2.groups.items() if pi.phase2 else []):
            for r in runs:
                add("Adaptive-25", Rule(key, "Adaptive-25", r["controller"], r["theta"], "k", run=str(r["dir"]),
                                        train_p=r["train_p"]), pi.p, pi.tag)
        if pi.fi_adaptive_dir is not None and (pi.fi_adaptive_dir / "result.json").exists():
            fi_adaptive.add(pi.fi_adaptive_dir)
    from optimizer.eval import load_run
    for d in sorted(fi_adaptive):
        _, _, controller, theta = load_run(d)
        add("Adaptive-25", Rule("fi_adaptive", "Adaptive-25", controller, theta, "k", run=str(d), train_p=1.0), 1.0,
            "fi_adaptive")
    ps = sorted({pt["p"] for pt in points} | {1.0})
    hand = hand_tuned_rule()
    hand.run = "configs/frozen.yaml"
    for p in ps:
        add("hand-tuned", hand, p, "configs/frozen.yaml")

    # Phase 3 on the Exp3 test maps: each invocation's Exp3-PI, and the fully informed Exp3 as p = 1
    exp3 = [(pi.p, pi.phase3, pi.tag) for pi in pis if pi.phase3 is not None]
    fi_tag = args.exp3_tag or newest_tag(args.results_root, "exp3_", "model.txt")
    if fi_tag:
        exp3.append((1.0, load_phase3(args.results_root, fi_tag), fi_tag))
    for p, p3, source in exp3:
        for recs in p3.finetune.values():
            for rec in recs:
                top = _top(rec)
                for r in rec["rows"]:
                    zero_shot = r["method"] in ("U-0", "A-0")
                    if zero_shot or (r["method"] in ("FT-U", "FT-A") and r["budget"] == top):
                        kind = PHASE3_STYLE[r["method"]][0] + ("" if r["method"].endswith("-0") else f" @ {top}")
                        points.append({"type": kind, "p": p, "split": "exp3", "run": f"{source} map {rec['map_id']}",
                                       "source": source, **{k: r[k] for k in PSWEEP_KEYS}})
    with open(out / "psweep.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["type", "p", "split", "run", "source", *PSWEEP_KEYS])
        writer.writeheader()
        writer.writerows(points)
    styles = dict(TYPE_STYLE) | {"hand-tuned": (REFERENCE, "--")}
    for method in ("U-0", "A-0", "FT-U", "FT-A"):
        for kind in {pt["type"] for pt in points if pt["type"].startswith(PHASE3_STYLE[method][0])}:
            styles[kind] = PHASE3_STYLE[method][1:]
    columns = [(s, s, False) for s in split_names] + ([("exp3", "Exp3 test maps", True)] if exp3 else [])
    path = AF.psweep_figure(points, columns, styles, out / "psweep.png")
    lines = ["## Success vs the training informed fraction p", "",
             f"Invocations: {', '.join(f'`{pi.tag}` (p = {pi.p:g})' for pi in pis)}"
             + (f"; fully informed Exp3 `{fi_tag}`" if fi_tag else "") + ".", "",
             f"- [`{path.name}`]({path.name}): every rule type trained at p and tested at the same p, success rate "
             "(top) and success-and-collision-free (bottom), median over seeds / starts (Exp3: maps) with the "
             "spread; p = 1 holds the invocations' FI controls, the FI adaptive baseline and the fully informed "
             "Exp3. The hand-tuned rule (dashed) is not trained; it is tested at every p",
             "- [`psweep.csv`](psweep.csv): every point", ""]
    lines += _psweep_table(points, split_names[0])
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    index = write_index(Path(args.out))
    print(f"psweep: {cache.new} new evaluations, {time.time() - t0:.0f}s; {index}")
    print(f"results: {out}")
    return out


def _psweep_table(points: list[dict], split: str) -> list[str]:
    ps = sorted({pt["p"] for pt in points if pt["split"] == split})
    lines = [f"### {split}: success rate, median over runs", "",
             "| Rule | " + " | ".join(f"p = {p:g}" for p in ps) + " |", "|---|" + "---|" * len(ps)]
    for kind in dict.fromkeys(pt["type"] for pt in points if pt["split"] == split):
        cells = []
        for p in ps:
            v = [pt["success_rate"] for pt in points if pt["type"] == kind and pt["split"] == split and pt["p"] == p]
            cells.append(f"{np.median(v):.2f} ({len(v)})" if v else "—")
        lines.append(f"| {kind} | " + " | ".join(cells) + " |")
    return lines


# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> Path | None:
    args = _parse(argv)
    return args.func(args)


if __name__ == "__main__":
    main()
