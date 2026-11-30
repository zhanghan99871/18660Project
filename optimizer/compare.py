"""Compare optimizer methods using their latest runs.

    python -m optimizer.compare                              # latest run of every method
    python -m optimizer.compare --seed 0 --run-tag exp1_check
    python -m optimizer.compare --methods cmaes,bo,diffevo
    python -m optimizer.compare --eval-split test_id         # re-evaluate every best rule on test_id
    python -m optimizer.compare --runs results/optimizer/cmaes/<run> results/optimizer/bo/<run>

    # phase 2: the six Exp2 cells (or any cells named in --methods)
    python -m optimizer.compare --phase 2
    python -m optimizer.compare --phase 2 --eval-split test_id
    python -m optimizer.compare --runs results/optimizer_phase2/cmaes_hard/*_start{0,1,2}*   # one cell, 3 starts

For each method (phase 1) or cell (phase 2) the newest finished run is used,
by default only among runs in the standard fully informed setting (p = 1,
full mask, the config's safety weight; --run-tag, --train-p, --mask,
--safety-weight and --train-split select others, as in optimizer.eval). For phase-1 runs the comparison reports:

  cost        wall-clock seconds (compile excluded), compile seconds, evaluations, rollouts
  efficiency  best training loss; evaluations and seconds until the best-so-far
              loss beats the hand-tuned rule's training loss on the same split
  quality     success-and-collision-free, success, collision-free, arrival,
              task loss, min clearance, completion time of the best rule (and
              of the hand-tuned rule), read from each run's validation.json, or
              evaluated fresh on --eval-split

For phase-2 runs (run_adaptive), whose stage training losses are not
comparable across schedules, it reports instead: gradient calls, lambda_R and
the context norm |A| of the selected rule, the safety weight, the hard validation loss of the start
and of the selected rule, and the first checkpoint time at which validation
beat the start. Quality columns describe the selected rule, and a "warm_start"
row joins the hand-tuned reference.

Several runs of one method or cell (via --runs) are labeled by their folder
name after the timestamp, e.g. "cmaes_hard [seed0_start2]".

Runs should share their settings (training split, controller or mask, N,
horizon, budget, validation split, start point, lambda_R). Mismatches are
reported, and --strict turns them into an error.

Output in results/optimizer/compare/<timestamp>[_tag]/:
    comparison.md     the table (Markdown)
    comparison.csv    the same, one row per method plus the hand-tuned reference
    comparison.json   everything, including the runs used and any setting mismatches
    convergence.png   phase 1: best-so-far training loss vs evaluations and vs wall-clock
    checkpoints.png   phase 2: hard validation loss at the checkpoints vs wall-clock
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from swarm.config import DATA_ROOT, RESULTS_ROOT, configure_jax, load_frozen, load_sim_params

configure_jax("float64")

import jax.numpy as jnp  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from experiments.common import make_run_dir  # noqa: E402
from optimizer.eval import (PHASE2_CELLS, add_selection_args, feature_centering, find_run, is_phase2,  # noqa: E402
                           load_run, run_label, selection, training_clock)
from optimizer.swarm_problem import swarm_problem, trained_loss_weights  # noqa: E402
from swarm.controllers import ControllerSpec  # noqa: E402
from swarm.datasets import get_split, load_data_config  # noqa: E402
from swarm.metrics import evaluate, summarize  # noqa: E402
from swarm.model import SimSpec, episodes_from_batch  # noqa: E402

DEFAULT_METHODS = ("random", "cmaes", "bo", "diffevo")
DEFAULT_CELLS = ("cmaes_hard", "cmaes_fixed_soft", "cmaes_continuation",
                 "lbfgsb_hard", "lbfgsb_fixed_soft", "lbfgsb_continuation")
SETTING_KEYS = ("split", "mask", "n_agents", "size_setting", "p", "horizon", "evals", "validate", "safety_weight")
PHASE2_SETTING_KEYS = ("split", "controller", "n_agents", "size_setting", "p", "horizon", "seconds", "evals",
                       "validate", "start", "init", "l2_reg", "safety_weight")
QUALITY_KEYS = ("success_and_collision_free", "success_rate", "collision_free_rate", "pair_events",
                "obstacle_events", "arrival", "task_loss", "min_clearance", "completion_time_s")

# reference palette (dataviz skill): fixed color per method; baselines recede in gray
COLORS = {"cmaes": "#257de0", "bo": "#f47230", "diffevo": "#00b894", "random": "#8c8c8c"}
TEXT, TEXT_2, GRID, REF = "#191919", "#666666", "#e6e6e6", "#404040"
# phase 2: color = schedule, line style = method (composite encoding instead of six hues)
SCHEDULE_COLORS = {"hard": "#257de0", "fixed_soft": "#f47230", "continuation": "#00b894", "horizon": "#6a4ce2"}
METHOD_STYLES = {"cmaes": "-", "lbfgsb": (0, (5, 3))}


def _parse(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", type=int, choices=[1, 2], default=1,
                    help="default method list: phase-1 methods or the six phase-2 cells")
    ap.add_argument("--methods", help="comma-separated phase-1 methods and/or phase-2 cells "
                                      "(default: all of the chosen phase)")
    ap.add_argument("--runs", type=Path, nargs="+", help="explicit run folders instead of the latest ones")
    ap.add_argument("--seed", type=int, help="only runs with this seed")
    ap.add_argument("--run-tag", help="only runs whose folder name contains this text (lifts the setting defaults)")
    add_selection_args(ap)
    ap.add_argument("--eval-split", help="evaluate every best rule (and the hand-tuned one) on this split now")
    ap.add_argument("--no-reference", action="store_true", help="skip the hand-tuned training-loss reference")
    ap.add_argument("--strict", action="store_true", help="fail if the runs' settings differ")
    ap.add_argument("--tag", help="suffix for the comparison folder")
    ap.add_argument("--results-root", type=Path, default=RESULTS_ROOT)
    return ap.parse_args(argv)


def _settings(entry: dict) -> dict:
    """The settings that must agree for a fair comparison (effective lambda_R and safety weight)."""
    info = entry["result"]["info"]
    if entry["phase"] == 2:
        values = {k: entry["config"].get(k) for k in PHASE2_SETTING_KEYS}
        values["l2_reg"] = info.get("l2_reg")
    else:
        values = {k: entry["config"].get(k) for k in SETTING_KEYS}
    values["safety_weight"] = _safety_weight(info)
    return values


def _safety_weight(info: dict) -> float:
    """The run's training collision weight lambda_c (= lambda_o = lambda_b with --safety-weight)."""
    return trained_loss_weights(info)["collision"]


def _data(config: dict):
    data_dir = Path(config.get("data_dir") or DATA_ROOT)
    return data_dir, load_data_config(config.get("data_config"))


def collect_runs(args) -> list[dict]:
    """[{label, dir, config, result, controller, theta, history}] in method order."""
    entries = []
    if args.runs:
        dirs = list(dict.fromkeys(Path(d) for d in args.runs))
    else:
        dirs = []
        default = DEFAULT_CELLS if args.phase == 2 else DEFAULT_METHODS
        methods = [m.strip() for m in args.methods.split(",")] if args.methods else list(default)
        unknown = [m for m in methods if m and m not in DEFAULT_METHODS + ("random_search", "bayesopt",
                                                                             "diffusion_evolution") + PHASE2_CELLS]
        if unknown:
            raise SystemExit(f"unknown methods / cells: {unknown}")
        for method in [m for m in methods if m]:
            try:
                dirs.append(find_run(args.results_root, method, args.seed, args.run_tag, **selection(args)))
            except SystemExit as err:
                print(f"skipping {method}: {err}")
    for d in dirs:
        config, result, controller, theta = load_run(d)
        with np.load(Path(d) / "history.npz") as h:
            history = {k: h[k] for k in h.files}
        label = run_label(d, result)
        entries.append({"label": label, "cell": label, "dir": Path(d), "config": config, "result": result,
                        "controller": controller, "theta": theta, "history": history,
                        "phase": 2 if is_phase2(result) else 1})
    if not entries:
        raise SystemExit("no runs to compare; run `python -m optimizer.run --method ...` first")
    _unique_labels(entries)
    return entries


def _unique_labels(entries: list[dict]) -> None:
    """Several runs of one method or cell (--runs): label them <cell> [<folder name after the timestamp>]."""
    counts = Counter(e["cell"] for e in entries)
    for e in entries:
        if counts[e["cell"]] > 1:
            name = e["dir"].name
            e["label"] = f"{e['cell']} [{name.split('_', 1)[1] if '_' in name else name}]"
    if len({e["label"] for e in entries}) < len(entries):          # same tag twice: use the full folder name
        for e in entries:
            if counts[e["cell"]] > 1:
                e["label"] = f"{e['cell']} [{e['dir'].name}]"


def setting_mismatches(entries: list[dict]) -> dict:
    """{setting: {label: value}} for every setting that differs between runs."""
    out = {}
    settings = {e["label"]: _settings(e) for e in entries}
    keys = list(dict.fromkeys(k for v in settings.values() for k in v))
    for key in keys:
        values = {label: s.get(key) for label, s in settings.items()}
        if len({json.dumps(v, sort_keys=True, default=str) for v in values.values()}) > 1:
            out[key] = values
    return out


def hand_tuned_training_loss(config: dict, sim, loss_weights: dict | None = None) -> float:
    """Training loss of the hand-tuned rule (full mask) under a run's settings and training loss weights."""
    data_dir, cfg = _data(config)
    problem = swarm_problem(config["split"], ControllerSpec("fixed"), sim, cfg, data_dir, p=config.get("p") or 1.0,
                            n_agents=config.get("n_agents"), size_setting=config.get("size_setting"),
                            horizon=config.get("horizon"), loss_weights=loss_weights)
    return problem.f(load_frozen()["b_hand"])


def hand_tuned_references(entries: list[dict], sim) -> dict[str, float]:
    """{label: hand-tuned training loss} under each phase-1 run's own data and training weights.

    A run's best training loss is only comparable with the hand-tuned rule's loss
    on the same split and with the same loss weights (they changed from 10 to 100
    for the safety terms), so every run gets its own reference; equal settings
    share one evaluation.
    """
    cache, out = {}, {}
    for e in entries:
        c, weights = e["config"], trained_loss_weights(e["result"]["info"])
        key = json.dumps([c.get(k) for k in ("split", "p", "n_agents", "size_setting", "horizon", "data_dir",
                                             "data_config")] + [weights], sort_keys=True, default=str)
        if key not in cache:
            cache[key] = hand_tuned_training_loss(c, sim, weights)
        out[e["label"]] = cache[key]
    return out


def evaluate_now(theta, controller: ControllerSpec, split: str, config: dict, sim) -> dict:
    data_dir, cfg = _data(config)
    p = config.get("p") or 1.0
    batch, meta = get_split(split, sim, cfg, data_dir, config.get("n_agents"), config.get("size_setting"))
    eps = episodes_from_batch(batch, p=p)
    spec = SimSpec(sim, controller, horizon=config.get("horizon") or meta["horizon"],
                   clock_horizon=training_clock(controller, config, sim, cfg, data_dir))
    mu = feature_centering(controller, p)
    return summarize(evaluate(jnp.asarray(theta), eps, spec, 0.0, None if mu is None else jnp.asarray(mu)), spec)


def first_reaching(best_f: np.ndarray, times: np.ndarray, target: float):
    hit = np.flatnonzero(best_f <= target)
    if hit.size == 0:
        return None, None
    return int(hit[0] + 1), float(times[hit[0]])


def main(argv: list[str] | None = None) -> Path:
    args = _parse(argv)
    sim = load_sim_params()
    entries = collect_runs(args)
    mismatches = setting_mismatches(entries)
    if mismatches:
        msg = "; ".join(f"{k}: {v}" for k, v in mismatches.items())
        if args.strict:
            raise SystemExit(f"runs differ in their settings: {msg}")
        print(f"warning: runs differ in their settings ({msg})")

    phase1 = [e for e in entries if e["phase"] == 1]
    phase2 = [e for e in entries if e["phase"] == 2]
    references = hand_tuned_references(phase1, sim) if phase1 and not args.no_reference else {}
    distinct = set(references.values())
    reference = distinct.pop() if len(distinct) == 1 else None      # one shared reference, else per run
    hand_quality, start_quality, quality_source = None, None, args.eval_split or "validation.json"
    rows = []
    for e in entries:
        r, h, info = e["result"], e["history"], e["result"]["info"]
        row = {"method": e["label"], "seed": r["seed"], "run": e["dir"].name,
               "evals": r["n_evals"], "rollouts": r["n_rollouts"],
               "wall_clock_s": r["elapsed_s"], "compile_s": r["compile_s"]}
        if e["phase"] == 1:
            row["best_train_loss"] = r["f_best"]
            if "weights" in info:
                row["weights"] = [round(float(w), 3) for w in info["weights"]]
            if e["label"] in references:
                ref = references[e["label"]]
                n, t = first_reaching(h["best_f"], h["time"], ref)
                row |= {"hand_tuned_train_loss": ref, "evals_to_hand_tuned": n, "seconds_to_hand_tuned": t}
        else:
            cps = info.get("checkpoints", [])
            start_val = cps[0]["value"] if cps else None
            beat = next((c["elapsed"] for c in cps[1:] if start_val is not None and c["value"] < start_val), None)
            row |= {"grad_calls": r.get("n_grad_calls", 0), "l2_reg": info.get("l2_reg"),
                    "safety_weight": _safety_weight(info), "context_norm": info.get("context_norm"), "val_start": start_val,
                    "val_selected": info.get("selected", {}).get("value"), "seconds_to_beat_start": beat}
        if args.eval_split:
            quality = evaluate_now(e["theta"], e["controller"], args.eval_split, e["config"], sim)
            if hand_quality is None:
                hand_quality = evaluate_now(load_frozen()["b_hand"], ControllerSpec("fixed"),
                                            args.eval_split, e["config"], sim)
            if e["phase"] == 2 and start_quality is None:
                start_quality = evaluate_now(np.asarray(info["start"]["theta"]), e["controller"],
                                             args.eval_split, e["config"], sim)
        else:
            path = e["dir"] / "validation.json"
            if path.exists():
                report = json.loads(path.read_text())
                quality = report["selected" if e["phase"] == 2 else "optimized"]
                hand_quality = hand_quality or report["hand_tuned"]
                if e["phase"] == 2:
                    start_quality = start_quality or report["start"]
                quality_source = f"validation.json ({report['split']})"
            else:
                quality = {}
        row |= {k: quality.get(k) for k in QUALITY_KEYS}
        rows.append(row)

    refs = []
    if phase2:
        info = phase2[0]["result"]["info"]
        cps = info.get("checkpoints", [])
        refs.append({"method": "warm_start", "seed": None, "run": str(info["start"]["init"]),
                     "context_norm": 0.0 if phase2[0]["controller"].has_matrix else None,
                     "val_start": cps[0]["value"] if cps else None,
                     **{k: (start_quality or {}).get(k) for k in QUALITY_KEYS}})
    hand_row = {"method": "hand_tuned", "seed": None, "run": "configs/frozen.yaml"}
    if reference is not None:
        hand_row["best_train_loss"] = reference
    hand_row |= {k: (hand_quality or {}).get(k) for k in QUALITY_KEYS}
    refs.append(hand_row)

    out_dir = make_run_dir("optimizer/compare", {k: (str(v) if isinstance(v, Path) else
                                                     [str(x) for x in v] if isinstance(v, list) else v)
                                                 for k, v in vars(args).items()}, args.results_root, args.tag)
    table = rows + refs
    fields = list(dict.fromkeys(k for row in table for k in row))
    with open(out_dir / "comparison.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(table)
    with open(out_dir / "comparison.json", "w") as fh:
        json.dump({"rows": table, "groups": group_rows(entries, rows), "quality_source": quality_source,
                   "hand_tuned_train_loss": reference if reference is not None else (references or None),
                   "runs": {e["label"]: str(e["dir"]) for e in entries},
                   "settings": _settings(entries[0]), "mismatched_settings": mismatches}, fh, indent=2,
                  default=str)
    markdown = to_markdown(table, quality_source, shared_reference=reference is not None or not references)
    groups = group_rows(entries, rows)
    if groups:
        group_fields = list(dict.fromkeys(k for g in groups for k in g))
        with open(out_dir / "comparison_groups.csv", "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=group_fields)
            writer.writeheader()
            writer.writerows(groups)
        markdown += "\n" + groups_markdown(groups)
    (out_dir / "comparison.md").write_text(markdown)
    if phase1:
        plot_comparison(phase1, reference, out_dir / "convergence.png")
    if phase2:
        plot_checkpoints(phase2, out_dir / "checkpoints.png")
    print(markdown)
    print(f"results: {out_dir}")
    return out_dir


GROUP_KEYS = ("best_train_loss", "val_selected", "context_norm") + QUALITY_KEYS


def group_rows(entries: list[dict], rows: list[dict]) -> list[dict]:
    """Mean and standard deviation over the runs of each method or cell (seeds, start points).

    Runs group by cell and training split, so e.g. single-map (H3) runs of a
    cell stay apart from its multi-map runs. Empty when no group has two runs.
    """
    keyed = {}
    for e, row in zip(entries, rows):
        keyed.setdefault((e["cell"], e["config"].get("split")), []).append(row)
    if all(len(v) < 2 for v in keyed.values()):
        return []
    cells_with_splits = {}
    for cell, split in keyed:
        cells_with_splits.setdefault(cell, set()).add(split)
    out = []
    for (cell, split), group in keyed.items():
        name = cell if len(cells_with_splits[cell]) == 1 else f"{cell} ({split})"
        g = {"group": name, "runs": len(group)}
        if any("evals_to_hand_tuned" in r for r in group):
            g["beat_hand_tuned"] = f"{sum(r.get('evals_to_hand_tuned') is not None for r in group)}/{len(group)}"
        for key in GROUP_KEYS:
            vals = [r[key] for r in group if r.get(key) is not None]
            if vals:
                g[f"{key}_mean"] = float(np.mean(vals))
                g[f"{key}_sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        out.append(g)
    return out


def groups_markdown(groups: list[dict]) -> str:
    labels = dict((k, label) for k, label, _ in COLUMNS)
    labels["beat_hand_tuned"] = "Beat hand-tuned"
    present = [k for k in GROUP_KEYS if any(f"{k}_mean" in g for g in groups)]
    extra = ["beat_hand_tuned"] if any("beat_hand_tuned" in g for g in groups) else []
    head = ["Method / cell", "Runs"] + [labels.get(k, k) for k in extra + present]
    lines = ["Mean ± standard deviation over the runs of each method or cell:", "",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for g in groups:
        cells = [g["group"], str(g["runs"])] + [g.get(k, "—") for k in extra]
        for k in present:
            cells.append(f"{g[k + '_mean']:.3f} ± {g[k + '_sd']:.3f}" if f"{k}_mean" in g else "—")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


COLUMNS = [
    ("method", "Method", "{}"), ("seed", "Seed", "{}"), ("evals", "Evals", "{}"),
    ("grad_calls", "Grad calls", "{}"),
    ("wall_clock_s", "Wall-clock s", "{:.1f}"), ("compile_s", "Compile s", "{:.1f}"),
    ("best_train_loss", "Best train loss", "{:.4f}"),
    ("weights", "Weights (sep ali coh goal obs)", "{}"),
    ("hand_tuned_train_loss", "Hand-tuned train loss", "{:.4f}"),
    ("evals_to_hand_tuned", "Evals to beat hand-tuned", "{}"),
    ("seconds_to_hand_tuned", "Seconds to beat hand-tuned", "{:.1f}"),
    ("l2_reg", "λ_R", "{:g}"), ("safety_weight", "λ_safety", "{:g}"), ("context_norm", "‖A‖", "{:.2f}"),
    ("val_start", "Val loss start", "{:.4f}"), ("val_selected", "Val loss selected", "{:.4f}"),
    ("seconds_to_beat_start", "Seconds to beat start", "{:.1f}"),
    ("success_and_collision_free", "Success & coll.-free", "{:.3f}"), ("success_rate", "Success", "{:.3f}"),
    ("collision_free_rate", "Coll.-free", "{:.3f}"), ("pair_events", "Agent contacts/ep", "{:.2f}"),
    ("obstacle_events", "Obstacle contacts/ep", "{:.2f}"), ("arrival", "Arrival", "{:.3f}"),
    ("task_loss", "Task loss", "{:.4f}"), ("min_clearance", "Min clearance", "{:+.3f}"),
    ("completion_time_s", "Completion s", "{:.2f}"),
]


def to_markdown(table: list[dict], quality_source: str, shared_reference: bool = True) -> str:
    present = {k for row in table for k in row}
    cols = [c for c in COLUMNS if c[0] in present]
    references = ("hand_tuned", "warm_start")
    lines = ["| " + " | ".join(c[1] for c in cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in table:
        cells = []
        for key, _, fmt in cols:
            v = row.get(key)
            if v is not None:
                cells.append(fmt.format(v))
                continue
            never = key in row and row["method"] not in references and key in (
                "evals_to_hand_tuned", "seconds_to_hand_tuned", "seconds_to_beat_start")
            cells.append("never" if never else "—")
        lines.append("| " + " | ".join(cells) + " |")
    notes = [f"Quality columns: {quality_source}."]
    if "evals_to_hand_tuned" in present:
        notes.append("'Beat hand-tuned' = best-so-far training loss at or below the hand-tuned rule's on the "
                     "same training split with the same training loss weights (column 'Hand-tuned train loss').")
        if not shared_reference:
            notes.append("The runs differ in training split or loss weights, so each has its own reference and "
                         "their training losses are not comparable with each other.")
    if "val_selected" in present:
        notes.append("Phase 2: validation losses are the hard task loss at full horizon (no regularization); "
                     "'selected' = the best checkpoint, the start included; 'beat start' = first checkpoint "
                     "below the start's validation loss; quality columns describe the selected rule.")
    notes.append("'never' = not within the budget.")
    return "\n".join(lines) + "\n\n" + " ".join(notes) + "\n"


def plot_checkpoints(entries: list[dict], path: Path) -> Path:
    """Phase 2: hard validation loss at the checkpoints vs wall-clock, one line per cell.

    Color encodes the schedule, line style the method; the shared start value is dashed.
    """
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    start_vals = []
    repeated = len({e["cell"] for e in entries}) < len(entries)
    run_colors = list(SCHEDULE_COLORS.values())
    for k, e in enumerate(entries):
        cps = e["result"]["info"].get("checkpoints", [])
        if not cps:
            continue
        method, _, rest = e["cell"].partition("_")
        schedule = rest.removesuffix("_time")
        color = run_colors[k % len(run_colors)] if repeated else SCHEDULE_COLORS.get(schedule, TEXT_2)
        t = [c["elapsed"] for c in cps]
        v = [c["value"] for c in cps]
        ax.plot(t, v, color=color, ls=METHOD_STYLES.get(method, "-"), lw=2, marker="o", ms=3.5, label=e["label"])
        sel = e["result"]["info"].get("selected")
        if sel:
            sel_t = next((c["elapsed"] for c in cps if c["value"] == sel["value"]), None)
            if sel_t is not None:
                ax.plot([sel_t], [sel["value"]], marker="o", ms=9, mfc="none", mec=TEXT, mew=1.2)
        start_vals.append(v[0])
    if start_vals and np.allclose(start_vals, start_vals[0]):
        ax.axhline(start_vals[0], color=REF, lw=1, ls=(0, (2, 2)))
        ax.annotate("start", (1.0, start_vals[0]), xytext=(0, 3), textcoords="offset points", fontsize=8,
                    color=TEXT_2, ha="right", va="bottom", xycoords=("axes fraction", "data"))
    ax.set_xlabel("wall-clock seconds (compile and checkpoints excluded)", color=TEXT_2)
    ax.set_ylabel("hard validation loss, full horizon", color=TEXT_2)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=8)
    title = ("color: run" if repeated else "color: schedule") + ", line: method\n(solid CMA-ES, dashed L-BFGS-B)"
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT, loc="center left", bbox_to_anchor=(1.01, 0.5),
              title=title, title_fontsize=7)
    fig.suptitle("Hard validation loss at checkpoints (circles: selected rule)", color=TEXT, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_comparison(entries: list[dict], reference: float | None, path: Path) -> Path:
    """Best-so-far training loss vs evaluations and vs wall-clock, one line per method.

    The y-axis is zoomed on the converged region (final values and the hand-tuned
    reference); the first, much larger evaluations run off the top.
    """
    finals = [float(e["history"]["best_f"][-1]) for e in entries] + ([reference] if reference else [])
    lo, hi = min(finals), max(finals)
    pad = max(hi - lo, 0.05 * hi)
    ylim = (max(lo - 0.25 * pad, 0.0), hi + 1.2 * pad)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9))
    repeated = len({e["cell"] for e in entries}) < len(entries)
    for ax, xkey, xlabel in ((axes[0], "evals", "evaluations"), (axes[1], "time", "wall-clock seconds (compile excluded)")):
        ends, seen = [], set()
        for e in entries:
            h = e["history"]
            x = np.arange(1, len(h["best_f"]) + 1) if xkey == "evals" else h["time"]
            method = e["cell"].split("_")[0]
            color = COLORS.get(method, TEXT_2)
            ls = "-" if e["cell"] == method else (0, (4, 2))          # ablations dashed, in their method's color
            label = (e["cell"] if e["cell"] not in seen else None) if repeated else e["label"]
            seen.add(e["cell"])
            ax.plot(x, h["best_f"], color=color, lw=1.2 if repeated else 2, ls=ls, alpha=0.8 if repeated else 1.0,
                    drawstyle="steps-post", label=label)
            if not repeated:
                ends.append((x[-1], h["best_f"][-1], e["label"], color))
        if reference is not None:
            ax.axhline(reference, color=REF, lw=1, ls=(0, (4, 3)), label="hand-tuned")
        ax.set_ylim(*ylim)
        ax.set_xlabel(xlabel, color=TEXT_2)
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=TEXT_2, labelsize=8)
        _direct_labels(ax, ends)
    axes[0].set_ylabel("best training loss so far", color=TEXT_2)
    axes[1].legend(frameon=False, fontsize=8, labelcolor=TEXT, loc="upper right")
    fig.suptitle("Best-so-far training loss by method (" + ("one line per run" if repeated else "latest runs")
                 + "; y-axis zoomed on the converged range)",
                 color=TEXT, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def _direct_labels(ax, ends):
    """Label each line at its end, nudging labels apart vertically so none overlap."""
    if not ends:
        return
    ymin, ymax = ax.get_ylim()
    gap = 0.07 * (ymax - ymin)
    placed = []
    for x, y, label, color in sorted(ends, key=lambda t: t[1]):
        ly = y if not placed else max(y, placed[-1] + gap)
        placed.append(ly)
        ax.text(x, ly, "  " + label, fontsize=8, color=TEXT, ha="left", va="center", clip_on=False)
        ax.plot([x], [y], marker="o", ms=4, color=color, clip_on=False)


if __name__ == "__main__":
    main()
