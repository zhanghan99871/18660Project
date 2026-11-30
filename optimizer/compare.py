"""Compare optimizer methods using their latest runs.

    python -m optimizer.compare                              # latest run of every method
    python -m optimizer.compare --seed 0 --run-tag exp1_check
    python -m optimizer.compare --methods cmaes,bo,diffevo
    python -m optimizer.compare --eval-split test_id         # re-evaluate every best rule on test_id
    python -m optimizer.compare --runs results/optimizer/cmaes/<run> results/optimizer/bo/<run>

For each method the newest finished run is used (filters as in optimizer.eval).
The comparison reports:

  cost        wall-clock seconds (compile excluded), compile seconds, evaluations, rollouts
  efficiency  best training loss; evaluations and seconds until the best-so-far
              loss beats the hand-tuned rule's training loss on the same split
  quality     success-and-collision-free, success, collision-free, arrival,
              task loss, min clearance, completion time of the best rule (and
              of the hand-tuned rule), read from each run's validation.json, or
              evaluated fresh on --eval-split

Runs should share their settings (training split, mask, N, horizon, budget,
validation split). Mismatches are reported, and --strict turns them into an error.

Output in results/optimizer/compare/<timestamp>[_tag]/:
    comparison.md     the table (Markdown)
    comparison.csv    the same, one row per method plus the hand-tuned reference
    comparison.json   everything, including the runs used and any setting mismatches
    convergence.png   best-so-far training loss vs evaluations and vs wall-clock
"""

from __future__ import annotations

import argparse
import csv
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
from optimizer.eval import SHORT, find_run, load_run  # noqa: E402
from optimizer.swarm_problem import swarm_problem  # noqa: E402
from swarm.controllers import ControllerSpec  # noqa: E402
from swarm.datasets import get_split, load_data_config  # noqa: E402
from swarm.metrics import evaluate, summarize  # noqa: E402
from swarm.model import SimSpec, episodes_from_batch  # noqa: E402

DEFAULT_METHODS = ("random", "cmaes", "bo", "diffevo")
SETTING_KEYS = ("split", "mask", "n_agents", "size_setting", "p", "horizon", "evals", "validate")
QUALITY_KEYS = ("success_and_collision_free", "success_rate", "collision_free_rate", "arrival",
                "task_loss", "min_clearance", "completion_time_s")

# reference palette (dataviz skill): fixed color per method; baselines recede in gray
COLORS = {"cmaes": "#257de0", "bo": "#f47230", "diffevo": "#00b894", "random": "#8c8c8c"}
TEXT, TEXT_2, GRID, REF = "#191919", "#666666", "#e6e6e6", "#404040"


def _parse(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--methods", default=",".join(DEFAULT_METHODS), help="comma-separated methods")
    ap.add_argument("--runs", type=Path, nargs="+", help="explicit run folders instead of the latest ones")
    ap.add_argument("--seed", type=int, help="only runs with this seed")
    ap.add_argument("--run-tag", help="only runs whose folder name contains this text")
    ap.add_argument("--eval-split", help="evaluate every best rule (and the hand-tuned one) on this split now")
    ap.add_argument("--no-reference", action="store_true", help="skip the hand-tuned training-loss reference")
    ap.add_argument("--strict", action="store_true", help="fail if the runs' settings differ")
    ap.add_argument("--tag", help="suffix for the comparison folder")
    ap.add_argument("--results-root", type=Path, default=RESULTS_ROOT)
    return ap.parse_args(argv)


def _settings(config: dict) -> dict:
    return {k: config.get(k) for k in SETTING_KEYS}


def _data(config: dict):
    data_dir = Path(config.get("data_dir") or DATA_ROOT)
    return data_dir, load_data_config(config.get("data_config"))


def collect_runs(args) -> list[dict]:
    """[{label, dir, config, result, controller, theta, history}] in method order."""
    entries = []
    if args.runs:
        dirs = list(args.runs)
    else:
        dirs = []
        for method in [m.strip() for m in args.methods.split(",") if m.strip()]:
            try:
                dirs.append(find_run(args.results_root, method, args.seed, args.run_tag))
            except SystemExit as err:
                print(f"skipping {method}: {err}")
    for d in dirs:
        config, result, controller, theta = load_run(d)
        with np.load(Path(d) / "history.npz") as h:
            history = {k: h[k] for k in h.files}
        entries.append({"label": SHORT.get(result["method"], result["method"]), "dir": Path(d), "config": config,
                        "result": result, "controller": controller, "theta": theta, "history": history})
    if not entries:
        raise SystemExit("no runs to compare; run `python -m optimizer.run --method ...` first")
    return entries


def setting_mismatches(entries: list[dict]) -> dict:
    """{setting: {label: value}} for every setting that differs between runs."""
    out = {}
    for key in SETTING_KEYS:
        values = {e["label"]: e["config"].get(key) for e in entries}
        if len({json.dumps(v, sort_keys=True) for v in values.values()}) > 1:
            out[key] = values
    return out


def hand_tuned_training_loss(config: dict, sim) -> float:
    """Training loss of the hand-tuned rule (full mask) under a run's settings."""
    data_dir, cfg = _data(config)
    problem = swarm_problem(config["split"], ControllerSpec("fixed"), sim, cfg, data_dir, p=config.get("p") or 1.0,
                            n_agents=config.get("n_agents"), size_setting=config.get("size_setting"),
                            horizon=config.get("horizon"))
    return problem.f(load_frozen()["b_hand"])


def evaluate_now(theta, controller: ControllerSpec, split: str, config: dict, sim) -> dict:
    data_dir, cfg = _data(config)
    batch, meta = get_split(split, sim, cfg, data_dir, config.get("n_agents"), config.get("size_setting"))
    eps = episodes_from_batch(batch, p=config.get("p") or 1.0)
    spec = SimSpec(sim, controller, horizon=config.get("horizon") or meta["horizon"])
    return summarize(evaluate(jnp.asarray(theta), eps, spec), spec)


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

    reference = None if args.no_reference else hand_tuned_training_loss(entries[0]["config"], sim)
    hand_quality, quality_source = None, args.eval_split or "validation.json"
    rows = []
    for e in entries:
        r, h = e["result"], e["history"]
        row = {"method": e["label"], "seed": r["seed"], "run": e["dir"].name,
               "evals": r["n_evals"], "rollouts": r["n_rollouts"],
               "wall_clock_s": r["elapsed_s"], "compile_s": r["compile_s"],
               "best_train_loss": r["f_best"]}
        if reference is not None:
            n, t = first_reaching(h["best_f"], h["time"], reference)
            row |= {"evals_to_hand_tuned": n, "seconds_to_hand_tuned": t}
        if args.eval_split:
            quality = evaluate_now(e["theta"], e["controller"], args.eval_split, e["config"], sim)
            if hand_quality is None:
                hand_quality = evaluate_now(load_frozen()["b_hand"], ControllerSpec("fixed"),
                                            args.eval_split, e["config"], sim)
        else:
            path = e["dir"] / "validation.json"
            if path.exists():
                report = json.loads(path.read_text())
                quality = report["optimized"]
                hand_quality = hand_quality or report["hand_tuned"]
                quality_source = f"validation.json ({report['split']})"
            else:
                quality = {}
        row |= {k: quality.get(k) for k in QUALITY_KEYS}
        rows.append(row)

    hand_row = {"method": "hand_tuned", "seed": None, "run": "configs/frozen.yaml", "evals": None,
                "rollouts": None, "wall_clock_s": None, "compile_s": None, "best_train_loss": reference}
    if reference is not None:
        hand_row |= {"evals_to_hand_tuned": None, "seconds_to_hand_tuned": None}
    hand_row |= {k: (hand_quality or {}).get(k) for k in QUALITY_KEYS}

    out_dir = make_run_dir("optimizer/compare", {k: (str(v) if isinstance(v, Path) else
                                                     [str(x) for x in v] if isinstance(v, list) else v)
                                                 for k, v in vars(args).items()}, args.results_root, args.tag)
    table = rows + [hand_row]
    with open(out_dir / "comparison.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    with open(out_dir / "comparison.json", "w") as fh:
        json.dump({"rows": table, "quality_source": quality_source, "hand_tuned_train_loss": reference,
                   "runs": {e["label"]: str(e["dir"]) for e in entries},
                   "settings": _settings(entries[0]["config"]), "mismatched_settings": mismatches}, fh, indent=2)
    markdown = to_markdown(table, quality_source)
    (out_dir / "comparison.md").write_text(markdown)
    plot_comparison(entries, reference, out_dir / "convergence.png")
    print(markdown)
    print(f"results: {out_dir}")
    return out_dir


COLUMNS = [
    ("method", "Method", "{}"), ("seed", "Seed", "{}"), ("evals", "Evals", "{}"),
    ("wall_clock_s", "Wall-clock s", "{:.1f}"), ("compile_s", "Compile s", "{:.1f}"),
    ("best_train_loss", "Best train loss", "{:.4f}"),
    ("evals_to_hand_tuned", "Evals to beat hand-tuned", "{}"),
    ("seconds_to_hand_tuned", "Seconds to beat hand-tuned", "{:.1f}"),
    ("success_and_collision_free", "Success & coll.-free", "{:.3f}"), ("success_rate", "Success", "{:.3f}"),
    ("collision_free_rate", "Coll.-free", "{:.3f}"), ("arrival", "Arrival", "{:.3f}"),
    ("task_loss", "Task loss", "{:.4f}"), ("min_clearance", "Min clearance", "{:+.3f}"),
    ("completion_time_s", "Completion s", "{:.2f}"),
]


def to_markdown(table: list[dict], quality_source: str) -> str:
    cols = [c for c in COLUMNS if c[0] in table[0]]
    lines = ["| " + " | ".join(c[1] for c in cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in table:
        cells = []
        for key, _, fmt in cols:
            v = row.get(key)
            if v is None:
                never = key in ("evals_to_hand_tuned", "seconds_to_hand_tuned") and row["method"] != "hand_tuned"
                cells.append("never" if never else "—")
            else:
                cells.append(fmt.format(v))
        lines.append("| " + " | ".join(cells) + " |")
    note = (f"\nQuality columns: {quality_source}. 'Beat hand-tuned' = best-so-far training loss at or "
            "below the hand-tuned rule's on the same training split; 'never' = not within the budget.\n")
    return "\n".join(lines) + "\n" + note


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
    for ax, xkey, xlabel in ((axes[0], "evals", "evaluations"), (axes[1], "time", "wall-clock seconds (compile excluded)")):
        ends = []
        for e in entries:
            h = e["history"]
            x = np.arange(1, len(h["best_f"]) + 1) if xkey == "evals" else h["time"]
            color = COLORS.get(e["label"], TEXT_2)
            ax.plot(x, h["best_f"], color=color, lw=2, drawstyle="steps-post", label=e["label"])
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
    fig.suptitle("Best-so-far training loss by method (latest runs; y-axis zoomed on the converged range)",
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
