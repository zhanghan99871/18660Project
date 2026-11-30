"""Exp2-PI test sweep: evaluate trained rules at several informed fractions p (doc §4.5, §8.2).

    python -m experiments.pi_evaluate --runs <run> <run> ... --tag pi0.2
    python -m experiments.pi_evaluate --runs <runs> --ps 1,0.5,0.2,0.1 --splits pi_test_id,pi_test_ood
    python -m experiments.pi_evaluate --runs <runs> --long-p-max -1        # skip the 2T check

Every run folder (optimizer.run or optimizer.run_adaptive) is evaluated on
every split at every p, on the hard simulator. Different p use the same maps,
initial states and nested informed masks, so the comparisons are paired.

  rules     phase 1: the best theta under the run's mask; phase 2: the selected
            rule. Adaptive rules keep the frozen mu_z of their own training data
            (mu_z_pi if trained with p < 1), whatever p they are tested at.
  transfer  adaptive rules trained with p = 1 (FI) are evaluated at p < 1 with the
            uninformed goal-distance feature gamma = 0 and gamma = 1 (doc §4.5).
            Fixed rules do not read gamma, so they are evaluated once.
  2T        for p <= --long-p-max (0.2) every rule is also evaluated at twice the
            split horizon, to tell "cannot navigate" from "not enough time".
  hand      --hand-tuned adds the hand-tuned fixed rule as a reference.

Output in results/partially_informed/<timestamp>[_tag]/:
    results.csv          one row per rule, split, p, horizon and gamma
    summary.md           success-and-collision-free and arrival per rule and p (mean over
                         seeds), arrival at T vs 2T, and the ablation gaps PI vs FI
    arrival_curves.png   overall and uninformed arrival over 2T for p <= --long-p-max
    curves.npz           the mean arrival curves behind the figure
    config.yaml, meta.json
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from swarm.config import RESULTS_ROOT, configure_jax, load_frozen, load_sim_params

configure_jax("float64")

import jax.numpy as jnp  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from experiments.common import make_run_dir  # noqa: E402
from optimizer.eval import feature_centering, is_phase2, load_run, training_clock  # noqa: E402
from swarm.config import DATA_ROOT  # noqa: E402
from swarm.controllers import MASKS, ControllerSpec  # noqa: E402
from swarm.datasets import get_split, load_data_config  # noqa: E402
from swarm.metrics import evaluate, summarize  # noqa: E402
from swarm.model import SimSpec, episodes_from_batch  # noqa: E402

METRICS = ("success_and_collision_free", "success_rate", "collision_free_rate", "arrival", "arrival_informed",
           "arrival_uninformed", "deadlock", "pair_events", "obstacle_events", "completion_time_s", "task_loss")
MASK_NAMES = {v: k for k, v in MASKS.items()}
RULE_NAMES = {"full": "Fixed-5", "no_alignment": "Fixed-4 no-ali", "no_cohesion": "Fixed-4 no-coh",
              "no_alignment_cohesion": "Fixed-3"}
# reference palette (dataviz skill); the hand-tuned reference recedes in gray
COLORS = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]
TEXT, TEXT_2, GRID, REF = "#191919", "#666666", "#e6e6e6", "#8c8c8c"


def _floats(text: str) -> list[float]:
    return [float(v) for v in str(text).replace(",", " ").split()]


def _parse(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, nargs="+", required=True, help="optimizer.run / run_adaptive folders")
    ap.add_argument("--ps", default="1,0.5,0.2,0.1", help="informed fractions to test (comma or space separated)")
    ap.add_argument("--splits", default="pi_test_id,pi_test_ood", help="comma-separated test splits")
    ap.add_argument("--long-p-max", type=float, default=0.2, help="also evaluate at 2T for p <= this (< 0: never)")
    ap.add_argument("--hand-tuned", action="store_true", help="add the hand-tuned fixed rule as a reference")
    ap.add_argument("--horizon", type=int, help="override the split horizon T (quick looks only)")
    ap.add_argument("--tag", help="suffix for the output folder")
    ap.add_argument("--results-root", type=Path, default=RESULTS_ROOT)
    ap.add_argument("--data-dir", type=Path, help="default: the first run's data folder")
    ap.add_argument("--data-config", type=Path, help="default: the first run's data config")
    return ap.parse_args(argv)


def describe(run_dir: Path) -> dict:
    """Rule identity of a run folder: FI/PI, controller name, seed, start, training p, theta."""
    config, result, controller, theta = load_run(run_dir)
    train_p = float(config.get("p") or 1.0)
    if controller.kind == "fixed":
        name = RULE_NAMES.get(MASK_NAMES.get(tuple(controller.mask), ""), f"Fixed {list(controller.mask)}")
    else:
        name = {"adaptive": "Adaptive-25", "time": "Time-25"}.get(controller.kind, controller.kind)
    info = "FI" if train_p >= 1 else "PI"
    return {"rule": f"{info} {name}", "info": info, "controller": controller, "theta": theta,
            "train_p": train_p, "seed": result["seed"], "start": config.get("start"),
            "run": str(run_dir), "phase": 2 if is_phase2(result) else 1, "config": config}


def gammas_for(rule: dict, p: float) -> list[float]:
    """Both missing values for FI-trained adaptive rules at p < 1, else the training convention 0."""
    if rule["controller"].kind == "adaptive" and rule["train_p"] >= 1 and p < 1:
        return [0.0, 1.0]
    return [0.0]


def evaluate_rules(rules: list[dict], splits: list[str], ps: list[float], long_p_max: float, sim, cfg,
                   data_dir: Path, horizon: int | None):
    """Rows (one per rule, split, p, horizon, gamma) and mean arrival curves keyed like the rows."""
    rows, curves = [], {}
    for split in splits:
        batch, meta = get_split(split, sim, cfg, data_dir)
        T = horizon or meta["horizon"]
        for p in ps:
            eps = episodes_from_batch(batch, p=p)
            n_informed = float(np.mean(np.asarray(eps.informed)))
            horizons = [T, 2 * T] if p <= long_p_max else [T]
            for rule in rules:
                mu = feature_centering(rule["controller"], rule["train_p"])
                mu = None if mu is None else jnp.asarray(mu)
                for H in horizons:
                    for g in gammas_for(rule, p):
                        spec = SimSpec(sim, rule["controller"], hard=True, horizon=H, gamma_missing=g,
                                       clock_horizon=rule.get("clock"))
                        m = evaluate(jnp.asarray(rule["theta"]), eps, spec, 0.0, mu)
                        s = summarize(m, spec)
                        key = (rule["label"], split, p, H, g)
                        curves[key] = (np.mean(np.asarray(m.arrival_curve), axis=0),
                                       np.nanmean(np.asarray(m.arrival_curve_uninformed), axis=0)
                                       if p < 1 else np.full(H + 1, np.nan))
                        rows.append({"rule": rule["rule"], "label": rule["label"], "info": rule["info"],
                                     "train_p": rule["train_p"], "seed": rule["seed"], "start": rule["start"],
                                     "split": split, "p": p, "informed_fraction": n_informed, "horizon": H,
                                     "long": H > T, "gamma_missing": g, "episodes": s["episodes"],
                                     **{k: s[k] for k in METRICS}, "run": rule["run"]})
                print(f"{split} p={p:g}: {rule['label']} done", flush=True)
    return rows, curves


def _name(row: dict, with_gamma: set[str]) -> str:
    return row["rule"] + (f" (γ = {row['gamma_missing']:g})" if row["rule"] in with_gamma else "")


def _group(rows: list[dict], long: bool) -> dict:
    """(rule name, with gamma if the rule has both values; split; p) -> rows over runs."""
    with_gamma = {r["rule"] for r in rows if r["gamma_missing"]}
    out = defaultdict(list)
    for r in rows:
        if r["long"] == long:
            out[(_name(r, with_gamma), r["split"], r["p"])].append(r)
    return out


def _cell(rows: list[dict] | None, key: str) -> str:
    if not rows:
        return "—"
    vals = np.array([r[key] for r in rows], dtype=float)
    if np.all(np.isnan(vals)):
        return "—"
    mean = np.nanmean(vals)
    return f"{mean:.2f}" if len(vals) == 1 else f"{mean:.2f} ± {np.nanstd(vals):.2f}"


def summary_markdown(rows: list[dict], splits: list[str], ps: list[float]) -> str:
    main_rows, long_rows = _group(rows, long=False), _group(rows, long=True)
    with_gamma = {r["rule"] for r in rows if r["gamma_missing"]}
    order = list(dict.fromkeys(r["rule"] for r in rows))           # the order of --runs, hand-tuned last
    pairs = sorted({(r["rule"], r["gamma_missing"]) for r in rows}, key=lambda rg: (order.index(rg[0]), rg[1]))
    names = list(dict.fromkeys(_name({"rule": r, "gamma_missing": g}, with_gamma) for r, g in pairs))
    runs = {n: len({r["run"] for k, rs in main_rows.items() if k[0] == n for r in rs}) for n in names}
    informed = {p: next(r["informed_fraction"] for r in rows if r["p"] == p) for p in ps}
    header = "| Rule | Runs | " + " | ".join(f"p = {p:g} (n_I/N = {informed[p]:.2f})" for p in ps) + " |"
    lines = []
    for split in splits:
        for key, title in (("success_and_collision_free", "success-and-collision-free"),
                           ("arrival", "arrival"), ("arrival_uninformed", "uninformed arrival")):
            lines += [f"### {split}: {title} at T", "", header, "|---|---|" + "---|" * len(ps)]
            lines += [f"| {n} | {runs[n]} | " + " | ".join(_cell(main_rows.get((n, split, p)), key) for p in ps) + " |"
                      for n in names]
            lines.append("")
    long_ps = sorted({k[2] for k in long_rows}, reverse=True)
    if long_ps:
        lines += [f"### {splits[0]}: arrival at T → 2T", "",
                  "| Rule | " + " | ".join(f"p = {p:g}" for p in long_ps) + " |", "|---|" + "---|" * len(long_ps)]
        for n in names:
            cells = [f"{_cell(main_rows.get((n, splits[0], p)), 'arrival')} → "
                     f"{_cell(long_rows.get((n, splits[0], p)), 'arrival')}" for p in long_ps]
            lines.append(f"| {n} | " + " | ".join(cells) + " |")
        lines.append("")
    gaps = ablation_gaps(rows, splits[0])
    if gaps:
        lines += [f"### {splits[0]}: ablation gaps (Fixed-5 minus the ablation, mean over runs)", "",
                  "| Ablation | PI gap: arrival | PI gap: succ. & coll.-free | FI gap (p = 1): arrival | "
                  "FI gap (p = 1): succ. & coll.-free |", "|---|---|---|---|---|"]
        lines += [f"| {g['ablation']} | {g['PI arrival']} | {g['PI scf']} | {g['FI arrival']} | {g['FI scf']} |"
                  for g in gaps]
        lines.append("")
    lines.append("Cells: mean ± standard deviation over runs (seeds or start points). Every rule is tested at "
                 "every p on the same maps and nested informed masks; FI rules at p < 1 are the FI→PI transfer "
                 "baselines. The PI gap is taken at the PI rules' training p, the FI gap at p = 1.")
    return "\n".join(lines) + "\n"


def ablation_gaps(rows: list[dict], split: str) -> list[dict]:
    """Fixed-5 minus each ablation for PI rules (at their training p) and FI rules (at p = 1)."""
    def mean(rule: str, p: float, key: str):
        vals = [r[key] for r in rows if r["rule"] == rule and r["split"] == split and r["p"] == p and not r["long"]]
        return float(np.mean(vals)) if vals else None

    pi_train = sorted({r["train_p"] for r in rows if r["info"] == "PI"})
    out = []
    for ablation in ("Fixed-4 no-ali", "Fixed-4 no-coh", "Fixed-3"):
        entry = {"ablation": ablation}
        for info, p in (("PI", pi_train[0] if pi_train else None), ("FI", 1.0)):
            for key, short in (("arrival", "arrival"), ("success_and_collision_free", "scf")):
                full = mean(f"{info} Fixed-5", p, key) if p is not None else None
                ab = mean(f"{info} {ablation}", p, key) if p is not None else None
                entry[f"{info} {short}"] = "—" if full is None or ab is None else f"{full - ab:+.2f}"
        if any(v != "—" for k, v in entry.items() if k != "ablation"):
            out.append(entry)
    return out


FIGURE_RULES = ("PI Fixed-5", "PI Adaptive-25", "FI Fixed-5", "FI Adaptive-25")


def plot_curves(curves: dict, rows: list[dict], split: str, dt: float, path: Path) -> Path | None:
    """Overall and uninformed arrival over 2T (mean over runs) for the main rules; one column per p."""
    long_rows = [r for r in rows if r["long"] and r["split"] == split
                 and (r["rule"] in FIGURE_RULES or r["rule"] == "hand-tuned")]
    if not long_rows:
        return None
    ps = sorted({r["p"] for r in long_rows}, reverse=True)
    fig, axes = plt.subplots(2, len(ps), figsize=(max(6.4, 4.2 * len(ps)), 6.8), squeeze=False, sharey=True)
    for j, p in enumerate(ps):
        here = [r for r in long_rows if r["p"] == p]
        H = here[0]["horizon"]
        t = np.arange(H + 1) * dt
        for row, (idx, ylabel) in enumerate(((0, "arrival"), (1, "uninformed arrival"))):
            ax = axes[row, j]
            for rule in FIGURE_RULES + ("hand-tuned",):
                for g in (0.0, 1.0):
                    sel = [curves[(r["label"], split, p, H, g)][idx] for r in here
                           if r["rule"] == rule and r["gamma_missing"] == g]
                    if not sel:
                        continue
                    hand = rule == "hand-tuned"
                    color = REF if hand else COLORS[FIGURE_RULES.index(rule)]
                    ax.plot(t, np.nanmean(sel, axis=0), color=color, lw=1.2 if hand else 1.8,
                            ls=(0, (4, 2)) if g else "-", label=rule + (" (γ = 1)" if g else ""))
            ax.axvline(H * dt / 2, color=TEXT_2, lw=0.8, ls=(0, (2, 2)))
            ax.set_title(f"p = {p:g}" if row == 0 else "", color=TEXT, fontsize=10)
            ax.set_xlabel("seconds" if row == 1 else "", color=TEXT_2)
            if j == 0:
                ax.set_ylabel(ylabel, color=TEXT_2)
            ax.set_ylim(0, 1.02)
            ax.grid(True, color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(GRID)
            ax.tick_params(colors=TEXT_2, labelsize=8)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 3 if len(ps) == 1 else 4), frameon=False,
               fontsize=8, labelcolor=TEXT)
    fig.suptitle(f"Arrival over 2T on {split}, mean over runs (dotted line: T)", color=TEXT, fontsize=10)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def main(argv: list[str] | None = None) -> Path:
    args = _parse(argv)
    sim = load_sim_params()
    ps = _floats(args.ps)
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    rules = [describe(Path(d)) for d in dict.fromkeys(args.runs)]
    for r in rules:
        r["label"] = f"{r['rule']} s{r['seed']}" + (f" start{r['start']}" if r["phase"] == 2 else "")
    if len({r["label"] for r in rules}) < len(rules):
        for r in rules:
            r["label"] = f"{r['label']} [{Path(r['run']).name}]"
    if args.hand_tuned:
        rules.append({"rule": "hand-tuned", "label": "hand-tuned", "info": "FI", "controller": ControllerSpec("fixed"),
                      "theta": np.asarray(load_frozen()["b_hand"]), "train_p": 1.0, "seed": None, "start": None,
                      "run": "configs/frozen.yaml", "phase": 0, "config": {}})
    first = rules[0]["config"]
    data_dir = Path(args.data_dir or first.get("data_dir") or DATA_ROOT)
    cfg = load_data_config(args.data_config or first.get("data_config"))
    for r in rules:                                  # Time-25 rules keep their training clock at 2T
        if r["phase"]:
            run_data = Path(r["config"].get("data_dir") or data_dir)
            run_cfg = load_data_config(r["config"].get("data_config")) if r["config"].get("data_config") else cfg
            r["clock"] = training_clock(r["controller"], r["config"], sim, run_cfg, run_data)

    out_dir = make_run_dir("partially_informed", {
        "runs": [r["run"] for r in rules], "ps": ps, "splits": splits, "long_p_max": args.long_p_max,
        "hand_tuned": args.hand_tuned, "horizon": args.horizon, "data_dir": str(data_dir),
        "data_config": str(args.data_config or first.get("data_config"))}, args.results_root, args.tag)
    rows, curves = evaluate_rules(rules, splits, ps, args.long_p_max, sim, cfg, data_dir, args.horizon)

    with open(out_dir / "results.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    md = summary_markdown(rows, splits, ps)
    (out_dir / "summary.md").write_text(md)
    np.savez(out_dir / "curves.npz", **{json.dumps(list(k)): np.stack(v) for k, v in curves.items()})
    plot_curves(curves, rows, splits[0], sim.simulation.dt, out_dir / "arrival_curves.png")
    print(md)
    print(f"results: {out_dir}")
    return out_dir


if __name__ == "__main__":
    main()
