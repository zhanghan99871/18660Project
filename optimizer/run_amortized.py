"""Exp3 command line: per-map solves, the amortized model, fine-tuning, the oracle and the report.

    python -m optimizer.run_amortized solve    --theta-u results/optimizer_phase2/<cell>/<run>   # training maps
    python -m optimizer.run_amortized fit      --solves results/optimizer_phase3/solves/<dir>   # g(psi), lambda_W on val
    python -m optimizer.run_amortized finetune --model results/optimizer_phase3/models/<dir> --split exp3_test_interp
    python -m optimizer.run_amortized oracle   --model results/optimizer_phase3/models/<dir> --split exp3_test_interp
    python -m optimizer.run_amortized select   --finetune <val dir, sigma0 a> <val dir, sigma0 b>   # sigma0 on val
    python -m optimizer.run_amortized report   --finetune <dir> ... --oracle <dir> ... --solves <dir>

The design (doc §5.5, §6.6, §8.2) is in optimizer/amortized.py. Budgets are in
rollouts; on a map one evaluation costs its number of adaptation episodes (8).

  solve     theta*_m on each training map: CMA-ES from theta_U (sigma0 0.2) on the
            adaptation episodes with the proximal term mu ||theta - theta_U||^2
  fit       ridge regression g(psi) = theta_U + W psi~ for every lambda_W in
            --lambdas (and every solve folder, i.e. every mu); keeps the one with
            the lowest zero-shot (A-0) task loss on the validation maps
  finetune  U-0, A-0, FT-cold, FT-U, FT-A on a split's maps: the best rule within
            each budget, scored on the evaluation episodes
  oracle    mu = 0 searches from the three starts, --budget rollouts each, the best
            on the adaptation episodes, scored on the evaluation episodes
  select    the fine-tuning sigma0 with the lowest median validation task loss
  report    anytime curves, Delta_U / Delta_A, budget-to-target, break-even, figures

Partially informed (Exp3-PI): `solve --p 0.2` runs every step at informed
fraction p; fit, finetune and oracle take p from the solves and the model.
theta_U must then be a rule trained at the same p (its feature centering).

solve, finetune and oracle write one file per map (maps/map_<id>.json) and take
--maps / --n-maps to run a subset; --into <folder> adds maps to an earlier
folder with the same settings and skips maps already done, so long runs can be
resumed or split across processes.

Output in results/optimizer_phase3/<solves|models|finetune|oracle|report>/<timestamp>[_tag]/.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import yaml

from swarm.config import DATA_ROOT, RESULTS_ROOT, configure_jax, load_sim_params

configure_jax("float64")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from experiments.common import make_run_dir  # noqa: E402
from optimizer.amortized import (FINE_TUNED, METHODS, AmortizedModel, _split, box, break_even, cold_start,  # noqa: E402
                                 evaluate_on, finetune_map, fit_ridge, map_report, oracle_map, quantiles,
                                 solve_map, split_maps)
from optimizer.eval import load_run  # noqa: E402
from swarm.datasets import load_data_config  # noqa: E402

# reference palette (dataviz skill): one hue per method; the zero-shot theta_U and the oracle recede
METHOD_COLORS = {"FT-A": "#257de0", "FT-U": "#f47230", "FT-cold": "#00b894", "A-0": "#6a4ce2", "U-0": "#8c8c8c"}
ORACLE_COLOR = "#404040"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
SPLIT_MARKERS = ["o", "^", "s", "D"]
SPLIT_COLORS = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]
FOLDERS = {"solve": "solves", "finetune": "finetune", "oracle": "oracle"}


# --------------------------------------------------------------------------- #
# Shared arguments
# --------------------------------------------------------------------------- #
def _common(ap) -> None:
    ap.add_argument("--tag", help="suffix for the output folder")
    ap.add_argument("--seed", type=int, default=0, help="base seed; map m uses seed + m")
    ap.add_argument("--horizon", type=int, help="override T (quick looks only)")
    ap.add_argument("--safety-weight", type=float, help="collision, obstacle and boundary loss weights for the "
                                                        "per-map objectives (default: configs/base.yaml)")
    ap.add_argument("--results-root", type=Path, default=RESULTS_ROOT)
    ap.add_argument("--data-dir", type=Path, default=DATA_ROOT)
    ap.add_argument("--data-config", type=Path)


def _maps_args(ap) -> None:
    ap.add_argument("--maps", help="map ids to run, e.g. '0-15,20' (default: all)")
    ap.add_argument("--n-maps", type=int, help="only the first n maps (the doc's minimum: 16 test maps)")
    ap.add_argument("--into", type=Path, help="add the maps to this earlier output folder (same settings)")


def parse_maps(text: str | None) -> list[int] | None:
    if not text:
        return None
    out = []
    for part in text.replace(" ", "").split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return sorted(set(out))


def _floats(text: str) -> list[float]:
    return [float(v) for v in str(text).replace(",", " ").split()]


def _context(args):
    sim = load_sim_params()
    cfg = load_data_config(args.data_config)
    weights = None
    if getattr(args, "safety_weight", None) is not None:
        weights = {k: args.safety_weight for k in ("collision", "obstacle", "boundary")}
    return sim, cfg, Path(args.data_dir), weights


def _select_maps(split: str, args, sim, cfg, data_dir) -> list:
    batch, _ = _split(split, sim, cfg, str(data_dir))
    ids = sorted(set(int(v) for v in batch.map_index))
    wanted = parse_maps(args.maps)
    if wanted is not None:
        missing = sorted(set(wanted) - set(ids))
        if missing:
            raise SystemExit(f"split {split!r} has no maps {missing} (maps {ids[0]}-{ids[-1]})")
        ids = wanted
    if args.n_maps is not None:
        ids = ids[: args.n_maps]
    return split_maps(split, sim, cfg, data_dir, ids)


SETTINGS = {"solve": ("split", "mu", "budget", "sigma0", "popsize", "seed", "horizon", "safety_weight", "theta_u",
                      "p"),
            "finetune": ("split", "model", "budgets", "sigma0", "ft_mu", "popsize", "seed", "horizon",
                         "safety_weight", "methods"),
            "oracle": ("split", "model", "budget", "sigma0", "popsize", "seed", "horizon", "safety_weight")}


def _out_dir(kind: str, args) -> Path:
    """A new output folder, or --into an earlier one with the same settings."""
    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items() if k != "func"}
    if args.into:
        into = Path(args.into)
        if not (into / "config.yaml").exists():
            raise SystemExit(f"--into {into}: not an output folder (no config.yaml)")
        old = yaml.safe_load((into / "config.yaml").read_text())
        old = {"p": 1.0} | old                          # folders made before p was recorded: p = 1
        differ = {k: (old.get(k), config.get(k)) for k in SETTINGS[kind] if old.get(k) != config.get(k)}
        if differ:
            raise SystemExit(f"--into {into}: settings differ from that folder's: {differ}")
        return into
    return make_run_dir(f"optimizer_phase3/{FOLDERS[kind]}", config, args.results_root, args.tag)


def _map_file(out_dir: Path, map_id: int) -> Path:
    return out_dir / "maps" / f"map_{map_id:03d}.json"


def _write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1, default=float))
    tmp.replace(path)                                   # whole files only, so --into never sees a partial map


def _map_records(folder: Path) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted((Path(folder) / "maps").glob("map_*.json"))]


def load_model(folder: Path) -> tuple[AmortizedModel, dict]:
    data = json.loads((Path(folder) / "model.json").read_text())
    return AmortizedModel.from_dict(data["model"]), data


def model_p(data: dict) -> float:
    """The informed fraction a model was fitted at (models made before p was recorded: 1)."""
    return float(data.get("p", 1.0))


def _theta_u_dir(spec: str) -> Path:
    path = Path(spec)
    if path.is_file():                                  # e.g. results/experiments/<tag>/theta_U.txt
        path = Path(path.read_text().strip())
    return path


def theta_u_p(spec: str) -> float | None:
    """The informed fraction theta_U was trained with (None for the hand-tuned rule, which has no centering)."""
    if spec == "hand":
        return None
    config, _, _, _ = load_run(_theta_u_dir(spec))
    return float(config.get("p") or 1.0)


def load_theta_u(spec: str, sim) -> tuple[np.ndarray, str]:
    """theta_U from a run_adaptive folder (its selected rule), a file holding such a path, or 'hand'."""
    if spec == "hand":
        return cold_start(sim), "hand-tuned rule (A = 0, b_hand)"
    path = _theta_u_dir(spec)
    _, _, controller, theta = load_run(path)
    if controller.kind != "adaptive":
        raise SystemExit(f"{path}: theta_U must be an adaptive (25-D) run, got {controller.kind}")
    return theta, f"selected rule of {path}"


# --------------------------------------------------------------------------- #
# solve
# --------------------------------------------------------------------------- #
def cmd_solve(args) -> Path:
    if not 0 < args.p <= 1:
        raise SystemExit(f"--p must be in (0, 1], got {args.p}")
    sim, cfg, data_dir, weights = _context(args)
    trained_p = theta_u_p(args.theta_u)
    if trained_p is not None and not math.isclose(trained_p, args.p):
        raise SystemExit(f"theta_U was trained at p = {trained_p:g}, but --p is {args.p:g}: Exp3 at p needs a theta_U "
                         f"trained at the same p (its feature centering); use partially_informed.sh's theta_U")
    theta_u, source = load_theta_u(args.theta_u, sim)
    maps = _select_maps(args.split, args, sim, cfg, data_dir)
    out_dir = _out_dir("solve", args)
    if not (out_dir / "theta_u.json").exists():
        _write(out_dir / "theta_u.json", {"theta_u": theta_u.tolist(), "source": source, "mu": args.mu, "p": args.p})
    print(f"per-map solves on {args.split}: {len(maps)} maps, mu = {args.mu:g}, {args.budget} rollouts each, "
          f"sigma0 = {args.sigma0:g}" + (f", informed fraction p = {args.p:g}" if args.p < 1 else "")
          + f"; theta_U = {source}")
    for k, m in enumerate(maps, 1):
        path = _map_file(out_dir, m.map_id)
        if path.exists():
            print(f"  map {m.map_id} done already")
            continue
        rec = solve_map(m, theta_u, args.mu, args.budget, args.sigma0, args.seed, sim, cfg, data_dir, args.popsize,
                        args.horizon, weights, args.p)
        _write(path, rec)
        print(f"  [{k}/{len(maps)}] map {m.map_id} ({m.scenario}): objective {rec['objective_start']:.4f} -> "
              f"{rec['objective_best']:.4f}, |theta* - theta_U| {rec['distance_from_theta_u']:.2f}, "
              f"{rec['rollouts']} rollouts, {rec['seconds']:.0f}s", flush=True)
    records = _map_records(out_dir)
    summary = {"maps": len(records), "rollouts": int(sum(r["rollouts"] for r in records)),
               "seconds": float(sum(r["seconds"] for r in records)),
               "mean_improvement": float(np.mean([r["objective_start"] - r["objective_best"] for r in records])),
               "mean_distance": float(np.mean([r["distance_from_theta_u"] for r in records]))}
    _write(out_dir / "summary.json", summary)
    print(f"{summary['maps']} maps solved, {summary['rollouts']} rollouts, {summary['seconds']:.0f}s")
    print(f"\nresults: {out_dir}")
    return out_dir


# --------------------------------------------------------------------------- #
# fit
# --------------------------------------------------------------------------- #
def _solve_set(folder: Path) -> dict:
    meta = json.loads((Path(folder) / "theta_u.json").read_text())
    records = _map_records(folder)
    if not records:
        raise SystemExit(f"{folder}: no per-map solves")
    return {"folder": str(folder), "mu": float(meta["mu"]), "p": float(meta.get("p", 1.0)),
            "theta_u": np.asarray(meta["theta_u"]),
            "source": meta["source"], "psi": np.asarray([r["psi"] for r in records]),
            "theta_star": np.asarray([r["theta_star"] for r in records]),
            "rollouts": int(sum(r["rollouts"] for r in records)), "maps": len(records)}


def cmd_fit(args) -> Path:
    sim, cfg, data_dir, _ = _context(args)
    sets = [_solve_set(Path(f)) for f in args.solves]
    if any(not np.allclose(s["theta_u"], sets[0]["theta_u"]) for s in sets):
        raise SystemExit("the solve folders were made from different theta_U")
    p = sets[0]["p"]
    if any(not math.isclose(s["p"], p) for s in sets):
        raise SystemExit(f"the solve folders were made at different informed fractions {[s['p'] for s in sets]}")
    lower, upper = box(sim)
    lambdas = _floats(args.lambdas)
    val_maps = _select_maps(args.val_split, args, sim, cfg, data_dir)
    print(f"validation: {len(val_maps)} maps of {args.val_split}" + (f", p = {p:g}" if p < 1 else ""))

    base = [evaluate_on(m, sets[0]["theta_u"], sim, cfg, data_dir, horizon=args.horizon, p=p) for m in val_maps]
    rows = [{"mu": None, "lambda_W": None, "rule": "theta_U (U-0)", "val_task_loss":
             float(np.mean([b["task_loss"] for b in base])), "val_success_and_collision_free":
             float(np.mean([b["success_and_collision_free"] for b in base]))}]
    best = None
    for s in sets:
        for lam in lambdas:
            model = fit_ridge(s["psi"], s["theta_star"], s["theta_u"], lam, lower, upper, args.intercept)
            res = [evaluate_on(m, model.predict(np.asarray(m.psi)), sim, cfg, data_dir, horizon=args.horizon, p=p)
                   for m in val_maps]
            Y = s["theta_star"] - s["theta_u"]
            pred = model.predict(s["psi"]) - s["theta_u"]
            r2 = 1.0 - np.sum((Y - pred) ** 2) / max(np.sum((Y - Y.mean(axis=0)) ** 2), 1e-12)
            row = {"mu": s["mu"], "lambda_W": lam, "rule": "g(psi) (A-0)", "solves": s["folder"],
                   "train_r2": float(r2), "val_task_loss": float(np.mean([r["task_loss"] for r in res])),
                   "val_success_and_collision_free": float(np.mean([r["success_and_collision_free"] for r in res]))}
            rows.append(row)
            print(f"  mu {s['mu']:g}, lambda_W {lam:g}: train R^2 {r2:.3f}, val task loss {row['val_task_loss']:.4f}, "
                  f"succ&cf {row['val_success_and_collision_free']:.3f}", flush=True)
            if best is None or row["val_task_loss"] < best[0]["val_task_loss"]:
                best = (row, model, s)
    row, model, s = best
    config = {k: (str(v) if isinstance(v, Path) else [str(x) for x in v] if isinstance(v, list) else v)
              for k, v in vars(args).items() if k != "func"}
    out_dir = make_run_dir("optimizer_phase3/models", config, args.results_root, args.tag)
    _write(out_dir / "model.json", {"model": model.to_dict(), "mu": s["mu"], "p": p, "lambda_W": row["lambda_W"],
                                    "solves": s["folder"], "theta_u_source": s["source"],
                                    "offline_rollouts": s["rollouts"], "train_maps": s["maps"],
                                    "intercept": bool(args.intercept), "val_split": args.val_split,
                                    "val_task_loss": row["val_task_loss"]})
    _write(out_dir / "selection.json", rows)
    print(f"selected mu {s['mu']:g}, lambda_W {row['lambda_W']:g} (val task loss {row['val_task_loss']:.4f}; "
          f"theta_U {rows[0]['val_task_loss']:.4f})")
    print(f"\nresults: {out_dir}")
    return out_dir


# --------------------------------------------------------------------------- #
# finetune / oracle / select
# --------------------------------------------------------------------------- #
def cmd_finetune(args) -> Path:
    sim, cfg, data_dir, weights = _context(args)
    model, data = load_model(args.model)
    p = model_p(data)
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    unknown = [m for m in methods if m not in METHODS]
    if unknown:
        raise SystemExit(f"unknown methods {unknown}; choose from {list(METHODS)}")
    budgets = sorted(set(int(b) for b in _floats(args.budgets)))
    maps = _select_maps(args.split, args, sim, cfg, data_dir)
    out_dir = _out_dir("finetune", args)
    print(f"fine-tuning on {args.split}: {len(maps)} maps, {methods}, budgets {budgets} rollouts, "
          f"sigma0 = {args.sigma0:g}" + (f", informed fraction p = {p:g} (the model's)" if p < 1 else ""))
    for k, m in enumerate(maps, 1):
        path = _map_file(out_dir, m.map_id)
        if path.exists():
            print(f"  map {m.map_id} done already")
            continue
        traces = {}
        rows = finetune_map(m, model, methods, budgets, args.sigma0, args.seed, sim, cfg, data_dir, args.ft_mu,
                            args.popsize, args.horizon, weights, traces, p)
        _write(path, {"map_id": m.map_id, "split": m.split, "psi": list(m.psi), "rows": rows, "traces": traces})
        final = {r["method"]: r["task_loss"] for r in rows if r["budget"] == (max(budgets) if r["method"] in
                                                                                FINE_TUNED else 0)}
        print(f"  [{k}/{len(maps)}] map {m.map_id} ({m.scenario}): eval task loss "
              + ", ".join(f"{name} {v:.4f}" for name, v in final.items()), flush=True)
    print(f"\nresults: {out_dir}")
    return out_dir


def cmd_oracle(args) -> Path:
    sim, cfg, data_dir, weights = _context(args)
    model, data = load_model(args.model)
    p = model_p(data)
    maps = _select_maps(args.split, args, sim, cfg, data_dir)
    out_dir = _out_dir("oracle", args)
    print(f"oracle on {args.split}: {len(maps)} maps, 3 starts x {args.budget} rollouts, sigma0 = {args.sigma0:g}"
          + (f", informed fraction p = {p:g} (the model's)" if p < 1 else ""))
    for k, m in enumerate(maps, 1):
        path = _map_file(out_dir, m.map_id)
        if path.exists():
            print(f"  map {m.map_id} done already")
            continue
        rec = oracle_map(m, model, args.budget, args.sigma0, args.seed, sim, cfg, data_dir, args.popsize,
                         args.horizon, weights, p)
        _write(path, rec)
        print(f"  [{k}/{len(maps)}] map {m.map_id} ({m.scenario}): best start {rec['best_start']}, "
              f"eval task loss {rec['task_loss']:.4f}", flush=True)
    print(f"\nresults: {out_dir}")
    return out_dir


def finetune_rows(folders) -> list[dict]:
    return [r for f in folders for rec in _map_records(Path(f)) for r in rec["rows"]]


def cmd_select(args) -> Path | None:
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    scores = []
    for folder in args.finetune:
        config = yaml.safe_load((Path(folder) / "config.yaml").read_text())
        rows = finetune_rows([folder])
        top = max(r["budget"] for r in rows)
        vals = [r["task_loss"] for r in rows if r["method"] in methods and r["budget"] == top]
        if not vals:
            raise SystemExit(f"{folder}: no rows of {methods}")
        scores.append((float(np.median(vals)), float(config["sigma0"]), str(folder)))
        print(f"  sigma0 {config['sigma0']:g}: median validation task loss {scores[-1][0]:.4f} "
              f"({', '.join(methods)}, budget {top})")
    best = min(scores)
    print(f"selected_sigma0: {best[1]:g}")
    print(f"results: {best[2]}")
    return Path(best[2])


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #
def _fmt(q: dict) -> str:
    if q["median"] is None:
        return "—"
    return f"{q['median']:.4f} [{q['q25']:.4f}, {q['q75']:.4f}]"


def _fmt_budget(b: float, top: int) -> str:
    return f"> {top}" if not math.isfinite(b) else f"{b:.0f}"


def build_report(ft_rows: list[dict], oracle: dict, offline: int | None, target_factor: float) -> dict:
    budgets = sorted({r["budget"] for r in ft_rows})
    top = budgets[-1]
    splits = list(dict.fromkeys(r["split"] for r in ft_rows))
    methods = [m for m in METHODS if any(r["method"] == m for r in ft_rows)]
    report = {"budgets": budgets, "methods": methods, "target_factor": target_factor,
              "offline_rollouts": offline, "splits": {}}
    for split in splits:
        rows = [r for r in ft_rows if r["split"] == split]
        maps = sorted({r["map_id"] for r in rows})
        anytime = {}
        for method in methods:
            mr = [r for r in rows if r["method"] == method]
            zero_shot = method not in FINE_TUNED
            anytime[method] = {str(B): {key: quantiles([r[key] for r in mr if (r["budget"] == 0 if zero_shot
                                                                                 else r["budget"] == B)])
                                        for key in ("task_loss", "success_and_collision_free")}
                               for B in budgets}
        per_map = [map_report([r for r in rows if r["map_id"] == mid], oracle.get((split, mid)), target_factor)
                   for mid in maps]
        entry = {"maps": len(maps), "anytime": anytime, "per_map": per_map}
        with_oracle = [p for p in per_map if "target" in p]
        if with_oracle:
            entry["oracle"] = quantiles([p["oracle_task_loss"] for p in with_oracle])
            entry["oracle_maps"] = len(with_oracle)
            btt = {}
            for method in methods:
                vals = [p[f"budget_to_target:{method}"] for p in with_oracle if f"budget_to_target:{method}" in p]
                if vals:
                    btt[method] = {"median": float(np.median(vals)), "reached": int(np.sum(np.isfinite(vals))),
                                   "maps": len(vals)}
            entry["budget_to_target"] = btt
            for gap in ("delta_U", "delta_A"):
                if any(gap in p for p in with_oracle):
                    entry[gap] = quantiles([p.get(gap) for p in with_oracle])
            pairs = [(p["delta_U"], p["delta_A"]) for p in with_oracle if "delta_U" in p and "delta_A" in p]
            if pairs:
                entry["delta_A_below_delta_U"] = f"{sum(a < u for u, a in pairs)}/{len(pairs)}"
            if "FT-U" in btt and "FT-A" in btt:
                entry["break_even_maps"] = break_even(offline, btt["FT-U"]["median"], btt["FT-A"]["median"])
        report["splits"][split] = entry
    report["top_budget"] = top
    return report


def report_markdown(rep: dict, oracle_budget) -> str:
    budgets, top = rep["budgets"], rep["top_budget"]
    lines = ["# Exp3 report", "",
             f"Budgets (rollouts): {budgets}. Oracle: 3 starts x {oracle_budget} rollouts, mu = 0. "
             f"Target: task loss <= {rep['target_factor']:g} x oracle. Offline per-map solves: "
             + (f"{rep['offline_rollouts']} rollouts." if rep["offline_rollouts"] else "not given."), ""]
    for split, e in rep["splits"].items():
        lines += [f"## {split} ({e['maps']} maps)", ""]
        for key, title in (("task_loss", "Evaluation task loss"),
                           ("success_and_collision_free", "Evaluation success-and-collision-free")):
            lines += [f"{title}, median [IQR] over maps:", "",
                      "| Method | " + " | ".join(f"B = {b}" for b in budgets) + " |",
                      "|---|" + "---|" * len(budgets)]
            for method, cells in e["anytime"].items():
                lines.append(f"| {method} | " + " | ".join(_fmt(cells[str(b)][key]) for b in budgets) + " |")
            if key == "task_loss" and "oracle" in e:
                lines.append(f"| oracle | {_fmt(e['oracle'])} | " + " | ".join("" for _ in budgets[1:]) + " |")
            lines.append("")
        if "budget_to_target" in e:
            lines += ["Budget to target (task loss <= target on the evaluation episodes), over maps with an oracle:",
                      "", "| Method | Reached | Median budget |", "|---|---|---|"]
            for method, b in e["budget_to_target"].items():
                lines.append(f"| {method} | {b['reached']}/{b['maps']} | {_fmt_budget(b['median'], top)} |")
            lines.append("")
            gap_parts = [f"{name}: {_fmt(e[key])}" for key, name in (("delta_U", "Delta_U"), ("delta_A", "Delta_A"))
                         if key in e]
            if gap_parts:
                lines.append("Gaps to the oracle (median [IQR]): " + "; ".join(gap_parts)
                             + (f"; Delta_A < Delta_U on {e['delta_A_below_delta_U']} maps." if
                                "delta_A_below_delta_U" in e else "."))
            if "break_even_maps" in e:
                be = e["break_even_maps"]
                lines.append("Amortization break-even: " + (f"{be:.0f} maps (offline cost / (B_FT-U - B_FT-A))."
                                                            if be is not None else
                                                            "n/a (FT-A does not reach the target with a smaller "
                                                            "median budget than FT-U, or no offline cost)."))
            lines.append("")
    return "\n".join(lines) + "\n"


def _style(ax):
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=8)


def plot_anytime(rep: dict, path: Path) -> Path:
    """Median (line) and IQR (band) over maps of the evaluation metrics vs fine-tuning budget, per split."""
    splits = list(rep["splits"])
    budgets = rep["budgets"]
    xs = np.arange(len(budgets))
    fig, axes = plt.subplots(len(splits), 2, figsize=(10.5, 3.6 * len(splits)), squeeze=False)
    for i, split in enumerate(splits):
        e = rep["splits"][split]
        for j, (key, label) in enumerate((("task_loss", "evaluation task loss"),
                                          ("success_and_collision_free", "success & collision-free"))):
            ax = axes[i, j]
            for method, cells in e["anytime"].items():
                stat = lambda name: np.array([np.nan if cells[str(b)][key][name] is None else cells[str(b)][key][name]
                                              for b in budgets], dtype=float)
                med, lo, hi = stat("median"), stat("q25"), stat("q75")
                color = METHOD_COLORS.get(method, TEXT_2)
                zero_shot = method not in FINE_TUNED
                ax.plot(xs, med, color=color, lw=1.6 if zero_shot else 2, ls=(0, (4, 2)) if zero_shot else "-",
                        marker=None if zero_shot else "o", ms=4, label=method)
                if not zero_shot:
                    ax.fill_between(xs, lo, hi, color=color, alpha=0.12, lw=0)
            if key == "task_loss" and e.get("oracle", {}).get("median") is not None:
                ax.axhline(e["oracle"]["median"], color=ORACLE_COLOR, lw=1, ls=(0, (1, 2)), label="oracle")
            ax.set_xticks(xs, [str(b) for b in budgets])
            ax.set_xlabel("fine-tuning budget (rollouts)" if i == len(splits) - 1 else "", color=TEXT_2)
            ax.set_ylabel(label, color=TEXT_2)
            ax.set_title(f"{split}, {e['maps']} maps", color=TEXT, fontsize=10)
            _style(ax)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=8, labelcolor=TEXT)
    fig.suptitle("Exp3 anytime curves: median over maps, band = interquartile range", color=TEXT, fontsize=10)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_gaps(rep: dict, path: Path) -> Path | None:
    """Delta_U vs Delta_A per map; below the diagonal the amortized start is closer to the oracle."""
    pts = [(split, p["delta_U"], p["delta_A"]) for split, e in rep["splits"].items() for p in e["per_map"]
           if "delta_U" in p and "delta_A" in p]
    if not pts:
        return None
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    for k, split in enumerate(dict.fromkeys(s for s, _, _ in pts)):
        u = [a for s, a, _ in pts if s == split]
        v = [b for s, _, b in pts if s == split]
        ax.scatter(u, v, s=26, marker=SPLIT_MARKERS[k % len(SPLIT_MARKERS)],
                   color=SPLIT_COLORS[k % len(SPLIT_COLORS)], label=split, zorder=3)
    lim = [min(min(a for _, a, _ in pts), min(b for _, _, b in pts)), max(max(a for _, a, _ in pts),
                                                                         max(b for _, _, b in pts))]
    pad = 0.05 * (lim[1] - lim[0] or 1.0)
    ax.plot([lim[0] - pad, lim[1] + pad], [lim[0] - pad, lim[1] + pad], color=TEXT_2, lw=0.8, ls=(0, (3, 3)))
    ax.axhline(0, color=GRID, lw=1)
    ax.axvline(0, color=GRID, lw=1)
    ax.set_xlabel("Delta_U = loss(theta_U) - loss(oracle)", color=TEXT_2)
    ax.set_ylabel("Delta_A = loss(g(psi)) - loss(oracle)", color=TEXT_2)
    ax.set_title("Per-map gaps to the oracle (below the diagonal: amortized start better)", color=TEXT, fontsize=9)
    _style(ax)
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def cmd_report(args) -> Path:
    ft_rows = finetune_rows(args.finetune)
    if not ft_rows:
        raise SystemExit("no fine-tuning rows in the given folders")
    oracle, oracle_budget = {}, None
    for folder in args.oracle or []:
        for rec in _map_records(Path(folder)):
            oracle[(rec["split"], rec["map_id"])] = rec
            oracle_budget = rec.get("budget_per_start", oracle_budget)
    offline = None
    if args.solves:
        offline = int(sum(r["rollouts"] for f in args.solves for r in _map_records(Path(f))))
    rep = build_report(ft_rows, oracle, offline, args.target)
    config = {k: (str(v) if isinstance(v, Path) else [str(x) for x in v] if isinstance(v, list) else v)
              for k, v in vars(args).items() if k != "func"}
    out_dir = make_run_dir("optimizer_phase3/report", config, args.results_root, args.tag)
    _write(out_dir / "report.json", rep)
    per_map = [p for e in rep["splits"].values() for p in e["per_map"]]
    if per_map:
        fields = list(dict.fromkeys(k for p in per_map for k in p))
        with open(out_dir / "maps.csv", "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            writer.writerows(per_map)
    fields = [k for k in ft_rows[0] if k != "theta"]
    with open(out_dir / "rows.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(ft_rows)
    md = report_markdown(rep, oracle_budget)
    (out_dir / "summary.md").write_text(md)
    plot_anytime(rep, out_dir / "anytime.png")
    plot_gaps(rep, out_dir / "gaps.png")
    print(md)
    print(f"results: {out_dir}")
    return out_dir


# --------------------------------------------------------------------------- #
def _parse(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("solve", help="per-map solves theta*_m on the training maps")
    p.add_argument("--theta-u", required=True, help="run_adaptive folder of theta_U, a file holding its path "
                                                     "(phase2.sh's theta_U.txt), or 'hand'")
    p.add_argument("--split", default="exp3_train")
    p.add_argument("--mu", type=float, default=0.01, help="proximal weight mu")
    p.add_argument("--budget", type=int, default=3200, help="rollouts per map (B_map)")
    p.add_argument("--sigma0", type=float, default=0.2)
    p.add_argument("--popsize", type=int, help="CMA-ES population (default 13 for 25-D)")
    p.add_argument("--p", type=float, default=1.0, help="informed fraction of every Exp3 step (fit, finetune and "
                                                        "oracle take it from the solves); theta_U trained at this p")
    _maps_args(p)
    _common(p)
    p.set_defaults(func=cmd_solve)

    p = sub.add_parser("fit", help="the amortized model g(psi); lambda_W (and mu) chosen on validation maps")
    p.add_argument("--solves", type=Path, nargs="+", required=True, help="solve folders (one per mu)")
    p.add_argument("--val-split", default="exp3_val")
    p.add_argument("--lambdas", default="0.1,1,10,100", help="lambda_W values")
    p.add_argument("--intercept", action="store_true", help="also fit the mean residual (not in the doc's form)")
    p.add_argument("--maps", help="validation map ids (default: all)")
    p.add_argument("--n-maps", type=int)
    _common(p)
    p.set_defaults(func=cmd_fit)

    p = sub.add_parser("finetune", help="U-0, A-0, FT-cold, FT-U, FT-A on a split's maps")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--split", default="exp3_test_interp")
    p.add_argument("--methods", default=",".join(METHODS))
    p.add_argument("--budgets", default="0,200,800,3200", help="rollout budgets")
    p.add_argument("--sigma0", type=float, default=0.2)
    p.add_argument("--ft-mu", type=float, default=0.0, help="proximal weight towards the start while fine-tuning")
    p.add_argument("--popsize", type=int)
    _maps_args(p)
    _common(p)
    p.set_defaults(func=cmd_finetune)

    p = sub.add_parser("oracle", help="the per-map oracle: mu = 0, three starts")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--split", default="exp3_test_interp")
    p.add_argument("--budget", type=int, default=6400, help="rollouts per start")
    p.add_argument("--sigma0", type=float, default=0.2)
    p.add_argument("--popsize", type=int)
    _maps_args(p)
    _common(p)
    p.set_defaults(func=cmd_oracle)

    p = sub.add_parser("select", help="the fine-tuning sigma0 with the lowest median validation task loss")
    p.add_argument("--finetune", type=Path, nargs="+", required=True, help="validation fine-tuning folders")
    p.add_argument("--methods", default="FT-U,FT-A")
    p.set_defaults(func=cmd_select)

    p = sub.add_parser("report", help="tables and figures from fine-tuning and oracle folders")
    p.add_argument("--finetune", type=Path, nargs="+", required=True)
    p.add_argument("--oracle", type=Path, nargs="*")
    p.add_argument("--solves", type=Path, nargs="*", help="solve folders, for the offline cost")
    p.add_argument("--target", type=float, default=1.1, help="target = this x the oracle's task loss")
    p.add_argument("--tag")
    p.add_argument("--results-root", type=Path, default=RESULTS_ROOT)
    p.set_defaults(func=cmd_report)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None):
    args = _parse(argv)
    return args.func(args)


if __name__ == "__main__":
    main()
