"""Load the results of phase1.sh / phase2.sh / phase3.sh and partially_informed.sh, and evaluate their rules.

Every invocation of a phase script leaves results/experiments/<tag>/ with the
run folders it made (runs.txt) and its selections (b_F_star.txt, theta_U.txt,
model.txt, ...). This module turns one tag per phase into:

  Phase1   every Exp1 run with its history, grouped by method (ablations apart), and
           the best run of each method by validation success-and-collision-free
           (ties: lower validation task loss)
  Phase2   every Exp2 run grouped by cell (Time-25 and H3 apart), the best start of
           each group, theta_U and the warm start b_F*
  Phase3   the Exp3 model, the fine-tuning and oracle records per test map, and the
           per-map solves, all with their search traces
  PIRuns   one partially_informed.sh invocation (results/partially_informed/<tag>/): the
           fixed rules at p grouped by mask, the FI controls, the adaptive runs at p, the
           selections (b_F*, theta_U^PI, the FI transfer baseline) and Exp3 at p
  Rule     one controller parameter vector with its display name and colour, ready to
           evaluate on a test split at an informed fraction p or to simulate one episode
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import yaml

from optimizer.eval import feature_centering, load_run, run_label, training_clock
from swarm.config import load_frozen
from swarm.controllers import MASKS, ControllerSpec
from swarm.datasets import get_split
from swarm.metrics import evaluate, summarize, timeline
from swarm.model import SimSpec, episodes_from_batch, take
from swarm.rollout import simulate

# Categorical slots of the reference palette, in their fixed order (dataviz skill).
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
BASELINE, REFERENCE = "#8c8c8c", "#404040"      # baselines and references recede in grays

PHASE1_STYLE = {          # hue per method; the ablations are dashed in their method's hue
    "cmaes": ("CMA-ES", BLUE, "-"), "bo": ("BO", ORANGE, "-"), "diffevo": ("Diffusion Evolution", AQUA, "-"),
    "random": ("Random search", BASELINE, "-"),
    "cmaes_no_alignment_cohesion": ("CMA-ES, Fixed-3 ablation", BLUE, "--"),
    "cmaes_no_alignment": ("CMA-ES, no alignment", BLUE, ":"), "cmaes_no_cohesion": ("CMA-ES, no cohesion", BLUE, "-."),
}
SCHEDULE_COLORS = {"hard": BLUE, "fixed_soft": ORANGE, "continuation": AQUA, "horizon": YELLOW}
SCHEDULE_NAMES = {"hard": "hard", "fixed_soft": "fixed soft", "continuation": "continuation", "horizon": "horizon"}
METHOD_NAMES = {"cmaes": "CMA-ES", "lbfgsb": "L-BFGS-B"}
PI_MASK_STYLE = {         # Exp1-PI: hue = mask; the FI controls are dashed in their mask's hue
    "full": ("Fixed-5", BLUE), "no_alignment": ("Fixed-4, no alignment", ORANGE),
    "no_cohesion": ("Fixed-4, no cohesion", AQUA), "no_alignment_cohesion": ("Fixed-3", YELLOW),
}
PHASE3_STYLE = {          # hue = start point; dashed = zero-shot, solid = fine-tuned
    "U-0": ("U-0: theta_U", ORANGE, "--"), "A-0": ("A-0: g(psi)", BLUE, "--"),
    "FT-cold": ("FT-cold", AQUA, "-"), "FT-U": ("FT-U", ORANGE, "-"), "FT-A": ("FT-A", BLUE, "-"),
    "oracle": ("oracle", REFERENCE, ":"),
}


@dataclasses.dataclass
class Rule:
    key: str
    name: str
    controller: ControllerSpec
    theta: np.ndarray
    color: str
    ls: str = "-"
    run: str | None = None
    note: str = ""
    train_p: float = 1.0
    clock: int | None = None
    gamma_missing: float = 0.0     # goal distance of uninformed agents (FI adaptive rules tested at p < 1)

    @property
    def mu_z(self):
        mu = feature_centering(self.controller, self.train_p)
        return None if mu is None else jnp.asarray(mu)


def hand_tuned_rule() -> Rule:
    return Rule("hand_tuned", "hand-tuned", ControllerSpec("fixed"), np.asarray(load_frozen()["b_hand"]),
                REFERENCE, "--", note="configs/frozen.yaml")


# --------------------------------------------------------------------------- #
# Finding the invocations
# --------------------------------------------------------------------------- #
def experiment_dir(results_root: Path, tag: str) -> Path:
    d = Path(results_root) / "experiments" / tag
    if not d.is_dir():
        raise SystemExit(f"no results/experiments/{tag}: run the phase script with --tag {tag} first")
    return d


def newest_tag(results_root: Path, prefix: str, marker: str) -> str | None:
    """The newest results/experiments/<prefix>* folder holding `marker` (default tags carry a timestamp)."""
    base = Path(results_root) / "experiments"
    found = sorted(d.name for d in base.glob(f"{prefix}*") if (d / marker).exists()) if base.is_dir() else []
    return found[-1] if found else None


def _run_dirs(exp_dir: Path) -> list[Path]:
    path = exp_dir / "runs.txt"
    if not path.exists():
        return []
    return [Path(p) for p in dict.fromkeys(path.read_text().split()) if (Path(p) / "result.json").exists()]


def _score(validation: dict | None, f_best: float) -> tuple[float, float]:
    """Sort key: higher validation success-and-collision-free first, then lower task loss."""
    if validation:
        return -validation["success_and_collision_free"], validation["task_loss"]
    return 0.0, f_best


def _load(d: Path) -> dict:
    config, result, controller, theta = load_run(d)
    val_path = d / "validation.json"
    validation = None
    if val_path.exists():
        report = json.loads(val_path.read_text())
        validation = report.get("selected") or report.get("optimized")
    with np.load(d / "history.npz") as h:
        history = {k: h[k] for k in h.files}
    return {"dir": d, "config": config, "result": result, "controller": controller, "theta": theta,
            "history": history, "validation": validation, "seed": result["seed"], "start": config.get("start"),
            "train_p": float(config.get("p") or 1.0)}


def _best(runs: list[dict]) -> dict:
    return min(runs, key=lambda r: _score(r["validation"], r["result"]["f_best"]))


# --------------------------------------------------------------------------- #
# Phase 1
# --------------------------------------------------------------------------- #
@dataclasses.dataclass
class Phase1:
    tag: str
    groups: dict[str, list[dict]]          # method key -> runs (seeds)

    @property
    def best(self) -> dict[str, dict]:
        return {k: _best(v) for k, v in self.groups.items()}

    def rules(self) -> list[Rule]:
        out = []
        for key, run in self.best.items():
            name, color, ls = PHASE1_STYLE.get(key, (key, BASELINE, "-"))
            out.append(Rule(key, name, run["controller"], run["theta"], color, ls, str(run["dir"]),
                            f"best of {len(self.groups[key])} seed(s) by validation, seed {run['seed']}"))
        return out


def load_phase1(results_root: Path, tag: str) -> Phase1:
    runs = [_load(d) for d in _run_dirs(experiment_dir(results_root, tag))]
    runs = [r for r in runs if r["train_p"] >= 1]
    if not runs:
        raise SystemExit(f"{tag}: no finished phase-1 runs in runs.txt")
    groups = {}
    for r in runs:
        groups.setdefault(run_label(r["dir"], r["result"]), []).append(r)
    order = [k for k in PHASE1_STYLE if k in groups] + [k for k in groups if k not in PHASE1_STYLE]
    return Phase1(tag, {k: groups[k] for k in order})


# --------------------------------------------------------------------------- #
# Phase 2
# --------------------------------------------------------------------------- #
def cell_style(key: str) -> tuple[str, str, str]:
    """(display name, colour, line style) of an Exp2 group key: <method>_<schedule>[_time | _h3]."""
    base, kind = key, "matrix"
    for suffix in ("_time", "_h3"):
        if key.endswith(suffix):
            base, kind = key[: -len(suffix)], suffix[1:]
    method, _, schedule = base.partition("_")
    label = f"{METHOD_NAMES.get(method, method)}, {SCHEDULE_NAMES.get(schedule, schedule)}"
    ls = "--" if method == "lbfgsb" else "-"
    if kind == "time":
        return f"Time-25 ({label})", VIOLET, ls
    if kind == "h3":
        return f"H3 single map ({label})", MAGENTA, ls
    return label, SCHEDULE_COLORS.get(schedule, BASELINE), ls


@dataclasses.dataclass
class Phase2:
    tag: str
    groups: dict[str, list[dict]]          # cell key -> runs (start points)
    theta_u_dir: Path | None
    b_f_star: np.ndarray | None

    @property
    def best(self) -> dict[str, dict]:
        return {k: _best(v) for k, v in self.groups.items()}

    def rules(self, sim=None, cfg=None, data_dir=None) -> list[Rule]:
        out = []
        for key, run in self.best.items():
            name, color, ls = cell_style(key)
            clock = None
            if run["controller"].kind == "time" and sim is not None:
                clock = training_clock(run["controller"], run["config"], sim, cfg, data_dir)
            u = " = theta_U" if self.theta_u_dir and Path(run["dir"]) == self.theta_u_dir else ""
            out.append(Rule(key, name + u, run["controller"], run["theta"], color, ls, str(run["dir"]),
                            f"best of {len(self.groups[key])} start(s) by validation, start {run['start']}",
                            run["train_p"], clock))
        return out

    def fixed_rule(self) -> Rule | None:
        if self.b_f_star is None:
            return None
        return Rule("b_F*", "Fixed-5 b_F* (Exp1)", ControllerSpec("fixed"), self.b_f_star, BASELINE, "-",
                    note="the warm start of the Exp2 runs")


def load_phase2(results_root: Path, tag: str) -> Phase2:
    exp_dir = experiment_dir(results_root, tag)
    runs = [_load(d) for d in _run_dirs(exp_dir)]
    runs = [r for r in runs if r["train_p"] >= 1]
    if not runs:
        raise SystemExit(f"{tag}: no finished phase-2 runs in runs.txt")
    groups = {}
    for r in runs:
        cell = r["dir"].parent.name
        key = f"{cell}_h3" if r["dir"].name.endswith("_h3") else cell
        groups.setdefault(key, []).append(r)
    order = sorted(groups, key=lambda k: (k.endswith("_time") or k.endswith("_h3"), k.endswith("_h3"),
                                          not k.startswith("cmaes"), k))
    theta_u = exp_dir / "theta_U.txt"
    theta_u_dir = Path(theta_u.read_text().strip()) if theta_u.exists() else None
    start1 = next((r for r in runs if r["start"] == 1), runs[0])
    b = start1["result"]["info"].get("start", {}).get("b_fixed")
    return Phase2(tag, {k: groups[k] for k in order}, theta_u_dir, None if b is None else np.asarray(b))


# --------------------------------------------------------------------------- #
# Phase 3
# --------------------------------------------------------------------------- #
@dataclasses.dataclass
class Phase3:
    tag: str
    model: dict
    finetune: dict[str, list[dict]]        # split -> map records (rows, traces)
    oracle: dict[str, dict[int, dict]]     # split -> map id -> oracle record
    solves: list[dict]                     # per-map solve records of the selected model
    p: float = 1.0                         # the informed fraction of every step (the model's)

    def map_rules(self, split: str, map_id: int) -> list[Rule]:
        """The rules shown for one test map: zero-shot, fine-tuned at the largest budget, oracle."""
        rec = next(r for r in self.finetune[split] if r["map_id"] == map_id)
        top = max(r["budget"] for r in rec["rows"])
        out = []
        for method in ("U-0", "A-0", "FT-cold", "FT-U", "FT-A"):
            rows = [r for r in rec["rows"] if r["method"] == method and r["budget"] == (0 if method.endswith("-0")
                                                                                       else top)]
            if rows:
                name, color, ls = PHASE3_STYLE[method]
                label = name if method.endswith("-0") else f"{name} @ {top}"
                out.append(Rule(method, label, ControllerSpec("adaptive"), np.asarray(rows[0]["theta"]), color, ls,
                                train_p=self.p))
        orc = self.oracle.get(split, {}).get(map_id)
        if orc is not None:
            out.append(Rule("oracle", f"oracle ({orc['best_start']} start)", ControllerSpec("adaptive"),
                            np.asarray(orc["theta"]), REFERENCE, ":", train_p=self.p))
        return out


def _records(folder: Path) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted((Path(folder) / "maps").glob("map_*.json"))]


def load_phase3(results_root: Path, tag: str) -> Phase3:
    exp_dir = experiment_dir(results_root, tag)
    if not (exp_dir / "model.txt").exists():
        raise SystemExit(f"{tag}: no model.txt; run phase3.sh's fit stage first")
    model = json.loads((Path((exp_dir / "model.txt").read_text().strip()) / "model.json").read_text())
    finetune, oracle = {}, {}
    for f in sorted(exp_dir.glob("finetune_*.txt")):
        split = f.stem[len("finetune_"):]
        finetune[split] = _records(Path(f.read_text().strip()))
    for f in sorted(exp_dir.glob("oracle_*.txt")):
        oracle[f.stem[len("oracle_"):]] = {r["map_id"]: r for r in _records(Path(f.read_text().strip()))}
    solves = _records(Path(model["solves"])) if Path(model["solves"]).is_dir() else []
    if not finetune:
        raise SystemExit(f"{tag}: no fine-tuning results; run phase3.sh's finetune stage first")
    return Phase3(tag, model, finetune, oracle, solves, float(model.get("p", 1.0)))


# --------------------------------------------------------------------------- #
# A partially informed invocation (partially_informed.sh)
# --------------------------------------------------------------------------- #
MASK_NAMES = {v: k for k, v in MASKS.items()}


def pi_style(key: str) -> tuple[str, str, str]:
    """(name, colour, line style) of an Exp1-PI group key: pi_<mask> (trained at p) or fi_<mask> (FI control)."""
    kind, _, mask = key.partition("_")
    name, color = PI_MASK_STYLE.get(mask, (mask, BASELINE))
    return (f"PI {name}", color, "-") if kind == "pi" else (f"FI {name} (control)", color, "--")


@dataclasses.dataclass
class PIRuns:
    tag: str
    root: Path                             # results/partially_informed/<tag>
    p: float
    phase1: Phase1 | None                  # fixed rules trained at p, keys pi_<mask>
    controls: Phase1 | None                # the same masks trained at p = 1, keys fi_<mask>
    phase2: Phase2 | None                  # adaptive runs at p by cell; theta_u_dir = theta_U^PI
    phase3: Phase3 | None                  # Exp3 at p
    b_f_star_dir: Path | None              # the PI Fixed-5 warm start
    fi_adaptive_dir: Path | None           # the FI adaptive transfer baseline of the test stage


def pi_root(results_root: Path, tag: str) -> Path:
    root = Path(results_root) / "partially_informed" / tag
    if not root.is_dir():
        raise SystemExit(f"no results/partially_informed/{tag}: run partially_informed.sh --tag {tag} first")
    return root


def newest_pi_tag(results_root: Path) -> str | None:
    """The partially_informed.sh invocation with the newest training runs (its folder holds optimizer*/)."""
    base = Path(results_root) / "partially_informed"
    found = [d for d in base.iterdir() if d.is_dir() and any(d.glob("optimizer*"))] if base.is_dir() else []
    return max(found, key=lambda d: d.stat().st_mtime).name if found else None


def _pi_runs(results_root: Path, root: Path, sub_dir: str, pattern: str) -> list[Path]:
    """Finished run folders of the tag: its own folder first, then the shared one (tags made before the layout)."""
    out = []
    for base in (root, Path(results_root)):
        out += sorted(d for d in (base / sub_dir).glob(pattern) if (d / "result.json").exists())
    return list(dict.fromkeys(out))


def _read_path(path: Path) -> Path | None:
    return Path(path.read_text().strip()) if path.exists() and path.read_text().strip() else None


def _fi_baseline_from_sweep(results_root: Path, tag: str) -> Path | None:
    """The FI adaptive run of the newest test sweep of the tag (tags made before fi_adaptive.txt)."""
    for d in sorted((Path(results_root) / "partially_informed").glob(f"*_{tag}"), reverse=True):
        if not (d / "config.yaml").exists():
            continue
        for run in read_yaml(d / "config.yaml").get("runs", []):
            run = Path(run)
            if (run / "config.yaml").exists() and (run / "history.npz").exists():
                config = read_yaml(run / "config.yaml")
                if float(config.get("p") or 1.0) >= 1 and run.parent.parent.name == "optimizer_phase2":
                    return run
    return None


def load_pi(results_root: Path, tag: str) -> PIRuns:
    """Every run and selection of one partially_informed.sh invocation, found by the script's own layout.

    Invocations made before the per-tag folder kept their runs in the shared folders; they are found too.
    """
    root = Path(results_root) / "partially_informed" / tag

    def fixed_groups(stage: str) -> dict[str, list[dict]]:
        groups = {}
        for d in _pi_runs(results_root, root, "optimizer/cmaes", f"*_{tag}_{stage}_*"):
            r = _load(d)
            mask = MASK_NAMES.get(tuple(r["controller"].mask), "masked")
            groups.setdefault(f"{stage}_{mask}", []).append(r)
        order = [f"{stage}_{m}" for m in PI_MASK_STYLE if f"{stage}_{m}" in groups]
        return {k: groups[k] for k in order + [k for k in groups if k not in order]}

    pi_groups, fi_groups = fixed_groups("pi"), fixed_groups("fi")
    adaptive = [_load(d) for d in _pi_runs(results_root, root, "optimizer_phase2", f"*/*_{tag}_adaptive")]
    if not (pi_groups or adaptive):
        if not root.is_dir():
            raise SystemExit(f"no results/partially_informed/{tag}: run partially_informed.sh --tag {tag} first")
        raise SystemExit(f"{tag}: no finished runs of partially_informed.sh in {root}")
    ps = [r["train_p"] for runs in pi_groups.values() for r in runs] + [r["train_p"] for r in adaptive]
    p = float(ps[0])

    b_dir = _read_path(root / "b_F_star.txt")
    if b_dir is None and pi_groups.get("pi_full"):
        b_dir = Path(_best(pi_groups["pi_full"])["dir"])
    phase2 = None
    if adaptive:
        cells = {}
        for r in adaptive:
            cells.setdefault(r["dir"].parent.name, []).append(r)
        theta_u = _read_path(root / "theta_U.txt") or Path(_best(adaptive)["dir"])
        b = None
        if b_dir is not None and (b_dir / "result.json").exists():
            b = load_run(b_dir)[3]
        phase2 = Phase2(tag, cells, theta_u, b)
    exp3_dir = root / "experiments" / f"{tag}_exp3"
    phase3 = load_phase3(root, f"{tag}_exp3") if (exp3_dir / "model.txt").exists() and any(
        exp3_dir.glob("finetune_*.txt")) else None
    fi_dir = _read_path(root / "fi_adaptive.txt") or _fi_baseline_from_sweep(results_root, tag)
    return PIRuns(tag, root, p, Phase1(tag, pi_groups) if pi_groups else None,
                  Phase1(tag, fi_groups) if fi_groups else None, phase2, phase3, b_dir, fi_dir)


# --------------------------------------------------------------------------- #
# Evaluation and simulation
# --------------------------------------------------------------------------- #
@dataclasses.dataclass
class SplitData:
    name: str
    batch: object
    meta: dict
    scenarios: list[str]
    horizon: int
    p: float = 1.0                 # informed fraction of the episodes (nested informed sets)

    @property
    def episodes(self):
        return episodes_from_batch(self.batch, p=self.p)


def load_split(name: str, sim, cfg, data_dir, horizon: int | None = None, p: float = 1.0,
               horizon_factor: int = 1) -> SplitData:
    """A test split with its scenario names, at informed fraction p.

    `horizon` overrides its T (quick looks only); horizon_factor 2 tests at 2T (Exp2-PI's long check).
    """
    batch, meta = get_split(name, sim, cfg, Path(data_dir))
    return SplitData(name, batch, meta, [meta["map_scenarios"][int(i)] for i in batch.map_index],
                     int(horizon or meta["horizon"]) * int(horizon_factor), float(p))


def _spec(rule: Rule, sim, horizon: int) -> SimSpec:
    return SimSpec(sim, rule.controller, hard=True, horizon=horizon, clock_horizon=rule.clock,
                   gamma_missing=rule.gamma_missing)


def evaluate_rule(rule: Rule, split: SplitData, sim) -> dict:
    """Overall metrics and per-episode task loss / success-and-collision-free of a rule on a split (at its p)."""
    spec = _spec(rule, sim, split.horizon)
    m = evaluate(jnp.asarray(rule.theta), split.episodes, spec, 0.0, rule.mu_z)
    a = lambda v: np.asarray(v, dtype=np.float64)
    return {"overall": summarize(m, spec), "task_loss": a(m.loss.total).tolist(),
            "success_and_collision_free": (a(m.success) * a(m.collision_free)).tolist(),
            "arrival": a(m.arrival).tolist()}


def timeline_rule(rule: Rule, split: SplitData, sim, indices=None) -> dict:
    """Curves over simulation time t = 0..T (seconds in "t"), averaged over the split's episodes (or `indices`).

    loss: mean task loss of the episode cut after t steps; success: fraction of episodes whose arrival
    fraction is at least the success threshold at t; collision_free: fraction without any contact up to t;
    arrival: mean arrival fraction.
    """
    eps = split.episodes if indices is None else take(split.episodes, np.asarray(indices, dtype=np.int64))
    tl = timeline(jnp.asarray(rule.theta), eps, _spec(rule, sim, split.horizon), 0.0, rule.mu_z)
    arrival = np.asarray(tl.arrival, dtype=np.float64)
    return {"t": np.arange(arrival.shape[1]) * sim.simulation.dt, "loss": np.asarray(tl.loss).mean(axis=0),
            "success": (arrival >= sim.evaluation.success_threshold).mean(axis=0),
            "collision_free": np.asarray(tl.collision_free, dtype=np.float64).mean(axis=0),
            "arrival": arrival.mean(axis=0), "episodes": int(arrival.shape[0])}


def simulate_rule(rule: Rule, ep, sim, horizon: int):
    return simulate(jnp.asarray(rule.theta), ep, _spec(rule, sim, horizon), 0.0, rule.mu_z)


def episode(split: SplitData, index: int):
    return take(split.episodes, index)


def pick_episodes(split: SplitData, losses: np.ndarray | None, per_scenario: int = 1, pick: str = "first") -> list[int]:
    """Episode indices to show: per scenario type, the first, the hardest or the median one.

    losses (rules x episodes) ranks episodes by their mean task loss over the rules shown.
    """
    chosen = []
    for scenario in dict.fromkeys(split.scenarios):
        idx = [i for i, s in enumerate(split.scenarios) if s == scenario]
        if pick != "first" and losses is not None:
            ranked = [idx[k] for k in np.argsort(np.mean(np.asarray(losses)[:, idx], axis=0))]   # easiest first
            if pick == "hardest":
                idx = ranked[::-1]
            elif pick == "median":
                mid = len(ranked) // 2
                idx = sorted(ranked, key=lambda i: abs(ranked.index(i) - mid))
        chosen += idx[:per_scenario]
    return chosen


def read_yaml(path: Path) -> dict:
    return yaml.safe_load(Path(path).read_text()) or {}
