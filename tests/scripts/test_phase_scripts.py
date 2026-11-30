"""phase1.sh and phase2.sh end to end on tiny splits, and the per-method summary of optimizer.compare."""

import json
import os
import subprocess

import numpy as np
import pytest
import yaml

from optimizer import compare
from swarm.config import PROJECT_ROOT
from swarm.datasets import build_split, parse_data_config, save_split

T = 30


@pytest.fixture(scope="module")
def tiny(tmp_path_factory, sim, data_cfg):
    """Training, single-bottleneck and test splits (8 agents) and the environment for the scripts."""
    root = tmp_path_factory.mktemp("scripts")
    raw = dict(data_cfg.raw)
    raw["splits"] = {"e2e_train": {"mixture": "train_id", "n_maps": 4, "episodes_per_map": 1, "n_agents": 8},
                     "e2e_single": {"mixture": "bottleneck_only", "n_maps": 1, "episodes_per_map": 4, "n_agents": 8},
                     "e2e_test": {"mixture": "train_id", "n_maps": 4, "episodes_per_map": 1, "n_agents": 8}}
    (root / "data.yaml").write_text(yaml.safe_dump(raw))
    cfg = parse_data_config(raw)
    for name in raw["splits"]:
        batch, meta = build_split(cfg.split(name), sim, cfg)
        save_split(batch, meta, root / "data")
    env = os.environ | {"DATA_DIR": str(root / "data"), "DATA_CONFIG": str(root / "data.yaml"),
                        "RESULTS_ROOT": str(root / "results"), "HORIZON": str(T), "SPLIT": "e2e_train",
                        "VALIDATE": "e2e_train", "TEST_SPLITS": "e2e_test"}
    return root / "results", env


def _run(script, env, *args, **extra):
    done = subprocess.run([str(PROJECT_ROOT / script), *args], env=env | extra, capture_output=True, text=True,
                          timeout=900)
    return done


@pytest.fixture(scope="module")
def exp1(tiny):
    results, env = tiny
    done = _run("phase1.sh", env, "--tag", "t1", METHODS="random cmaes", SEEDS="0 1", EVALS="8")
    assert done.returncode == 0, done.stderr[-3000:]
    return results


def test_phase1_script(exp1):
    results = exp1
    runs = (results / "experiments" / "t1" / "runs.txt").read_text().split()
    names = sorted(p.split("/")[-2] + "/" + p.split("/")[-1].split("_", 1)[1] for p in runs)
    assert names == ["cmaes/seed0_t1", "cmaes/seed0_t1_no_alignment_cohesion", "cmaes/seed1_t1",
                     "cmaes/seed1_t1_no_alignment_cohesion", "random/seed0_t1", "random/seed1_t1"]
    full = [p for p in runs if not p.endswith("_no_alignment_cohesion")]

    def score(d):
        v = json.load(open(f"{d}/validation.json"))["optimized"]
        return -v["success_and_collision_free"], v["task_loss"]
    best = (results / "experiments" / "t1" / "b_F_star.txt").read_text().strip()
    assert best == min(full, key=score)                                     # chosen on validation, full mask only

    compare_dir = next((results / "optimizer" / "compare").glob("*_t1_e2e_test"))
    data = json.loads((compare_dir / "comparison.json").read_text())
    groups = {g["group"]: g for g in data["groups"]}
    assert set(groups) == {"random", "cmaes", "cmaes_no_alignment_cohesion"}
    assert all(g["runs"] == 2 for g in groups.values())
    rows = [r for r in data["rows"] if r["method"].startswith("cmaes [")]
    assert len(rows) == 2 and all(len(r["weights"]) == 5 for r in rows)
    vals = [r["task_loss"] for r in data["rows"] if r["method"].startswith("random [")]
    assert groups["random"]["task_loss_mean"] == pytest.approx(np.mean(vals))
    assert groups["random"]["task_loss_sd"] == pytest.approx(np.std(vals, ddof=1))
    md = (compare_dir / "comparison.md").read_text()
    assert "Mean ± standard deviation" in md and "Weights (sep ali coh goal obs)" in md
    summary = (results / "experiments" / "t1" / "summary.md").read_text()
    assert "b_F*" in summary and str(compare_dir) in summary


def test_phase2_script(exp1, tiny):
    results, env = tiny
    done = _run("phase2.sh", env, "--exp1-tag", "t1", "--tag", "t2", CELLS="cmaes:hard lbfgsb:hard",
                STARTS="1 2", EVALS="13", H3_SPLIT="e2e_single")
    assert done.returncode == 0, done.stderr[-3000:]
    out = results / "experiments" / "t2"
    runs = out.joinpath("runs.txt").read_text().split()
    assert len(runs) == 8                                                   # 2 cells x 2 starts, Time-25 x 2, H3 x 2
    protocol = out.joinpath("protocol.txt").read_text().strip()
    assert protocol in ("cmaes:hard", "lbfgsb:hard")
    cell = protocol.replace(":", "_")
    b_f = (results / "experiments" / "t1" / "b_F_star.txt").read_text().strip()
    for d in runs:
        r = json.load(open(f"{d}/result.json"))
        assert r["info"]["start"]["init"] == f"phase-1 run {b_f}"           # every run warm-starts from b_F*
        stage = d.rsplit("_", 1)[1]
        config = yaml.safe_load(open(f"{d}/config.yaml"))
        assert config["start"] == config["seed"]
        if stage == "time":
            assert d.split("/")[-2] == f"{cell}_time" and config["controller"] == "time"
        if stage == "h3":
            assert d.split("/")[-2] == cell and config["split"] == "e2e_single"
    theta_u = out.joinpath("theta_U.txt").read_text().strip()
    assert theta_u in runs and theta_u.endswith("_matrix")

    compare_dir = next((results / "optimizer" / "compare").glob("*_t2_e2e_test"))
    data = json.loads((compare_dir / "comparison.json").read_text())
    groups = {g["group"] for g in data["groups"]}
    assert f"{cell} (e2e_single)" in groups and f"{cell}_time" in groups and len(groups) == 4
    warm = next(r for r in data["rows"] if r["method"] == "warm_start")
    assert warm["context_norm"] == 0.0

    bad = _run("phase2.sh", env, "--exp1-tag", "missing")
    assert bad.returncode == 2 and "b_F_star.txt" in bad.stderr


def test_script_options(tiny):
    _, env = tiny
    for script in ("phase1.sh", "phase2.sh"):
        assert _run(script, env, "--help").returncode == 0
        bad = _run(script, env, "--nope")
        assert bad.returncode == 2 and "unknown option" in bad.stderr


def test_group_rows():
    entries = [{"cell": "a", "config": {"split": "s1"}}, {"cell": "a", "config": {"split": "s1"}},
               {"cell": "a", "config": {"split": "s2"}}, {"cell": "b", "config": {"split": "s1"}}]
    rows = [{"success_rate": 0.5, "evals_to_hand_tuned": 3}, {"success_rate": 0.7, "evals_to_hand_tuned": None},
            {"success_rate": 0.1}, {"success_rate": 0.2}]
    groups = {g["group"]: g for g in compare.group_rows(entries, rows)}
    assert set(groups) == {"a (s1)", "a (s2)", "b"}                        # a cell split by training split
    assert groups["a (s1)"]["runs"] == 2 and groups["a (s1)"]["beat_hand_tuned"] == "1/2"
    assert groups["a (s1)"]["success_rate_mean"] == pytest.approx(0.6)
    assert groups["a (s1)"]["success_rate_sd"] == pytest.approx(np.std([0.5, 0.7], ddof=1))
    assert groups["b"]["success_rate_sd"] == 0.0
    assert compare.group_rows(entries[:1], rows[:1]) == []                 # nothing repeated: no summary
