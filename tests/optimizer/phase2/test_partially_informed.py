"""Partially informed (Exp2-PI) support: centering, gamma, warm starts, the test sweep and the script."""

import csv
import json
import os
import subprocess
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest
import yaml

from experiments import pi_evaluate
from optimizer import compare, run_adaptive
from optimizer import eval as opt_eval
from optimizer import run as phase1_run
from swarm.config import PROJECT_ROOT, load_frozen, load_sim_params
from swarm.controllers import ControllerSpec
from swarm.datasets import build_split, get_split, parse_data_config, save_split
from swarm.metrics import evaluate, summarize
from swarm.model import SimSpec, episodes_from_batch

T = 30
P = 0.25                      # 8 agents -> 2 informed


def _data_args(data):
    data_dir, cfg_path, _ = data
    return ["--split", "tiny_p2", "--validate", "tiny_p2", "--data-dir", str(data_dir), "--data-config",
            str(cfg_path), "--horizon", str(T)]


@pytest.fixture(scope="module")
def pi_runs(phase2_data, tmp_path_factory):
    """A PI and an FI adaptive run (start 2, so A != 0) and a PI Fixed-5 run."""
    root = tmp_path_factory.mktemp("pi_results")
    common = _data_args(phase2_data) + ["--results-root", str(root)]
    adaptive = common + ["--no-time-limit", "--evals", "13", "--start", "2", "--seed", "2"]
    return root, {
        "pi_adaptive": run_adaptive.main(adaptive + ["--p", str(P), "--tag", "pi", "--init", "hand"]),
        "fi_adaptive": run_adaptive.main(adaptive + ["--tag", "fi", "--init", "hand"]),
        "pi_fixed": phase1_run.main(common + ["--evals", "8", "--p", str(P), "--tag", "pi"]),
    }


def _direct(run_dir, data, p, mu_key, gamma=0.0):
    """Metrics of a run's selected rule at informed fraction p, centering mu_key (None: no centering)."""
    _, _, cfg = data
    _, _, controller, theta = opt_eval.load_run(run_dir)
    sim = load_sim_params()
    batch, _ = get_split("tiny_p2", sim, cfg, data[0])
    spec = SimSpec(sim, controller, hard=True, horizon=T, gamma_missing=gamma)
    mu = None if mu_key is None else jnp.asarray(load_frozen()[mu_key])
    return summarize(evaluate(jnp.asarray(theta), episodes_from_batch(batch, p=p), spec, 0.0, mu), spec)


# --------------------------------------------------------------------------- #
# optimizer.eval: frozen centering and the gamma missing value
# --------------------------------------------------------------------------- #
def test_eval_keeps_the_training_centering(pi_runs, phase2_data):
    root, made = pi_runs
    _, _, _, theta = opt_eval.load_run(made["pi_adaptive"])
    assert np.linalg.norm(theta[:20]) > 0.5                                     # A != 0: centering matters
    out = opt_eval.main(["--run", str(made["pi_adaptive"]), "--p", "1.0", "--no-animate"])
    summary = json.loads((out / "summary.json").read_text())
    assert summary["train_p"] == P and summary["p"] == 1.0
    got = summary["rules"]["cmaes_hard"]["splits"]["tiny_p2"]["overall"]["task_loss"]
    assert got == pytest.approx(_direct(made["pi_adaptive"], phase2_data, 1.0, "mu_z_pi")["task_loss"], rel=1e-9)
    assert got != pytest.approx(_direct(made["pi_adaptive"], phase2_data, 1.0, "mu_z_fi")["task_loss"], rel=1e-9)


def test_eval_gamma_missing(pi_runs, phase2_data):
    _, made = pi_runs
    out = opt_eval.main(["--run", str(made["fi_adaptive"]), "--p", str(P), "--gamma-missing", "1", "--no-animate"])
    summary = json.loads((out / "summary.json").read_text())
    assert summary["gamma_missing"] == 1.0 and summary["train_p"] == 1.0
    got = summary["rules"]["cmaes_hard"]["splits"]["tiny_p2"]["overall"]["task_loss"]
    assert got == pytest.approx(_direct(made["fi_adaptive"], phase2_data, P, "mu_z_fi", gamma=1.0)["task_loss"],
                                rel=1e-9)


# --------------------------------------------------------------------------- #
# run_adaptive --init auto: same p, Exp1 split preferred
# --------------------------------------------------------------------------- #
def _fake_phase1(root: Path, name: str, p: float, split: str, value: float, mask=(1, 1, 1, 1, 1)):
    d = root / "optimizer" / "cmaes" / name
    d.mkdir(parents=True)
    (d / "result.json").write_text(json.dumps({"info": {"mask": list(mask), "logits_all": [value] * 5}}))
    (d / "config.yaml").write_text(yaml.safe_dump({"p": p, "split": split}))


def test_auto_warm_start_matches_p(tmp_path):
    _fake_phase1(tmp_path, "20260101-000000_seed0", 1.0, "exp1_train", 1.0)
    _fake_phase1(tmp_path, "20260102-000000_seed0_fi", 1.0, "exp2_train", 2.0)              # newer FI control
    _fake_phase1(tmp_path, "20260103-000000_seed0_pi", 0.2, "pi_train", 3.0)
    _fake_phase1(tmp_path, "20260104-000000_seed0_pi_abl", 0.2, "pi_train", 4.0, mask=(1, 0, 1, 1, 1))
    assert run_adaptive.find_phase1_logits(tmp_path, 1.0)[0][0] == 1.0      # the Exp1 rule wins
    assert run_adaptive.find_phase1_logits(tmp_path, 0.2)[0][0] == 3.0      # full mask, same p
    assert run_adaptive.find_phase1_logits(tmp_path, 0.5) is None
    b, source = run_adaptive.initial_logits("auto", tmp_path, 0.5)
    assert "no phase-1 CMA-ES run with p = 0.5" in source and np.allclose(b, load_frozen()["b_hand"])
    with pytest.raises(SystemExit, match="p = 0.5"):
        run_adaptive.initial_logits("phase1", tmp_path, 0.5)
    other = tmp_path / "only_fi"
    _fake_phase1(other, "20260102-000000_seed0_fi", 1.0, "exp2_train", 2.0)
    assert run_adaptive.find_phase1_logits(other, 1.0)[0][0] == 2.0         # fallback: any FI full-mask run


# --------------------------------------------------------------------------- #
# optimizer.run --safety-weight
# --------------------------------------------------------------------------- #
def test_phase1_safety_weight(phase2_data, tmp_path, sim):
    common = _data_args(phase2_data) + ["--results-root", str(tmp_path), "--evals", "8", "--validate", "none"]
    plain = phase1_run.main(common + ["--tag", "plain"])
    safe = phase1_run.main(common + ["--safety-weight", "40", "--tag", "safe"])
    w = json.loads((safe / "result.json").read_text())["info"]["loss_weights"]
    assert w["collision"] == w["obstacle"] == w["boundary"] == 40.0 and w["goal"] == sim.loss.weights.goal
    out = compare.main(["--results-root", str(tmp_path), "--runs", str(plain), str(safe), "--no-reference"])
    assert "safety_weight" in json.loads((out / "comparison.json").read_text())["mismatched_settings"]


# --------------------------------------------------------------------------- #
# experiments.pi_evaluate
# --------------------------------------------------------------------------- #
def test_pi_evaluate_sweep(pi_runs, phase2_data):
    root, made = pi_runs
    out = pi_evaluate.main(["--runs", str(made["pi_fixed"]), str(made["pi_adaptive"]), str(made["fi_adaptive"]),
                            "--ps", f"1,{P}", "--splits", "tiny_p2", "--long-p-max", str(P), "--horizon", str(T),
                            "--hand-tuned", "--results-root", str(root), "--tag", "sweep"])
    with open(out / "results.csv") as fh:
        rows = list(csv.DictReader(fh))
    count = lambda rule: sum(r["rule"] == rule for r in rows)
    assert count("PI Fixed-5") == 3 and count("PI Adaptive-25") == 3 and count("hand-tuned") == 3   # p=1; p<1 at T, 2T
    assert count("FI Adaptive-25") == 5                                       # p=1; p<1: 2 gammas x (T, 2T)
    pi_row = next(r for r in rows if r["rule"] == "PI Fixed-5" and float(r["p"]) == P and r["long"] == "False")
    assert float(pi_row["informed_fraction"]) == pytest.approx(0.25) and int(pi_row["horizon"]) == T
    assert {int(r["horizon"]) for r in rows if r["long"] == "True"} == {2 * T}

    fi_g1 = next(r for r in rows if r["rule"] == "FI Adaptive-25" and r["gamma_missing"] == "1.0" and r["long"] == "False")
    assert float(fi_g1["task_loss"]) == pytest.approx(
        _direct(made["fi_adaptive"], phase2_data, P, "mu_z_fi", gamma=1.0)["task_loss"], rel=1e-9)
    pi_p1 = next(r for r in rows if r["rule"] == "PI Adaptive-25" and float(r["p"]) == 1.0)
    assert float(pi_p1["task_loss"]) == pytest.approx(
        _direct(made["pi_adaptive"], phase2_data, 1.0, "mu_z_pi")["task_loss"], rel=1e-9)   # training centering

    md = (out / "summary.md").read_text()
    assert "FI Adaptive-25 (γ = 1)" in md and "FI Adaptive-25 (γ = 0)" in md and "T → 2T" in md
    assert md.index("PI Fixed-5") < md.index("FI Adaptive-25 (γ = 0)") < md.index("FI Adaptive-25 (γ = 1)") \
        < md.index("hand-tuned")
    assert (out / "arrival_curves.png").exists() and (out / "curves.npz").exists()


def test_ablation_gaps():
    def row(rule, info, p, arrival, scf, train_p):
        return {"rule": rule, "info": info, "split": "s", "p": p, "long": False, "arrival": arrival,
                "success_and_collision_free": scf, "train_p": train_p}
    rows = [row("PI Fixed-5", "PI", 0.2, 0.8, 0.5, 0.2), row("PI Fixed-4 no-ali", "PI", 0.2, 0.5, 0.4, 0.2),
            row("FI Fixed-5", "FI", 1.0, 0.9, 0.6, 1.0), row("FI Fixed-4 no-ali", "FI", 1.0, 0.85, 0.6, 1.0),
            row("PI Fixed-5", "PI", 1.0, 0.0, 0.0, 0.2)]                    # other p: ignored
    gaps = pi_evaluate.ablation_gaps(rows, "s")
    assert gaps == [{"ablation": "Fixed-4 no-ali", "PI arrival": "+0.30", "PI scf": "+0.10",
                     "FI arrival": "+0.05", "FI scf": "+0.00"}]


# --------------------------------------------------------------------------- #
# partially_informed.sh (project root)
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def script_data(tmp_path_factory, sim, data_cfg):
    """tiny_p2 (4 maps) and small Exp3 splits with 2 adaptation + 2 evaluation episodes per map, 8 agents."""
    root = tmp_path_factory.mktemp("pi_script_data")
    raw = dict(data_cfg.raw)
    roles = lambda n: {"mixture": "train_id", "n_maps": n, "episodes_per_map": 4, "n_agents": 8,
                       "roles": {"adapt": 2, "eval": 2}}
    raw["splits"] = {"tiny_p2": {"mixture": "train_id", "n_maps": 4, "episodes_per_map": 1, "n_agents": 8},
                     "pe3_train": roles(3), "pe3_val": roles(2), "pe3_test": roles(2)}
    cfg_path = root / "data.yaml"
    cfg_path.write_text(yaml.safe_dump(raw))
    cfg = parse_data_config(raw)
    for name in raw["splits"]:
        batch, meta = build_split(cfg.split(name), sim, cfg)
        save_split(batch, meta, root / "data")
    return root / "data", cfg_path, cfg


def test_script_end_to_end(script_data, tmp_path):
    data_dir, cfg_path, _ = script_data
    env = os.environ | {"DATA_DIR": str(data_dir), "DATA_CONFIG": str(cfg_path), "RESULTS_ROOT": str(tmp_path),
                        "HORIZON": str(T), "SEEDS": "0", "STARTS": "1 2", "EVALS": "8", "P2_EVALS": "13",
                        "MASKS": "full no_cohesion", "TEST_PS": f"1 {P}", "LONG_P_MAX": str(P),
                        "PI_TRAIN": "tiny_p2", "PI_VAL": "tiny_p2", "FI_TRAIN": "tiny_p2", "FI_VAL": "tiny_p2",
                        "TEST_SPLITS": "tiny_p2", "FI_ADAPTIVE_RUN": "none",
                        # Exp3 (phase3.sh's options); TEST_SPLITS above must not reach phase3.sh
                        "TRAIN_SPLIT": "pe3_train", "VAL_SPLIT": "pe3_val", "EXP3_TEST_SPLITS": "pe3_test",
                        "B_MAP": "16", "BUDGETS": "0 8", "ORACLE_BUDGET": "8", "LAMBDAS": "1"}
    script = PROJECT_ROOT / "partially_informed.sh"
    done = subprocess.run([str(script), "--p", str(P), "--tag", "e2e"], env=env, capture_output=True, text=True,
                          timeout=600)
    assert done.returncode == 0, done.stderr[-3000:]
    runs_root = tmp_path / "partially_informed" / "e2e"                # this tag's own results folder
    assert not (tmp_path / "optimizer").exists() and not (tmp_path / "optimizer_phase2").exists()
    p1 = runs_root / "optimizer" / "cmaes"
    runs = sorted(p.name for p in p1.iterdir())
    assert [r.split("_", 1)[1] for r in runs] == ["seed0_e2e_pi_full", "seed0_e2e_pi_no_cohesion",
                                                  "seed0_e2e_fi_full", "seed0_e2e_fi_no_cohesion"]
    pi_full = next(p1.glob("*_e2e_pi_full"))
    for r in p1.iterdir():
        assert yaml.safe_load((r / "config.yaml").read_text())["p"] == (P if "_pi_" in r.name else 1.0)
    adaptive = next((runs_root / "optimizer_phase2" / "cmaes_hard").glob("*_seed1_start1_e2e_adaptive"))
    info = json.loads((adaptive / "result.json").read_text())["info"]
    assert info["start"]["init"] == f"phase-1 run {pi_full}"                 # warm start from the PI Fixed-5 run
    assert yaml.safe_load((adaptive / "config.yaml").read_text())["p"] == P
    assert (runs_root / "b_F_star.txt").read_text().strip() == str(pi_full)

    # exp3: theta_U^PI = the best adaptive run on validation, phase3.sh at p inside this tag's folder
    starts = sorted((runs_root / "optimizer_phase2" / "cmaes_hard").glob("*_e2e_adaptive"))
    assert len(starts) == 2
    score = lambda d: (lambda v: (-v["success_and_collision_free"], v["task_loss"]))(
        json.loads((d / "validation.json").read_text())["selected"])
    theta_u = min(starts, key=score)
    assert (runs_root / "theta_U.txt").read_text().strip() == str(theta_u)
    exp3 = runs_root / "experiments" / "e2e_exp3"
    assert not (tmp_path / "optimizer_phase3").exists() and not (tmp_path / "experiments").exists()
    model = json.loads((Path((exp3 / "model.txt").read_text().strip()) / "model.json").read_text())
    assert model["p"] == P and str(theta_u) in model["theta_u_source"]
    solves = Path((exp3 / "solves.txt").read_text().split()[0])
    assert yaml.safe_load((solves / "config.yaml").read_text())["p"] == P and solves.is_relative_to(runs_root)
    assert (exp3 / "finetune_pe3_test.txt").exists() and (exp3 / "oracle_pe3_test.txt").exists()
    assert f"Informed fraction p = {P}" in (exp3 / "summary.md").read_text()
    summary = next((tmp_path / "partially_informed").glob("*_e2e")) / "summary.md"
    md = summary.read_text()
    assert "PI Adaptive-25" in md and "FI Fixed-4 no-coh" in md and "Fixed-4 no-coh" in md.split("ablation gaps")[1]
    log = (tmp_path / "partially_informed" / "e2e.log").read_text()
    assert "transfer baseline is skipped" in log and "done (tag e2e" in log and "exp3: summary in" in log
    bad = subprocess.run([str(script), "--p", "1"], env=env, capture_output=True, text=True)
    assert bad.returncode == 2 and "(0, 1)" in bad.stderr
