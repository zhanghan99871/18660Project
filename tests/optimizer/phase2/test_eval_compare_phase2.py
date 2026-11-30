"""optimizer.eval and optimizer.compare on phase-2 (25-D) runs."""

import csv
import json

import numpy as np
import pytest

from optimizer import compare, run_adaptive
from optimizer import eval as opt_eval
from optimizer import run as phase1_run

T = 30


@pytest.fixture(scope="module")
def p2_runs(phase2_data, tmp_path_factory):
    data_dir, cfg_path, _ = phase2_data
    root = tmp_path_factory.mktemp("p2_results")
    base = ["--split", "tiny_p2", "--validate", "tiny_p2", "--data-dir", str(data_dir), "--data-config",
            str(cfg_path), "--horizon", str(T), "--results-root", str(root), "--no-time-limit",
            "--checkpoint-every", "0.5"]
    made = {
        "cmaes_hard": run_adaptive.main(base + ["--method", "cmaes", "--sim", "hard", "--evals", "26"]),
        "lbfgsb_continuation": run_adaptive.main(base + ["--method", "lbfgsb", "--sim", "continuation",
                                                         "--evals", "8"]),
        "phase1_cmaes": phase1_run.main(["--split", "tiny_p2", "--validate", "tiny_p2", "--data-dir", str(data_dir),
                                         "--data-config", str(cfg_path), "--horizon", str(T), "--results-root",
                                         str(root), "--method", "cmaes", "--evals", "8"]),
    }
    return root, made


# --------------------------------------------------------------------------- #
# eval
# --------------------------------------------------------------------------- #
def test_eval_finds_phase2_cells(p2_runs):
    root, made = p2_runs
    assert opt_eval.find_run(root, "cmaes_hard") == made["cmaes_hard"]
    assert opt_eval.find_run(root, "cmaes") == made["phase1_cmaes"]            # phase-1 name unchanged
    with pytest.raises(SystemExit, match="no complete"):
        opt_eval.find_run(root, "cmaes_fixed_soft")
    assert "lbfgsb_horizon_time" in opt_eval.PHASE2_CELLS


def test_load_run_returns_the_selected_adaptive_rule(p2_runs):
    _, made = p2_runs
    config, result, controller, theta = opt_eval.load_run(made["cmaes_hard"])
    assert controller.kind == "adaptive" and theta.shape == (25,)
    np.testing.assert_allclose(theta, result["info"]["selected_theta"])
    _, _, _, final = opt_eval.load_run(made["cmaes_hard"], rule="final")
    np.testing.assert_allclose(final, result["x_best"])
    assert opt_eval.run_label(made["cmaes_hard"], result) == "cmaes_hard"


def test_eval_phase2_reproduces_the_run_validation(p2_runs):
    root, made = p2_runs
    out = opt_eval.main(["--results-root", str(root), "--method", "cmaes_hard", "--hand-tuned",
                         "--stride", "15", "--indices", "0,2"])
    assert out.parent.parent == made["cmaes_hard"]
    summary = json.loads((out / "summary.json").read_text())
    assert summary["phase"] == 2 and summary["rule"] == "selected" and summary["label"] == "cmaes_hard"
    rule = summary["rules"]["cmaes_hard"]
    assert rule["controller"] == "adaptive" and len(rule["theta"]) == 25 and "context_norm" in rule
    report = json.loads((made["cmaes_hard"] / "validation.json").read_text())
    overall = rule["splits"]["tiny_p2"]["overall"]
    for key in ("success_rate", "arrival", "task_loss"):
        assert overall[key] == pytest.approx(report["selected"][key], rel=1e-9)
    hand = summary["rules"]["hand_tuned"]["splits"]["tiny_p2"]["overall"]
    assert hand["task_loss"] == pytest.approx(report["hand_tuned"]["task_loss"], rel=1e-9)
    gifs = sorted(p.name for p in (out / "animations").glob("*.gif"))
    assert sum(g.startswith("cmaes_hard_tiny_p2_") for g in gifs) == 2
    assert sum(g.startswith("hand_tuned_tiny_p2_") for g in gifs) == 2


def test_eval_final_rule_and_no_animation(p2_runs):
    root, made = p2_runs
    out = opt_eval.main(["--results-root", str(root), "--run", str(made["lbfgsb_continuation"]),
                         "--rule", "final", "--no-animate"])
    summary = json.loads((out / "summary.json").read_text())
    assert summary["rule"] == "final" and summary["label"] == "lbfgsb_continuation"
    result = json.loads((made["lbfgsb_continuation"] / "result.json").read_text())
    np.testing.assert_allclose(summary["rules"]["lbfgsb_continuation"]["theta"], result["x_best"])


# --------------------------------------------------------------------------- #
# compare
# --------------------------------------------------------------------------- #
def test_compare_phase2_cells(p2_runs):
    root, made = p2_runs
    out = compare.main(["--results-root", str(root), "--phase", "2"])
    data = json.loads((out / "comparison.json").read_text())
    rows = {r["method"]: r for r in data["rows"]}
    assert set(data["runs"]) == {"cmaes_hard", "lbfgsb_continuation"}       # missing cells are skipped
    assert set(rows) == {"cmaes_hard", "lbfgsb_continuation", "warm_start", "hand_tuned"}
    for cell in ("cmaes_hard", "lbfgsb_continuation"):
        result = json.loads((made[cell] / "result.json").read_text())
        report = json.loads((made[cell] / "validation.json").read_text())
        row, info = rows[cell], result["info"]
        assert row["val_start"] == info["checkpoints"][0]["value"]
        assert row["val_selected"] == info["selected"]["value"] <= row["val_start"]
        assert row["l2_reg"] == info["l2_reg"] and row["grad_calls"] == result["n_grad_calls"]
        assert row["success_rate"] == report["selected"]["success_rate"]
        assert "best_train_loss" not in row                                # not comparable across schedules
    assert rows["warm_start"]["task_loss"] == json.loads(
        (made["cmaes_hard"] / "validation.json").read_text())["start"]["task_loss"]
    assert "l2_reg" in data["mismatched_settings"]                          # CMA-ES default is stronger
    assert (out / "checkpoints.png").exists() and not (out / "convergence.png").exists()
    md = (out / "comparison.md").read_text()
    assert "Val loss selected" in md and "warm_start" in md
    with open(out / "comparison.csv") as fh:
        assert len(list(csv.DictReader(fh))) == 4


def test_compare_phase2_fresh_evaluation_matches_validation(p2_runs):
    root, made = p2_runs
    out = compare.main(["--results-root", str(root), "--methods", "cmaes_hard", "--eval-split", "tiny_p2"])
    rows = {r["method"]: r for r in json.loads((out / "comparison.json").read_text())["rows"]}
    report = json.loads((made["cmaes_hard"] / "validation.json").read_text())
    assert rows["cmaes_hard"]["task_loss"] == pytest.approx(report["selected"]["task_loss"], rel=1e-9)
    assert rows["warm_start"]["task_loss"] == pytest.approx(report["start"]["task_loss"], rel=1e-9)


def test_compare_mixed_phases(p2_runs):
    root, _ = p2_runs
    out = compare.main(["--results-root", str(root), "--methods", "cmaes,cmaes_hard"])
    data = json.loads((out / "comparison.json").read_text())
    assert set(data["runs"]) == {"cmaes", "cmaes_hard"}
    assert (out / "convergence.png").exists() and (out / "checkpoints.png").exists()
    assert data["mismatched_settings"]                                      # phases differ by design
    with pytest.raises(SystemExit, match="unknown"):
        compare.main(["--results-root", str(root), "--methods", "cmaes_annealing"])


def test_compare_several_runs_of_one_cell(p2_runs, phase2_data, tmp_path):
    root, made = p2_runs
    data_dir, cfg_path, _ = phase2_data
    other = run_adaptive.main(["--split", "tiny_p2", "--validate", "tiny_p2", "--data-dir", str(data_dir),
                               "--data-config", str(cfg_path), "--horizon", str(T), "--results-root", str(tmp_path),
                               "--no-time-limit", "--method", "cmaes", "--sim", "hard", "--evals", "13",
                               "--start", "2", "--tag", "second"])
    out = compare.main(["--results-root", str(root), "--runs", str(made["cmaes_hard"]), str(other),
                        str(made["cmaes_hard"])])                                   # a repeated folder counts once
    data = json.loads((out / "comparison.json").read_text())
    labels = sorted(data["runs"])
    assert labels == ["cmaes_hard [seed0_start1]", "cmaes_hard [seed0_start2_second]"]
    rows = [r["method"] for r in data["rows"]]
    assert rows[:2] == ["cmaes_hard [seed0_start1]", "cmaes_hard [seed0_start2_second]"]
    assert "start" in data["mismatched_settings"]
    assert (out / "checkpoints.png").exists()
