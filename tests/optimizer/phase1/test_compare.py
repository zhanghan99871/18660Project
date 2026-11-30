"""optimizer.compare on tiny runs of every method."""

import csv
import json

import pytest
import yaml

from optimizer import compare
from optimizer import run as opt_run

T = 30


@pytest.fixture(scope="module")
def method_runs(tiny_swarm_data, tmp_path_factory):
    data_dir, cfg_path, _ = tiny_swarm_data
    root = tmp_path_factory.mktemp("compare_results")
    base = ["--split", "tiny_opt", "--validate", "tiny_opt", "--data-dir", str(data_dir),
            "--data-config", str(cfg_path), "--horizon", str(T), "--results-root", str(root),
            "--evals", "12", "--seed", "0"]
    made = {
        "random": opt_run.main(base + ["--method", "random"]),
        "cmaes": opt_run.main(base + ["--method", "cmaes"]),
        "bo": opt_run.main(base + ["--method", "bo", "--n-init", "4"]),
        "diffevo": opt_run.main(base + ["--method", "diffevo", "--popsize", "4"]),
    }
    return root, made


def _compare(root, *extra):
    return compare.main(["--results-root", str(root), *extra])


def test_compare_all_methods(method_runs):
    root, made = method_runs
    out = _compare(root)
    data = json.loads((out / "comparison.json").read_text())
    assert set(data["runs"]) == {"random", "cmaes", "bo", "diffevo"}
    assert data["mismatched_settings"] == {}
    rows = {r["method"]: r for r in data["rows"]}
    assert set(rows) == {"random", "cmaes", "bo", "diffevo", "hand_tuned"}
    for method, run_dir in made.items():
        result = json.loads((run_dir / "result.json").read_text())
        report = json.loads((run_dir / "validation.json").read_text())
        row = rows[method]
        assert row["evals"] == 12 and row["rollouts"] == 48
        assert row["wall_clock_s"] == result["elapsed_s"] and row["best_train_loss"] == result["f_best"]
        assert row["success_rate"] == report["optimized"]["success_rate"]
        assert row["arrival"] == report["optimized"]["arrival"]
    hand = rows["hand_tuned"]
    assert hand["best_train_loss"] > 0 and hand["success_rate"] is not None
    # time-to-target is consistent with the run's own history
    for method in made:
        n = rows[method]["evals_to_hand_tuned"]
        assert n is None or 1 <= n <= 12
    assert (out / "convergence.png").stat().st_size > 0
    md = (out / "comparison.md").read_text()
    assert md.startswith("| Method |") and "hand_tuned" in md
    with open(out / "comparison.csv") as fh:
        assert len(list(csv.DictReader(fh))) == 5


def test_reference_matches_a_direct_evaluation(method_runs, sim):
    root, made = method_runs
    out = _compare(root, "--methods", "cmaes")
    data = json.loads((out / "comparison.json").read_text())
    config = yaml.safe_load((made["cmaes"] / "config.yaml").read_text())
    assert data["hand_tuned_train_loss"] == pytest.approx(compare.hand_tuned_training_loss(config, sim))


def test_subset_fresh_evaluation_and_no_reference(method_runs):
    root, _ = method_runs
    out = _compare(root, "--methods", "cmaes,bo", "--eval-split", "tiny_opt", "--no-reference")
    data = json.loads((out / "comparison.json").read_text())
    assert [r["method"] for r in data["rows"]] == ["cmaes", "bo", "hand_tuned"]
    assert data["quality_source"] == "tiny_opt" and data["hand_tuned_train_loss"] is None
    assert "evals_to_hand_tuned" not in data["rows"][0]


def test_missing_methods_are_skipped_and_none_is_an_error(tiny_swarm_data, tmp_path):
    data_dir, cfg_path, _ = tiny_swarm_data
    with pytest.raises(SystemExit, match="no runs"):
        _compare(tmp_path)                                      # nothing has been run yet
    opt_run.main(["--split", "tiny_opt", "--validate", "tiny_opt", "--data-dir", str(data_dir),
                  "--data-config", str(cfg_path), "--horizon", str(T), "--results-root", str(tmp_path),
                  "--evals", "4", "--method", "random"])
    out = _compare(tmp_path)                                    # only random search exists
    data = json.loads((out / "comparison.json").read_text())
    assert list(data["runs"]) == ["random"]
    assert [r["method"] for r in data["rows"]] == ["random", "hand_tuned"]


def test_setting_mismatch_is_reported_and_strict_fails(method_runs, tiny_swarm_data):
    root, made = method_runs
    data_dir, cfg_path, _ = tiny_swarm_data
    other = opt_run.main(["--split", "tiny_opt", "--validate", "none", "--data-dir", str(data_dir),
                          "--data-config", str(cfg_path), "--horizon", "20", "--results-root", str(root),
                          "--evals", "8", "--method", "random", "--seed", "5"])
    out = _compare(root, "--runs", str(made["cmaes"]), str(other))
    mism = json.loads((out / "comparison.json").read_text())["mismatched_settings"]
    assert {"horizon", "evals", "validate"} <= set(mism)
    with pytest.raises(SystemExit, match="differ"):
        _compare(root, "--runs", str(made["cmaes"]), str(other), "--strict")
