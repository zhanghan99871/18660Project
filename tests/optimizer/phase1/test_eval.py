"""optimizer.eval: find a run, reuse its settings, evaluate and animate its best rule."""

import csv
import json
import time

import numpy as np
import pytest

from optimizer import eval as opt_eval
from optimizer import run as opt_run

T = 30


@pytest.fixture(scope="module")
def runs(tiny_swarm_data, tmp_path_factory):
    """Three CMA-ES runs (seed 0, seed 1 tagged 'later', 3-D ablation) and one random run."""
    data_dir, cfg_path, _ = tiny_swarm_data
    root = tmp_path_factory.mktemp("opt_results")
    base = ["--split", "tiny_opt", "--validate", "tiny_opt", "--data-dir", str(data_dir),
            "--data-config", str(cfg_path), "--horizon", str(T), "--results-root", str(root), "--evals", "8"]
    made = {
        "cmaes0": opt_run.main(base + ["--method", "cmaes", "--seed", "0"]),
        "cmaes1": opt_run.main(base + ["--method", "cmaes", "--seed", "1", "--tag", "later"]),
        "ablation": opt_run.main(base + ["--method", "cmaes", "--seed", "2", "--mask", "no_alignment_cohesion",
                                         "--tag", "ablation"]),
        "random": opt_run.main(base + ["--method", "random", "--seed", "0"]),
    }
    # an unfinished run (no result.json) must be ignored
    time.sleep(0.01)
    (root / "optimizer" / "cmaes" / "29991231-000000-000000_seed9").mkdir(parents=True)
    return root, made


def _eval(root, *extra):
    return opt_eval.main(["--results-root", str(root), "--stride", "15", *extra])


def test_latest_finished_run_is_used(runs):
    root, made = runs
    assert opt_eval.find_run(root, "cmaes") == made["cmaes1"]            # newest full-mask one, not the ablation
    assert opt_eval.find_run(root, "cmaes", mask="no_alignment_cohesion") == made["ablation"]
    assert opt_eval.find_run(root, "cmaes", tag="ablation") == made["ablation"]    # a tag lifts the defaults
    assert opt_eval.find_run(root, "cmaes", mask="any") == made["ablation"]
    assert opt_eval.find_run(root, "cmaes", seed=0) == made["cmaes0"]
    assert opt_eval.find_run(root, "cmaes", tag="later") == made["cmaes1"]
    assert opt_eval.find_run(root, "random_search") == made["random"]     # method name aliases
    with pytest.raises(SystemExit, match="no complete"):
        opt_eval.find_run(root, "bo")
    with pytest.raises(SystemExit, match="seed 7"):
        opt_eval.find_run(root, "cmaes", seed=7)


def test_eval_reuses_the_run_settings_and_writes_animations(runs):
    root, made = runs
    out = _eval(root, "--method", "cmaes", "--seed", "1")
    assert out.parent.parent == made["cmaes1"]                          # stored inside the run folder
    summary = json.loads((out / "summary.json").read_text())
    assert summary["method"] == "cmaes" and summary["seed"] == 1
    split = summary["rules"]["cmaes"]["splits"]["tiny_opt"]             # the run's validation split
    assert split["horizon"] == T and split["n_agents"] == 8
    report = json.loads((made["cmaes1"] / "validation.json").read_text())
    assert split["overall"]["success_rate"] == pytest.approx(report["optimized"]["success_rate"])
    gifs = sorted(p.name for p in (out / "animations").glob("*.gif"))
    assert len(gifs) == 4 and all(g.startswith("cmaes_tiny_opt_N8_") for g in gifs)
    assert (out / "trajectories_cmaes.png").exists()
    with open(out / "episodes.csv") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 4 and {r["rule"] for r in rows} == {"cmaes"}


def test_hand_tuned_comparison_uses_the_same_maps(runs):
    root, made = runs
    out = _eval(root, "--run", str(made["cmaes0"]), "--hand-tuned", "--indices", "1,3")
    summary = json.loads((out / "summary.json").read_text())
    assert set(summary["rules"]) == {"cmaes", "hand_tuned"}
    assert summary["rendered"] == {"tiny_opt": [1, 3]}
    names = sorted(p.name for p in (out / "animations").glob("*.gif"))
    assert [n.split("_N8_")[1] for n in names if n.startswith("cmaes_")] == \
           [n.split("_N8_")[1] for n in names if n.startswith("hand_tuned_")]
    assert (out / "trajectories_hand_tuned.png").exists()
    with open(out / "episodes.csv") as fh:
        assert len(list(csv.DictReader(fh))) == 8


def test_masked_run_and_overrides(runs):
    root, made = runs
    out = _eval(root, "--method", "cmaes", "--run-tag", "ablation", "--no-animate", "-N", "12")
    summary = json.loads((out / "summary.json").read_text())
    rule = summary["rules"]["cmaes_no_alignment_cohesion"]                # ablations are labeled by their mask
    assert rule["mask"] == [1, 0, 0, 1, 1]
    assert rule["weights"][1] == 0.0 and rule["weights"][2] == 0.0
    assert rule["splits"]["tiny_opt"]["n_agents"] == 12
    assert not (out / "animations").exists()


def test_unfinished_run_is_rejected(runs):
    root, _ = runs
    with pytest.raises(SystemExit, match="result.json"):
        opt_eval.load_run(root / "optimizer" / "cmaes" / "29991231-000000-000000_seed9")


def test_loaded_rule_matches_the_run(runs):
    _, made = runs
    config, result, controller, theta = opt_eval.load_run(made["ablation"])
    assert controller.mask == (1, 0, 0, 1, 1) and theta.shape == (3,)
    np.testing.assert_allclose(theta, result["x_best"])
    assert config["mask"] == "no_alignment_cohesion"
