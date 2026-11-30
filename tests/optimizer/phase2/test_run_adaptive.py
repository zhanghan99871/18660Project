"""optimizer.run_adaptive end to end on a tiny dataset."""

import json

import numpy as np
import pytest

from optimizer import run as phase1_run
from optimizer import run_adaptive
from swarm.config import load_frozen

T = 30


def _run(data, root, *extra):
    data_dir, cfg_path, _ = data
    return run_adaptive.main(["--split", "tiny_p2", "--validate", "tiny_p2", "--data-dir", str(data_dir),
                              "--data-config", str(cfg_path), "--horizon", str(T), "--results-root", str(root),
                              "--no-time-limit", *extra])


def _result(run_dir):
    return json.loads((run_dir / "result.json").read_text())


def test_cmaes_hard_run(phase2_data, tmp_path):
    run_dir = _run(phase2_data, tmp_path, "--method", "cmaes", "--sim", "hard", "--evals", "26",
                   "--checkpoint-every", "0.5")
    assert run_dir.parent.name == "cmaes_hard" and run_dir.name.endswith("_seed0_start1")
    r = _result(run_dir)
    assert r["n_evals"] == 26 and r["n_grad_calls"] == 0 and len(r["x_best"]) == 25
    assert r["info"]["popsize"] == 13 and r["info"]["controller"] == "adaptive"
    assert r["info"]["start"]["init"].startswith("hand-tuned")           # no phase-1 run in this root
    assert [c["at"] for c in r["info"]["checkpoints"]] == ["start", 13.0, 26.0]
    assert r["info"]["selected_theta"] == r["info"]["selected"]["x"]
    with np.load(run_dir / "history.npz") as h:
        assert h["x"].shape == (26, 25)
    report = json.loads((run_dir / "validation.json").read_text())
    assert {"selected", "start", "hand_tuned"} <= set(report) and report["episodes"] == 4
    assert (run_dir / "convergence.png").stat().st_size > 0


def test_lbfgsb_continuation_run(phase2_data, tmp_path):
    run_dir = _run(phase2_data, tmp_path, "--method", "lbfgsb", "--sim", "continuation", "--evals", "12")
    r = _result(run_dir)
    assert r["n_evals"] == r["n_grad_calls"] <= 12
    stages = r["info"]["schedule"]
    assert [s["eta"] for s in stages] == [0.4, 0.2, 0.1, 0.05] and all("messages" in s for s in stages)
    assert len(r["info"]["stages"]) == 4


def test_start_points_are_shared_across_cells(phase2_data, tmp_path):
    one = _result(_run(phase2_data, tmp_path, "--method", "cmaes", "--evals", "13", "--validate", "none"))
    two_c = _result(_run(phase2_data, tmp_path, "--method", "cmaes", "--evals", "13", "--start", "2",
                         "--validate", "none"))
    two_l = _result(_run(phase2_data, tmp_path, "--method", "lbfgsb", "--sim", "fixed_soft", "--evals", "3",
                         "--start", "2", "--validate", "none", "--seed", "5"))
    t1 = np.asarray(one["info"]["start"]["theta"])
    np.testing.assert_allclose(t1[:20], 0.0)                              # start 1: A = 0
    np.testing.assert_allclose(t1[20:], load_frozen()["b_hand"])
    assert two_c["info"]["start"]["theta"] == two_l["info"]["start"]["theta"]
    assert not np.allclose(two_c["info"]["start"]["theta"], t1)
    assert "selected" not in one["info"]                                  # no validation, no checkpoints


def test_warm_start_from_a_phase1_run(phase2_data, tmp_path):
    data_dir, cfg_path, _ = phase2_data
    common = ["--split", "tiny_p2", "--validate", "none", "--data-dir", str(data_dir), "--data-config",
              str(cfg_path), "--horizon", str(T), "--results-root", str(tmp_path), "--method", "cmaes"]
    with pytest.raises(SystemExit, match="no full-mask"):
        _run(phase2_data, tmp_path, "--method", "cmaes", "--evals", "13", "--init", "phase1")
    masked = phase1_run.main(common + ["--evals", "7", "--mask", "no_alignment", "--tag", "masked"])
    full = phase1_run.main(common + ["--evals", "8"])
    r = _result(_run(phase2_data, tmp_path, "--method", "cmaes", "--evals", "13", "--init", "phase1",
                     "--validate", "none"))
    assert str(full) in r["info"]["start"]["init"]
    logits = json.loads((full / "result.json").read_text())["info"]["logits_all"]
    np.testing.assert_allclose(r["info"]["start"]["theta"][20:], np.clip(logits, -4, 4))
    with pytest.raises(SystemExit, match="mask"):
        _run(phase2_data, tmp_path, "--method", "cmaes", "--evals", "13", "--init", str(masked))


def test_time25_controller(phase2_data, tmp_path):
    run_dir = _run(phase2_data, tmp_path, "--method", "cmaes", "--controller", "time", "--evals", "13")
    assert run_dir.parent.name == "cmaes_hard_time"
    assert _result(run_dir)["info"]["parameter_names"][0] == "A_separation_t"
