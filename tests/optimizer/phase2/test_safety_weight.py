"""Task-loss weight overrides (--safety-weight) for the 25-D runs."""

import json

import numpy as np
import pytest

from optimizer import compare, run_adaptive
from optimizer.swarm_problem import LEGACY_LOSS_WEIGHTS, override_sim, swarm_problem
from swarm.controllers import ControllerSpec

T = 30
ADAPTIVE = ControllerSpec("adaptive")
NAMES = ("goal", "time", "collision", "obstacle", "boundary", "energy")


def test_override_sim(sim):
    out = override_sim(sim, loss_weights={"collision": 30, "obstacle": 40})
    assert out.loss.weights.collision == 30.0 and out.loss.weights.obstacle == 40.0
    assert out.loss.weights.goal == sim.loss.weights.goal and out.controller == sim.controller
    assert override_sim(sim) == sim
    with pytest.raises(ValueError, match="unknown loss weights"):
        override_sim(sim, loss_weights={"colision": 1.0})
    with pytest.raises(ValueError, match="non-negative"):
        override_sim(sim, loss_weights={"time": -1.0})


def test_loss_weights_enter_the_objective_linearly(phase2_data, sim):
    """f(W) = sum_k W_k J_k, with J_k from one-hot weights (the trajectory does not depend on W)."""
    data_dir, _, cfg = phase2_data
    theta = np.random.default_rng(1).uniform(-1, 1, 25)
    make = lambda w: swarm_problem("tiny_p2", ADAPTIVE, sim, cfg, data_dir, horizon=T, l2_reg=0.0, loss_weights=w)
    terms = {k: make({n: float(n == k) for n in NAMES}).f(theta) for k in NAMES}
    weights = {"goal": 2.0, "time": 0.5, "collision": 30.0, "obstacle": 100.0, "boundary": 7.0, "energy": 0.1}
    expected = sum(weights[k] * terms[k] for k in NAMES)
    problem = make(weights)
    assert problem.f(theta) == pytest.approx(expected, rel=1e-12, abs=1e-15)
    base = sim.loss.weights
    assert make(None).f(theta) == pytest.approx(sum(getattr(base, k) * terms[k] for k in NAMES), rel=1e-12)
    assert problem.info["loss_weights"] == weights


def _run(data, root, *extra):
    data_dir, cfg_path, _ = data
    return run_adaptive.main(["--split", "tiny_p2", "--validate", "tiny_p2", "--data-dir", str(data_dir),
                              "--data-config", str(cfg_path), "--horizon", str(T), "--results-root", str(root),
                              "--no-time-limit", "--method", "cmaes", "--evals", "13", *extra])


def test_safety_weight_run_and_comparison(phase2_data, tmp_path, sim):
    data_dir, _, cfg = phase2_data
    default = _run(phase2_data, tmp_path, "--tag", "default")
    safe = _run(phase2_data, tmp_path, "--safety-weight", "50", "--tag", "safe")
    r = json.loads((safe / "result.json").read_text())
    w = r["info"]["loss_weights"]
    assert w["collision"] == w["obstacle"] == w["boundary"] == 50.0 and w["time"] == sim.loss.weights.time
    assert json.loads((default / "result.json").read_text())["info"]["loss_weights"]["collision"] == \
        sim.loss.weights.collision

    # checkpoints score the run's own task loss; validation.json keeps the config weights
    theta0 = np.asarray(r["info"]["start"]["theta"])
    own = swarm_problem("tiny_p2", ADAPTIVE, sim, cfg, data_dir, horizon=T, l2_reg=0.0,
                        loss_weights={"collision": 50.0, "obstacle": 50.0, "boundary": 50.0})
    plain = swarm_problem("tiny_p2", ADAPTIVE, sim, cfg, data_dir, horizon=T, l2_reg=0.0)
    assert r["info"]["checkpoints"][0]["value"] == pytest.approx(own.f(theta0), rel=1e-12)
    report = json.loads((safe / "validation.json").read_text())
    assert report["start"]["task_loss"] == pytest.approx(plain.f(theta0), rel=1e-6)

    out = compare.main(["--results-root", str(tmp_path), "--runs", str(default), str(safe)])
    data = json.loads((out / "comparison.json").read_text())
    assert data["mismatched_settings"]["safety_weight"] == {
        "cmaes_hard [seed0_start1_default]": sim.loss.weights.collision, "cmaes_hard [seed0_start1_safe]": 50.0}
    assert compare._safety_weight({}) == LEGACY_LOSS_WEIGHTS["collision"] == 10.0      # runs from before the field
    rows = {row["method"]: row for row in data["rows"]}
    assert rows["cmaes_hard [seed0_start1_safe]"]["safety_weight"] == 50.0
    assert rows["cmaes_hard [seed0_start1_safe]"]["pair_events"] == report["selected"]["pair_events"]
    md = (out / "comparison.md").read_text()
    assert "λ_safety" in md and "Agent contacts/ep" in md and "Obstacle contacts/ep" in md
