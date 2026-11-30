"""The Time-25 basis keeps its training horizon: horizon continuation, 2T tests and evaluation overrides."""

import json

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import pi_evaluate
from optimizer import run_adaptive
from optimizer import eval as opt_eval
from optimizer.swarm_problem import swarm_problem
from swarm.controllers import ControllerSpec
from swarm.datasets import get_split
from swarm.metrics import evaluate, summarize
from swarm.model import SimSpec, episodes_from_batch

TIME = ControllerSpec("time")


def test_swarm_problem_clock(phase2_data, sim):
    data_dir, _, cfg = phase2_data
    theta = np.random.default_rng(3).uniform(-1, 1, 25)
    stage = swarm_problem("tiny_p2", TIME, sim, cfg, data_dir, horizon=15, clock_horizon=30)
    default = swarm_problem("tiny_p2", TIME, sim, cfg, data_dir, horizon=15)
    assert stage.info["clock_horizon"] == 30 and default.info["clock_horizon"] == 15
    assert stage.f(theta) != pytest.approx(default.f(theta), rel=1e-9)
    adaptive = swarm_problem("tiny_p2", ControllerSpec("adaptive"), sim, cfg, data_dir, horizon=15, clock_horizon=30)
    assert adaptive.info["spec"].clock_horizon is None                     # only the time controller reads it


def test_horizon_schedule_keeps_the_full_clock(phase2_data, tmp_path, monkeypatch):
    data_dir, cfg_path, _ = phase2_data
    calls = []
    real = run_adaptive.swarm_problem

    def recording(split, *args, **kw):
        calls.append((kw.get("horizon"), kw.get("clock_horizon")))
        return real(split, *args, **kw)

    monkeypatch.setattr(run_adaptive, "swarm_problem", recording)
    run_adaptive.main(["--split", "tiny_p2", "--validate", "tiny_p2", "--data-dir", str(data_dir), "--data-config",
                       str(cfg_path), "--horizon", "150", "--results-root", str(tmp_path), "--no-time-limit",
                       "--evals", "39", "--method", "cmaes", "--controller", "time", "--sim", "horizon"])
    # stages T = 100, 200 -> capped at the full 150, full; plus the validation problem; one clock throughout
    assert calls.count((100, 150)) >= 1 and calls.count((150, 150)) >= 3
    assert {h for h, _ in calls} == {100, 150} and {c for _, c in calls} == {150}


def _direct(theta, data, p, horizon, clock, sim):
    _, _, cfg = data
    batch, _ = get_split("tiny_p2", sim, cfg, data[0])
    spec = SimSpec(sim, TIME, hard=True, horizon=horizon, clock_horizon=clock)
    return summarize(evaluate(jnp.asarray(theta), episodes_from_batch(batch, p=p), spec), spec)["task_loss"]


def test_time_rules_keep_their_clock_at_other_horizons(phase2_data, tmp_path, sim):
    data_dir, cfg_path, _ = phase2_data
    run = run_adaptive.main(["--split", "tiny_p2", "--validate", "tiny_p2", "--data-dir", str(data_dir),
                             "--data-config", str(cfg_path), "--horizon", "30", "--results-root", str(tmp_path),
                             "--no-time-limit", "--evals", "13", "--controller", "time", "--start", "2"])
    _, _, controller, theta = opt_eval.load_run(run)
    assert controller.kind == "time" and np.linalg.norm(theta[:20]) > 0.5
    trained = _direct(theta, phase2_data, 0.25, 60, 30, sim)
    assert trained != pytest.approx(_direct(theta, phase2_data, 0.25, 60, None, sim), rel=1e-9)

    out = pi_evaluate.main(["--runs", str(run), "--ps", "1,0.25", "--splits", "tiny_p2", "--long-p-max", "0.25",
                            "--horizon", "30", "--results-root", str(tmp_path)])
    rows = (out / "results.csv").read_text().splitlines()
    header = rows[0].split(",")
    long_row = next(dict(zip(header, r.split(","))) for r in rows[1:] if ",True," in r)
    assert int(long_row["horizon"]) == 60
    assert float(long_row["task_loss"]) == pytest.approx(trained, rel=1e-9)        # 2T with the T = 30 clock

    ev = opt_eval.main(["--run", str(run), "--p", "0.25", "--horizon", "60", "--no-animate"])
    summary = json.loads((ev / "summary.json").read_text())
    got = summary["rules"]["cmaes_hard_time"]["splits"]["tiny_p2"]["overall"]["task_loss"]
    assert got == pytest.approx(trained, rel=1e-9)
