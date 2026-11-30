"""Context-weight regularization (lambda_R) for the 25-D runs."""

import json

import jax.numpy as jnp
import numpy as np
import pytest

from optimizer import run_adaptive
from optimizer.swarm_problem import swarm_problem
from swarm.controllers import ControllerSpec

T = 30
ADAPTIVE = ControllerSpec("adaptive")


def _problem(data, sim, **kw):
    data_dir, _, cfg = data
    return swarm_problem("tiny_p2", ADAPTIVE, sim, cfg, data_dir, horizon=T, **kw)


def test_l2_reg_override_changes_only_the_penalty(phase2_data, sim):
    theta = np.random.default_rng(0).uniform(-1, 1, 25)
    a_sq = float(np.sum(theta[:20] ** 2))
    base = _problem(phase2_data, sim)
    zero = _problem(phase2_data, sim, l2_reg=0.0)
    strong = _problem(phase2_data, sim, l2_reg=0.05)
    task = zero.f(theta)
    assert base.f(theta) == pytest.approx(task + sim.controller.l2_reg * a_sq, rel=1e-10)
    assert strong.f(theta) == pytest.approx(task + 0.05 * a_sq, rel=1e-10)
    _, g0 = zero.f_and_grad(theta)
    _, g1 = strong.f_and_grad(theta)
    np.testing.assert_allclose(g1[:20] - g0[:20], 2 * 0.05 * theta[:20], rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(g1[20:], g0[20:], rtol=1e-10, atol=1e-12)     # b is not penalized
    assert strong.info["l2_reg"] == 0.05 and base.info["l2_reg"] == sim.controller.l2_reg
    with pytest.raises(ValueError, match="non-negative"):
        _problem(phase2_data, sim, l2_reg=-1.0)


def _run(data, root, *extra):
    data_dir, cfg_path, _ = data
    return run_adaptive.main(["--split", "tiny_p2", "--validate", "tiny_p2", "--data-dir", str(data_dir),
                              "--data-config", str(cfg_path), "--horizon", str(T), "--results-root", str(root),
                              "--no-time-limit", *extra])


def test_method_defaults_and_override(phase2_data, tmp_path, sim):
    cma = json.loads((_run(phase2_data, tmp_path, "--method", "cmaes", "--evals", "13") / "result.json").read_text())
    lb = json.loads((_run(phase2_data, tmp_path, "--method", "lbfgsb", "--evals", "3") / "result.json").read_text())
    ov = json.loads((_run(phase2_data, tmp_path, "--method", "cmaes", "--evals", "13", "--l2-reg", "0.2")
                     / "result.json").read_text())
    assert cma["info"]["l2_reg"] == run_adaptive.CMAES_L2_REG
    assert lb["info"]["l2_reg"] == sim.controller.l2_reg
    assert ov["info"]["l2_reg"] == 0.2
    assert ov["info"]["context_norm"] >= 0.0


def test_validation_checkpoints_are_unregularized(phase2_data, tmp_path, sim):
    """With start 2 (A != 0), the start checkpoint must equal the pure task loss."""
    data_dir, _, cfg = phase2_data
    r = json.loads((_run(phase2_data, tmp_path, "--method", "cmaes", "--evals", "13", "--start", "2",
                         "--l2-reg", "0.5") / "result.json").read_text())
    theta0 = np.asarray(r["info"]["start"]["theta"])
    assert np.linalg.norm(theta0[:20]) > 0.5
    pure = swarm_problem("tiny_p2", ADAPTIVE, sim, cfg, data_dir, hard=True, horizon=T, l2_reg=0.0)
    regularized = swarm_problem("tiny_p2", ADAPTIVE, sim, cfg, data_dir, hard=True, horizon=T)
    start = r["info"]["checkpoints"][0]["value"]
    assert start == pytest.approx(pure.f(theta0), rel=1e-12)
    assert start != pytest.approx(regularized.f(theta0), rel=1e-6)
