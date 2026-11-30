"""The 25-D swarm objective: values, gradients, warm start, warm-up cache."""

import jax.numpy as jnp
import numpy as np
import pytest

from optimizer import swarm_problem as sp_module
from optimizer.swarm_problem import parameter_names, swarm_problem
from swarm import rollout
from swarm.config import load_frozen
from swarm.controllers import ControllerSpec, warm_start
from swarm.datasets import load_split
from swarm.model import SimSpec, episodes_from_batch

T = 30
ADAPTIVE = ControllerSpec("adaptive")


def _problem(data, sim, controller=ADAPTIVE, **kw):
    data_dir, _, cfg = data
    return swarm_problem("tiny_p2", controller, sim, cfg, data_dir, horizon=T, **kw)


def _theta(seed=0, scale=0.3):
    base = np.asarray(warm_start(jnp.asarray(load_frozen()["b_hand"]), ADAPTIVE))
    return np.clip(base + scale * np.random.default_rng(seed).standard_normal(25), -4, 4)


def test_dimension_and_names(phase2_data, sim):
    p = _problem(phase2_data, sim)
    assert p.dim == 25 and p.f_and_grad is not None
    names = parameter_names(ADAPTIVE)
    assert names[:4] == ["A_separation_rho", "A_separation_o", "A_separation_gamma", "A_separation_kappa"]
    assert names[20:] == ["b_separation", "b_alignment", "b_cohesion", "b_goal", "b_obstacle"]
    time25 = _problem(phase2_data, sim, controller=ControllerSpec("time"))
    assert time25.dim == 25 and parameter_names(ControllerSpec("time"))[:4] == [
        "A_separation_t", "A_separation_t2", "A_separation_sin", "A_separation_cos"]


def test_value_and_gradient_match_the_simulator(phase2_data, sim):
    data_dir, _, cfg = phase2_data
    p = _problem(phase2_data, sim, hard=False, eta=0.4)
    theta = _theta()
    f, g = p.f_and_grad(theta)
    assert f == pytest.approx(p.f(theta), rel=1e-12)
    batch, _ = load_split("tiny_p2", sim, cfg, data_dir)
    spec = SimSpec(sim, ADAPTIVE, hard=False, horizon=T)
    mu = jnp.asarray(load_frozen()["mu_z_fi"])
    v, g_ref = rollout.loss_and_grad(jnp.asarray(theta), episodes_from_batch(batch), spec, 0.4, mu)
    assert f == pytest.approx(float(v), rel=1e-12)
    np.testing.assert_allclose(g, np.asarray(g_ref), rtol=1e-10)


@pytest.mark.parametrize("hard,eta", [(False, 0.4), (False, 0.05), (True, 0.0)])
def test_gradient_matches_central_differences(phase2_data, sim, hard, eta):
    p = _problem(phase2_data, sim, hard=hard, eta=eta)
    theta = _theta(seed=1)
    _, g = p.f_and_grad(theta)
    d = np.random.default_rng(2).standard_normal(25)
    d /= np.linalg.norm(d)
    h = 1e-6
    fd = (p.f(theta + h * d) - p.f(theta - h * d)) / (2 * h)
    assert float(g @ d) == pytest.approx(fd, rel=1e-4, abs=1e-8)


def test_warm_start_equals_the_fixed_rule(phase2_data, sim):
    b = load_frozen()["b_hand"]
    adaptive = _problem(phase2_data, sim)
    fixed = _problem(phase2_data, sim, controller=ControllerSpec("fixed"))
    theta0 = np.asarray(warm_start(jnp.asarray(b), ADAPTIVE))
    assert adaptive.f(theta0) == pytest.approx(fixed.f(b), rel=1e-12)   # A = 0: no regularization either


def test_warm_up_runs_once_per_compiled_function(phase2_data, sim):
    p1 = _problem(phase2_data, sim, hard=False, eta=0.2)
    p1.prepare([3], grad=True)
    size = len(sp_module._WARMED)
    p2 = _problem(phase2_data, sim, hard=False, eta=0.1)     # same spec and shapes, other eta
    p2.prepare([3], grad=True)
    assert len(sp_module._WARMED) == size
