import numpy as np
import pytest
from scipy.stats import norm

from optimizer.bayesopt import bayesopt, expected_improvement
from optimizer.budget import Budget
from optimizer.problem import Problem, flat, rosenbrock, sphere, step_sphere
from optimizer.random_search import random_search

FAST = dict(gp_restarts=0, n_candidates=2000)      # keeps the tests quick


# --------------------------------------------------------------------------- #
# Expected improvement
# --------------------------------------------------------------------------- #
def test_expected_improvement_properties():
    best = 0.0
    assert expected_improvement(1.0, 0.0, best) == pytest.approx(0.0, abs=1e-12)   # certain, worse
    assert expected_improvement(-1.0, 0.0, best) == pytest.approx(1.0)              # certain, better
    sig = np.array([0.1, 0.5, 1.0])
    assert np.all(np.diff(expected_improvement(0.0, sig, best)) > 0)                # grows with sigma
    mu = np.array([-1.0, 0.0, 1.0])
    assert np.all(np.diff(expected_improvement(mu, 0.5, best)) < 0)                 # shrinks with mu
    assert np.all(expected_improvement(np.linspace(-3, 3, 50), 0.7, best) >= 0)


def test_expected_improvement_matches_monte_carlo():
    rng = np.random.default_rng(0)
    mu, sigma, best = 0.3, 0.8, 0.5
    samples = rng.normal(mu, sigma, 400_000)
    mc = np.mean(np.maximum(best - samples, 0.0))
    assert expected_improvement(mu, sigma, best) == pytest.approx(mc, rel=1e-2)
    z = (best - mu) / sigma
    assert expected_improvement(mu, sigma, best) == pytest.approx((best - mu) * norm.cdf(z) + sigma * norm.pdf(z))


# --------------------------------------------------------------------------- #
# Optimization behavior
# --------------------------------------------------------------------------- #
def test_initial_design_is_a_spread_sobol_set_in_the_box():
    r = bayesopt(sphere(), Budget(max_evals=10), seed=0, n_init=10, **FAST)
    X = r.history["x"]
    assert r.n_evals == 10 and np.all(np.abs(X) <= 4.0)
    assert len({tuple(x) for x in np.round(X, 9)}) == 10
    for k in range(5):                                       # both halves of every axis are covered
        assert np.any(X[:, k] < 0) and np.any(X[:, k] > 0)


@pytest.mark.parametrize("make", [sphere, rosenbrock], ids=["sphere", "rosenbrock"])
def test_bo_beats_random_search_with_a_small_budget(make):
    for seed in range(3):
        bo = bayesopt(make(), Budget(max_evals=30), seed=seed, **FAST)
        rs = random_search(make(), Budget(max_evals=30), seed=seed)
        assert bo.f_best < rs.f_best


def test_no_point_is_evaluated_twice_and_all_stay_in_the_box():
    r = bayesopt(step_sphere(), Budget(max_evals=30), seed=1, **FAST)
    X = r.history["x"]
    d = np.linalg.norm(X[:, None] - X[None], axis=-1) + np.eye(len(X)) * 1e9
    assert d.min() > 1e-9
    assert np.all(np.abs(X) <= 4.0)


def test_bo_is_seeded_and_reports_the_model():
    a = bayesopt(sphere(), Budget(max_evals=16), seed=3, **FAST)
    b = bayesopt(sphere(), Budget(max_evals=16), seed=3, **FAST)
    np.testing.assert_allclose(a.history["x"], b.history["x"])
    assert len(a.info["length_scales_unit_cube"]) == 5 and a.info["noise_level"] > 0
    assert a.info["timers"]["gp_fit"] > 0 and a.info["timers"]["acquisition"] > 0


def test_learned_noise_handles_a_discontinuous_objective():
    r = bayesopt(step_sphere(), Budget(max_evals=25), seed=0, **FAST)
    assert np.isfinite(r.f_best) and r.f_best <= r.history["f"][:10].min()


def test_budget_smaller_than_initial_design():
    r = bayesopt(sphere(), Budget(max_evals=4), seed=0, n_init=10, **FAST)
    assert r.n_evals == 4 and r.info["n_init"] == 4


def test_log_transform():
    shifted = sphere()
    shifted.f_pop = lambda X, base=shifted.f_pop: base(X) + 1.0
    r = bayesopt(shifted, Budget(max_evals=15), seed=0, log_y=True, **FAST)
    assert r.f_best >= 1.0
    with pytest.raises(ValueError, match="positive"):
        bayesopt(flat(), Budget(max_evals=12), seed=0, n_init=10, log_y=True, **FAST)


def test_bo_works_in_three_dimensions():
    p = Problem("sphere3", np.full(3, -4.0), np.full(3, 4.0), lambda X: np.sum((X - 1) ** 2, axis=1))
    r = bayesopt(p, Budget(max_evals=20), seed=0, **FAST)
    assert r.history["x"].shape == (20, 3) and r.f_best < 2.0
