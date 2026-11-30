import time

import numpy as np
import pytest

from optimizer.budget import Budget
from optimizer.cmaes import cmaes, default_popsize
from optimizer.problem import Problem, flat, sphere
from optimizer.random_search import random_search


# --------------------------------------------------------------------------- #
# Random search
# --------------------------------------------------------------------------- #
def test_random_search_uses_exact_budget_inside_the_box():
    r = random_search(sphere(), Budget(max_evals=21), seed=0, batch_size=8)
    assert r.n_evals == 21
    assert np.all(np.abs(r.history["x"]) <= 4.0)


def test_random_search_is_seeded():
    a = random_search(sphere(), Budget(max_evals=10), seed=1)
    b = random_search(sphere(), Budget(max_evals=10), seed=1)
    c = random_search(sphere(), Budget(max_evals=10), seed=2)
    np.testing.assert_array_equal(a.history["x"], b.history["x"])
    assert not np.array_equal(a.history["x"], c.history["x"])


# --------------------------------------------------------------------------- #
# CMA-ES
# --------------------------------------------------------------------------- #
def test_default_population_sizes_match_the_doc():
    assert default_popsize(5) == 8 and default_popsize(3) == 7 and default_popsize(25) == 13


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_cmaes_converges_on_the_5d_sphere(seed):
    r = cmaes(sphere(), Budget(max_evals=300), seed=seed)
    assert r.f_best < 0.05
    np.testing.assert_allclose(r.x_best, np.ones(5), atol=0.25)


def test_cmaes_spends_exactly_the_budget_with_a_partial_last_generation():
    r = cmaes(sphere(), Budget(max_evals=300), seed=0)
    assert r.n_evals == 300
    assert r.info["popsize"] == 8 and r.info["generations"] == 37      # 37 * 8 + 4 = 300


def test_cmaes_stays_in_the_box_when_the_optimum_is_outside():
    r = cmaes(sphere(center=np.full(5, 6.0)), Budget(max_evals=200), seed=0)
    assert np.all(r.history["x"] <= 4.0) and np.all(r.history["x"] >= -4.0)
    # boundary optimum is 20; BoundTransform approaches box edges asymptotically
    assert r.f_best < 5 * 2.0**2 + 1.0
    assert np.all(r.x_best > 3.5)


def test_cmaes_is_seeded():
    a = cmaes(sphere(), Budget(max_evals=40), seed=4)
    b = cmaes(sphere(), Budget(max_evals=40), seed=4)
    c = cmaes(sphere(), Budget(max_evals=40), seed=5)
    np.testing.assert_array_equal(a.history["x"], b.history["x"])
    assert not np.array_equal(a.history["x"], c.history["x"])


def test_cmaes_seed_zero_is_reproducible():
    """cma treats its own seed 0 as 'use the clock'; our seed 0 must still reproduce."""
    a = cmaes(sphere(), Budget(max_evals=16), seed=0)
    b = cmaes(sphere(), Budget(max_evals=16), seed=0)
    np.testing.assert_array_equal(a.history["x"], b.history["x"])


def test_cmaes_start_points():
    r = cmaes(sphere(), Budget(max_evals=8), seed=0, x0="center")
    assert r.info["start_points"][0] == [0.0] * 5
    r = cmaes(sphere(), Budget(max_evals=8), seed=0, x0=np.full(5, 2.0))
    assert r.info["start_points"][0] == [2.0] * 5
    with pytest.raises(ValueError):
        cmaes(sphere(), Budget(max_evals=8), x0=np.full(5, 9.0))
    with pytest.raises(ValueError):
        cmaes(sphere(), Budget(max_evals=8), x0="middle")


def test_cmaes_restarts_instead_of_leaving_budget_unused():
    r = cmaes(flat(), Budget(max_evals=120), seed=0)
    assert r.n_evals == 120 and r.info["restarts"] >= 1 and r.info["stop_reasons"]
    r = cmaes(flat(), Budget(max_evals=120), seed=0, restarts=False)
    assert r.n_evals < 120 and r.info["restarts"] == 0


def test_cmaes_population_override_and_low_dimension():
    r = cmaes(sphere(3), Budget(max_evals=50), seed=0, popsize=10)
    assert r.info["popsize"] == 10 and r.n_evals == 50


def test_cmaes_respects_a_time_budget():
    def slow(X):
        time.sleep(0.01)
        return np.sum(X**2, axis=1)

    p = Problem("slow_sphere", np.full(5, -4.0), np.full(5, 4.0), slow)
    t0 = time.perf_counter()
    r = cmaes(p, Budget(max_seconds=0.15), seed=0)
    assert time.perf_counter() - t0 < 1.0
    assert r.n_evals % 8 == 0 and r.n_evals >= 8                     # whole generations
