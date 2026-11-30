import time

import numpy as np
import pytest

from optimizer.budget import Budget
from optimizer.diffevo import alpha_schedule, ddim_step, diffusion_evolution, estimate_x0, fitness_weights
from optimizer.problem import Problem, rosenbrock, sphere, step_sphere
from optimizer.random_search import random_search


# --------------------------------------------------------------------------- #
# Building blocks
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("kind", ["cosine", "linear"])
def test_alpha_schedule_runs_from_clean_to_noisy(kind):
    a = alpha_schedule(10, kind)
    assert a.shape == (11,)
    assert np.all(np.diff(a) < 0)                         # alpha_0 cleanest ... alpha_R noisiest
    assert a[0] == pytest.approx(1 - 1e-3) and a[-1] == pytest.approx(1e-3)
    with pytest.raises(ValueError):
        alpha_schedule(0)
    with pytest.raises(ValueError):
        alpha_schedule(5, "quadratic")


def test_fitness_weights_favor_low_loss_and_are_scale_free():
    f = np.array([1.0, 2.0, 3.0, 10.0])
    g = fitness_weights(f, 0.5)
    assert g[0] == 1.0 and np.all(np.diff(g) < 0) and np.all(g > 0)
    np.testing.assert_allclose(fitness_weights(1000 * f + 7, 0.5), g)   # invariant to affine rescaling
    np.testing.assert_array_equal(fitness_weights(np.zeros(4), 0.5), 1.0)


def test_x0_estimate_limits():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(6, 3))
    g = np.array([1.0, 0.5, 0.2, 0.1, 0.1, 0.05])
    # flat kernel (alpha -> 0): every target is the fitness-weighted population mean
    # (sqrt(alpha) = 3e-5 still tilts the kernel slightly, hence the tolerance)
    x0 = estimate_x0(z, g, 1e-9)
    np.testing.assert_allclose(x0, np.tile(g @ z / g.sum(), (6, 1)), atol=1e-3)
    # narrow kernel (alpha -> 1): each individual's target is itself
    np.testing.assert_allclose(estimate_x0(z, g, 1 - 1e-9), z, atol=1e-6)


def test_ddim_step_without_noise_lands_on_the_target_when_alpha_is_one():
    rng = np.random.default_rng(0)
    z, x0 = rng.normal(size=(5, 2)), rng.normal(size=(5, 2))
    np.testing.assert_allclose(ddim_step(z, x0, 0.5, 1.0, 0.0, rng), x0)
    out = ddim_step(z, x0, 0.3, 0.6, 1.0, np.random.default_rng(1))
    assert out.shape == z.shape and np.all(np.isfinite(out))


# --------------------------------------------------------------------------- #
# Optimizer
# --------------------------------------------------------------------------- #
def test_exact_budget_with_partial_final_population():
    r = diffusion_evolution(sphere(), Budget(max_evals=300), seed=0)
    assert r.n_evals == 300
    assert r.info["popsize"] == 40 and r.info["rounds_done"] == 7 and r.info["final_population_evaluated"] == 20
    assert np.all(np.abs(r.history["x"]) <= 4.0)


def test_seeded():
    a = diffusion_evolution(sphere(), Budget(max_evals=80), seed=3)
    b = diffusion_evolution(sphere(), Budget(max_evals=80), seed=3)
    c = diffusion_evolution(sphere(), Budget(max_evals=80), seed=4)
    np.testing.assert_array_equal(a.history["x"], b.history["x"])
    assert not np.array_equal(a.history["x"], c.history["x"])


@pytest.mark.parametrize("make", [sphere, rosenbrock, step_sphere], ids=["sphere", "rosenbrock", "step"])
def test_beats_random_search_at_the_exp1_budget(make):
    de = [diffusion_evolution(make(), Budget(max_evals=300), seed=s).f_best for s in range(5)]
    rs = [random_search(make(), Budget(max_evals=300), seed=s).f_best for s in range(5)]
    assert np.median(de) < np.median(rs)


def test_population_contracts_onto_the_optimum():
    r = diffusion_evolution(sphere(), Budget(max_evals=400), seed=0)
    assert r.f_best < 0.5 and r.info["final_spread"] < 1.0


def test_invalid_settings():
    with pytest.raises(ValueError, match="popsize"):
        diffusion_evolution(sphere(), Budget(max_evals=50), popsize=1)
    with pytest.raises(ValueError, match="too small"):
        diffusion_evolution(sphere(), Budget(max_evals=30), popsize=40)
    with pytest.raises(ValueError, match="rounds"):
        diffusion_evolution(sphere(), Budget(max_seconds=1.0))


def test_time_budget_with_explicit_rounds():
    def slow(X):
        time.sleep(0.02)
        return np.sum(X**2, axis=1)

    p = Problem("slow", np.full(5, -4.0), np.full(5, 4.0), slow)
    r = diffusion_evolution(p, Budget(max_seconds=0.1), seed=0, popsize=10, rounds=50)
    assert r.info["rounds_done"] < 50 and r.n_evals % 10 == 0 and r.n_evals >= 10


def test_three_dimensions_and_linear_schedule():
    p = Problem("sphere3", np.full(3, -4.0), np.full(3, 4.0), lambda X: np.sum((X - 1) ** 2, axis=1))
    r = diffusion_evolution(p, Budget(max_evals=120), seed=0, popsize=20, schedule="linear")
    assert r.history["x"].shape == (120, 3) and r.info["schedule"] == "linear"
