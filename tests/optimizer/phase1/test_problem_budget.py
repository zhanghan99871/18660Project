import time

import numpy as np
import pytest

from optimizer.budget import Budget, OptimizeResult, Tracker
from optimizer.problem import Problem, flat, rosenbrock, sphere, step_sphere


# --------------------------------------------------------------------------- #
# Problems
# --------------------------------------------------------------------------- #
def test_analytic_minima():
    assert sphere().f(np.ones(5)) == 0.0
    assert rosenbrock().f(np.ones(5)) == 0.0
    assert step_sphere().f(np.ones(5)) == 0.0
    assert np.all(flat().f_pop(np.zeros((3, 5))) == 0.0)
    assert sphere(center=np.full(5, 6.0)).info["x_opt"].tolist() == [4.0] * 5   # clipped to the box


def test_unit_cube_mapping_and_containment():
    p = sphere(3, low=-2.0, high=6.0)
    x = np.array([[-2.0, 2.0, 6.0]])
    np.testing.assert_allclose(p.to_unit(x), [[0.0, 0.5, 1.0]])
    np.testing.assert_allclose(p.from_unit(p.to_unit(x)), x)
    assert p.contains(x) and not p.contains(x + np.array([0, 0, 1e-6]))
    assert p.dim == 3


def test_invalid_box_is_rejected():
    with pytest.raises(ValueError):
        Problem("bad", [0.0, 1.0], [1.0, 1.0], lambda X: np.zeros(len(X)))


# --------------------------------------------------------------------------- #
# Budget and tracker
# --------------------------------------------------------------------------- #
def test_budget_validation():
    with pytest.raises(ValueError):
        Budget()
    with pytest.raises(ValueError):
        Budget(max_evals=0)
    with pytest.raises(ValueError):
        Budget(max_seconds=-1.0)


def test_tracker_counts_evaluations_rollouts_and_best():
    p = sphere()
    p.rollouts_per_eval = 16
    t = Tracker(p, Budget(max_evals=5)).start()
    y = t.evaluate(np.array([[0.0] * 5, [1.0] * 5]))
    np.testing.assert_allclose(y, [5.0, 0.0])
    t.evaluate(np.full((1, 5), 2.0))
    assert t.n_evals == 3 and t.remaining_evals == 2
    assert t.best_f == 0.0 and t.best_x.tolist() == [1.0] * 5
    h = t.history()
    np.testing.assert_allclose(h["best_f"], [5.0, 0.0, 0.0])
    assert h["x"].shape == (3, 5) and np.all(np.diff(h["time"]) >= 0)
    r = t.result("test", seed=3)
    assert r.n_rollouts == 48 and r.n_evals == 3 and r.seed == 3


def test_tracker_refuses_bad_batches():
    t = Tracker(sphere(), Budget(max_evals=2)).start()
    with pytest.raises(ValueError, match="remaining"):
        t.evaluate(np.zeros((3, 5)))
    with pytest.raises(ValueError, match="outside"):
        t.evaluate(np.full((1, 5), 4.5))
    with pytest.raises(ValueError, match="dimension"):
        t.evaluate(np.zeros((1, 4)))
    with pytest.raises(RuntimeError):
        Tracker(sphere(), Budget(max_evals=2)).evaluate(np.zeros((1, 5)))   # not started
    t.evaluate(np.zeros((2, 5)))
    assert t.exhausted and not t.can_evaluate(1)


def test_time_budget_and_warmup_excluded_from_wall_clock():
    def slow(X):
        time.sleep(0.02)
        return np.zeros(len(X))

    calls = []
    p = Problem("slow", np.zeros(2), np.ones(2), slow, warmup=lambda sizes: (calls.append(sizes), time.sleep(0.2)))
    t = Tracker(p, Budget(max_seconds=0.1)).start(batch_sizes=[4, 1, 4])
    assert calls == [[1, 4]] and t.compile_seconds >= 0.2
    assert t.elapsed < 0.1
    while t.can_evaluate(1):
        t.evaluate(np.full((1, 2), 0.5))
    assert t.out_of_time and 3 <= t.n_evals <= 8


def test_timers_accumulate():
    t = Tracker(sphere(), Budget(max_evals=1)).start()
    for _ in range(2):
        with t.time_it("fit"):
            time.sleep(0.01)
    assert t.timers["fit"] >= 0.02


def test_result_save_and_load(tmp_path):
    t = Tracker(sphere(), Budget(max_evals=4)).start()
    t.evaluate(np.random.default_rng(0).uniform(-4, 4, (4, 5)))
    r = t.result("test", 1, {"array": np.arange(3), "nested": {"x": np.float64(2.5)}})
    r.save(tmp_path)
    back = OptimizeResult.load(tmp_path)
    assert back.method == "test" and back.n_evals == 4 and back.f_best == r.f_best
    np.testing.assert_allclose(back.x_best, r.x_best)
    for k in r.history:
        np.testing.assert_allclose(back.history[k], r.history[k])
    assert back.info["array"] == [0, 1, 2] and back.info["nested"]["x"] == 2.5
