"""Tracker additions for phase 2: gradients, paused clock, stages, checkpoints."""

import time

import numpy as np
import pytest

from optimizer.budget import Budget, OptimizeResult, Tracker
from optimizer.problem import Problem, flat, sphere


def test_evaluate_with_grad_counts_and_records():
    t = Tracker(sphere(), Budget(max_evals=5)).start(grad=True)
    f, g = t.evaluate_with_grad(np.zeros(5))
    assert f == 5.0 and np.allclose(g, -2.0)
    t.evaluate(np.ones((2, 5)))
    assert t.n_evals == 3 and t.n_grads == 1 and t.best_f == 0.0
    r = t.result("test", 0)
    assert r.n_grad_calls == 1 and r.n_evals == 3
    with pytest.raises(ValueError, match="no gradient"):
        Tracker(flat(), Budget(max_evals=2)).start().evaluate_with_grad(np.zeros(5))


def test_bad_gradient_shape_is_rejected():
    p = sphere()
    p.f_and_grad = lambda x: (0.0, np.zeros(3))
    with pytest.raises(ValueError, match="gradient of shape"):
        Tracker(p, Budget(max_evals=2)).start().evaluate_with_grad(np.zeros(5))


def test_paused_time_is_excluded_and_nests():
    t = Tracker(sphere(), Budget(max_seconds=10)).start()
    with t.paused():
        time.sleep(0.05)
        with t.paused():
            time.sleep(0.05)
        frozen = t.elapsed
        time.sleep(0.02)
        assert t.elapsed == frozen                     # the clock does not move while paused
    assert t.elapsed < 0.05


def test_stages_reset_the_best_and_mark_the_history():
    calls = []
    a = sphere()
    b = sphere(center=np.full(5, -1.0))
    b.warmup = lambda sizes: (calls.append(sizes), time.sleep(0.05))
    t = Tracker(a, Budget(max_evals=10)).start()
    t.evaluate(np.ones((2, 5)))                        # best 0 on stage 0
    t.new_stage(b, batch_sizes=[4], label="second")
    assert t.best_x is None and t.stage == 1 and calls == [[4]]
    assert t.stage_switch_seconds >= 0.05 and t.elapsed < 0.05
    t.evaluate(np.zeros((1, 5)))
    h = t.history()
    np.testing.assert_array_equal(h["stage"], [0, 0, 1])
    np.testing.assert_allclose(h["best_f"], [0.0, 0.0, 5.0])  # restarted at the stage boundary
    r = t.result("test", 0)
    assert [s["index"] for s in r.info["stages"]] == [0, 1]
    assert r.info["stages"][0]["best_f"] == 0.0 and r.info["stages"][1]["label"] == "second"
    assert r.f_best == 5.0                              # result = final stage's best


def test_new_stage_must_keep_the_box():
    t = Tracker(sphere(), Budget(max_evals=4)).start()
    with pytest.raises(ValueError, match="box"):
        t.new_stage(sphere(3))
    with pytest.raises(ValueError, match="box"):
        t.new_stage(sphere(5, low=-2.0))


def test_checkpoints_by_evaluations_are_paused_and_selected():
    seen = []

    def check(x):
        time.sleep(0.02)
        seen.append(x.copy())
        return float(np.sum((x - 0.5) ** 2))          # a different, "validation" objective

    t = Tracker(sphere(), Budget(max_evals=25)).start()
    t.add_checkpoint(np.full(5, 3.0), check(np.full(5, 3.0)))
    t.set_checkpoints(check, every=10)
    rng = np.random.default_rng(0)
    for _ in range(25):
        t.evaluate(rng.uniform(-1, 2, (1, 5)))
    t.finish()
    at = [c["at"] for c in t.checkpoints]
    assert at == ["start", 10.0, 20.0, "final"]
    assert t.elapsed < 0.06 and t.checkpoint_seconds >= 0.06
    r = t.result("test", 0)
    values = [c["value"] for c in r.info["checkpoints"]]
    assert r.info["selected"]["value"] == min(values)
    np.testing.assert_allclose(seen[1], r.info["checkpoints"][1]["x"])


def test_checkpoints_by_time():
    def slow(X):
        time.sleep(0.01)
        return np.sum(X**2, axis=1)

    p = Problem("slow", np.full(2, -1.0), np.full(2, 1.0), slow)
    t = Tracker(p, Budget(max_seconds=0.2)).start()
    t.set_checkpoints(lambda x: float(x @ x), every=0.05)
    while t.can_evaluate(1):
        t.evaluate(np.zeros((1, 2)))
    t.finish()
    numeric = [c["at"] for c in t.checkpoints if c["at"] != "final"]
    assert numeric == pytest.approx([0.05, 0.1, 0.15, 0.2][: len(numeric)]) and len(numeric) >= 3


def test_start_point_can_be_selected():
    t = Tracker(sphere(), Budget(max_evals=4)).start()
    t.add_checkpoint(np.ones(5), 0.0)
    t.set_checkpoints(lambda x: 1.0 + float(x @ x), every=2)
    t.evaluate(np.zeros((4, 5)))
    t.finish()
    assert t.result("test", 0).info["selected"]["at"] == "start"


def test_result_roundtrip_keeps_gradients_and_stages(tmp_path):
    t = Tracker(sphere(), Budget(max_evals=4)).start(grad=True)
    t.evaluate_with_grad(np.zeros(5))
    t.new_stage(sphere(center=np.zeros(5)))
    t.evaluate_with_grad(np.ones(5))
    r = t.result("test", 2)
    r.save(tmp_path)
    back = OptimizeResult.load(tmp_path)
    assert back.n_grad_calls == 2
    np.testing.assert_array_equal(back.history["stage"], [0, 1])
    assert len(back.info["stages"]) == 2
