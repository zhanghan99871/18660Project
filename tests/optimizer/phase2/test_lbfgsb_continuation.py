"""L-BFGS-B, the resumable CMA-ES runner and the continuation driver on analytic problems."""

import time

import numpy as np
import pytest

from optimizer.budget import Budget
from optimizer.cmaes import CMAES, cmaes
from optimizer.continuation import Stage, make_schedule, optimize_schedule
from optimizer.lbfgsb import lbfgsb
from optimizer.problem import Problem, flat, rosenbrock, sphere


# --------------------------------------------------------------------------- #
# L-BFGS-B
# --------------------------------------------------------------------------- #
def test_lbfgsb_solves_rosenbrock_and_counts_gradient_calls():
    r = lbfgsb(rosenbrock(), Budget(max_evals=300), x0=np.zeros(5))
    assert r.f_best < 1e-8 and r.n_evals == r.n_grad_calls < 300
    assert r.info["messages"][0].startswith("CONVERGENCE")
    np.testing.assert_allclose(r.x_best, np.ones(5), atol=1e-4)


def test_lbfgsb_respects_the_box():
    r = lbfgsb(sphere(center=np.full(5, 6.0)), Budget(max_evals=50), x0=np.zeros(5))
    np.testing.assert_allclose(r.x_best, 4.0)
    assert np.all(np.abs(r.history["x"]) <= 4.0)


def test_lbfgsb_stops_exactly_at_the_evaluation_budget():
    r = lbfgsb(rosenbrock(), Budget(max_evals=7), x0=np.zeros(5))
    assert r.n_evals == 7 and r.info["messages"] == ["budget exhausted"]


def test_lbfgsb_time_budget():
    p = rosenbrock()
    base = p.f_and_grad

    def slow(x):
        time.sleep(0.01)
        return base(x)

    p.f_and_grad = slow
    r = lbfgsb(p, Budget(max_seconds=0.1), x0=np.zeros(5))
    assert r.info["messages"][-1] == "budget exhausted" and 3 <= r.n_evals <= 12


def test_lbfgsb_restarts_spend_the_budget():
    r = lbfgsb(sphere(), Budget(max_evals=40), x0=np.zeros(5), restarts=True)
    assert r.n_evals == 40 and r.info["restarts"] >= 1
    r = lbfgsb(sphere(), Budget(max_evals=40), x0=np.zeros(5))
    assert r.n_evals < 40 and r.info["budget_left"] > 0


def test_lbfgsb_needs_a_gradient_and_valid_start():
    with pytest.raises(ValueError, match="gradient"):
        lbfgsb(flat(), Budget(max_evals=5))
    with pytest.raises(ValueError):
        lbfgsb(sphere(), Budget(max_evals=5), x0=np.full(5, 9.0))
    a = lbfgsb(sphere(), Budget(max_evals=5), x0="random", seed=1)
    b = lbfgsb(sphere(), Budget(max_evals=5), x0="random", seed=1)
    np.testing.assert_array_equal(a.history["x"], b.history["x"])


# --------------------------------------------------------------------------- #
# Resumable CMA-ES
# --------------------------------------------------------------------------- #
def test_cmaes_runner_resumes_with_its_state():
    from optimizer.budget import Tracker

    p = sphere()
    runner = CMAES(p, seed=0, x0=np.zeros(5))
    t = Tracker(p, Budget(max_evals=80)).start([runner.popsize])
    runner.run(t, eval_limit=40, final=False)
    assert t.n_evals == 40 and runner.generations == 5
    sigma = runner.es.sigma
    runner.run(t)                                        # continues the same search
    assert t.n_evals == 80 and runner.generations == 10 and runner.es.sigma != sigma
    runner.reset(runner.mean, 0.3)
    assert runner.resets == 1 and runner.es.sigma == pytest.approx(0.3)


def test_cmaes_function_is_unchanged():
    a = cmaes(sphere(), Budget(max_evals=100), seed=0)
    assert a.n_evals == 100 and a.info["generations"] == 12


# --------------------------------------------------------------------------- #
# Schedules and the continuation driver
# --------------------------------------------------------------------------- #
def test_named_schedules(sim):
    assert make_schedule("hard", sim) == (Stage(None, None, 1.0),)
    assert make_schedule("fixed_soft", sim) == (Stage(sim.smoothing.fixed_soft_eta, None, 1.0),)
    cont = make_schedule("continuation", sim)
    assert [s.eta for s in cont] == list(sim.smoothing.eta_schedule)
    assert sum(s.share for s in cont) == pytest.approx(1.0)
    assert [s.horizon for s in make_schedule("horizon", sim)] == [100, 200, None]
    assert cont[0].label == "eta=0.4" and Stage(None, 100, 1).label == "hard,T=100"
    with pytest.raises(ValueError):
        make_schedule("annealing")


def _family(stage):
    """Each stage shifts the optimum: center 1 + eta (hard stage: center 1)."""
    return sphere(center=np.full(5, 1.0 + (stage.eta or 0.0)))


def test_cmaes_continuation_splits_the_budget_on_whole_generations(sim):
    r = optimize_schedule("cmaes", _family, make_schedule("continuation", sim), Budget(max_evals=200),
                          seed=0, x0=np.zeros(5))
    used = [s["evals_used"] for s in r.info["schedule"]]
    assert used == [48, 96, 144, 200]                   # popsize 8: stages end on whole generations
    assert r.n_evals == 200 and r.info["inherit"] == "full"
    np.testing.assert_array_equal(np.unique(r.history["stage"]), [0, 1, 2, 3])
    np.testing.assert_allclose(r.x_best, 1.05, atol=0.25)  # the last stage's optimum


def test_cmaes_mean_only_inheritance(sim):
    r = optimize_schedule("cmaes", _family, make_schedule("continuation", sim), Budget(max_evals=120),
                          seed=0, x0=np.zeros(5), cma_inherit="mean")
    assert r.info["inherit"] == "mean" and r.n_evals == 120


def test_lbfgsb_continuation_restarts_each_stage_from_the_previous_best(sim):
    stages = make_schedule("continuation", sim)
    r = optimize_schedule("lbfgsb", _family, stages, Budget(max_evals=200), x0=np.zeros(5))
    assert r.n_grad_calls == r.n_evals
    per_stage = r.info["schedule"]
    assert all(s["messages"][0].startswith("CONVERGENCE") for s in per_stage)
    np.testing.assert_allclose(r.x_best, 1.05, atol=1e-6)
    # stage k+1 starts where stage k ended
    h = r.history
    for k in range(1, 4):
        first = np.flatnonzero(h["stage"] == k)[0]
        np.testing.assert_allclose(h["x"][first], np.full(5, 1.0 + stages[k - 1].eta), atol=1e-6)


def test_time_budget_shares():
    def slow(stage):
        p = _family(stage)
        base = p.f_pop

        def f_pop(X):
            time.sleep(0.005)
            return base(X)

        p.f_pop = f_pop
        return p

    stages = (Stage(0.4, None, 0.5), Stage(0.1, None, 0.5))
    r = optimize_schedule("cmaes", slow, stages, Budget(max_seconds=0.2), seed=0, x0=np.zeros(5))
    st = r.info["stages"]
    assert st[1]["start_time"] == pytest.approx(0.1, abs=0.03)
    assert r.elapsed == pytest.approx(0.2, abs=0.05)


def test_checkpoints_in_a_schedule_include_the_start(sim):
    truth = lambda x: float(np.sum((x - 1.0) ** 2))
    r = optimize_schedule("cmaes", _family, make_schedule("continuation", sim), Budget(max_evals=160),
                          seed=0, x0=np.zeros(5), checkpoint=truth, checkpoint_every=0.25)
    cps = r.info["checkpoints"]
    assert cps[0]["at"] == "start" and cps[0]["value"] == pytest.approx(5.0)
    assert [c["at"] for c in cps[1:]] == [40.0, 80.0, 120.0, 160.0]
    assert r.info["selected"]["value"] == min(c["value"] for c in cps) < 0.5


def test_invalid_driver_settings(sim):
    with pytest.raises(ValueError, match="method"):
        optimize_schedule("bo", _family, make_schedule("hard"), Budget(max_evals=8))
    with pytest.raises(ValueError, match="positive"):
        optimize_schedule("cmaes", _family, (Stage(None, None, 0.0),), Budget(max_evals=8))
    with pytest.raises(ValueError, match="inherit"):
        optimize_schedule("cmaes", _family, make_schedule("hard"), Budget(max_evals=8), cma_inherit="none")
    with pytest.raises(ValueError, match="f_and_grad"):
        optimize_schedule("lbfgsb", lambda s: flat(), make_schedule("hard"), Budget(max_evals=8))
