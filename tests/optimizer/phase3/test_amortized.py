"""optimizer.amortized: maps, proximal problems, anytime search, the ridge model, fine-tuning, oracle, report math."""

import math

import numpy as np
import pytest

from optimizer import amortized as am
from optimizer.swarm_problem import swarm_problem
from swarm.datasets import get_split
from swarm.descriptors import DescriptorScaler, map_descriptor, map_spec_from_batch

T = 30


def _maps(exp3_data, sim, split="e3_train", ids=None):
    data_dir, _, cfg = exp3_data
    return am.split_maps(split, sim, cfg, data_dir, ids)


def test_split_maps_and_map_specs(exp3_data, sim):
    data_dir, _, cfg = exp3_data
    maps = _maps(exp3_data, sim)
    batch, meta = get_split("e3_train", sim, cfg, data_dir)
    assert [m.map_id for m in maps] == [0, 1, 2, 3]
    for m in maps:
        assert len(m.adapt) == 2 and len(m.eval) == 2 and not set(m.adapt) & set(m.eval)
        assert set(batch.map_index[list(m.adapt + m.eval)]) == {m.map_id}
        assert m.scenario == meta["map_scenarios"][m.map_id]
        spec = map_spec_from_batch(batch, m.adapt[0])
        assert len(spec.radii) == int(batch.valid[m.adapt[0]].sum())
        assert m.psi == pytest.approx(tuple(map_descriptor(spec, sim, cfg.descriptor_resolution, cfg.gap_cap)))
    assert [m.map_id for m in _maps(exp3_data, sim, ids=[1, 3])] == [1, 3]
    with pytest.raises(ValueError, match="no maps"):
        _maps(exp3_data, sim, ids=[7])
    with pytest.raises(ValueError, match="adapt"):
        _maps(exp3_data, sim, split="e3_plain")


def test_proximal_problem(exp3_data, sim):
    data_dir, _, cfg = exp3_data
    m = _maps(exp3_data, sim)[0]
    base = am.map_problem(m, sim, cfg, data_dir, horizon=T)
    direct = swarm_problem("e3_train", am.ADAPTIVE, sim, cfg, data_dir, horizon=T, l2_reg=0.0, episode_indices=m.adapt)
    rng = np.random.default_rng(0)
    x, c = rng.uniform(-1, 1, 25), rng.uniform(-1, 1, 25)
    assert base.rollouts_per_eval == 2 and base.f(x) == pytest.approx(direct.f(x), rel=1e-12)
    prox = am.with_proximal(base, c, 0.3)
    assert prox.f(x) == pytest.approx(base.f(x) + 0.3 * np.sum((x - c) ** 2), rel=1e-12)
    (v0, g0), (v1, g1) = base.f_and_grad(x), prox.f_and_grad(x)
    assert v1 == pytest.approx(v0 + 0.3 * np.sum((x - c) ** 2), rel=1e-12)
    np.testing.assert_allclose(g1 - g0, 0.6 * (x - c), rtol=1e-10, atol=1e-12)
    assert am.with_proximal(base, c, 0.0) is base
    evals = am.map_problem(m, sim, cfg, data_dir, role="eval", horizon=T)
    assert "2 episodes" in evals.name and evals.f(x) != pytest.approx(base.f(x), rel=1e-9)


def test_local_search_budgets_are_prefixes(exp3_data, sim):
    data_dir, _, cfg = exp3_data
    m = _maps(exp3_data, sim)[1]
    problem = am.map_problem(m, sim, cfg, data_dir, horizon=T)
    x0 = am.cold_start(sim)
    big = am.local_search(problem, x0, 60, 0.3, seed=4)
    assert len(big.fs) == 30 and big.rollouts == 60 and np.allclose(big.start, x0)
    assert big.fs[0] == pytest.approx(problem.f(x0), rel=1e-12)              # the start is evaluated first
    theta, value, n = big.best_within(0)
    assert np.allclose(theta, x0) and value is None and n == 0
    assert big.best_within(1)[2] == 0                                       # less than one evaluation
    best = [big.best_within(b)[1] for b in (2, 10, 26, 60)]
    assert best == sorted(best, reverse=True) and best[0] == big.fs[0]      # never worse than the start
    small = am.local_search(problem, x0, 26, 0.3, seed=4)                   # a smaller run = a prefix
    np.testing.assert_allclose(small.xs, big.xs[:13])
    theta_s, value_s, _ = small.best_within(26)
    np.testing.assert_allclose(theta_s, big.best_within(26)[0])
    assert value_s == big.best_within(26)[1]
    zero = am.local_search(problem, x0, 0, 0.3, seed=4)
    assert zero.rollouts == 0 and np.allclose(zero.best_within(0)[0], x0)


# --------------------------------------------------------------------------- #
# the ridge model
# --------------------------------------------------------------------------- #
def test_fit_ridge(sim):
    rng = np.random.default_rng(1)
    lo, hi = am.box(sim)
    psi = rng.normal(size=(40, 6)) * [1, 2, 3, 0.5, 0.0, 4] + [0, 1, 2, 3, 3.4, 5]   # column 4 constant (log N)
    theta_u = rng.uniform(-1, 1, 25)
    W_true = rng.normal(size=(25, 6)) * 0.1
    W_true[:, 4] = 0.0
    Z = DescriptorScaler.fit(psi).transform(psi)
    Y = Z @ W_true.T
    exact = am.fit_ridge(psi, theta_u + Y, theta_u, 1e-12, lo, hi)
    np.testing.assert_allclose(exact.W, W_true, atol=1e-8)                  # recovery without regularization
    np.testing.assert_allclose(exact.predict(psi), np.clip(theta_u + Y, lo, hi), atol=1e-8)

    noisy = theta_u + Y + 0.05 * rng.normal(size=Y.shape)
    model = am.fit_ridge(psi, noisy, theta_u, 2.0, lo, hi)
    s = (noisy - theta_u).std(axis=0)
    for j in (0, 7, 24):                                                    # brute force: weighted ridge per coordinate
        A = np.vstack([Z / s[j], np.sqrt(2.0) * np.eye(6)])
        rhs = np.concatenate([(noisy - theta_u)[:, j] / s[j], np.zeros(6)])
        np.testing.assert_allclose(model.W[j], np.linalg.lstsq(A, rhs, rcond=None)[0], atol=1e-10)
    assert np.allclose(model.W[:, 4], 0.0) and np.allclose(model.b, 0.0)

    shifted = am.fit_ridge(psi, noisy + 0.3, theta_u, 2.0, lo, hi, intercept=True)
    np.testing.assert_allclose(shifted.b, (noisy + 0.3 - theta_u).mean(axis=0))
    np.testing.assert_allclose(shifted.W, am.fit_ridge(psi, noisy + 0.3, theta_u, 2.0, lo, hi).W, atol=1e-9)

    far = model.predict(psi[0] + 1e4)                                       # predictions stay in the box
    assert np.all(far >= lo) and np.all(far <= hi)
    restored = am.AmortizedModel.from_dict(model.to_dict())
    np.testing.assert_allclose(restored.predict(psi), model.predict(psi))
    with pytest.raises(ValueError, match="non-negative"):
        am.fit_ridge(psi, noisy, theta_u, -1.0, lo, hi)
    with pytest.raises(ValueError, match="one descriptor row"):
        am.fit_ridge(psi[:5], noisy, theta_u, 1.0, lo, hi)


# --------------------------------------------------------------------------- #
# fine-tuning and the oracle
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def model(exp3_data, sim):
    data_dir, _, cfg = exp3_data
    maps = _maps(exp3_data, sim)
    theta_u = am.cold_start(sim) + 0.1
    solved = [am.solve_map(m, theta_u, 0.05, 16, 0.3, 0, sim, cfg, data_dir, horizon=T) for m in maps]
    for r in solved:
        assert r["rollouts"] == 16 and r["objective_best"] <= r["objective_start"]
    lo, hi = am.box(sim)
    return am.fit_ridge([r["psi"] for r in solved], [r["theta_star"] for r in solved], theta_u, 1.0, lo, hi)


def test_finetune_rows(exp3_data, sim, model):
    data_dir, _, cfg = exp3_data
    m = _maps(exp3_data, sim, "e3_test")[0]
    rows = am.finetune_map(m, model, am.METHODS, [0, 4, 16], 0.3, 0, sim, cfg, data_dir, horizon=T)
    by = {(r["method"], r["budget"]): r for r in rows}
    assert {k for k in by if k[0] in ("U-0", "A-0")} == {("U-0", 0), ("A-0", 0)}
    for method in am.FINE_TUNED:
        assert [by[(method, b)]["rollouts_used"] for b in (0, 4, 16)] == [0, 4, 16]
        vals = [by[(method, b)]["objective_adapt"] for b in (4, 16)]
        assert vals[1] <= vals[0]
    starts = am.starts_for(m, model, sim)
    np.testing.assert_allclose(by[("FT-A", 0)]["theta"], starts["A"])
    np.testing.assert_allclose(by[("FT-cold", 0)]["theta"], starts["cold"])
    assert by[("FT-U", 0)]["task_loss"] == by[("U-0", 0)]["task_loss"]
    direct = am.evaluate_on(m, np.asarray(by[("FT-A", 16)]["theta"]), sim, cfg, data_dir, horizon=T)
    assert by[("FT-A", 16)]["task_loss"] == pytest.approx(direct["task_loss"], rel=1e-12)


def test_oracle(exp3_data, sim, model):
    data_dir, _, cfg = exp3_data
    m = _maps(exp3_data, sim, "e3_test")[1]
    rec = am.oracle_map(m, model, 16, 0.3, 0, sim, cfg, data_dir, horizon=T)
    assert rec["best_start"] == min(rec["objective_adapt_by_start"], key=rec["objective_adapt_by_start"].get)
    assert rec["rollouts"] == 3 * 16 and rec["budget_per_start"] == 16
    direct = am.evaluate_on(m, np.asarray(rec["theta"]), sim, cfg, data_dir, horizon=T)
    assert rec["task_loss"] == pytest.approx(direct["task_loss"], rel=1e-12)


# --------------------------------------------------------------------------- #
# report quantities
# --------------------------------------------------------------------------- #
def _row(method, budget, loss, map_id=0, split="s"):
    return {"map_id": map_id, "split": split, "scenario": "open", "method": method, "budget": budget, "task_loss": loss,
            "success_and_collision_free": 0.5}


def test_report_quantities():
    rows = [_row("U-0", 0, 1.3), _row("A-0", 0, 1.15), _row("FT-U", 0, 1.3), _row("FT-U", 200, 1.2),
            _row("FT-U", 800, 1.05), _row("FT-A", 0, 1.15), _row("FT-A", 200, 1.08), _row("FT-A", 800, 1.0)]
    rep = am.map_report(rows, {"task_loss": 1.0}, 1.1)
    assert rep["target"] == pytest.approx(1.1) and rep["delta_U"] == pytest.approx(0.3)
    assert rep["delta_A"] == pytest.approx(0.15)
    assert rep["budget_to_target:FT-A"] == 200 and rep["budget_to_target:FT-U"] == 800
    assert rep["budget_to_target:U-0"] == math.inf and rep["budget_to_target:A-0"] == math.inf
    assert am.break_even(3200 * 96, 800, 200) == pytest.approx(3200 * 96 / 600)
    assert am.break_even(1000, 200, 800) is None and am.break_even(1000, math.inf, 200) is None
    assert am.break_even(None, 800, 200) is None
    assert am.map_report(rows, None, 1.1) == {"map_id": 0, "split": "s", "scenario": "open"}
    q = am.quantiles([1, 2, 3, 4, None, float("inf")])
    assert q["median"] == 2.5 and q["n"] == 4 and am.quantiles([])["median"] is None
