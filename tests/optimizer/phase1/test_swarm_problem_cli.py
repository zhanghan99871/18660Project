"""The swarm objective as a Problem, and the optimizer.run command end to end."""

import json

import jax.numpy as jnp
import numpy as np
import pytest

from optimizer.budget import Budget
from optimizer.cmaes import cmaes
from optimizer.swarm_problem import parameter_names, swarm_problem
from swarm import rollout
from swarm.controllers import MASKS, ControllerSpec, logits_from_weights
from swarm.datasets import load_split
from swarm.model import SimSpec, episodes_from_batch

T = 30
HAND = logits_from_weights([1.5, 1.0, 0.3, 0.7, 3.9], (4.0,) * 5)


def _problem(tiny, sim, **kw):
    data_dir, _, cfg = tiny
    return swarm_problem("tiny_opt", sim=sim, cfg=cfg, data_dir=data_dir, horizon=T, **kw)


# --------------------------------------------------------------------------- #
# Problem adapter
# --------------------------------------------------------------------------- #
def test_fixed_problem_shape_bounds_and_names(tiny_swarm_data, sim):
    p = _problem(tiny_swarm_data, sim)
    assert p.dim == 5 and p.rollouts_per_eval == 4
    np.testing.assert_array_equal(p.lower, -4.0)
    np.testing.assert_array_equal(p.upper, 4.0)
    assert p.info["parameter_names"] == ["b_separation", "b_alignment", "b_cohesion", "b_goal", "b_obstacle"]
    assert p.info["n_agents"] == 8 and p.info["horizon"] == T
    ablation = _problem(tiny_swarm_data, sim, controller=ControllerSpec("fixed", MASKS["no_alignment_cohesion"]))
    assert ablation.dim == 3
    assert ablation.info["parameter_names"] == ["b_separation", "b_goal", "b_obstacle"]


def test_objective_matches_the_simulator(tiny_swarm_data, sim):
    data_dir, _, cfg = tiny_swarm_data
    p = _problem(tiny_swarm_data, sim)
    batch, _ = load_split("tiny_opt", sim, cfg, data_dir)
    eps = episodes_from_batch(batch)
    spec = SimSpec(sim, ControllerSpec("fixed"), horizon=T)
    X = np.stack([HAND, HAND + 0.5, np.zeros(5)])
    expected = np.asarray(rollout.population_loss(jnp.asarray(X), eps, spec, 0.0, None))
    np.testing.assert_allclose(p.f_pop(X), expected, rtol=1e-12)
    assert p.f(HAND) == pytest.approx(float(rollout.loss(jnp.asarray(HAND), eps, spec, 0.0, None)))


def test_smaller_batches_are_padded_to_compiled_sizes(tiny_swarm_data, sim):
    p = _problem(tiny_swarm_data, sim)
    X = np.stack([HAND + 0.1 * k for k in range(5)])
    full = p.f_pop(X)
    p.prepare([8])
    np.testing.assert_allclose(p.f_pop(X[:3]), full[:3], rtol=1e-12)    # padded 3 -> 8
    np.testing.assert_allclose(p.f_pop(X[:1]), full[:1], rtol=1e-12)


def test_other_controllers_and_sizes(tiny_swarm_data, sim):
    adaptive = _problem(tiny_swarm_data, sim, controller=ControllerSpec("adaptive"))
    assert adaptive.dim == 25 and len(parameter_names(ControllerSpec("adaptive"))) == 25
    assert np.isfinite(adaptive.f(np.zeros(25)))
    big = _problem(tiny_swarm_data, sim, n_agents=12)
    assert big.info["n_agents"] == 12 and big.info["regenerated"]
    with pytest.raises(ValueError, match="eta"):
        _problem(tiny_swarm_data, sim, hard=False, eta=0.0)


def test_cmaes_improves_on_the_swarm_objective(tiny_swarm_data, sim):
    p = _problem(tiny_swarm_data, sim)
    r = cmaes(p, Budget(max_evals=24), seed=0)
    assert r.n_evals == 24 and r.n_rollouts == 24 * 4
    assert r.f_best <= r.history["f"][:8].min()
    assert r.compile_seconds > 0


# --------------------------------------------------------------------------- #
# Command line
# --------------------------------------------------------------------------- #
def _run(tiny, tmp_path, *extra):
    from optimizer import run

    data_dir, cfg_path, _ = tiny
    return run.main(["--split", "tiny_opt", "--validate", "tiny_opt", "--data-dir", str(data_dir),
                     "--data-config", str(cfg_path), "--horizon", str(T), "--results-root", str(tmp_path), *extra])


@pytest.mark.parametrize("method,extra", [("random", []), ("cmaes", []), ("bo", ["--n-init", "4"])])
def test_run_writes_results(tiny_swarm_data, tmp_path, method, extra):
    run_dir = _run(tiny_swarm_data, tmp_path, "--method", method, "--evals", "10", "--seed", "1", *extra)
    assert run_dir.parent.name == method and run_dir.name.endswith("_seed1")
    result = json.loads((run_dir / "result.json").read_text())
    assert result["method"] == {"random": "random_search", "cmaes": "cmaes", "bo": "bayesopt"}[method]
    assert result["n_evals"] == 10 and result["n_rollouts"] == 40
    assert len(result["info"]["weights"]) == 5
    with np.load(run_dir / "history.npz") as h:
        assert h["x"].shape == (10, 5) and h["best_f"][-1] == pytest.approx(result["f_best"])
    assert (run_dir / "convergence.png").stat().st_size > 0
    report = json.loads((run_dir / "validation.json").read_text())
    assert report["episodes"] == 4
    assert {"optimized", "hand_tuned"} <= set(report)
    assert 0.0 <= report["optimized"]["success_rate"] <= 1.0


def test_run_ablation_mask(tiny_swarm_data, tmp_path):
    run_dir = _run(tiny_swarm_data, tmp_path, "--method", "cmaes", "--evals", "7",
                   "--mask", "no_alignment_cohesion", "--validate", "none")
    result = json.loads((run_dir / "result.json").read_text())
    assert len(result["x_best"]) == 3 and result["info"]["mask"] == [1, 0, 0, 1, 1]
    w = result["info"]["weights"]
    assert w[1] == 0.0 and w[2] == 0.0 and all(v > 0 for v in (w[0], w[3], w[4]))
    assert not (run_dir / "validation.json").exists()


def test_run_ablation_mask_with_validation(tiny_swarm_data, tmp_path):
    """Regression: validation used to pass all 5 logits to the 3-parameter masked controller."""
    run_dir = _run(tiny_swarm_data, tmp_path, "--method", "random", "--evals", "4", "--mask", "no_alignment")
    report = json.loads((run_dir / "validation.json").read_text())
    assert 0.0 <= report["optimized"]["arrival"] <= 1.0
    assert len(json.loads((run_dir / "result.json").read_text())["x_best"]) == 4
