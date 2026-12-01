"""visualization.results end to end on tiny Exp1 / Exp2 / Exp3 runs, and its helpers."""

import json

import numpy as np
import pytest
import yaml

from optimizer import run as phase1_run
from optimizer import run_adaptive
from optimizer import run_amortized as ra
from swarm.datasets import build_split, parse_data_config, save_split
from visualization import collect as C
from visualization import figures as F
from visualization import results as R

T = 30


@pytest.fixture(scope="module")
def tiny(tmp_path_factory, sim, data_cfg):
    """Splits (8 agents) and tiny runs of all three phases, registered like the phase scripts do."""
    root = tmp_path_factory.mktemp("viz")
    raw = dict(data_cfg.raw)
    plain = lambda n, mix="train_id", per=1: {"mixture": mix, "n_maps": n, "episodes_per_map": per, "n_agents": 8}
    roles = lambda n: plain(n, per=4) | {"roles": {"adapt": 2, "eval": 2}}
    raw["splits"] = {"v_train": plain(4), "v_test": plain(6), "v_single": plain(1, "bottleneck_only", 4),
                     "v3_train": roles(4), "v3_val": roles(2), "v3_test": roles(2)}
    (root / "data.yaml").write_text(yaml.safe_dump(raw))
    cfg = parse_data_config(raw)
    for name in raw["splits"]:
        batch, meta = build_split(cfg.split(name), sim, cfg)
        save_split(batch, meta, root / "data")
    results = root / "results"
    data = ["--data-dir", str(root / "data"), "--data-config", str(root / "data.yaml"), "--horizon", str(T),
            "--results-root", str(results)]

    def register(tag, runs, **files):
        d = results / "experiments" / tag
        d.mkdir(parents=True, exist_ok=True)
        (d / "runs.txt").write_text("".join(f"{r}\n" for r in runs))
        for name, value in files.items():
            (d / name).write_text(f"{value}\n")

    p1 = ["--split", "v_train", "--validate", "v_train", "--evals", "8", *data]
    runs1 = [phase1_run.main(p1 + ["--method", m, "--seed", str(s), "--tag", "t1"])
             for m in ("cmaes", "random") for s in (0, 1)]
    runs1.append(phase1_run.main(p1 + ["--method", "cmaes", "--mask", "no_alignment_cohesion", "--tag",
                                       "t1_no_alignment_cohesion"]))
    pi_run = phase1_run.main(p1 + ["--method", "cmaes", "--p", "0.25", "--tag", "t1_pi"])   # p < 1: left out
    register("t1", runs1 + [pi_run])

    p2 = ["--split", "v_train", "--validate", "v_train", "--no-time-limit", "--init", str(runs1[0]), *data]
    runs2 = [run_adaptive.main(p2 + ["--method", "cmaes", "--evals", "13", "--start", str(s), "--seed", str(s),
                                     "--tag", "t2_matrix"]) for s in (1, 2)]
    runs2.append(run_adaptive.main(p2 + ["--method", "lbfgsb", "--evals", "3", "--tag", "t2_matrix"]))
    runs2.append(run_adaptive.main(p2 + ["--method", "cmaes", "--evals", "13", "--controller", "time",
                                         "--tag", "t2_time"]))
    runs2.append(run_adaptive.main([a if a != "v_train" else "v_single" for a in p2[:2]] + p2[2:]
                                   + ["--method", "cmaes", "--evals", "13", "--tag", "t2_h3"]))
    register("t2", runs2, **{"theta_U.txt": runs2[0]})

    solves = ra.main(["solve", "--theta-u", str(runs2[0]), "--split", "v3_train", "--budget", "16", *data])
    model = ra.main(["fit", "--solves", str(solves), "--val-split", "v3_val", "--lambdas", "1", *data])
    ft = ra.main(["finetune", "--model", str(model), "--split", "v3_test", "--budgets", "0,4,16", *data])
    orc = ra.main(["oracle", "--model", str(model), "--split", "v3_test", "--budget", "16", *data])
    register("t3", [], **{"model.txt": model, "finetune_v3_test.txt": ft, "oracle_v3_test.txt": orc})
    return {"root": root, "results": results, "data": data, "runs1": runs1, "runs2": runs2, "pi_run": pi_run}


@pytest.fixture(scope="module")
def figures(tiny):
    out = R.main(["--exp1-tag", "t1", "--exp2-tag", "t2", "--exp3-tag", "t3", "--splits", "v_test",
                  "--anim-split", "v_test", "--stride", "15", "--fps", "5", "--tag", "viz", *tiny["data"]])
    return out


def test_every_figure_is_written(figures):
    for name in ("convergence", "wallclock", "test_metrics", "trajectories"):
        for phase in ("phase1", "phase2", "phase3"):
            assert (figures / phase / f"{name}.png").exists(), (phase, name)
    assert (figures / "phase1" / "weights.png").exists() and (figures / "phase2" / "weights_heatmap.png").exists()
    assert (figures / "phase3" / "gaps.png").exists()
    for phase in ("phase1", "phase2", "phase3"):
        assert list((figures / phase / "animations").glob("*.gif")), phase
    assert len(list((figures / "demo").glob("demo_*.gif"))) == 1
    index = (figures / "index.md").read_text()
    for heading in ("## Exp1", "## Exp2", "## Exp3", "## Demo"):
        assert heading in index
    assert "phase1/convergence.png" in index and "| Rule | Run | Selection |" in index


def test_runs_rules_and_metrics(figures, tiny, sim):
    p1 = C.load_phase1(tiny["results"], "t1")
    assert set(p1.groups) == {"cmaes", "random", "cmaes_no_alignment_cohesion"}          # the p < 1 run left out
    assert all(str(tiny["pi_run"]) != str(r["dir"]) for runs in p1.groups.values() for r in runs)
    for key, runs in p1.groups.items():
        best = min(runs, key=lambda r: (-r["validation"]["success_and_collision_free"], r["validation"]["task_loss"]))
        assert p1.best[key]["dir"] == best["dir"]
    p2 = C.load_phase2(tiny["results"], "t2")
    assert list(p2.groups) == ["cmaes_hard", "lbfgsb_hard", "cmaes_hard_time", "cmaes_hard_h3"]
    assert len(p2.groups["cmaes_hard"]) == 2 and p2.theta_u_dir == tiny["runs2"][0]
    np.testing.assert_allclose(p2.b_f_star, json.loads((tiny["runs1"][0] / "result.json").read_text())["info"]
                               ["logits_all"])
    names = {r.key: r.name for r in p2.rules(sim)}
    assert names["cmaes_hard_time"].startswith("Time-25") and names["cmaes_hard_h3"].startswith("H3")
    metrics = json.loads((figures / "metrics.json").read_text())
    assert sum(k.startswith("exp1:") for k in metrics) == 5 and sum(k.startswith("exp2:") for k in metrics) == 5
    assert set(metrics["hand_tuned"]) == {"v_test"}


def test_phase3_traces_and_rules(tiny):
    p3 = C.load_phase3(tiny["results"], "t3")
    rec = p3.finetune["v3_test"][0]
    for method in ("FT-cold", "FT-U", "FT-A"):
        tr = rec["traces"][method]
        assert len(tr["f"]) == len(tr["t"]) == 8 and tr["t"] == sorted(tr["t"]) and tr["seconds"] >= 0
    assert all("trace" in s and len(s["trace"]["f"]) == 8 for s in p3.solves)
    assert all("seconds" in o for o in p3.oracle["v3_test"].values())
    rules = p3.map_rules("v3_test", rec["map_id"])
    assert [r.key for r in rules] == ["U-0", "A-0", "FT-cold", "FT-U", "FT-A", "oracle"]
    top = [r for r in rec["rows"] if r["method"] == "FT-A" and r["budget"] == 16][0]
    np.testing.assert_allclose(rules[4].theta, top["theta"])


def test_helpers():
    grid = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    out = F.on_grid([1.0, 3.0], [5.0, 2.0], grid, until=4.0)
    assert np.isnan(out[0]) and list(out[1:5]) == [5.0, 5.0, 2.0, 2.0] and np.isnan(out[5])
    assert np.isnan(F.on_grid([1.0, 3.0], [5.0, 2.0], grid)[4])                          # default: stop at the end
    assert list(F.best_so_far([3, 1, 2, 0.5])) == [3, 1, 1, 0.5]
    assert C.cell_style("lbfgsb_fixed_soft") == ("L-BFGS-B, fixed soft", C.ORANGE, "--")
    assert C.cell_style("cmaes_continuation_time")[0] == "Time-25 (CMA-ES, continuation)"


def test_pick_episodes():
    split = C.SplitData("s", None, {}, ["a", "a", "a", "b", "b"], 30)
    losses = np.array([[0.5, 0.9, 0.1, 0.3, 0.7], [0.5, 0.9, 0.1, 0.3, 0.7]])
    assert C.pick_episodes(split, losses, 1, "first") == [0, 3]
    assert C.pick_episodes(split, losses, 1, "hardest") == [1, 4]
    assert C.pick_episodes(split, losses, 1, "median") == [0, 4]
    assert C.pick_episodes(split, losses, 2, "first") == [0, 1, 3, 4]


def test_newest_tag_and_missing(tiny, tmp_path):
    assert C.newest_tag(tiny["results"], "t", "model.txt") == "t3"
    assert C.newest_tag(tmp_path, "exp1_", "runs.txt") is None
    with pytest.raises(SystemExit, match="no phase results"):
        R.main(["--results-root", str(tmp_path)])
    with pytest.raises(SystemExit, match="no results/experiments/nope"):
        C.load_phase1(tiny["results"], "nope")
