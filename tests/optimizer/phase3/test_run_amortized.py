"""optimizer.run_amortized end to end, and phase3.sh, on the tiny Exp3 splits."""

import csv
import json
import os
import subprocess

import numpy as np
import pytest

from optimizer import amortized as am
from optimizer import run_adaptive
from optimizer import run_amortized as ra
from swarm.config import PROJECT_ROOT

T = 30


def _args(exp3_data, root):
    data_dir, cfg_path, _ = exp3_data
    return ["--data-dir", str(data_dir), "--data-config", str(cfg_path), "--results-root", str(root),
            "--horizon", str(T)]


@pytest.fixture(scope="module")
def pipeline(exp3_data, tmp_path_factory):
    root = tmp_path_factory.mktemp("exp3_results")
    common = _args(exp3_data, root)
    solves = ra.main(["solve", "--theta-u", "hand", "--split", "e3_train", "--budget", "16", "--sigma0", "0.3",
                      "--mu", "0.05", *common])
    model = ra.main(["fit", "--solves", str(solves), "--val-split", "e3_val", "--lambdas", "0.1,10", *common])
    tests = {s: ra.main(["finetune", "--model", str(model), "--split", s, "--budgets", "0,4,16", "--sigma0", "0.3",
                         *common]) for s in ("e3_test", "e3_ood")}
    oracle = ra.main(["oracle", "--model", str(model), "--split", "e3_test", "--budget", "16", "--sigma0", "0.3",
                      *common])
    report = ra.main(["report", "--finetune", *map(str, tests.values()), "--oracle", str(oracle), "--solves",
                      str(solves), "--results-root", str(root)])
    return {"root": root, "solves": solves, "model": model, "tests": tests, "oracle": oracle, "report": report,
            "common": common}


def test_solve_outputs_and_resume(pipeline, exp3_data):
    solves, common = pipeline["solves"], pipeline["common"]
    files = sorted(p.name for p in (solves / "maps").glob("*.json"))
    assert files == [f"map_{i:03d}.json" for i in range(4)]
    summary = json.loads((solves / "summary.json").read_text())
    assert summary["maps"] == 4 and summary["rollouts"] == 4 * 16
    meta = json.loads((solves / "theta_u.json").read_text())
    assert meta["mu"] == 0.05 and "hand-tuned" in meta["source"]
    again = ra.main(["solve", "--theta-u", "hand", "--split", "e3_train", "--budget", "16", "--sigma0", "0.3",
                     "--mu", "0.05", "--into", str(solves), "--maps", "1-2", *common])
    assert again == solves and json.loads((solves / "summary.json").read_text())["maps"] == 4
    with pytest.raises(SystemExit, match="settings differ"):
        ra.main(["solve", "--theta-u", "hand", "--split", "e3_train", "--budget", "32", "--into", str(solves),
                 *common])
    with pytest.raises(SystemExit, match="no maps"):
        ra.main(["solve", "--theta-u", "hand", "--split", "e3_train", "--maps", "9", *common])


@pytest.fixture(scope="module")
def fi_run(exp3_data, tmp_path_factory):
    """A tiny fully informed run_adaptive run (p = 1), for theta_U."""
    data_dir, cfg_path, _ = exp3_data
    return run_adaptive.main(["--split", "e3_train", "--validate", "none", "--data-dir", str(data_dir),
                              "--data-config", str(cfg_path), "--horizon", str(T), "--results-root",
                              str(tmp_path_factory.mktemp("fi_run")), "--no-time-limit", "--evals", "13", "--start", "2",
                              "--init", "hand"])


def test_theta_u_from_a_run_or_file(fi_run, tmp_path, sim):
    run = fi_run
    selected = np.asarray(json.loads((run / "result.json").read_text())["info"]["selected_theta"])
    theta, source = ra.load_theta_u(str(run), sim)
    np.testing.assert_allclose(theta, selected)
    pointer = tmp_path / "theta_U.txt"
    pointer.write_text(f"{run}\n")
    np.testing.assert_allclose(ra.load_theta_u(str(pointer), sim)[0], selected)
    assert str(run) in source
    assert ra.theta_u_p(str(pointer)) == 1.0 and ra.theta_u_p("hand") is None


def test_partially_informed_pipeline(exp3_data, fi_run, tmp_path, sim):
    """--p 0.5: every step at p (the PI centering), fit / finetune / oracle take p from the solves and the model."""
    data_dir, _, cfg = exp3_data
    common = _args(exp3_data, tmp_path)
    solves = ra.main(["solve", "--theta-u", "hand", "--split", "e3_train", "--budget", "8", "--p", "0.5",
                      "--n-maps", "2", *common])
    assert json.loads((solves / "theta_u.json").read_text())["p"] == 0.5
    model = ra.main(["fit", "--solves", str(solves), "--val-split", "e3_val", "--lambdas", "1", *common])
    _, data = ra.load_model(model)
    assert ra.model_p(data) == 0.5
    ft = ra.main(["finetune", "--model", str(model), "--split", "e3_test", "--methods", "U-0,FT-U", "--budgets",
                  "0,8", "--n-maps", "1", *common])
    orc = ra.main(["oracle", "--model", str(model), "--split", "e3_test", "--budget", "8", "--n-maps", "1", *common])
    rec, orc_rec = ra._map_records(ft)[0], ra._map_records(orc)[0]
    m = am.split_maps("e3_test", sim, cfg, data_dir, [rec["map_id"]])[0]
    u0 = next(r for r in rec["rows"] if r["method"] == "U-0")
    at_p = am.evaluate_on(m, u0["theta"], sim, cfg, data_dir, horizon=T, p=0.5)
    at_1 = am.evaluate_on(m, u0["theta"], sim, cfg, data_dir, horizon=T, p=1.0)
    assert u0["task_loss"] == pytest.approx(at_p["task_loss"]) and at_p["task_loss"] != pytest.approx(at_1["task_loss"])
    assert orc_rec["task_loss"] == pytest.approx(
        am.evaluate_on(m, orc_rec["theta"], sim, cfg, data_dir, horizon=T, p=0.5)["task_loss"])
    problem = am.map_problem(m, sim, cfg, data_dir, horizon=T, p=0.5)
    first = rec["traces"]["FT-U"]["f"][0]                                  # FT-U starts by evaluating theta_U at p
    assert first == pytest.approx(problem.f(np.asarray(u0["theta"])), rel=1e-5)
    with pytest.raises(SystemExit, match="trained at p = 1"):             # theta_U's centering must match p
        ra.main(["solve", "--theta-u", str(fi_run), "--split", "e3_train", "--p", "0.5", *common])
    with pytest.raises(SystemExit, match="--p must be in"):
        ra.main(["solve", "--theta-u", "hand", "--split", "e3_train", "--p", "0", *common])


def test_fit_selects_lambda_on_validation(pipeline, exp3_data, sim):
    data_dir, _, cfg = exp3_data
    model_dir = pipeline["model"]
    model, data = ra.load_model(model_dir)
    rows = json.loads((model_dir / "selection.json").read_text())
    assert rows[0]["rule"] == "theta_U (U-0)" and len(rows) == 3
    best = min(rows[1:], key=lambda r: r["val_task_loss"])
    assert data["lambda_W"] == best["lambda_W"] and data["mu"] == 0.05 and data["offline_rollouts"] == 64
    val = am.split_maps("e3_val", sim, cfg, data_dir)
    loss = np.mean([am.evaluate_on(m, model.predict(np.asarray(m.psi)), sim, cfg, data_dir, horizon=T)["task_loss"]
                    for m in val])
    assert loss == pytest.approx(best["val_task_loss"], rel=1e-12)
    np.testing.assert_allclose(model.theta_u, am.cold_start(sim))


def test_finetune_oracle_and_report(pipeline):
    rep_dir, tests = pipeline["report"], pipeline["tests"]
    rows = [r for rec in ra._map_records(tests["e3_test"]) for r in rec["rows"]]
    assert {r["method"] for r in rows} == set(am.METHODS) and {r["budget"] for r in rows} == {0, 4, 16}
    oracle = {rec["map_id"]: rec for rec in ra._map_records(pipeline["oracle"])}
    rep = json.loads((rep_dir / "report.json").read_text())
    assert set(rep["splits"]) == {"e3_test", "e3_ood"} and rep["offline_rollouts"] == 64
    test = rep["splits"]["e3_test"]
    for p in test["per_map"]:
        u0 = next(r for r in rows if r["map_id"] == p["map_id"] and r["method"] == "U-0")
        assert p["delta_U"] == pytest.approx(u0["task_loss"] - oracle[p["map_id"]]["task_loss"])
        own = [r for r in rows if r["map_id"] == p["map_id"] and r["method"] == "FT-A"]
        assert p["budget_to_target:FT-A"] == am.budget_to_target(own, 1.1 * oracle[p["map_id"]]["task_loss"])
    flat = test["anytime"]["U-0"]
    assert flat["0"] == flat["16"]                                          # zero-shot: the same at every budget
    assert "budget_to_target" not in rep["splits"]["e3_ood"]                 # no oracle for that split
    md = (rep_dir / "summary.md").read_text()
    assert "## e3_test (2 maps)" in md and "Budget to target" in md and "Delta_U" in md
    assert (rep_dir / "anytime.png").exists() and (rep_dir / "gaps.png").exists()
    with open(rep_dir / "maps.csv") as fh:
        assert len(list(csv.DictReader(fh))) == 4
    with pytest.raises(SystemExit, match="unknown methods"):
        ra.main(["finetune", "--model", str(pipeline["model"]), "--split", "e3_test", "--methods", "FT-X",
                 *pipeline["common"]])


def test_select_sigma(pipeline):
    common, model = pipeline["common"], str(pipeline["model"])
    dirs = [ra.main(["finetune", "--model", model, "--split", "e3_val", "--methods", "FT-U,FT-A", "--budgets", "16",
                     "--sigma0", s, *common]) for s in ("0.1", "0.6")]
    medians = [np.median([r["task_loss"] for rec in ra._map_records(d) for r in rec["rows"] if r["budget"] == 16])
               for d in dirs]
    assert ra.cmd_select(ra._parse(["select", "--finetune", *map(str, dirs)])) == dirs[int(np.argmin(medians))]


def test_phase3_script(exp3_data, tmp_path):
    data_dir, cfg_path, _ = exp3_data
    env = os.environ | {"DATA_DIR": str(data_dir), "DATA_CONFIG": str(cfg_path), "RESULTS_ROOT": str(tmp_path),
                        "HORIZON": str(T), "THETA_U": "hand", "TRAIN_SPLIT": "e3_train", "VAL_SPLIT": "e3_val",
                        "TEST_SPLITS": "e3_test", "MUS": "0.01 0.1", "SIGMAS": "0.2 0.5", "B_MAP": "16",
                        "BUDGETS": "0 4 16", "ORACLE_BUDGET": "16", "LAMBDAS": "1,10"}
    script = str(PROJECT_ROOT / "phase3.sh")
    done = subprocess.run([script, "--tag", "p3"], env=env, capture_output=True, text=True, timeout=900)
    assert done.returncode == 0, done.stderr[-3000:]
    out = tmp_path / "experiments" / "p3"
    for name in ("solves.txt", "model.txt", "sigma.txt", "finetune_e3_test.txt", "oracle_e3_test.txt", "report.txt"):
        assert (out / name).read_text().strip(), name
    assert len((out / "solves.txt").read_text().split()) == 2              # one solve folder per mu
    assert (out / "sigma.txt").read_text().strip() in ("0.2", "0.5")
    model = json.loads((open((out / "model.txt").read_text().strip() + "/model.json")).read())
    assert model["mu"] in (0.01, 0.1)
    assert "Report:" in (out / "summary.md").read_text()

    again = subprocess.run([script, "--tag", "p3", "--stages", "oracle"], env=env, capture_output=True, text=True)
    assert again.returncode == 0 and (out / "log.txt").read_text().count("done already") == 2   # resumed, no redo
    missing = subprocess.run([script, "--tag", "p4", "--stages", "solve"], env=env | {"THETA_U": ""},
                             capture_output=True, text=True)
    assert missing.returncode == 2 and "THETA_U" in missing.stderr
    assert subprocess.run([script, "--nope"], env=env, capture_output=True, text=True).returncode == 2
