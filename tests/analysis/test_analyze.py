"""experiments.analyze (generalization gap, Figure 4, Figure 9, progress, timeline, p-sweep) and analyze.sh."""

import csv
import os
import subprocess

import numpy as np
import pytest
import yaml

from experiments import analyze as A
from experiments import pi_evaluate
from optimizer import run as phase1_run
from optimizer import run_adaptive
from optimizer import run_amortized as ra
from optimizer.eval import load_run
from swarm.config import PROJECT_ROOT
from swarm.datasets import build_split, load_data_config, parse_data_config, save_split
from visualization import analysis_figures as AF
from visualization import collect as C

T = 30
SCALE = ["a_n6", "a_n12", "a_n6d", "a_n12d"]


@pytest.fixture(scope="module")
def runs(tmp_path_factory, sim, data_cfg):
    """Splits (8 agents; the scale-like splits 6 and 12), and tiny Exp1 / Exp2 runs and a PI test sweep."""
    root = tmp_path_factory.mktemp("analysis")
    raw = dict(data_cfg.raw)
    s = lambda n, mix="train_id", agents=8, per=1, size=None: (
        {"mixture": mix, "n_maps": n, "episodes_per_map": per, "n_agents": agents}
        | ({"size_setting": size} if size else {}))
    raw["splits"] = {"a_train": s(4), "a_single": s(1, "bottleneck_only", per=4), "a_id": s(4), "a_ood": s(4, "ood"),
                     "a_n6": s(3, agents=6), "a_n12": s(3, agents=12), "a_n6d": s(3, agents=6, size="fixed_density"),
                     "a_n12d": s(3, agents=12, size="fixed_density"),
                     **{name: s(n, per=4) | {"roles": {"adapt": 2, "eval": 2}}
                        for name, n in (("a3_train", 4), ("a3_val", 2), ("a3_test", 2))}}
    (root / "data.yaml").write_text(yaml.safe_dump(raw))
    cfg = parse_data_config(raw)
    for name in raw["splits"]:
        batch, meta = build_split(cfg.split(name), sim, cfg)
        save_split(batch, meta, root / "data")
    results = root / "results"
    data = ["--data-dir", str(root / "data"), "--data-config", str(root / "data.yaml"), "--horizon", str(T),
            "--results-root", str(results)]

    def register(tag, made, **files):
        d = results / "experiments" / tag
        d.mkdir(parents=True, exist_ok=True)
        (d / "runs.txt").write_text("".join(f"{r}\n" for r in made))
        for name, value in files.items():
            (d / name).write_text(f"{value}\n")

    p1 = ["--split", "a_train", "--validate", "a_train", "--evals", "8", *data]
    runs1 = [phase1_run.main(p1 + ["--method", m, "--seed", str(k), "--tag", "t1"])
             for m, k in (("cmaes", 0), ("cmaes", 1), ("random", 0))]
    register("t1", runs1)
    p2 = ["--split", "a_train", "--validate", "a_train", "--no-time-limit", "--init", str(runs1[0]), "--evals", "13",
          *data]
    runs2 = [run_adaptive.main(p2 + ["--start", str(k), "--seed", str(k), "--tag", "t2_matrix"]) for k in (1, 2)]
    runs2.append(run_adaptive.main(p2 + ["--controller", "time", "--tag", "t2_time"]))
    runs2.append(run_adaptive.main(["--split", "a_single", *p2[2:], "--tag", "t2_h3"]))
    register("t2", runs2, **{"theta_U.txt": runs2[1]})

    pi_fixed = phase1_run.main(p1 + ["--method", "cmaes", "--p", "0.5", "--tag", "pt_pi_full"])
    sweep = pi_evaluate.main(["--runs", str(pi_fixed), str(runs1[0]), str(runs2[1]), "--ps", "1,0.5",
                              "--splits", "a_id", "--long-p-max", "0.5", "--hand-tuned", "--tag", "pt",
                              "--horizon", str(T), "--results-root", str(results), "--data-dir", str(root / "data"),
                              "--data-config", str(root / "data.yaml")])
    out = root / "out"
    split_args = ["--id-splits", "a_id", "--ood-splits", "a_ood", "--scale-splits", ",".join(SCALE)]
    gen = A.main(["generalization", "--exp1-tag", "t1", "--exp2-tag", "t2", "--out", str(out), *split_args, *data])
    pi = A.main(["pi", "--pi-tag", "pt", "--out", str(out), "--results-root", str(results)])
    return {"root": root, "results": results, "data": data, "runs1": runs1, "runs2": runs2, "sweep": sweep,
            "out": out, "gen": gen, "pi": pi, "split_args": split_args, "cfg": load_data_config(root / "data.yaml")}


@pytest.fixture(scope="module")
def curves(runs):
    """A tiny Exp3 (t3), two partially_informed.sh-style invocations (p = 0.5, 0.25), and the three new stages."""
    results, data = runs["results"], runs["data"]
    solves = ra.main(["solve", "--theta-u", str(runs["runs2"][1]), "--split", "a3_train", "--budget", "16", *data])
    model = ra.main(["fit", "--solves", str(solves), "--val-split", "a3_val", "--lambdas", "1", *data])
    ft = ra.main(["finetune", "--model", str(model), "--split", "a3_test", "--budgets", "0,4,16", *data])
    orc = ra.main(["oracle", "--model", str(model), "--split", "a3_test", "--budget", "16", *data])
    d = results / "experiments" / "t3"
    d.mkdir(parents=True)
    for name, value in (("model.txt", model), ("finetune_a3_test.txt", ft), ("oracle_a3_test.txt", orc)):
        (d / name).write_text(f"{value}\n")
    pis = {}
    for tag, p in (("pa", 0.5), ("pb", 0.25)):              # the layout partially_informed.sh writes
        own = [a if a != str(results) else str(results / "partially_informed" / tag) for a in data]
        p1 = ["--split", "a_train", "--validate", "a_train", "--evals", "8", "--method", "cmaes", *own]
        full = phase1_run.main(p1 + ["--p", str(p), "--tag", f"{tag}_pi_full"])
        control = phase1_run.main(p1 + ["--tag", f"{tag}_fi_full"])
        adaptive = run_adaptive.main(["--split", "a_train", "--validate", "a_train", "--no-time-limit", "--evals", "13",
                                      "--p", str(p), "--init", str(full), "--tag", f"{tag}_adaptive", *own])
        pis[tag] = {"p": p, "full": full, "control": control, "adaptive": adaptive}
    out = runs["root"] / "out_curves"
    tags = ["--exp1-tag", "t1", "--exp2-tag", "t2", "--exp3-tag", "t3"]
    progress = A.main(["progress", *tags, "--split", "a_id", "--points", "3", "--out", str(out), *data])
    timeline = A.main(["timeline", *tags, "--split", "a_id", "--out", str(out), *data])
    psweep = A.main(["psweep", "--pi-tags", "pa,pb", "--exp3-tag", "t3", "--splits", "a_id", "--out", str(out), *data])
    return {"out": out, "progress": progress, "timeline": timeline, "psweep": psweep, "pis": pis}


def _rows(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def test_outputs_and_index(runs):
    gen, pi, out = runs["gen"], runs["pi"], runs["out"]
    for name in ("gap.csv", "gap.md", "gap.png", "h3.md", "fig4_tests.png", "evaluations.json", "summary.md"):
        assert (gen / name).exists(), name
    assert (pi / "fig9_a_id.png").exists() and (pi / "fig9.csv").exists()
    index = (out / "index.md").read_text()
    assert "## Generalization gap and Figure 4" in index and "## Figure 9" in index
    assert "(generalization/gap.png)" in index and "(pi/fig9_a_id.png)" in index     # links point into the stages
    md = (gen / "gap.md").read_text()
    for group in ("Exp1 CMA-ES", "Exp1 Random search", "Exp2 CMA-ES, hard = theta_U", "Exp2 Time-25", "Exp2 H3"):
        assert group in md, group
    assert "single-map" in (gen / "h3.md").read_text() and "| T-Scale |" in (gen / "h3.md").read_text()


def test_gap_equals_test_minus_train(runs, sim):
    rows = _rows(runs["gen"] / "gap.csv")
    run = str(runs["runs2"][1])
    mine = [r for r in rows if r["run"] == run]
    train = next(r for r in mine if r["set"] == "train")
    assert train["split"] == "a_train" and {r["set"] for r in mine} == {"train", "T-ID", "T-OOD", "T-Scale"}
    # the training value is a direct evaluation of the selected rule on its training split
    p2 = C.load_phase2(runs["results"], "t2")
    r = next(x for x in p2.groups["cmaes_hard"] if str(x["dir"]) == run)
    rule = C.Rule("x", "x", r["controller"], r["theta"], "k", train_p=1.0)
    direct = C.evaluate_rule(rule, C.load_split("a_train", sim, runs["cfg"], runs["root"] / "data", T), sim)["overall"]
    assert float(train["task_loss"]) == pytest.approx(direct["task_loss"])
    for t in (x for x in mine if x["set"] != "train"):
        assert float(t["task_loss_gap"]) == pytest.approx(float(t["task_loss"]) - float(train["task_loss"]))
        assert float(t["scf_drop"]) == pytest.approx(float(train["success_and_collision_free"])
                                                     - float(t["success_and_collision_free"]))
    scale = {x["split"]: (int(x["n"]), x["setting"]) for x in mine if x["set"] == "T-Scale"}
    assert scale == {"a_n6": (6, "fixed_area"), "a_n12": (12, "fixed_area"), "a_n6d": (6, "fixed_density"),
                     "a_n12d": (12, "fixed_density")}
    h3 = [x for x in rows if x["group"].startswith("Exp2 H3") and x["set"] == "train"]
    assert h3 and h3[0]["split"] == "a_single"                                     # its own training split
    assert len({x["run"] for x in rows}) == 3 + 4                                   # scope all: every seed / start


def test_resume_and_selected_scope(runs, capsys):
    capsys.readouterr()
    A.main(["generalization", "--exp1-tag", "t1", "--exp2-tag", "t2", "--out", str(runs["out"]),
            *runs["split_args"], *runs["data"]])
    assert "generalization: 0 new evaluations" in capsys.readouterr().out        # everything came from the cache
    out = runs["root"] / "out_selected"
    gen = A.main(["generalization", "--exp1-tag", "t1", "--exp2-tag", "t2", "--scope", "selected", "--out", str(out),
                  *runs["split_args"], *runs["data"]])
    assert len({r["run"] for r in _rows(gen / "gap.csv")}) == 2 + 3               # one run per group
    assert A.main(["generalization", "--out", str(out), "--results-root", str(runs["root"] / "empty")]) is None


def test_figure9_aggregates_the_sweep(runs):
    stats = _rows(runs["pi"] / "fig9.csv")
    sweep = A.read_sweep(runs["sweep"])
    pi_rows = [r for r in sweep if r["rule"] == "PI Fixed-5" and r["p"] == 0.5 and not r["long"]]
    entry = next(s for s in stats if s["rule"] == "PI Fixed-5" and float(s["p"]) == 0.5 and s["long"] == "False")
    assert float(entry["arrival_median"]) == pytest.approx(np.median([r["arrival"] for r in pi_rows]))
    assert entry["column"] == "pi"
    lines = {s["rule"] for s in stats}
    assert {"FI Adaptive-25, gamma = 0 (transfer)", "FI Adaptive-25, gamma = 1 (transfer)", "FI Fixed-5 (transfer)",
            "hand-tuned"} <= lines
    for g in ("0", "1"):                       # at p = 1 nobody is uninformed: both gamma lines get that point
        assert any(s["rule"] == f"FI Adaptive-25, gamma = {g} (transfer)" and float(s["p"]) == 1.0 for s in stats)
    long = [s for s in stats if s["long"] == "True"]
    assert long and {float(s["p"]) for s in long} == {0.5}                        # 2T only for p <= long-p-max
    assert "p = 0.5" in (runs["pi"] / "summary.md").read_text()


def test_protocol_cell(runs, tmp_path):
    p2 = C.load_phase2(runs["results"], "t2")
    assert A.protocol_cell(runs["results"], "t2", p2) == "cmaes_hard"           # from the Time-25 / H3 groups
    assert "`cmaes_hard`" in (runs["gen"] / "h3.md").read_text()                  # H3 within one cell
    (tmp_path / "experiments" / "t2").mkdir(parents=True)
    (tmp_path / "experiments" / "t2" / "protocol.txt").write_text("cmaes:continuation\n")
    assert A.protocol_cell(tmp_path, "t2", p2) == "cmaes_continuation"           # phase2.sh's choice first
    assert A.protocol_cell(tmp_path, "t2", None) is None
    assert "protocol cell `cmaes_hard`" in (runs["gen"] / "summary.md").read_text()   # Figure 4's cell


def test_helpers(runs):
    assert A.sweep_tag(runs["sweep"]) == "pt" and A.find_sweep(runs["results"], "pt") == runs["sweep"]
    assert A.find_sweep(runs["results"], "nope") is None
    assert A.rule_style("PI Fixed-4 no-ali", 0.0, False)[:3] == ("PI Fixed-4, no alignment", C.ORANGE, "-")
    assert A.rule_style("FI Fixed-3", 0.0, False)[0] == "FI Fixed-3 (control)"
    assert A.rule_style("FI Adaptive-25", 1.0, True)[2] == ":"
    assert AF.spread([3.0, 1.0]) == (2.0, 1.0, 3.0) and AF.spread([1.0, 2.0, 3.0, 4.0])[1:] == (1.75, 3.25)
    assert np.isnan(AF.spread([np.nan])[0])
    with pytest.raises(SystemExit, match="no partially informed test sweep"):
        A.main(["pi", "--pi-tag", "nope", "--out", str(runs["root"] / "x"), "--results-root", str(runs["results"])])
    assert A.main(["pi", "--out", str(runs["root"] / "x"), "--results-root", str(runs["root"] / "empty")]) is None


def test_analyze_script(runs):
    root = runs["root"]
    env = os.environ | {"DATA_DIR": str(root / "data"), "DATA_CONFIG": str(root / "data.yaml"),
                        "RESULTS_ROOT": str(runs["results"]), "HORIZON": str(T), "SCOPE": "selected",
                        "ID_SPLITS": "a_id", "OOD_SPLITS": "a_ood", "SCALE_SPLITS": "a_n6 a_n12d",
                        "PROGRESS_SPLIT": "a_id", "PROGRESS_POINTS": "3", "TIMELINE_SPLIT": "a_id",
                        "PSWEEP_SPLITS": "a_id"}
    script = str(PROJECT_ROOT / "analyze.sh")
    done = subprocess.run([script, "--exp1-tag", "t1", "--exp2-tag", "t2", "--pi-tag", "pt", "--tag", "e2e"], env=env,
                          capture_output=True, text=True, timeout=900)
    assert done.returncode == 0, done.stderr[-3000:]
    out = next((runs["results"] / "analysis").glob("*_e2e"))
    assert (out / "index.md").exists() and (out / "generalization" / "fig4_tests.png").exists()
    assert (out / "pi" / "fig9_a_id.png").exists() and "done:" in (out / "log.txt").read_text()
    assert (out / "progress" / "progress_phase1.png").exists() and (out / "progress" / "progress_phase2.png").exists()
    assert (out / "timeline" / "timeline.png").exists()
    assert "psweep: no partially_informed.sh invocation" in (out / "log.txt").read_text()     # only a sweep: skipped
    again = subprocess.run([script, "--exp1-tag", "t1", "--exp2-tag", "t2", "--stages", "generalization", "--from",
                            str(out)], env=env, capture_output=True, text=True, timeout=900)
    assert again.returncode == 0 and "0 new evaluations" in (out / "log.txt").read_text()       # resumed, no redo
    missing = subprocess.run([script, "--stages", "pi", "--pi-tag", "nope"], env=env, capture_output=True, text=True)
    assert missing.returncode != 0 and "FAILED" in missing.stderr
    skipped = subprocess.run([script, "--stages", "pi"], env=env | {"RESULTS_ROOT": str(root / "empty")},
                             capture_output=True, text=True)
    assert skipped.returncode == 0 and "skipped" in skipped.stderr
    assert subprocess.run([script, "--nope"], env=env, capture_output=True, text=True).returncode == 2


# --------------------------------------------------------------------------- #
# progress, timeline, psweep
# --------------------------------------------------------------------------- #
def test_checkpoints_and_points():
    ks = A.checkpoints(300, 10)
    assert ks[0] == 1 and ks[-1] == 300 and ks == sorted(set(ks)) and len(ks) <= 10
    assert A.checkpoints(4, 10) == [1, 2, 3, 4] and A.checkpoints(0, 5) == []
    f = np.array([5.0, 3.0, 4.0, 1.0, 2.0])
    run = {"history": {"f": f, "x": np.arange(10.0).reshape(5, 2), "time": np.arange(1.0, 6.0)}}
    pts = A.phase1_points(run, 5)
    assert [p["evals"] for p in pts] == [1, 2, 3, 4, 5]
    assert [list(p["theta"]) for p in pts] == [[0, 1], [2, 3], [2, 3], [6, 7], [6, 7]]   # best so far
    assert [p["best"] for p in pts] == [0, 1, 1, 3, 3]          # an unchanged best rule shares its evaluation
    cps = [{"n_evals": 0, "elapsed": 0.0, "value": 2.0, "x": [0.0]}, {"n_evals": 5, "elapsed": 1.0, "value": 1.0,
           "x": [1.0]}, {"n_evals": 9, "elapsed": 2.0, "value": 3.0, "x": [2.0]}]
    pts = A.phase2_points({"result": {"info": {"checkpoints": cps}}}, 10)
    assert [p["evals"] for p in pts] == [0, 5, 9] and [float(p["theta"][0]) for p in pts] == [0.0, 1.0, 1.0]
    assert [p["best"] for p in pts] == [0, 1, 1]


def test_progress(curves, runs, sim):
    out = curves["progress"]
    for name in ("progress_phase1.png", "progress_phase2.png", "progress_phase3_a3_test.png", "progress.csv",
                 "summary.md"):
        assert (out / name).exists(), name
    rows = _rows(out / "progress.csv")
    assert {r["phase"] for r in rows} == {"1", "2", "3"}
    run = runs["runs1"][0]
    mine = [r for r in rows if r["run"] == str(run)]
    assert [int(r["evals"]) for r in mine] == A.checkpoints(8, 3)
    h = np.load(run / "history.npz")
    k = int(mine[1]["evals"])
    p1 = C.load_phase1(runs["results"], "t1")
    r = next(x for x in p1.groups["cmaes"] if x["dir"] == run)
    rule = C.Rule("x", "x", r["controller"], h["x"][int(np.argmin(h["f"][:k]))], "k")
    direct = C.evaluate_rule(rule, C.load_split("a_id", sim, runs["cfg"], runs["root"] / "data", T), sim)["overall"]
    assert float(mine[1]["task_loss"]) == pytest.approx(direct["task_loss"])
    assert float(mine[1]["success_rate"]) == pytest.approx(direct["success_rate"])
    p3 = [r for r in rows if r["phase"] == "3"]
    assert {int(r["evals"]) for r in p3} == {0, 4, 16} and {r["group"] for r in p3} == {"FT-cold", "FT-U", "FT-A"}
    index = (curves["out"] / "index.md").read_text()
    assert "## Loss and success along optimization" in index and "(progress/progress_phase1.png)" in index


def test_timeline(curves, runs, sim):
    out = curves["timeline"]
    assert (out / "timeline.png").exists() and (out / "timeline.csv").exists()
    rows = _rows(out / "timeline.csv")
    columns = list(dict.fromkeys(r["column"] for r in rows))
    assert len(columns) == 3 and columns[2].startswith("Phase 3")
    p1 = C.load_phase1(runs["results"], "t1")
    best = p1.best["cmaes"]
    last = [r for r in rows if r["column"] == columns[0] and r["rule"] == "CMA-ES"][-1]
    assert float(last["t"]) == pytest.approx(T * sim.simulation.dt)
    rule = C.Rule("x", "x", best["controller"], best["theta"], "k")
    direct = C.evaluate_rule(rule, C.load_split("a_id", sim, runs["cfg"], runs["root"] / "data", T), sim)["overall"]
    assert float(last["loss"]) == pytest.approx(direct["task_loss"], rel=1e-5)       # the loss at T is the task loss
    assert float(last["success"]) == pytest.approx(direct["success_rate"])
    assert float(last["collision_free"]) == pytest.approx(direct["collision_free_rate"])
    assert {"hand-tuned", "FT-A @ 16", "oracle"} <= {r["rule"] for r in rows if r["column"] == columns[2]}
    assert "t to 50 % of final success" in (out / "summary.md").read_text()


def test_psweep(curves, runs, sim):
    out = curves["psweep"]
    assert (out / "psweep.png").exists()
    points = _rows(out / "psweep.csv")
    a_id = [pt for pt in points if pt["split"] == "a_id"]
    assert {float(pt["p"]) for pt in a_id if pt["type"] == "Fixed-5"} == {0.25, 0.5, 1.0}     # FI controls at 1
    assert {float(pt["p"]) for pt in a_id if pt["type"] == "hand-tuned"} == {0.25, 0.5, 1.0}
    assert {float(pt["p"]) for pt in a_id if pt["type"] == "Adaptive-25"} == {0.25, 0.5}
    run = curves["pis"]["pb"]["full"]
    pt = next(x for x in a_id if x["run"] == str(run))
    _, _, controller, theta = load_run(run)
    rule = C.Rule("x", "x", controller, theta, "k", train_p=0.25)
    direct = C.evaluate_rule(rule, C.load_split("a_id", sim, runs["cfg"], runs["root"] / "data", T, p=0.25),
                             sim)["overall"]
    assert float(pt["success_rate"]) == pytest.approx(direct["success_rate"])        # tested at its own p
    exp3 = [x for x in points if x["split"] == "exp3"]
    assert {x["type"] for x in exp3} == {"U-0: theta_U", "A-0: g(psi)", "FT-U @ 16", "FT-A @ 16"}
    assert {float(x["p"]) for x in exp3} == {1.0}                                    # the fully informed Exp3
    assert "| Fixed-5 |" in (out / "summary.md").read_text()
    assert A.main(["psweep", "--pi-tags", "nope", "--out", str(out), "--results-root", str(runs["results"])]) is None
