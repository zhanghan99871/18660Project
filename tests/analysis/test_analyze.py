"""experiments.analyze (generalization gap, Figure 4, Figure 9) and analyze.sh on tiny runs."""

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
                     "a_n12d": s(3, agents=12, size="fixed_density")}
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
                        "ID_SPLITS": "a_id", "OOD_SPLITS": "a_ood", "SCALE_SPLITS": "a_n6 a_n12d"}
    script = str(PROJECT_ROOT / "analyze.sh")
    done = subprocess.run([script, "--exp1-tag", "t1", "--exp2-tag", "t2", "--pi-tag", "pt", "--tag", "e2e"], env=env,
                          capture_output=True, text=True, timeout=900)
    assert done.returncode == 0, done.stderr[-3000:]
    out = next((runs["results"] / "analysis").glob("*_e2e"))
    assert (out / "index.md").exists() and (out / "generalization" / "fig4_tests.png").exists()
    assert (out / "pi" / "fig9_a_id.png").exists() and "done:" in (out / "log.txt").read_text()
    again = subprocess.run([script, "--exp1-tag", "t1", "--exp2-tag", "t2", "--stages", "generalization", "--from",
                            str(out)], env=env, capture_output=True, text=True, timeout=900)
    assert again.returncode == 0 and "0 new evaluations" in (out / "log.txt").read_text()       # resumed, no redo
    missing = subprocess.run([script, "--stages", "pi", "--pi-tag", "nope"], env=env, capture_output=True, text=True)
    assert missing.returncode != 0 and "FAILED" in missing.stderr
    skipped = subprocess.run([script, "--stages", "pi"], env=env | {"RESULTS_ROOT": str(root / "empty")},
                             capture_output=True, text=True)
    assert skipped.returncode == 0 and "skipped" in skipped.stderr
    assert subprocess.run([script, "--nope"], env=env, capture_output=True, text=True).returncode == 2
