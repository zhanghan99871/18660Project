"""Which runs eval / compare / --init auto pick, and how compare scores phase-1 runs against the hand-tuned rule."""

import json
import shutil

import numpy as np
import pytest
import yaml

from optimizer import compare, run_adaptive
from optimizer import eval as opt_eval
from optimizer import run as phase1_run
from optimizer.swarm_problem import LEGACY_LOSS_WEIGHTS

T = 30


def _fake(root, sub, name, sim, p=1.0, mask=(1, 1, 1, 1, 1), weight="config", split="exp1_train",
          phase2=False, value=0.0):
    """A minimal finished run folder: config.yaml and result.json with the fields the lookups read."""
    d = root / sub / name
    d.mkdir(parents=True)
    info = {"controller": "adaptive", "selected_theta": [0.0] * 25} if phase2 else \
        {"mask": list(mask), "logits_all": [value] * 5}
    if weight is not None:                         # None: a run from before loss_weights was recorded
        w = sim.loss.weights.collision if weight == "config" else float(weight)
        info["loss_weights"] = {"goal": 1.0, "time": 1.0, "collision": w, "obstacle": w, "boundary": w,
                                "energy": 0.05}
    (d / "result.json").write_text(json.dumps({"info": info}))
    (d / "config.yaml").write_text(yaml.safe_dump({"p": p, "split": split}))
    return d


# --------------------------------------------------------------------------- #
# default selection: the standard fully informed setting
# --------------------------------------------------------------------------- #
def test_default_selection_is_the_standard_setting(tmp_path, sim):
    sub = "optimizer/cmaes"
    std = _fake(tmp_path, sub, "20260101-000000_seed0", sim)
    abl = _fake(tmp_path, sub, "20260102-000000_seed0_abl", sim, mask=(1, 0, 0, 1, 1))
    pi = _fake(tmp_path, sub, "20260103-000000_seed0_pi", sim, p=0.2)
    s300 = _fake(tmp_path, sub, "20260104-000000_seed0_s300", sim, weight=300)
    old = _fake(tmp_path, sub, "20260105-000000_seed0_old", sim, weight=None)        # trained at 10
    find = lambda **kw: opt_eval.find_run(tmp_path, "cmaes", **kw)
    assert find() == std                                           # not the newer ablation / PI / other-weight runs
    assert find(mask="no_alignment_cohesion") == abl
    assert find(train_p="0.2") == pi
    assert find(safety_weight="300") == s300
    assert find(safety_weight="10") == old                         # legacy runs count as 10
    assert find(tag="pi") == pi                                    # a tag lifts the defaults
    assert find(train_p="any", mask="any", safety_weight="any") == old
    assert find(split="exp1_train") == std and opt_eval.run_settings(old)["safety_weight"] == 10.0

    only = tmp_path / "only_ablation"
    _fake(only, sub, "20260102-000000_seed0_abl", sim, mask=(1, 0, 0, 1, 1))
    with pytest.raises(SystemExit, match=r"mask full.*1 run\(s\) have other settings.*--run-tag"):
        opt_eval.find_run(only, "cmaes")


def test_phase2_cells_filter_p_and_safety_weight(tmp_path, sim):
    sub = "optimizer_phase2/cmaes_hard"
    std = _fake(tmp_path, sub, "20260101-000000_seed0_start1", sim, phase2=True, split="exp2_train")
    _fake(tmp_path, sub, "20260102-000000_seed1_start1_pi", sim, phase2=True, p=0.2, split="pi_train")
    _fake(tmp_path, sub, "20260103-000000_seed0_start1_s30", sim, phase2=True, weight=30, split="exp2_train")
    assert opt_eval.find_run(tmp_path, "cmaes_hard") == std         # no mask filter for phase-2 cells
    assert opt_eval.find_run(tmp_path, "cmaes_hard", safety_weight="any").name.endswith("_s30")
    assert opt_eval.resolve_filters("cmaes_hard", None)["mask"] is None


def test_init_auto_matches_the_safety_weight(tmp_path, sim):
    sub = "optimizer/cmaes"
    _fake(tmp_path, sub, "20260101-000000_seed0", sim, weight=None, value=1.0)                   # Exp1 at 10
    _fake(tmp_path, sub, "20260102-000000_seed0_new", sim, weight=100, value=2.0)
    _fake(tmp_path, sub, "20260103-000000_seed0_fi", sim, weight=100, split="exp2_train", value=3.0)
    assert run_adaptive.find_phase1_logits(tmp_path, 1.0, 100.0)[0][0] == 2.0      # Exp1 split, same weight
    assert run_adaptive.find_phase1_logits(tmp_path, 1.0, 10.0)[0][0] == 1.0
    assert run_adaptive.find_phase1_logits(tmp_path, 1.0, 50.0) is None
    assert run_adaptive.find_phase1_logits(tmp_path, 1.0)[0][0] == 2.0             # no weight filter
    b, source = run_adaptive.initial_logits("auto", tmp_path, 1.0, 50.0)
    assert "safety weight 50" in source and np.allclose(b, opt_eval.load_frozen()["b_hand"])


# --------------------------------------------------------------------------- #
# compare: the hand-tuned reference uses each run's training weights
# --------------------------------------------------------------------------- #
def test_compare_reference_uses_each_runs_training_weights(phase2_data, tmp_path, sim):
    data_dir, cfg_path, _ = phase2_data
    common = ["--split", "tiny_p2", "--validate", "none", "--data-dir", str(data_dir), "--data-config",
              str(cfg_path), "--horizon", str(T), "--results-root", str(tmp_path), "--evals", "8"]
    plain = phase1_run.main(common + ["--tag", "plain"])
    other = phase1_run.main(common + ["--tag", "other"])
    legacy = plain.parent / plain.name.replace("plain", "legacy")
    shutil.copytree(plain, legacy)
    for d, change in ((other, {"time": 2.0}), (legacy, None)):       # trained with other weights / before the field
        r = json.loads((d / "result.json").read_text())
        if change is None:
            r["info"].pop("loss_weights")
        else:
            r["info"]["loss_weights"] |= change
        (d / "result.json").write_text(json.dumps(r))

    out = compare.main(["--results-root", str(tmp_path), "--runs", str(plain), str(other), str(legacy)])
    data = json.loads((out / "comparison.json").read_text())
    rows = {row["method"]: row for row in data["rows"]}
    config = yaml.safe_load((plain / "config.yaml").read_text())
    expected = {
        "plain": compare.hand_tuned_training_loss(config, sim, None),
        "other": compare.hand_tuned_training_loss(config, sim, {"time": 2.0}),
        "legacy": compare.hand_tuned_training_loss(config, sim, LEGACY_LOSS_WEIGHTS),
    }
    assert expected["other"] != pytest.approx(expected["plain"])
    for tag, ref in expected.items():
        row = rows[f"cmaes [seed0_{tag}]"]
        assert row["hand_tuned_train_loss"] == pytest.approx(ref, rel=1e-12)
        with np.load((plain if tag == "plain" else other if tag == "other" else legacy) / "history.npz") as h:
            n, _ = compare.first_reaching(h["best_f"], h["time"], ref)
        assert row["evals_to_hand_tuned"] == n
    assert isinstance(data["hand_tuned_train_loss"], dict) and len(data["hand_tuned_train_loss"]) == 3
    assert "best_train_loss" not in rows["hand_tuned"]                 # no single reference to show
    assert "not comparable" in (out / "comparison.md").read_text()

    single = json.loads((compare.main(["--results-root", str(tmp_path), "--runs", str(plain)])
                         / "comparison.json").read_text())
    assert single["hand_tuned_train_loss"] == pytest.approx(expected["plain"], rel=1e-12)
    assert {r["method"]: r for r in single["rows"]}["hand_tuned"]["best_train_loss"] == single["hand_tuned_train_loss"]
