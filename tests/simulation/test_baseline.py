"""End-to-end test of experiments.baseline on a tiny dataset built in tmp_path."""

import csv
import json

import numpy as np
import pytest
import yaml

from experiments import baseline
from swarm.datasets import build_split, parse_data_config, save_split

HAND = ["1.5", "1.0", "0.3", "0.7", "3.9"]


@pytest.fixture(scope="module")
def tiny_data(tmp_path_factory, sim, data_cfg):
    """Four maps (one per training scenario type), 8 agents, saved like build_datasets would."""
    root = tmp_path_factory.mktemp("baseline")
    raw = dict(data_cfg.raw)
    raw["splits"] = {"tiny_base": {"mixture": "train_id", "n_maps": 4, "episodes_per_map": 1, "n_agents": 8}}
    cfg_path = root / "data.yaml"
    cfg_path.write_text(yaml.safe_dump(raw))
    cfg = parse_data_config(raw)
    batch, meta = build_split(cfg.split("tiny_base"), sim, cfg)
    save_split(batch, meta, root / "data")
    return root, cfg_path


def _run(tiny_data, tmp_path, *extra):
    root, cfg_path = tiny_data
    return baseline.main(["--splits", "tiny_base", "--data-dir", str(root / "data"),
                          "--data-config", str(cfg_path), "--results-root", str(tmp_path),
                          "--horizon", "40", "--stride", "20", *extra])


def test_baseline_writes_metrics_animations_and_trajectories(tiny_data, tmp_path):
    run_dir = _run(tiny_data, tmp_path, "--weights", *HAND)
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["weights"] == pytest.approx([float(w) for w in HAND])
    split = summary["splits"]["tiny_base"]
    assert split["n_agents"] == 8 and split["horizon"] == 40
    assert set(split["by_scenario"]) == {"open", "single_obstacle", "bottleneck", "random_obstacles"}
    with open(run_dir / "episodes.csv") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 4
    # per-episode rows agree with the summary
    arrival = np.mean([float(r["arrival"]) for r in rows])
    assert arrival == pytest.approx(split["overall"]["arrival"], abs=1e-3)
    # one animation per scenario type by default
    gifs = sorted((run_dir / "animations").glob("*.gif"))
    assert len(gifs) == 4
    assert {r["animation"] for r in rows if r["animation"]} == {f"animations/{g.name}" for g in gifs}
    assert (run_dir / "trajectories.png").stat().st_size > 0
    assert (run_dir / "meta.json").exists() and (run_dir / "config.yaml").exists()


def test_explicit_indices_and_no_animation(tiny_data, tmp_path):
    run_dir = _run(tiny_data, tmp_path, "--weights", *HAND, "--indices", "1,3", "--no-animate")
    assert not (run_dir / "animations").exists()
    assert (run_dir / "trajectories.png").exists()
    with open(run_dir / "episodes.csv") as fh:
        assert all(r["animation"] == "" for r in csv.DictReader(fh))


def test_default_rule_is_the_frozen_hand_tuned_one(tiny_data, tmp_path):
    from swarm.config import load_frozen

    run_dir = _run(tiny_data, tmp_path, "--no-animate", "--indices", "0")
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["rule_source"] == "configs/frozen.yaml"
    np.testing.assert_allclose(summary["weights"], load_frozen()["hand_weights"], rtol=1e-9)


def test_out_of_range_index_is_rejected(tiny_data, tmp_path):
    with pytest.raises(SystemExit, match="out of range"):
        _run(tiny_data, tmp_path, "--weights", *HAND, "--indices", "9", "--no-animate")


def test_pick_worst_prefers_failures():
    from swarm.losses import LossTerms
    from swarm.metrics import EpisodeMetrics

    n = 4
    zeros = np.zeros(n)
    loss = LossTerms(*([zeros] * 6), total=np.array([0.1, 0.9, 0.5, 0.2]))
    fields = {f: zeros for f in EpisodeMetrics._fields}
    fields.update(success=np.array([True, False, True, True]),
                  collision_free=np.array([True, True, True, False]), loss=loss)
    m = EpisodeMetrics(**fields)
    scen = ["open", "open", "bottleneck", "bottleneck"]
    assert baseline.pick_episodes(m, scen, 1, "first") == [0, 2]
    assert baseline.pick_episodes(m, scen, 1, "worst") == [1, 3]
    assert baseline.pick_episodes(m, scen, 2, "worst") == [0, 1, 2, 3]


def test_number_of_agents_option(tiny_data, tmp_path):
    run_dir = _run(tiny_data, tmp_path, "--weights", *HAND, "-N", "12", "--indices", "0")
    split = json.loads((run_dir / "summary.json").read_text())["splits"]["tiny_base"]
    assert split["n_agents"] == 12 and split["regenerated"] is True
    with open(run_dir / "episodes.csv") as fh:
        rows = list(csv.DictReader(fh))
    assert {r["n_agents"] for r in rows} == {"12"}
    assert [p.name for p in (run_dir / "animations").glob("*.gif")][0].startswith("tiny_base_N12_000_")

    own = _run(tiny_data, tmp_path, "--weights", *HAND, "-N", "8", "--no-animate", "--indices", "0")
    assert json.loads((own / "summary.json").read_text())["splits"]["tiny_base"]["regenerated"] is False


def test_too_many_agents_for_fixed_area_suggests_fixed_density(tiny_data, tmp_path):
    with pytest.raises(SystemExit, match="fixed_density"):
        _run(tiny_data, tmp_path, "--weights", *HAND, "-N", "1000", "--no-animate")
