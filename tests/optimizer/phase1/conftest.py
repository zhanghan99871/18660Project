"""Fixtures for the phase-1 optimizer tests (root tests/conftest.py also applies)."""

import pytest
import yaml

from swarm.datasets import build_split, parse_data_config, save_split


@pytest.fixture(scope="session")
def tiny_swarm_data(tmp_path_factory, sim, data_cfg):
    """A 4-map training split with 8 agents, saved like build_datasets would.

    Returns (data_dir, data_config_path, DataConfig).
    """
    root = tmp_path_factory.mktemp("optimizer_data")
    raw = dict(data_cfg.raw)
    raw["splits"] = {"tiny_opt": {"mixture": "train_id", "n_maps": 4, "episodes_per_map": 1, "n_agents": 8}}
    cfg_path = root / "data.yaml"
    cfg_path.write_text(yaml.safe_dump(raw))
    cfg = parse_data_config(raw)
    batch, meta = build_split(cfg.split("tiny_opt"), sim, cfg)
    save_split(batch, meta, root / "data")
    return root / "data", cfg_path, cfg
