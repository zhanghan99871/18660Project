"""Fixtures for the phase-2 optimizer tests (root tests/conftest.py also applies)."""

import pytest
import yaml

from swarm.datasets import build_split, parse_data_config, save_split


@pytest.fixture(scope="session")
def phase2_data(tmp_path_factory, sim, data_cfg):
    """A 4-map split with 8 agents, saved like build_datasets would.

    Returns (data_dir, data_config_path, DataConfig).
    """
    root = tmp_path_factory.mktemp("phase2_data")
    raw = dict(data_cfg.raw)
    raw["splits"] = {"tiny_p2": {"mixture": "train_id", "n_maps": 4, "episodes_per_map": 1, "n_agents": 8}}
    cfg_path = root / "data.yaml"
    cfg_path.write_text(yaml.safe_dump(raw))
    cfg = parse_data_config(raw)
    batch, meta = build_split(cfg.split("tiny_p2"), sim, cfg)
    save_split(batch, meta, root / "data")
    return root / "data", cfg_path, cfg
