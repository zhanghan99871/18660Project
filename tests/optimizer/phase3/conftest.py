"""Fixtures for the Exp3 tests: tiny splits with adaptation / evaluation episodes per map."""

import pytest
import yaml

from swarm.datasets import build_split, parse_data_config, save_split

T = 30


@pytest.fixture(scope="session")
def exp3_data(tmp_path_factory, sim, data_cfg):
    """Splits e3_train (4 maps), e3_val (2), e3_test (2), e3_ood (2, OOD scenarios) with 2 adaptation +
    2 evaluation episodes per map, 8 agents; e3_plain has no roles. Returns (data_dir, cfg_path, cfg)."""
    root = tmp_path_factory.mktemp("exp3_data")
    raw = dict(data_cfg.raw)
    split = lambda n, mix="train_id", roles=True: {"mixture": mix, "n_maps": n, "episodes_per_map": 4, "n_agents": 8,
                                                   **({"roles": {"adapt": 2, "eval": 2}} if roles else {})}
    raw["splits"] = {"e3_train": split(4), "e3_val": split(2), "e3_test": split(2), "e3_ood": split(2, "ood"),
                     "e3_plain": split(2, roles=False)}
    cfg_path = root / "data.yaml"
    cfg_path.write_text(yaml.safe_dump(raw))
    cfg = parse_data_config(raw)
    for name in raw["splits"]:
        batch, meta = build_split(cfg.split(name), sim, cfg)
        save_split(batch, meta, root / "data")
    return root / "data", cfg_path, cfg
