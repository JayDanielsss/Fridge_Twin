"""Black-box twin (#7): hyperparameter config, one JSON file per run."""

import json

import pytest

from fridge_twin.blackbox.config import TwinConfig, load_config, save_config


def test_config_round_trips_through_json(tmp_path):
    cfg = TwinConfig(family="transformer", hidden=32, fill_window_frac=0.1, seed=3)
    save_config(cfg, tmp_path / "c.json")
    assert load_config(tmp_path / "c.json") == cfg


def test_unknown_config_key_raises(tmp_path):
    (tmp_path / "c.json").write_text(json.dumps({"family": "gru", "hiden": 64}))
    with pytest.raises(ValueError, match="hiden"):
        load_config(tmp_path / "c.json")


def test_transformer_defaults_two_layers():
    assert TwinConfig.for_family("transformer").layers == 2
    assert TwinConfig.for_family("gru").layers == 1
    with pytest.raises(ValueError):
        TwinConfig.for_family("lstm")
