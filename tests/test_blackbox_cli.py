"""Black-box CLI (#7): train, eval and replay end to end on a tiny synthetic dataset."""

import json

import pandas as pd
import pytest

pytest.importorskip("torch")

from fridge_twin.blackbox.__main__ import main  # noqa: E402

from .blackbox_helpers import bb_dataset  # noqa: E402

TINY = {"hidden": 8, "d_model": 8, "heads": 2, "window": 8, "rollout_min": 20, "windows_per_epoch": 16, "batch": 8,
        "max_epochs_stage1": 1, "max_epochs_stage2": 1}


def test_cli_train_eval_end_to_end_on_a_tiny_dataset(tmp_path):
    ds = bb_dataset(tmp_path / "ds", n_episodes=5, n=120)
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps(TINY))
    out = tmp_path / "out"
    common = ["--dataset", str(ds), "--out", str(out)]
    assert main(["train", "--family", "all", "--final", "--config", str(cfg), *common]) == 0
    assert main(["eval", "--family", "all", *common]) == 0
    assert (out / "folds.csv").exists()
    m = pd.read_csv(out / "metrics.csv")
    assert {"one_step", "episode", "30"} <= set(m["horizon"].astype(str))
    assert set(m["family"]) == {"gru", "transformer"}
    rep = (out / "report.md").read_text()
    for s in ("Data limits", "Trustworthy horizon", "one-step", "Per-type", "lhe_drawn", "Defaults"):
        assert s in rep
    assert any((out / "plots").glob("*.png"))
    assert "Which folds hold what" in rep and "no cold fill" in rep
    assert main(["replay", "--family", "gru", "--episode", "E901", *common]) == 0
    assert (out / "rollouts" / "gru" / "E901.parquet").exists()


def test_cli_rejects_a_bad_config_key(tmp_path):
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"hiden": 8}))
    with pytest.raises(ValueError):
        main(["train", "--family", "gru", "--config", str(cfg), "--dataset", str(tmp_path), "--out", str(tmp_path)])
