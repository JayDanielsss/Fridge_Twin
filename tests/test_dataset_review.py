"""The dataset build applies the #1 label review, as `python -m fridge_twin.labels` does."""

import argparse
from pathlib import Path

import pandas as pd
import pytest

from fridge_twin.dataset import __main__ as cli
from fridge_twin.dataset.adapter import SpinQuest2024


def _args(argv):
    ap = argparse.ArgumentParser()
    rv = ap.add_mutually_exclusive_group()
    rv.add_argument("--no-review", action="store_true")
    rv.add_argument("--review")
    return ap, ap.parse_args(argv)


def test_default_review_is_applied_when_it_exists(tmp_path, monkeypatch):
    f = tmp_path / "review.csv"
    f.write_text("id,verdict\nF066,ok\n")
    monkeypatch.setattr(cli, "DEFAULT_REVIEW", f)
    review, path = cli.resolve_review(*_args([]))
    assert path == f and review.loc[0, "id"] == "F066" and "new_end" in review   # every reviewer column present


def test_no_review_and_missing_default_give_raw_labels(tmp_path, monkeypatch):
    f = tmp_path / "review.csv"
    f.write_text("id,verdict\nF066,ok\n")
    monkeypatch.setattr(cli, "DEFAULT_REVIEW", f)
    assert cli.resolve_review(*_args(["--no-review"])) == (None, None)
    monkeypatch.setattr(cli, "DEFAULT_REVIEW", tmp_path / "missing.csv")
    assert cli.resolve_review(*_args([])) == (None, None)


def test_a_missing_explicit_review_is_an_error(tmp_path):
    with pytest.raises(SystemExit):
        cli.resolve_review(*_args(["--review", str(tmp_path / "nope.csv")]))


def test_source_passes_the_review_to_the_label_pipeline(monkeypatch):
    seen = {}
    import fridge_twin.labels.pipeline as pipeline
    monkeypatch.setattr(pipeline, "build", lambda root, loads, cache_dir=None, review=None: seen.update(review=review))
    review = pd.DataFrame({"id": ["F066"]})
    SpinQuest2024(Path("."), review=review).labels(["L08"])
    assert seen["review"] is review
    SpinQuest2024(Path(".")).labels(["L08"])
    assert seen["review"] is None
