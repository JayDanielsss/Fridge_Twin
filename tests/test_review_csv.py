"""review.csv: verdicts, notes and adjusted label times survive regeneration; set_review updates one row."""

import pandas as pd
import pytest

from fridge_twin import sources as S
from fridge_twin.labels.plots import _write_review, read_review, set_review


def _ev(rows):
    return pd.DataFrame([dict(id=i, load="L06", kind=k, start=S.central(a), end=S.central(b),
                              needs_confirmation=False, logbook_ids="") for i, k, a, b in rows])


EV = _ev([("F001", "cold_fill (hold)", "2024-06-06 20:11", "2024-06-06 20:29"),
          ("B01", "boiloff", "2024-06-07 01:00", "2024-06-07 05:00")])


def test_new_review_has_blank_time_columns(tmp_path):
    _write_review(tmp_path, EV)
    r = read_review(tmp_path)
    assert {"verdict", "note", "new_start", "new_end"} <= set(r.columns)
    assert (r[["verdict", "note", "new_start", "new_end"]] == "").all().all()


def test_set_review_updates_one_row_and_regeneration_keeps_it(tmp_path):
    _write_review(tmp_path, EV)
    set_review(tmp_path, "F001", "2024-06-06 20:11", new_start="2024-06-06 20:05", new_end="", verdict="ok")
    r = read_review(tmp_path).set_index("id")
    assert r.loc["F001", "new_start"] == "2024-06-06 20:05" and r.loc["F001", "verdict"] == "ok"
    assert r.loc["B01", "verdict"] == ""
    # an adjusted time alone (no verdict, no note) is still kept when the plots are regenerated
    set_review(tmp_path, "B01", "2024-06-07 01:00", new_end="2024-06-07 06:00")
    _write_review(tmp_path, EV.assign(id=["F002", "B02"]))  # renumbered: rows follow the start time
    r = read_review(tmp_path).set_index("id")
    assert r.loc["F002", "new_start"] == "2024-06-06 20:05" and r.loc["F002", "verdict"] == "ok"
    assert r.loc["B02", "new_end"] == "2024-06-07 06:00"


def test_set_review_unknown_event_raises(tmp_path):
    _write_review(tmp_path, EV)
    with pytest.raises(KeyError):
        set_review(tmp_path, "F999", "2024-06-06 20:11", verdict="ok")
    with pytest.raises(KeyError):  # right id, but the row is for a different event (stale review.csv)
        set_review(tmp_path, "F001", "2024-06-06 19:00", verdict="ok")


def test_old_review_without_time_columns_is_read(tmp_path):
    pd.DataFrame(dict(id=["F001"], load=["L06"], kind=["cold_fill (hold)"], start=["2024-06-06 20:11"],
                      end=["2024-06-06 20:29"], needs_confirmation=["False"], logbook_ids=[""],
                      plot=["events/F001.png"], verdict=["ok"], note=[""])).to_csv(tmp_path / "review.csv", index=False)
    _write_review(tmp_path, EV)
    r = read_review(tmp_path).set_index("id")
    assert r.loc["F001", "verdict"] == "ok" and r.loc["F001", "new_start"] == ""
