"""review.csv: verdicts, notes and adjusted label times survive regeneration; set_review updates one row."""

import pandas as pd
import pytest

from fridge_twin import sources as S
from fridge_twin.labels.plots import (REVIEW_KINDS, _write_review, display_kinds, get_review, is_orphan, read_review,
                                      relabel_kinds, reviewed, set_review)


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


# --------------------------------------------------------------------------- 1. atomic save

def _boom_after_partial_write(self, path_or_buf=None, *a, **k):
    """A to_csv that writes half a file, then dies (a crash mid-write)."""
    if hasattr(path_or_buf, "write"):
        path_or_buf.write("id,lo")
    else:
        open(path_or_buf, "w").write("id,lo")
    raise OSError("disk full")


def test_crash_mid_write_keeps_the_old_file(tmp_path, monkeypatch):
    _write_review(tmp_path, EV)
    set_review(tmp_path, "F001", "2024-06-06 20:11", verdict="ok")
    before = (tmp_path / "review.csv").read_text()
    monkeypatch.setattr(pd.DataFrame, "to_csv", _boom_after_partial_write)
    with pytest.raises(OSError):
        set_review(tmp_path, "B01", "2024-06-07 01:00", verdict="wrong")
    with pytest.raises(OSError):
        _write_review(tmp_path, EV)
    assert (tmp_path / "review.csv").read_text() == before
    assert [p.name for p in tmp_path.iterdir()] == ["review.csv"]      # no temp files left behind


# --------------------------------------------------------------------------- 2. set_review validation

@pytest.mark.parametrize("fields", [
    dict(new_kind="nonsense"),
    dict(new_kind="logbook_unmatched"),                         # not a relabel target
    dict(new_start="2024-06-06 20:05:00"),                     # seconds: wrong format
    dict(new_start="06/06/2024 20:05"),
    dict(new_end="2024-06-06 25:00"),                          # not a time
    dict(new_start="2024-06-06 20:29"),                        # start == the label's end
    dict(new_start="2024-06-06 20:40"),                        # start after the label's end
    dict(new_end="2024-06-06 20:11"),                          # end == the label's start
    dict(new_start="2024-06-06 20:20", new_end="2024-06-06 20:15"),
])
def test_set_review_rejects_bad_fields(tmp_path, fields):
    _write_review(tmp_path, EV)
    with pytest.raises(ValueError):
        set_review(tmp_path, "F001", "2024-06-06 20:11", **fields)
    assert (read_review(tmp_path)[["new_start", "new_end", "new_kind"]] == "").all().all()   # nothing written


def test_set_review_range_uses_the_stored_other_edge(tmp_path):
    _write_review(tmp_path, EV)
    set_review(tmp_path, "F001", "2024-06-06 20:11", new_end="2024-06-06 21:00")
    set_review(tmp_path, "F001", "2024-06-06 20:11", new_start="2024-06-06 20:40")   # < stored new_end: fine
    with pytest.raises(ValueError):
        set_review(tmp_path, "F001", "2024-06-06 20:11", new_start="2024-06-06 21:00")
    set_review(tmp_path, "F001", "2024-06-06 20:11", new_start="", new_end="", new_kind="stall")
    r = get_review(tmp_path, "F001", "2024-06-06 20:11")
    assert (r.new_start, r.new_end, r.new_kind) == ("", "", "stall")


def test_point_event_with_no_new_times_is_fine(tmp_path):
    ev = _ev([("M001", "logbook_unmatched", "2024-06-06 12:00", "2024-06-06 12:00")])
    _write_review(tmp_path, ev)
    set_review(tmp_path, "M001", "2024-06-06 12:00", verdict="unsure", note="start == end is ok untouched")
    with pytest.raises(ValueError):                             # but a new time must leave a real range
        set_review(tmp_path, "M001", "2024-06-06 12:00", new_end="2024-06-06 12:00")
    set_review(tmp_path, "M001", "2024-06-06 12:00", new_end="2024-06-06 12:30")


# --------------------------------------------------------------------------- 3. relabel kinds

def test_relabel_kinds_are_targets_only():
    kinds = relabel_kinds()
    assert {"top_up (hold)", "cold_fill (production)", "boiloff", "stall", "feed", "production_feed"} <= set(kinds)
    assert not any(k.startswith("logbook_unmatched") for k in kinds)
    assert len(kinds) == len(set(kinds))
    ev = _ev([("M001", "logbook_unmatched", "2024-06-06 12:00", "2024-06-06 12:00")])
    assert relabel_kinds(ev) == kinds                           # the events do not change the targets
    shown = display_kinds(ev)
    assert shown[:len(kinds)] == kinds and shown[len(kinds):] == ["logbook_unmatched"]


def test_every_kind_detect_emits_is_a_relabel_target():
    import re
    from pathlib import Path

    import fridge_twin.labels.detect as detect
    src = Path(detect.__file__).read_text()
    emitted = set(re.findall(r'kind(?:, reason)? ?= ?\(?"([a-z_]+)"', src))
    assert {"blip", "stall", "feed", "production_feed", "vapour_cooling"} <= emitted
    assert emitted <= set(relabel_kinds())
    assert set(REVIEW_KINDS) <= set(relabel_kinds())


# --------------------------------------------------------------------------- 4. duplicate keys

def test_two_typed_mentions_at_the_same_minute(tmp_path):
    ev = _ev([("M001", "logbook_unmatched", "2024-06-06 12:00", "2024-06-06 12:00"),
              ("M002", "logbook_unmatched", "2024-06-06 12:00", "2024-06-06 12:00")]).assign(
        logbook_ids=["ECL #1", "ECL #2"])
    _write_review(tmp_path, ev)
    set_review(tmp_path, "M001", "2024-06-06 12:00", verdict="ok", note="one")
    set_review(tmp_path, "M002", "2024-06-06 12:00", verdict="wrong", note="two")
    swapped = ev.assign(id=["M002", "M001"], logbook_ids=["ECL #2", "ECL #1"])   # renumbered, other order
    _write_review(tmp_path, swapped)                            # used to raise InvalidIndexError
    r = read_review(tmp_path).set_index("logbook_ids")
    assert len(r) == 2
    assert (r.loc["ECL #1", "note"], r.loc["ECL #2", "note"]) == ("one", "two")   # follows the logbook entry
    _write_review(tmp_path, swapped)                            # stable on a second pass
    assert read_review(tmp_path).set_index("logbook_ids").loc["ECL #2", "verdict"] == "wrong"


def test_one_typed_row_is_never_copied_onto_two_new_rows(tmp_path):
    ev = _ev([("M001", "logbook_unmatched", "2024-06-06 12:00", "2024-06-06 12:00")]).assign(logbook_ids="ECL #1")
    _write_review(tmp_path, ev)
    set_review(tmp_path, "M001", "2024-06-06 12:00", note="typed")
    two = _ev([("M001", "logbook_unmatched", "2024-06-06 12:00", "2024-06-06 12:00"),
               ("M002", "logbook_unmatched", "2024-06-06 12:00", "2024-06-06 12:00")]).assign(
        logbook_ids=["ECL #9", "ECL #1"])
    _write_review(tmp_path, two)
    r = read_review(tmp_path).set_index("id")
    assert (r.loc["M002", "note"], r.loc["M001", "note"]) == ("typed", "")


def test_duplicate_typed_rows_in_the_file_are_all_kept(tmp_path):
    rows = [dict(id=i, load="L06", kind="stall", start="2024-06-06 12:00", end="2024-06-06 12:10",
                 needs_confirmation="False", logbook_ids="", plot="", verdict=v, note="", new_start="",
                 new_end="", new_kind="") for i, v in (("N001", "ok"), ("N002", "wrong"))]
    pd.DataFrame(rows).to_csv(tmp_path / "review.csv", index=False)
    _write_review(tmp_path, _ev([("N007", "stall", "2024-06-06 12:00", "2024-06-06 12:10")]))
    r = read_review(tmp_path)
    assert sorted(r.verdict) == ["ok", "wrong"]                 # one carried, one orphaned: nothing lost
    assert len(read_review(tmp_path, live=True)) == 1


# --------------------------------------------------------------------------- 5/6. orphans and lookup

def test_orphans_are_easy_to_exclude(tmp_path):
    _write_review(tmp_path, EV)
    set_review(tmp_path, "F001", "2024-06-06 20:11", verdict="ok")
    set_review(tmp_path, "B01", "2024-06-07 01:00", verdict="exclude")
    # F001 vanishes; a new, unrelated F001 appears elsewhere
    _write_review(tmp_path, _ev([("F001", "top_up (hold)", "2024-06-09 08:00", "2024-06-09 08:20"),
                                 ("B01", "boiloff", "2024-06-07 01:00", "2024-06-07 05:00")]))
    r = read_review(tmp_path)
    assert is_orphan(r).sum() == 1 and len(r) == 3
    live = read_review(tmp_path, live=True)
    assert not is_orphan(live).any() and len(live) == 2
    assert reviewed(r) == {("B01", "2024-06-07 01:00")}         # the new F001 is not "done"
    assert get_review(tmp_path, "F001", "2024-06-09 08:00").verdict == ""
    assert get_review(tmp_path, "F001", "2024-06-06 20:11") is None      # the orphan is not found
    assert get_review(tmp_path, "F999", "2024-06-09 08:00") is None
    with pytest.raises(KeyError):
        set_review(tmp_path, "F001", "2024-06-06 20:11", verdict="wrong")


def test_orphan_comes_back_when_its_event_returns(tmp_path):
    _write_review(tmp_path, EV)
    set_review(tmp_path, "F001", "2024-06-06 20:11", verdict="ok")
    _write_review(tmp_path, EV.iloc[1:])
    _write_review(tmp_path, EV.iloc[1:])                        # an orphan stays one orphan
    assert is_orphan(read_review(tmp_path)).sum() == 1
    _write_review(tmp_path, EV.assign(id=["F003", "B01"]))
    r = read_review(tmp_path)
    assert not is_orphan(r).any() and r.set_index("id").loc["F003", "verdict"] == "ok"
    assert r.kind.tolist() == ["cold_fill (hold)", "boiloff"]


# --------------------------------------------------------------------------- 7. shifted start

def test_shifted_fill_start_does_not_hand_its_verdict_to_a_non_fill(tmp_path):
    """ADR-0007: F001 used to start at 09:04; vapour cooling split off as N001 09:04-20:10 and F001 now starts at
    20:11. F001's old verdict must not land on N001."""
    old = _ev([("F001", "cold_fill (hold)", "2024-06-06 09:04", "2024-06-06 20:29")])
    _write_review(tmp_path, old)
    set_review(tmp_path, "F001", "2024-06-06 09:04", verdict="wrong", note="vapour cooling, not a fill")
    new = _ev([("N001", "vapour_cooling", "2024-06-06 09:04", "2024-06-06 20:10"),
               ("F001", "cold_fill (hold)", "2024-06-06 20:11", "2024-06-06 20:29")])
    _write_review(tmp_path, new)
    r = read_review(tmp_path)
    live = read_review(tmp_path, live=True).set_index("id")
    assert (live[["verdict", "note"]] == "").all().all()        # neither new event inherits it
    orphan = r[is_orphan(r)].iloc[0]
    assert orphan.verdict == "wrong" and orphan.note == "vapour cooling, not a fill"


def test_relabelled_row_follows_its_new_kind(tmp_path):
    old = _ev([("F001", "cold_fill (hold)", "2024-06-06 09:04", "2024-06-06 20:29")])
    _write_review(tmp_path, old)
    set_review(tmp_path, "F001", "2024-06-06 09:04", verdict="ok", new_kind="vapour_cooling")
    _write_review(tmp_path, _ev([("N001", "vapour_cooling", "2024-06-06 09:04", "2024-06-06 20:10")]))
    r = read_review(tmp_path)
    assert not is_orphan(r).any() and r.set_index("id").loc["N001", "new_kind"] == "vapour_cooling"


def test_non_fill_kind_change_keeps_the_verdict(tmp_path):
    _write_review(tmp_path, _ev([("N001", "stall", "2024-06-06 09:04", "2024-06-06 09:30")]))
    set_review(tmp_path, "N001", "2024-06-06 09:04", verdict="ok")
    _write_review(tmp_path, _ev([("N001", "boiloff_transition", "2024-06-06 09:04", "2024-06-06 09:30")]))
    assert get_review(tmp_path, "N001", "2024-06-06 09:04").verdict == "ok"


def test_every_label_kind_has_a_definition():
    from fridge_twin.labels.plots import FILL_KINDS, NON_FILL_KINDS, kind_definitions, kind_glossary
    defs = kind_definitions()
    base = {k.split(" (")[0] for k in FILL_KINDS} | set(NON_FILL_KINDS) | {"boiloff", "logbook_unmatched"}
    assert base <= set(defs), f"no definition for {sorted(base - set(defs))}"
    text = kind_glossary()
    assert all(k in text for k in base)


def test_atomic_save_keeps_the_file_permissions(tmp_path):
    import os
    import stat

    import pandas as pd

    from fridge_twin.labels.plots import _write_csv
    path = tmp_path / "review.csv"
    _write_csv(pd.DataFrame({"a": [1]}), path)              # new file: the umask's usual mode, not mkstemp's 0600
    umask = os.umask(0)
    os.umask(umask)
    assert stat.S_IMODE(path.stat().st_mode) == 0o666 & ~umask
    os.chmod(path, 0o640)
    _write_csv(pd.DataFrame({"a": [2]}), path)              # existing file: its own mode is kept
    assert stat.S_IMODE(path.stat().st_mode) == 0o640
