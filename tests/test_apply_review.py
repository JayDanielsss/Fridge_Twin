"""Applying review.csv after detection ("overrides after detect"), on a synthetic 30 h hold-mode load."""

import numpy as np
import pandas as pd
import pytest

from fridge_twin.labels.apply_review import ORPHAN, load_review
from fridge_twin.labels.pipeline import label_frame, reviewed
from fridge_twin.labels.plots import _write_review, events, read_review, set_review
from tests.synthetic import add_blip, add_top_up, hold_frame

CENTRAL = "America/Chicago"


def T(s):
    return pd.Timestamp(s).tz_localize(CENTRAL)


@pytest.fixture(scope="module")
def raw():
    """Top-ups F001-F006 at 03, 08, 13, 18, 23 h and 04:00 next day (18 min, 6 L each); a blip N001 at 05:30;
    one unmatched logbook mention M001 at 10:00. Episodes: E001 = F001-F005, E002 = F006."""
    f = hold_frame("2024-06-17 00:00", hours=30)
    for h in (3, 8, 13, 18, 23, 28):
        f = add_top_up(f, f"{T('2024-06-17') + pd.Timedelta(hours=h):%Y-%m-%d %H:%M}", minutes=18, nose_from=40)
    f = add_blip(f, "2024-06-17 05:30")
    f["microwaves"] = False
    ld = pd.DataFrame(dict(load_id=["L07"], start=[f.index[0]], end=[f.index[-1]]))
    lab = label_frame(f, ld, pd.DataFrame(columns=["fill_id", "start", "end"]),
                      pd.DataFrame(columns=["date", "text", "subject", "log", "id"]))
    lab.mentions = pd.DataFrame([dict(
        mention_id="M001", entry="ECL #1", log="ECL", id=1, entry_time=T("2024-06-17 10:30"),
        ref_time=T("2024-06-17 10:30"), stated_start=T("2024-06-17 10:00"), stated_end=pd.NaT, phase="start",
        text="filled the fridge at 10:00", match_kind="none", matched_id="", nearest_id="F002",
        nearest_offset_min=-120.0)])
    return lab


def _review(raw, tmp_path, *edits):
    """review.csv for `raw` (as the plots write it) with `edits` = (id, field=value, ...) applied via set_review."""
    _write_review(tmp_path, events(raw))
    starts = read_review(tmp_path).set_index("id").start
    for eid, fields in edits:
        set_review(tmp_path, eid, starts[eid], **fields)
    return load_review(tmp_path / "review.csv")


def _fill(lab, fid):
    return lab.fills.set_index("fill_id").loc[fid]


def test_raw_fixture_is_what_the_tests_assume(raw):
    assert list(raw.fills.fill_id) == [f"F00{i}" for i in range(1, 7)]
    assert list(raw.non_fills.kind) == ["blip"]
    assert list(raw.episodes.fill_ids) == ["F001;F002;F003;F004;F005", "F006"]
    assert raw.raw is None and raw.review_log is None   # no review: the labels are the detector's


def test_exclude_drops_the_event_everywhere_but_the_raw_labels(raw, tmp_path):
    lab = reviewed(raw, _review(raw, tmp_path, ("F002", dict(verdict="exclude")), ("N001", dict(verdict="exclude")),
                                ("M001", dict(verdict="exclude"))))
    assert "F002" not in set(lab.fills.fill_id) and lab.non_fills.empty
    assert "F002" not in ";".join(lab.episodes.fill_ids)
    assert "F002" in set(lab.raw.fills.fill_id)                       # raw untouched
    assert lab.mentions.set_index("mention_id").loc["M001", "match_kind"] == "excluded_by_review"
    flagged = set(lab.ambiguous.case_id) | set(", ".join(lab.ambiguous.subject).replace(" ", ",").split(","))
    assert not {"F002", "N001", "M001"} & flagged                     # never asked about again
    assert list(lab.fills.fill_id) == ["F001", "F003", "F004", "F005", "F006"]   # ids not renumbered
    assert (lab.review_log.action == "excluded").sum() == 3


def test_a_time_change_moves_the_fill_and_its_lhe_and_episode(raw, tmp_path):
    lab = reviewed(raw, _review(raw, tmp_path, ("F005", dict(verdict="ok", new_start="2024-06-17 23:10",
                                                              new_end="2024-06-18 00:30"))))
    old, new = _fill(raw, "F005"), _fill(lab, "F005")
    assert (new.start, new.end, new.duration_min) == (T("2024-06-17 23:10"), T("2024-06-18 00:30"), 81)
    assert new.review == "corrected" and new.confidence == "reviewed"
    # the later start leaves part of the draw in the pre-fill fit window, so the estimate drops
    assert old.operator_lhe_drawn_L == pytest.approx(6.0) and new.operator_lhe_drawn_L < 5.5
    # the end is now past 24 h, so the first episode is cut at F004's end instead and F005 joins the second
    assert old.episode_id == "E001" and new.episode_id == "E002"
    assert list(lab.episodes.fill_ids) == ["F001;F002;F003;F004", "F005;F006"]
    assert lab.review_log.set_index("id").loc["F005", "action"] == "corrected"


def test_a_fill_kind_relabel_sets_type_and_mode(raw, tmp_path):
    lab = reviewed(raw, _review(raw, tmp_path, ("F001", dict(verdict="wrong", new_kind="cold_fill (production)"))))
    r = _fill(lab, "F001")
    assert (r.type, r["mode"], r.review) == ("cold_fill", "production", "relabelled")
    assert "production_mode" in r["flags"]


def test_a_fill_relabelled_as_a_non_fill_moves_table(raw, tmp_path):
    lab = reviewed(raw, _review(raw, tmp_path, ("F003", dict(verdict="wrong", new_kind="stall", note="no liquid"))))
    assert "F003" not in set(lab.fills.fill_id)
    n = lab.non_fills.set_index("non_fill_id").loc["F003"]
    assert n.kind == "stall" and n.review == "relabelled" and "no liquid" in n.reason
    assert n.start == _fill(raw, "F003").start and n.duration_min == 18
    assert "F003" not in ";".join(lab.episodes.fill_ids)


def test_a_non_fill_relabelled_as_a_fill_is_measured_as_one(raw, tmp_path):
    lab = reviewed(raw, _review(raw, tmp_path, ("N001", dict(verdict="ok", new_kind="top_up (hold)"))))
    assert lab.non_fills.empty
    r = _fill(lab, "N001")
    assert (r.type, r["mode"], r.confidence) == ("top_up", "hold", "reviewed")
    assert r.max_run_turns == pytest.approx(0.9) and r.reached_target == "none"   # re-read from the frame
    assert "relabelled_from_blip" in r["flags"]
    assert r.episode_id == "E001"


def test_a_logbook_mention_relabelled_as_a_fill_becomes_a_new_fill(raw, tmp_path):
    lab = reviewed(raw, _review(raw, tmp_path, ("M001", dict(verdict="ok", new_kind="top_up (hold)",
                                                            new_end="2024-06-17 10:10"))))
    r = _fill(lab, "M001")
    assert (r.load, r.start, r.end, r.type, r.logbook_ids) == ("L07", T("2024-06-17 10:00"), T("2024-06-17 10:10"),
                                                                "top_up", "ECL #1")
    assert pd.notna(r.nose_start_pct)
    assert lab.mentions.set_index("mention_id").loc["M001", "match_kind"] == "reviewed_as_event"
    assert len(lab.fills) == len(raw.fills) + 1


def test_unsure_applies_nothing_but_stays_flagged(raw, tmp_path):
    lab = reviewed(raw, _review(raw, tmp_path, ("F004", dict(verdict="unsure", new_start="2024-06-17 17:50"))))
    cols = ["fill_id", "start", "end", "type", "mode", "operator_lhe_drawn_L", "episode_id"]
    pd.testing.assert_frame_equal(lab.fills[cols], raw.fills[cols])
    assert _fill(lab, "F004").review == "unsure" and _fill(lab, "F004").confidence == "inferred"
    case = lab.ambiguous.set_index("case_id").loc["F004"]
    assert case.kind == "review_unsure"
    assert "ignored: new_start" in lab.review_log.set_index("id").loc["F004", "detail"]


def test_wrong_with_no_correction_is_kept_and_flagged(raw, tmp_path):
    lab = reviewed(raw, _review(raw, tmp_path, ("F006", dict(verdict="wrong"))))
    assert _fill(lab, "F006").review == "wrong" and _fill(lab, "F006").end == _fill(raw, "F006").end
    assert lab.ambiguous.set_index("case_id").loc["F006", "kind"] == "review_wrong"


def test_orphans_and_mismatches_are_reported_not_applied(raw, tmp_path):
    from fridge_twin.labels.report import _review_section
    review = _review(raw, tmp_path, ("F001", dict(verdict="ok")))
    extra = review.iloc[[0, 0, 0]].copy()
    extra["id"], extra["start"], extra["verdict"] = ["F001", "F099", "F002"], \
        ["2024-06-17 02:00", "2024-06-17 09:00", "2024-06-17 08:00"], ["exclude", "exclude", "exclude"]
    extra.iloc[0, extra.columns.get_loc("kind")] = "top_up (hold)" + ORPHAN
    extra["load"] = ["L07", "L07", "L06"]                                # L06 is not in this run
    lab = reviewed(raw, pd.concat([review, extra], ignore_index=True))
    log = lab.review_log
    assert list(log.action) == ["ok", "not_applied", "not_applied", "outside_loads"]
    assert "orphan" in log.detail.iloc[1] and "no labelled event F099" in log.detail.iloc[2]
    assert set(lab.fills.fill_id) == set(raw.fills.fill_id)              # nothing dropped
    text = _review_section(lab, tmp_path / "review.csv")
    assert "### Not applied (2)" in text and "F099" in text and "orphan" in text


def test_keys_stay_stable_when_review_csv_is_regenerated(raw, tmp_path):
    edits = [("F001", dict(verdict="ok", new_start="2024-06-17 02:55")),
             ("F002", dict(verdict="exclude")),
             ("F003", dict(verdict="wrong", new_kind="stall")),
             ("N001", dict(verdict="ok", new_kind="top_up (hold)", new_end="2024-06-17 05:35")),
             ("M001", dict(verdict="ok", new_kind="top_up (hold)")),
             ("F004", dict(verdict="unsure"))]
    lab = reviewed(raw, _review(raw, tmp_path, *edits))
    _write_review(tmp_path, events(lab.for_review))                       # what plots / review / window do
    r = read_review(tmp_path)
    assert not r.kind.str.endswith(ORPHAN).any()
    typed = r[r.verdict != ""].set_index("id")
    assert set(typed.index) == {e for e, _ in edits}
    assert typed.loc["F001", "new_start"] == "2024-06-17 02:55"
    # reapplying the regenerated file gives the same labels
    again = reviewed(raw, load_review(tmp_path / "review.csv"))
    pd.testing.assert_frame_equal(again.fills, lab.fills)
    # (keying review.csv on the reviewed labels instead would orphan the corrected rows)
    _write_review(tmp_path, events(lab))
    assert read_review(tmp_path).kind.str.endswith(ORPHAN).any()


def test_cli_applies_review_csv_by_default_and_not_with_no_review(raw, tmp_path, monkeypatch):
    import fridge_twin.labels.__main__ as cli
    seen = []

    def fake_build(root, loads, cache_dir, review=None):
        seen.append(review)
        return raw if review is None else reviewed(raw, review)

    monkeypatch.setattr(cli, "build", fake_build)
    out = tmp_path / "out"
    (out / "plots").mkdir(parents=True)
    _review(raw, out / "plots", ("F002", dict(verdict="exclude")))
    (tmp_path / "Data" / "_store").mkdir(parents=True)          # a data root the CLI accepts (build is faked)
    base = ["--data-root", str(tmp_path), "--out", str(out), "--loads", "L07"]
    assert cli.main(base) == 0
    assert isinstance(seen[-1], pd.DataFrame)
    assert "F002" not in set(pd.read_csv(out / "fills.csv").fill_id)
    assert "## Human review applied" in (out / "report.md").read_text()
    assert cli.main(base + ["--no-review"]) == 0
    assert seen[-1] is None
    assert "F002" in set(pd.read_csv(out / "fills.csv").fill_id)
    assert "_Not applied_" in (out / "report.md").read_text()
    other = tmp_path / "other.csv"
    _review(raw, tmp_path, ("F003", dict(verdict="exclude")))
    (tmp_path / "review.csv").rename(other)
    assert cli.main(base + ["--review", str(other)]) == 0
    assert set(seen[-1][seen[-1].verdict == "exclude"].id) == {"F003"}
    assert np.isin(["F002"], pd.read_csv(out / "fills.csv").fill_id).all()


def test_a_correction_that_runs_into_another_event_is_listed(raw, tmp_path):
    from fridge_twin.labels.report import _overlaps
    lab = reviewed(raw, _review(raw, tmp_path, ("F001", dict(verdict="ok", new_end="2024-06-17 05:31"))))
    ov = _overlaps(lab)
    assert list(ov.event) == ["F001 top_up (hold)"] and list(ov.overlaps) == ["N001 blip"]


def _nf(nid, start, end, kind="production_feed"):
    from fridge_twin import sources as S
    return dict(non_fill_id=nid, load="L07", start=S.central(start), end=S.central(end), kind=kind, mode="production",
                duration_min=0, max_run_turns=1.0, max_bypass_turns=0.0, nose_start_pct=100.0, nose_end_pct=100.0,
                reason="", logbook_ids="")


def _trim_case(rows, review_rows):
    from fridge_twin.labels.apply_review import Tables, apply_review
    empty = pd.DataFrame()
    t = Tables(pd.DataFrame(columns=["fill_id", "start", "end", "type", "mode", "confidence"]), pd.DataFrame(rows),
               pd.DataFrame(columns=["boiloff_id", "start", "end"]), pd.DataFrame(columns=["mention_id", "match_kind"]))
    review = pd.DataFrame(review_rows).reindex(columns=["id", "load", "kind", "start", "end", "verdict", "note",
                                                        "new_start", "new_end", "new_kind"]).fillna("")
    return apply_review(t, review)


def test_a_corrected_event_trims_the_unreviewed_neighbour_it_runs_into():
    # Jun 13 2024: N024 (kick) moved to start 17:23, into N023 (feed, 16:58-17:24)
    out, log = _trim_case([_nf("N023", "2024-06-13 16:58", "2024-06-13 17:24"),
                           _nf("N024", "2024-06-13 17:25", "2024-06-13 17:26", "production_kick")],
                          [dict(id="N024", load="L07", kind="production_kick", start="2024-06-13 17:25",
                                end="2024-06-13 17:26", verdict="ok", new_start="2024-06-13 17:23")])
    nf = out.non_fills.set_index("non_fill_id")
    assert str(nf.at["N023", "end"])[:16] == "2024-06-13 17:22:00"[:16] and nf.at["N023", "review"] == "trimmed"
    assert str(nf.at["N024", "start"])[:16] == "2024-06-13 17:23"
    t = log[log.action == "trimmed"]
    assert list(t.id) == ["N023"] and "N024" in t.detail.iat[0]


def test_an_unreviewed_event_inside_a_corrected_one_is_dropped_and_after_it_is_pushed_later():
    out, log = _trim_case([_nf("N001", "2024-06-13 10:00", "2024-06-13 10:05"),
                           _nf("N002", "2024-06-13 10:07", "2024-06-13 10:08"),
                           _nf("N003", "2024-06-13 10:09", "2024-06-13 10:20")],
                          [dict(id="N001", load="L07", kind="production_feed", start="2024-06-13 10:00",
                                end="2024-06-13 10:05", verdict="ok", new_end="2024-06-13 10:10")])
    nf = out.non_fills.set_index("non_fill_id")
    assert "N002" not in nf.index
    assert str(nf.at["N003", "start"])[:16] == "2024-06-13 10:11"
    assert sorted(log[log.action == "trimmed"].id) == ["N002", "N003"]


def test_two_reviewed_events_that_overlap_are_left_and_logged():
    out, log = _trim_case([_nf("N001", "2024-06-13 10:00", "2024-06-13 10:05"),
                           _nf("N002", "2024-06-13 10:07", "2024-06-13 10:08")],
                          [dict(id="N001", load="L07", kind="production_feed", start="2024-06-13 10:00",
                                end="2024-06-13 10:05", verdict="ok", new_end="2024-06-13 10:07"),
                           dict(id="N002", load="L07", kind="production_feed", start="2024-06-13 10:07",
                                end="2024-06-13 10:08", verdict="ok", new_end="2024-06-13 10:09")])
    assert len(out.non_fills) == 2
    assert (log.action == "not_applied").sum() >= 1 and "both reviewed" in " ".join(log.detail)
