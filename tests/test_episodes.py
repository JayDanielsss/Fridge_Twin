import pandas as pd

from fridge_twin.labels.episodes import EpisodeParams, cut_episodes, split_stretch


def T(s):
    return pd.Timestamp(s).tz_localize("America/Chicago")


def test_long_stretch_is_split_at_fill_ends_into_12_to_24h_pieces():
    start, end = T("2024-06-17 00:00"), T("2024-06-19 12:00")   # 60 h
    fill_ends = [T("2024-06-17 05:00"), T("2024-06-17 18:00"), T("2024-06-18 08:00"),
                 T("2024-06-18 20:00"), T("2024-06-19 09:00")]
    pieces = split_stretch(start, end, fill_ends, EpisodeParams())
    assert pieces[0] == (start, T("2024-06-17 18:00"))
    assert pieces[-1][1] == end
    assert all(b > a for a, b in pieces)
    assert all((b - a) <= pd.Timedelta(hours=24) for a, b in pieces[:-1])


def test_stretch_with_no_fill_after_the_last_cut_is_merged_back():
    start, end = T("2024-06-17 00:00"), T("2024-06-18 06:00")   # 30 h
    pieces = split_stretch(start, end, [T("2024-06-17 20:00")], EpisodeParams())
    # cutting at 20:00 would leave a 10 h tail with no fill: keep it in one piece instead
    assert pieces == [(start, end)]


def test_exclusions_cut_episodes_and_are_listed_with_reasons():
    idx = pd.date_range(T("2024-06-17 00:00"), T("2024-06-18 23:59"), freq="1min")
    f = pd.DataFrame(index=idx, data=dict(pump="backing", p_fridge=600.0, nose=80.0, rv=0.0))
    f.loc[T("2024-06-17 12:00"):T("2024-06-17 15:59"), "pump"] = "off"
    loads = pd.DataFrame(dict(load_id=["L07"], start=[idx[0]], end=[idx[-1]]))
    fills = pd.DataFrame(dict(fill_id=["F1", "F2"], start=[T("2024-06-17 03:00"), T("2024-06-18 03:00")],
                              end=[T("2024-06-17 03:20"), T("2024-06-18 03:20")], mode="hold"))
    quenches = pd.DataFrame(dict(time_central=[T("2024-06-18 20:00")], kind=["soft"], source=["ECL #1"]))
    boil = pd.DataFrame(columns=["start", "end"])
    ep, ex = cut_episodes(f, loads, fills, boil, quenches)
    assert list(ex.reason) == ["pump_stack_off", "quench", "fragment"]
    assert len(ep) == 2
    assert ep.iloc[0].end == T("2024-06-17 11:59")
    assert ep.iloc[0].fill_ids == "F1"
    assert ep.iloc[1].start == T("2024-06-17 16:00")
    assert ep.iloc[1].fill_ids == "F2"
    assert ep.iloc[1].end == T("2024-06-18 19:59")


def test_pieces_never_share_a_minute_and_start_after_the_closing_fill():
    start, end = T("2024-06-17 00:00"), T("2024-06-19 12:00")
    fill_ends = [T("2024-06-17 05:00"), T("2024-06-17 18:00"), T("2024-06-18 08:00"),
                 T("2024-06-18 20:00"), T("2024-06-19 09:00")]
    pieces = split_stretch(start, end, fill_ends, EpisodeParams())
    assert len(pieces) > 1
    for (_, b), (a, _) in zip(pieces, pieces[1:]):
        assert b in fill_ends                       # each piece ends on a fill's last minute
        assert a == b + pd.Timedelta(minutes=1)     # the next starts on the minute after it


def test_episode_after_a_cut_starts_after_the_fill_that_closed_the_one_before():
    idx = pd.date_range(T("2024-06-17 00:00"), T("2024-06-19 11:59"), freq="1min")
    f = pd.DataFrame(index=idx, data=dict(pump="backing", p_fridge=600.0, nose=80.0, rv=0.0))
    loads = pd.DataFrame(dict(load_id=["L07"], start=[idx[0]], end=[idx[-1]]))
    starts = [T("2024-06-17 04:40"), T("2024-06-17 17:40"), T("2024-06-18 07:40"), T("2024-06-18 19:40"),
              T("2024-06-19 08:40")]
    fills = pd.DataFrame(dict(fill_id=[f"F{i}" for i in range(1, 6)], start=starts,
                              end=[s + pd.Timedelta(minutes=20) for s in starts], mode="hold"))
    ep, _ = cut_episodes(f, loads, fills, pd.DataFrame(columns=["start", "end"]),
                         pd.DataFrame(columns=["time_central", "kind", "source"]))
    assert len(ep) > 1
    for prev, nxt in zip(ep.itertuples(), ep.iloc[1:].itertuples()):
        closing = fills[fills.fill_id == prev.fill_ids.split(";")[-1]].iloc[0]
        assert prev.end == closing.end and nxt.start > closing.end


def test_a_stretch_that_opens_or_closes_inside_a_fill_is_trimmed_to_whole_fills():
    # a quench window ends at 06:00 in the middle of fill F1 (05:40-06:20): the episode starts after F1
    idx = pd.date_range(T("2024-06-17 00:00"), T("2024-06-18 23:59"), freq="1min")
    f = pd.DataFrame(index=idx, data=dict(pump="backing", p_fridge=600.0, nose=80.0, rv=0.0))
    f.loc[T("2024-06-18 22:00"):, "pump"] = "boosters"          # production starts inside F3 (21:50-22:10)
    loads = pd.DataFrame(dict(load_id=["L07"], start=[idx[0]], end=[idx[-1]]))
    starts = [T("2024-06-17 05:40"), T("2024-06-18 03:00"), T("2024-06-18 21:50")]
    fills = pd.DataFrame(dict(fill_id=["F1", "F2", "F3"], start=starts,
                              end=[s + pd.Timedelta(minutes=20) for s in starts], mode="hold"))
    quenches = pd.DataFrame(dict(time_central=[T("2024-06-17 04:00")], kind=["soft"], source=["ECL #1"]))
    ep, ex = cut_episodes(f, loads, fills, pd.DataFrame(columns=["start", "end"]), quenches)
    assert len(ep) == 1
    assert ep.iloc[0].start == T("2024-06-17 06:01") and ep.iloc[0].end == T("2024-06-18 21:49")
    assert ep.iloc[0].fill_ids == "F2"
    part = ex[ex.reason == "partial_fill"]
    assert list(part.start) == [T("2024-06-17 06:00"), T("2024-06-18 21:50")]
    assert list(part.end) == [T("2024-06-17 06:00"), T("2024-06-18 21:59")]


def _frame(a, b):
    idx = pd.date_range(T(a), T(b), freq="1min")
    return idx, pd.DataFrame(index=idx, data=dict(pump="backing", p_fridge=600.0, nose=80.0, rv=0.0))


def test_a_boiloff_stretch_with_no_hold_fill_is_a_boiloff_episode_with_its_refill():
    """Like B04 (Jul 7 2024): hold with no fill until the nose dries, boil-off cooling with the boosters on,
    then a cold fill straight after it."""
    idx, f = _frame("2024-07-06 20:00", "2024-07-07 23:59")
    f.loc[T("2024-07-07 08:00"):T("2024-07-07 20:30"), "pump"] = "boosters"
    loads = pd.DataFrame(dict(load_id=["L08"], start=[idx[0]], end=[idx[-1]]))
    boil = pd.DataFrame(dict(boiloff_id=["B04"], start=[T("2024-07-07 08:00")], end=[T("2024-07-07 20:00")]))
    fills = pd.DataFrame(dict(fill_id=["F089"], start=[T("2024-07-07 20:01")], end=[T("2024-07-07 20:25")],
                              mode="production"))
    ep, ex = cut_episodes(f, loads, fills, boil, pd.DataFrame(columns=["time_central", "kind", "source"]))
    assert len(ep) == 1
    e = ep.iloc[0]
    assert e.episode_type == "boiloff" and e.boiloff_ids == "B04" and e.fill_ids == "F089"
    assert e.start == idx[0] and e.end >= T("2024-07-07 20:25")
    # boosters on outside the boil-off and its refill is still production
    assert ex[ex.reason == "production"].start.tolist() == [T("2024-07-07 20:26")]


def test_a_stretch_with_neither_a_hold_fill_nor_boiloff_is_still_no_fill():
    idx, f = _frame("2024-07-06 00:00", "2024-07-06 11:59")
    loads = pd.DataFrame(dict(load_id=["L08"], start=[idx[0]], end=[idx[-1]]))
    ep, ex = cut_episodes(f, loads, pd.DataFrame(columns=["fill_id", "start", "end", "mode"]),
                          pd.DataFrame(columns=["boiloff_id", "start", "end"]),
                          pd.DataFrame(columns=["time_central", "kind", "source"]))
    assert ep.empty and list(ex.reason) == ["no_fill"]


def test_episodes_longer_than_the_maximum_say_why():
    # one fill near the end of a 30 h stretch: the only cut point leaves a fill-less tail, so no cut
    idx, f = _frame("2024-06-17 00:00", "2024-06-18 05:59")
    loads = pd.DataFrame(dict(load_id=["L07"], start=[idx[0]], end=[idx[-1]]))
    fills = pd.DataFrame(dict(fill_id=["F1"], start=[T("2024-06-17 20:00")], end=[T("2024-06-17 20:20")], mode="hold"))
    ep, _ = cut_episodes(f, loads, fills, pd.DataFrame(columns=["boiloff_id", "start", "end"]),
                         pd.DataFrame(columns=["time_central", "kind", "source"]))
    e = ep.iloc[0]
    assert e.duration_h > EpisodeParams().max_episode_h
    assert "fill end" in e.over_max_reason and "20.3 h" in e.over_max_reason
    short = ep[ep.duration_h <= EpisodeParams().max_episode_h]
    assert (short.over_max_reason == "").all()
