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
