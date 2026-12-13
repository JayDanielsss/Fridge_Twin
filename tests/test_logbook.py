import pandas as pd

from fridge_twin.labels.logbook import extract_mentions, match_mentions


def T(s):
    return pd.Timestamp(s).tz_localize("America/Chicago")


def entries(*rows):
    return pd.DataFrame([dict(id=i, log=log, date=T(d), subject="", text=t) for i, log, d, t in rows])


def test_fill_lines_are_found_with_their_stated_times():
    e = entries((5867, "ECL", "2024-06-26 16:09",
                 "Summary: [8:31] started the Fridge Fill Procedure\n\n-> changed to separator flow to 20 SLM"
                 "\n\n[9:33] fridge finished filling and set the separator flow to 10 SLM.\n"))
    m = extract_mentions(e)
    assert list(m.entry) == ["ECL #5867", "ECL #5867"]
    assert list(m.stated_start) == [T("2024-06-26 08:31"), T("2024-06-26 09:33")]


def test_comment_timestamps_and_am_pm_are_used():
    e = entries((5453, "ECL", "2024-06-08 03:56",
                 "Owl shift summary Comment by A (a) 06/08/2024 06:07:02: 05:05 a.m. Target Operator filled "
                 "the fridge to heat-Ex bottom Comment by A (a) 06/08/2024 07:26:08: 07:23 a.m. Run ended"))
    m = extract_mentions(e)
    assert len(m) == 1
    assert m.iloc[0].stated_start == T("2024-06-08 05:05")


def test_clock_times_after_the_entry_belong_to_the_previous_day_or_the_evening():
    e = entries((1, "ECL", "2024-07-04 01:53", "Today at 18:28 we filled the fridge"),
                (2, "ELOG", "2024-06-09 21:07", "Fridge fill started 8:39"))
    m = extract_mentions(e)
    assert list(m.stated_start) == [T("2024-07-03 18:28"), T("2024-06-09 20:39")]


def test_non_fridge_and_negated_fills_are_ignored():
    e = entries((1, "ECL", "2024-06-07 23:31", "Fill out this form (only for the Day Shift)"),
                (2, "ECL", "2024-06-05 23:42", "Filling purifier and magnet shield"),
                (3, "ECL", "2024-06-06 16:19", "Fridge not filled just kept cold with vapours."),
                (4, "ELOG", "2024-06-07 11:55", "Filling the magnet LHe space using the dewar A"))
    assert extract_mentions(e).empty


def test_mentions_match_fills_by_stated_time_or_are_listed_with_the_nearest_fill():
    e = entries((5867, "ECL", "2024-06-26 16:09",
                 "[8:31] started the Fridge Fill Procedure\n[9:33] fridge finished filling"),
                (5463, "ECL", "2024-06-09 00:52", "00:17 a.m. Target operator Filled the fridge to heat-Ex Bottom."))
    fills = pd.DataFrame(dict(fill_id=["F1", "F2"],
                              start=[T("2024-06-09 00:16"), T("2024-06-26 10:01")],
                              end=[T("2024-06-09 00:19"), T("2024-06-26 10:31")]))
    m = match_mentions(extract_mentions(e), fills)
    hit = m[m.entry == "ECL #5463"].iloc[0]
    assert hit.match_kind == "stated_time" and hit.matched_id == "F1"
    miss = m[m.entry == "ECL #5867"]
    assert (miss.match_kind == "none").all()
    assert miss.iloc[-1].nearest_id == "F2"
    # "[9:33] fridge finished filling" is an end statement: compared with the fill's end (10:31)
    assert miss.iloc[-1].nearest_offset_min == 58


def test_elog_html_tables_keep_the_time_with_the_action():
    html = ("<table><tr><td>Time</td><td>Action</td></tr><tr><td>3:21</td><td><p>Started filling the "
            "fridge</p></td></tr><tr><td>3:45</td><td>Stopped the fridge fill (filled up to Heat Ex Bottom)"
            "</td></tr></table>")
    m = extract_mentions(entries((1203, "ELOG", "2024-06-18 03:50", html)))
    assert list(m.stated_start) == [T("2024-06-18 03:21"), T("2024-06-18 03:45")]
    assert list(m.phase) == ["start", "end"]


def test_explicit_dates_override_the_entry_date():
    m = extract_mentions(entries((1202, "ELOG", "2024-06-17 17:31", "06/18/2024 08:30 am: Fill the fridge up to Heat Ex.")))
    assert m.iloc[0].stated_start == T("2024-06-18 08:30")


def test_zero_padded_hours_are_24h_and_elog_rows_may_come_after_the_posting_time():
    # ELOG #1203 was posted 03:21 and later edited: its "08:34 Started filling" row is that morning
    e = entries((1203, "ELOG", "2024-06-18 03:21", "<tr><td>08:34</td><td>Started filling the fridge</td></tr>"))
    assert extract_mentions(e).iloc[0].stated_start == T("2024-06-18 08:34")


def test_planning_lines_are_not_mentions():
    e = entries((1206, "ELOG", "2024-06-18 18:19", "<tr><td>06/20/2024</td><td>06:30</td><td>Need a fridge fill</td></tr>"),
                (5587, "ECL", "2024-06-15 09:05", "They are maintaining the fridge until they start filling it up."))
    assert extract_mentions(e).empty


def test_month_name_dates_set_the_day():
    e = entries((1198, "ELOG", "2024-06-16 14:05", "June 15, 19:50: filled fridge and put it in hold mode"))
    assert extract_mentions(e).iloc[0].stated_start == T("2024-06-15 19:50")


def test_out_only_counts_as_a_whole_word():
    # "about", "without", "throughout" end in "out" but are not "fill out [a form]"
    e = entries((1, "ECL", "2024-06-10 02:00", "Fridge filled at 01:30, took about 15 min"),
                (2, "ECL", "2024-06-10 02:00", "Filled the fridge without any problem at 01:40"),
                (3, "ECL", "2024-06-10 02:00", "Fridge filled at 01:50, nose level stable throughout"))
    assert list(extract_mentions(e).id) == [1, 2, 3]


def test_a_reported_fill_with_if_in_the_line_is_kept_but_a_conditional_one_is_not():
    e = entries((1, "ECL", "2024-06-10 02:00", "Fridge filled to Heat-Ex Bottom at 01:30; not sure if the probe is right"),
                (2, "ECL", "2024-06-10 02:00", "Fill the fridge if the nose drops below 40%"))
    assert list(extract_mentions(e).id) == [1]


def test_month_names_work_for_every_month():
    e = entries((1, "ELOG", "2024-08-03 14:05", "Aug 2, 19:50: filled fridge and put it in hold mode"),
                (2, "ELOG", "2024-05-02 10:00", "May 1 17:15 fridge filled to Heat-Ex Bottom"),
                (3, "ELOG", "2024-12-02 10:00", "December 1, 13:15 fridge filled"))
    assert list(extract_mentions(e).stated_start) == [T("2024-08-02 19:50"), T("2024-05-01 17:15"),
                                                      T("2024-12-01 13:15")]


def test_an_impossible_day_is_not_a_date():
    e = entries((1, "ELOG", "2024-07-02 10:00", "July 45 07:15 fridge filled"))
    assert extract_mentions(e).iloc[0].stated_start == T("2024-07-02 07:15")
