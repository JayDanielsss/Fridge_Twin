"""The maintainer's decisions on the #4 verdicts (Jay, 2026-12-14).

`CONFIRMED` maps a constant to the value Jay confirmed and his note. The report lists a confirmed item as such only
while the data still gives that value; if a rerun changes it, the item goes back on the confirm list.
"""

DECIDED = "2026-12-14"

PRIMING_NOTE = ("reference only: priming is not a hard requirement, the agent discovers whether precool helps "
                "(`priming_required` = off)")

CONFIRMED: dict[str, tuple[str | float, str]] = {
    "interlock_fill_timer_verdict": ("disabled", "no fill timer in 2024; default off"),
    "interlock_heatex_top_verdict": ("disabled", "no trip in L06-L07: the bypass never stopped at the 0.5-turn trip "
                                                 "position (Fridge Fill Procedure); it was switched off in May (ELOG #1123). "
                                                 "The default stays on, because overfilling is a failure mode"),
    "interlock_trip_position_turns": (0.5, "the procedure value: a Heat-Ex Top trip sets the bypass valve to 0.5 turns; "
                                           "the procedure names the bypass only"),
    "prime_minutes_top_up": (30.0, PRIMING_NOTE),
    "prime_minutes_cold_fill": (105.0, PRIMING_NOTE),
}

GVB_SAME_DRIVE = ("assumed (Jay, 2026-12-14): the GV bypass uses the same drive as RV and BV, so its top speed is the "
                  "RV speed; it has no command channel, so the data cannot measure it. The measured `gvb_speed_p95` is a "
                  "lower bound and is consistent with this")
HEATEX_DEFAULT = ("on, whatever the 2024 verdict: overfilling is a failure mode, and the agent must not learn to rely "
                  "on overfilling (Jay, 2026-12-14)")
PRIMING_REQUIRED = ("off (Jay, 2026-12-14): the environment does not enforce priming; the agent discovers whether "
                    "precooling the separator helps. 2024 cold fills opened after ~12 min of precool, not the "
                    "procedure's 90-120 min")
