"""Changepoint alignment against grid-filled MTA truth (training/review.py).

The truth dict only holds alert-bearing ticks; the matcher must walk the full
tick grid so alert-clear (recovery) changepoints exist.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from momentarily.hmm import Observation
from momentarily.mapping import CANONICAL_SEVERITY_FLOOR
from training.eval import PredictionRecord, TransitionRecord, published_arm
from training.load import TickObservation
from training.recovery_baseline import derive_graded_mta_state, mta_truth
from training.review import (
    changepoint_alignment,
    confusion,
    escalation_published_map,
    select_escalation_source,
)

TICK = 300
T0 = 1_700_000_100  # tick-aligned


def _transition(
    exited_at: int,
    route: str = "1",
    prev: str = "disrupted",
    new: str = "normal",
) -> TransitionRecord:
    return TransitionRecord(
        ts=exited_at,
        route=route,
        prev_state=prev,
        new_state=new,
        regime_entered_at=T0,
        exited_at=exited_at,
        dwell_sec=exited_at - T0,
    )


def test_recovery_changepoint_is_visible():
    # Alerts active T0..T0+25min, absent after. MTA changepoints: T0
    # (normal→disrupted) and T0+30min (first alert-free tick → normal). An HMM
    # exit 2 minutes after the recovery must match it — before the grid fill,
    # recoveries never appeared in the truth series and this returned None.
    truth = {("1", T0 + i * TICK): "disrupted" for i in range(6)}
    deltas = changepoint_alignment(
        [_transition(T0 + 6 * TICK + 120)],
        truth,
        window_start=T0 - 2 * TICK,
        window_end=T0 + 24 * TICK,
    )
    assert deltas == [-2.0]


def test_unmatched_when_no_nearby_change():
    truth = {("1", T0): "disrupted"}
    deltas = changepoint_alignment(
        [_transition(T0 + 7200)],
        truth,
        window_start=T0,
        window_end=T0 + 7200,
    )
    assert deltas == [None]


def test_route_without_truth_entries_is_unmatched():
    truth = {("1", T0): "disrupted"}
    deltas = changepoint_alignment(
        [_transition(T0 + TICK, route="Q")],
        truth,
        window_start=T0,
        window_end=T0 + 7200,
    )
    assert deltas == [None]


# ---------------------------------------------------------------------------
# Severity-graded MTA truth
# ---------------------------------------------------------------------------


def test_graded_state_demotes_minor_alerts_at_severe_floor():
    """Ordinary delays / routine reroutes (tier 1) read normal at floor 2, so the
    HMM filtering them is scored as correct rather than a miss."""
    assert derive_graded_mta_state(("Delays",), floor=2) == "normal"
    assert derive_graded_mta_state(("Trains Rerouted",), floor=2) == "normal"
    # At floor 1 the same tick counts as disrupted — the breadth truth.
    assert derive_graded_mta_state(("Delays",), floor=1) == "disrupted"


def test_graded_state_keeps_severe_and_suspension():
    assert derive_graded_mta_state(("Severe Delays",), floor=2) == "disrupted"
    assert derive_graded_mta_state(("Suspended",), floor=2) == "suspended"
    # A severe alert alongside minor ones still grades disrupted.
    assert derive_graded_mta_state(("Delays", "Severe Delays"), floor=2) == "disrupted"
    # Suspension outranks everything regardless of floor.
    assert derive_graded_mta_state(("Suspended", "Delays"), floor=5) == "suspended"


def test_graded_state_no_alerts_is_normal():
    assert derive_graded_mta_state((), floor=2) == "normal"
    assert derive_graded_mta_state(("Planned - Service Change",), floor=2) == "normal"


def _tick_obs(route: str, tick: int, types: tuple[str, ...]) -> TickObservation:
    return TickObservation(
        route_id=route,
        tick=tick,
        observation=Observation(
            alert_count=len(types),
            severity_sum=0,
            has_suspended_alert=any("Suspend" in t or "No Trains" in t for t in types),
            has_delays=any("Delays" in t for t in types),
            has_service_change=any(
                "Rerouted" in t or "Service Change" in t for t in types
            ),
        ),
        disruptive_types=types,
    )


def test_mta_truth_floor_tightens_truth():
    """The graded floor reclassifies a minor-delays route-tick from disrupted to
    normal while leaving a severe one disrupted."""
    obs = [
        _tick_obs("1", T0, ("Delays",)),
        _tick_obs("A", T0, ("Severe Delays",)),
    ]
    broad = mta_truth(obs, severity_floor=1)
    graded = mta_truth(obs, severity_floor=2)
    assert broad[("1", T0)] == "disrupted"
    assert graded[("1", T0)] == "normal"
    assert broad[("A", T0)] == graded[("A", T0)] == "disrupted"


# ---------------------------------------------------------------------------
# Canonical default severity floor: mta_truth(obs) with no severity_floor arg
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("types", "expected"),
    [
        (("Delays",), "normal"),
        (("Trains Rerouted",), "normal"),
        (("Severe Delays",), "disrupted"),
        (("Suspended",), "suspended"),
        (("Planned - Service Change",), "normal"),
    ],
)
def test_mta_truth_default_uses_canonical_severe_only_floor(
    types: tuple[str, ...], expected: str
) -> None:
    """With no severity_floor argument, mta_truth grades by the severe-only
    canonical floor: a minor delay or routine reroute reads normal, and only
    Severe Delays / a suspension registers as disrupted / suspended. Planned
    work stays normal too, so it never masquerades as a stochastic episode."""
    obs = [_tick_obs("1", T0, types)]
    assert mta_truth(obs)[("1", T0)] == expected


def test_mta_truth_default_matches_explicit_canonical_floor():
    """Omitting severity_floor must be identical to passing
    severity_floor=CANONICAL_SEVERITY_FLOOR explicitly — the default is an
    alias for the canonical floor, not a separate code path that could drift
    from it."""
    obs = [
        _tick_obs("1", T0, ("Delays",)),
        _tick_obs("A", T0, ("Severe Delays",)),
        _tick_obs("Q", T0, ("Suspended",)),
        _tick_obs("N", T0, ("Planned - Service Change",)),
    ]
    assert mta_truth(obs) == mta_truth(obs, severity_floor=CANONICAL_SEVERITY_FLOOR)


def test_mta_truth_explicit_floor_1_still_recovers_breadth_truth():
    """Even though breadth is no longer the default, explicitly passing
    severity_floor=1 must still reproduce the legacy breadth truth (any
    delay counts as disrupted) — the sensitivity path stays reachable."""
    obs = [_tick_obs("1", T0, ("Delays",))]
    assert mta_truth(obs, severity_floor=1)[("1", T0)] == "disrupted"


def _window(n: int) -> set[int]:
    return {T0 + i * TICK for i in range(n)}


def test_escalation_source_prefers_usable_published_archive():
    # Full coverage, real calls (normal/disrupted) -> use the published archive.
    win = _window(10)
    pub = {
        ("1", t): ("disrupted" if i == 3 else "normal")
        for i, t in enumerate(sorted(win))
    }
    off = {("1", t): "normal" for t in win}
    state, source = select_escalation_source(pub, off, win)
    assert source == "published_archive"
    assert state is pub


def test_escalation_source_falls_back_when_archive_all_unknown():
    # Full coverage but every call is 'unknown' (movement disabled) -> fall back
    # to the offline recompute rather than score a spurious zero.
    win = _window(10)
    pub = {("1", t): "unknown" for t in win}
    off = {
        ("1", t): ("disrupted" if i < 3 else "normal")
        for i, t in enumerate(sorted(win))
    }
    state, source = select_escalation_source(pub, off, win)
    assert source == "offline_movement_rule"
    assert state is off


def test_escalation_source_quiet_healthy_archive_stays_on_archive():
    # A healthy but calm window (all 'normal', no disruption) is a true negative,
    # NOT a reason to switch sources -- usability is about real calls, not events.
    win = _window(10)
    pub = {("1", t): "normal" for t in win}
    off = {("1", t): "normal" for t in win}
    _state, source = select_escalation_source(pub, off, win)
    assert source == "published_archive"


def test_escalation_source_falls_back_on_thin_coverage():
    # Archive carries real calls but covers <90% of the window -> fall back.
    win = _window(10)
    pub = {("1", t): "normal" for t in sorted(win)[:5]}
    off = {("1", t): "normal" for t in win}
    _state, source = select_escalation_source(pub, off, win)
    assert source == "offline_movement_rule"


def test_escalation_source_usability_is_window_scoped():
    # Real calls OUTSIDE the window must not rescue an all-'unknown' window: the
    # usability check is scoped to in-window ticks, else it scores a spurious zero.
    win = _window(10)
    pub = {("1", t): "unknown" for t in win}
    pub |= {("1", T0 - (i + 1) * TICK): "normal" for i in range(50)}  # before window
    off = {
        ("1", t): ("disrupted" if i < 3 else "normal")
        for i, t in enumerate(sorted(win))
    }
    _state, source = select_escalation_source(pub, off, win)
    assert source == "offline_movement_rule"


# --- confusion: arm selection ----------------------------------------------


def _pred(
    ts: int,
    *,
    route: str = "1",
    condition: str = "normal",
    published_condition: str | None = None,
) -> PredictionRecord:
    return PredictionRecord(
        ts=ts,
        route=route,
        condition=condition,
        regime_entered_at=ts,
        p_normal=0.9,
        p_disrupted=0.05,
        p_suspended=0.05,
        p_normal_in_30min=0.9,
        p_normal_in_60min=0.8,
        p_normal_in_120min=0.7,
        recovery_minutes=0,
        recovery_minutes_low=0,
        recovery_minutes_high=0,
        published_condition=published_condition,
    )


def test_confusion_grades_the_selected_arm():
    """Same tick, same truth, two axes: the alert-shadow condition reads normal
    while the movement-primary published arm reads disrupted. The default arm
    scores the shadow; arm=published_arm scores what consumers actually read."""
    truth = {("1", T0): "disrupted"}
    preds = [_pred(T0, condition="normal", published_condition="disrupted")]

    shadow = confusion(preds, truth)
    assert shadow["normal"]["disrupted"] == 1
    assert shadow["disrupted"]["disrupted"] == 0

    published = confusion(preds, truth, arm=published_arm)
    assert published["disrupted"]["disrupted"] == 1
    assert published["normal"]["disrupted"] == 0


def test_confusion_skips_arm_states_outside_the_matrix():
    """A movement arm's 'unknown' is not a normal/disrupted/suspended call, so it
    is skipped, never folded into the normal row."""
    truth = {("1", T0): "disrupted"}
    preds = [_pred(T0, condition="normal", published_condition="unknown")]
    published = confusion(preds, truth, arm=published_arm)
    assert sum(v for row in published.values() for v in row.values()) == 0


def test_escalation_source_excludes_post_cutover_schedule_rows() -> None:
    """After the cutover a route's rows are 'alerts' plus 'schedule'/'unknown';
    none is a movement call. A source filtered only on != 'alerts' kept the
    schedule rows, passed the usability check, and scored a not_scheduled run as
    a movement escalation. Movement-era rows before the cutover still count."""
    win = _window(12)
    ticks = sorted(win)

    def row(t: int, route: str, cond: str, source: str) -> PredictionRecord:
        return replace(
            _pred(t, route=route, published_condition=cond), condition_source=source
        )

    post = [row(t, "1", "normal", "alerts") for t in ticks]
    post += [row(t, "W", "not_scheduled", "schedule") for t in ticks[:6]]
    post += [row(t, "W", "unknown", "unknown") for t in ticks[6:]]
    off = {("1", t): "normal" for t in win}

    # The old filter: schedule rows survive and the archive is chosen, so W's
    # not_scheduled run would become an escalation episode.
    old = {
        (p.route, p.ts): p.published_condition
        for p in post
        if p.published_condition is not None and p.condition_source != "alerts"
    }
    assert select_escalation_source(old, off, win)[1] == "published_archive"
    assert "not_scheduled" in old.values()

    assert escalation_published_map(post) == {}
    assert select_escalation_source({}, off, win)[1] == "offline_movement_rule"

    early = T0 - 5 * TICK
    pre = [
        row(early, "1", "disrupted", "movement"),
        row(early, "W", "not_scheduled", "schedule"),
    ]
    assert escalation_published_map(pre + post) == {
        ("1", early): "disrupted",
        ("W", early): "not_scheduled",
    }
