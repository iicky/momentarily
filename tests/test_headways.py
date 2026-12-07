"""Layer 3, slice 6: pattern-scope service headways and open gaps
(docs/model-events.md §4, §10 slice 6, minimal-detector path).

Unit cases build StopEvents directly on slice 4's synthetic network
(``tests.test_trip_match``), whose ``1-N-local`` pattern runs every 10
minutes from 06:00 to 08:00 and at 00:14, 03:00, 24:01 and 24:10, so its
schedule has closures. The DST cases run real rows through runs, matching
and stop events. The recorded hour drives the prefix replay and the
byte-identical rebuild through the CLI.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Iterable, Sequence
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from momentarily.model.conventions import Interval
from momentarily.model.events import coverage as coverage_module
from momentarily.model.events import match_build
from momentarily.model.events.__main__ import main as events_main
from momentarily.model.events.contracts import (
    CoverageInterval,
    CoverageState,
    EventBound,
    Headway,
    OpenState,
    PatternAttribution,
    StopEvent,
    TripMatch,
    passing_order,
)
from momentarily.model.events.coverage import (
    Evidence,
    FetchKind,
    Poll,
    coverage_intervals,
)
from momentarily.model.events.files import read_records
from momentarily.model.events.headways import (
    Schedule,
    Uncovered,
    checkpoint_as_of,
    headways,
    open_states,
    passings,
    series,
)
from momentarily.model.events.match_build import read_window
from momentarily.model.events.match_index import MatchIndex
from momentarily.model.events.matching import Matcher, service_day_window, trip_matches
from momentarily.model.events.route_feed import load_route_feed
from momentarily.model.events.runs import PatternBook, Row, Run, build_runs
from momentarily.model.events.stop_events import CoverageIndex, stop_events
from momentarily.model.observations.contracts import GtfsRtSource
from momentarily.model.observations.derive.run import derive
from momentarily.model.observations.derive.storage import LocalStorage
from tests.test_stop_events import (
    _recorded_index,  # pyright: ignore[reportPrivateUsage]
)
from tests.test_trip_match import (
    BASE_BUILD,
    DAY,
    LOCAL,
    RECORDED,
    RECORDED_DAY,
    TZ,
    _at,  # pyright: ignore[reportPrivateUsage]
    _index,  # pyright: ignore[reportPrivateUsage]
    _network_root,  # pyright: ignore[reportPrivateUsage]
    _runs,  # pyright: ignore[reportPrivateUsage]
    _utc,  # pyright: ignore[reportPrivateUsage]
    _walk,  # pyright: ignore[reportPrivateUsage]
)

LOCAL_P = "1-N-local"
SHORT_P = "1-N-short"


@pytest.fixture(scope="module")
def recorded(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The recorded hour with its layer-2 files derived beside the recorder
    objects, as a store root holds them (as in ``tests.test_stop_events``)."""
    root = tmp_path_factory.mktemp("recorded") / "store"
    shutil.copytree(RECORDED, root)
    derive(
        LocalStorage(root), LocalStorage(root), RECORDED_DAY, "test", False, cutover=0
    )
    return root


def _schedule(day: str = DAY) -> Schedule:
    """The synthetic schedule around ``day``, as a build merges it."""
    d = date.fromisoformat(day)
    around = [(d + timedelta(days=k)).isoformat() for k in (-1, 0, 1)]
    return Schedule(ix for ix in map(_index, around) if ix is not None)


def _rid(n: int, source: GtfsRtSource = "numbered") -> str:
    return f"raw:{source}:{n:06d}_1..N01R@1#0"


def _event(
    run: int,
    stop: str,
    after: int | None,
    by: int,
    *,
    seq: int = 0,
    attribution: PatternAttribution = "scheduled_trip",
    pattern: str | None = LOCAL_P,
    service_date: str = DAY,
    flags: Sequence[str] = (),
    departure: bool = True,
    uncovered_s: int = 0,
) -> StopEvent:
    """A "next"-family ``stopped`` event whose departure is ``(after, by]``
    (the passing), after an arrival 60 s earlier."""
    first = after if after is not None else by - 1
    arrival = {
        "after": first - 60,
        "by": first,
        "reported": None,
        "uncovered_s": 0,
        "suspect_s": None,
    }
    dep: dict[str, Any] = {
        "after": after,
        "by": by,
        "reported": None,
        "uncovered_s": None if after is None else uncovered_s,
        "suspect_s": None,
    }
    fixed = attribution in ("scheduled_trip", "unique_fit")
    return StopEvent.model_validate(
        {
            "run_id": _rid(run),
            "seq": seq,
            "service_date": service_date,
            "lineage": "raw",
            "source": "numbered",
            "source_basis": "published",
            "family": "next",
            "stop_id": stop,
            "pattern_id": pattern if fixed else None,
            "pattern_index": None,
            "pattern_attribution": attribution,
            "service_evidence": "stopped",
            "arrival": arrival,
            "departure": dep
            if departure
            else {"unknown": True, "reason": "the run left the feed at this stop"},
            "passage": None,
            "departure_basis": "vehicle",
            "dwell": {"unknown": True, "reason": "not emitted"},
            "flags": sorted(flags),
        }
    )


def _match(
    run: int,
    *,
    attribution: PatternAttribution = "scheduled_trip",
    compatible: Sequence[str] = (LOCAL_P,),
    stale_only: bool = False,
) -> TripMatch:
    # Only the fields ``passings`` reads; the record itself is slice 4's.
    return TripMatch.model_construct(
        run_id=_rid(run),
        pattern_attribution=attribution,
        compatible_pattern_ids=list(compatible),
        stale_only=stale_only,
    )


def _cov(
    feed: GtfsRtSource, start: int, end: int, kinds: dict[int, FetchKind] | None = None
) -> list[CoverageInterval]:
    """Slice 3's rule on one fetch a minute from ``start`` to ``end``, one
    UTC day's part at a time (an interval never crosses 00:00Z)."""
    polls = [Poll(t, (kinds or {}).get(t, "good")) for t in range(start, end + 1, 60)]
    out: list[CoverageInterval] = []
    d0 = start - start % 86400
    while d0 <= end:
        window = (max(start, d0), min(end + 1, d0 + 86400))
        records, _ = coverage_intervals(Evidence("raw", window, [], {feed: polls}))
        out += records
        d0 += 86400
    return out


def _build(
    events: Iterable[StopEvent],
    matches: Iterable[TripMatch],
    cov: Iterable[CoverageInterval] = (),
    *,
    day: str = DAY,
    start: int | None = None,
) -> tuple[list[Headway], Schedule, Uncovered, dict[Any, Any]]:
    schedule = _schedule(day)
    uncovered = Uncovered(cov)
    w0 = service_day_window(day, TZ)[0] if start is None else start
    by_series = series(passings(events, {m.run_id: m for m in matches}, w0), schedule)
    return (
        headways(by_series, day, "raw", schedule, uncovered),
        schedule,
        uncovered,
        by_series,
    )


def _pairs(
    hws: Iterable[Headway], pattern: str, amb: str
) -> list[tuple[int | None, int]]:
    def num(run_id: str | None) -> int | None:
        return None if run_id is None else int(run_id.split(":")[2][:6])

    return [
        (num(h.leader_run_id), num(h.follower_run_id) or 0)
        for h in hws
        if h.pattern_id == pattern and h.ambiguity_set == amb and h.stop_id == "103N"
    ]


T0 = _at(f"{DAY}T06:30:00")


# --- adjacency -------------------------------------------------------------------------


def test_pattern_scope_ignores_other_patterns_and_keeps_both_ambiguity_series() -> None:
    # P (1-N-local), A (ambiguous: local or short), Q (1-N-short), P at 103N.
    events = [
        _event(1, "103N", T0, T0 + 60),
        _event(2, "103N", T0 + 120, T0 + 180, attribution="ambiguous"),
        _event(3, "103N", T0 + 240, T0 + 300, pattern=SHORT_P),
        _event(4, "103N", T0 + 360, T0 + 420),
    ]
    matches = [
        _match(1),
        _match(2, attribution="ambiguous", compatible=(LOCAL_P, SHORT_P)),
        _match(3, compatible=(SHORT_P,)),
        _match(4),
    ]
    hws, *_ = _build(events, matches)
    assert _pairs(hws, LOCAL_P, "certain") == [(None, 1), (1, 4)]
    assert _pairs(hws, LOCAL_P, "with_ambiguous") == [(None, 1), (1, 2), (2, 4)]
    assert _pairs(hws, SHORT_P, "certain") == [(None, 3)]
    assert _pairs(hws, SHORT_P, "with_ambiguous") == [(None, 2), (2, 3)]
    p_p = next(
        h
        for h in hws
        if (h.ambiguity_set, h.follower_seq) == ("certain", 0)
        and h.leader_run_id == _rid(1)
        and h.pattern_id == LOCAL_P
    )
    # Departures (T0, T0 + 60] and (T0 + 360, T0 + 420] (EVIDENCE_BASIS).
    assert p_p.basis == "departure"
    assert (p_p.headway.lo, p_p.headway.hi) == (300, 420)
    assert p_p.leader_service_evidence == p_p.follower_service_evidence == "stopped"
    first = next(h for h in hws if h.follower_run_id == _rid(1))
    assert first.leader_unknown
    assert first.headway.lo == 0
    assert first.headway.hi is None
    assert not first.spans_no_service


def test_frozen_reports_stale_runs_and_unknown_departures_never_pass() -> None:
    events = [
        _event(1, "103N", T0, T0 + 60),
        _event(2, "103N", T0 + 120, T0 + 180, flags=["held_old_timestamp"]),
        _event(3, "103N", T0 + 240, T0 + 300),
        _event(4, "103N", T0 + 360, T0 + 420, departure=False),
        _event(5, "103N", T0 + 480, T0 + 540),
    ]
    matches = [_match(1), _match(2), _match(3, stale_only=True), _match(4), _match(5)]
    hws, *_ = _build(events, matches)
    assert _pairs(hws, LOCAL_P, "certain") == [(None, 1), (1, 5)]
    used = {h.leader_run_id for h in hws} | {h.follower_run_id for h in hws}
    assert not used & {_rid(2), _rid(3), _rid(4)}


def test_a_revisit_gives_its_own_follower_key() -> None:
    events = [
        _event(1, "103N", T0, T0 + 60),
        _event(2, "103N", T0 + 120, T0 + 180, seq=1),
        _event(2, "103N", T0 + 600, T0 + 660, seq=4),
    ]
    hws, *_ = _build(events, [_match(1), _match(2)])
    mine = [h for h in hws if h.ambiguity_set == "certain"]
    assert [(h.follower_run_id, h.follower_seq) for h in mine] == [
        (_rid(1), 0),
        (_rid(2), 1),
        (_rid(2), 4),
    ]
    assert (mine[2].leader_run_id, mine[2].leader_seq) == (_rid(2), 1)


# --- the Headway validator (review finding O-14) --------------------------------------------


def _valid_headway() -> dict[str, Any]:
    hws, *_ = _build(
        [_event(1, "103N", T0, T0 + 60), _event(2, "103N", T0 + 360, T0 + 420)],
        [_match(1), _match(2)],
    )
    return next(h for h in hws if not h.leader_unknown).model_dump(mode="json")


def _rejected(doc: dict[str, Any], error: str) -> None:
    with pytest.raises(ValidationError) as info:
        Headway.model_validate(doc)
    assert error in {e["type"] for e in info.value.errors()}


def test_headway_rejects_a_self_leading_record() -> None:
    doc = _valid_headway()
    doc |= {"leader_run_id": doc["follower_run_id"], "leader_seq": doc["follower_seq"]}
    _rejected(doc, "headway_leader")


def test_headway_rejects_inverted_midpoints() -> None:
    doc = _valid_headway()
    f = doc["follower_passing"]
    # A wide leader bound around the follower: the duration bounds hold
    # (lo 0, hi 160), but the leader's midpoint lies after the follower's.
    doc["leader_passing"] = f | {"after": f["after"] - 100, "by": f["by"] + 440}
    doc["headway"] |= {"lo": 0, "hi": f["by"] - f["after"] + 100, "uncovered_s": 0}
    _rejected(doc, "headway_bound")


@pytest.mark.parametrize("change", [{"lo": 30}, {"spans": True}])
def test_headway_rejects_an_unknown_leader_that_bounds_anything(
    change: dict[str, Any],
) -> None:
    hws, *_ = _build([_event(1, "103N", T0, T0 + 60)], [_match(1)])
    doc = hws[0].model_dump(mode="json")
    assert doc["leader_unknown"]
    Headway.model_validate(doc)
    if "lo" in change:
        doc["headway"]["lo"] = change["lo"]
    else:
        doc["spans_no_service"] = True
    _rejected(doc, "headway_leader")


# --- outages and closures ---------------------------------------------------------------


def test_a_headway_across_an_outage_counts_its_uncovered_seconds() -> None:
    # Fetches every minute; three fetches between the passings fail.
    kinds: dict[int, FetchKind] = {T0 + 180 + 60 * k: "fetch_failed" for k in range(3)}
    cov = _cov("numbered", T0 - 600, T0 + 1200, kinds)
    events = [_event(1, "103N", T0, T0 + 60), _event(2, "103N", T0 + 480, T0 + 540)]
    hws, *_ = _build(events, [_match(1), _match(2)], cov)
    (h,) = [x for x in hws if not x.leader_unknown and x.ambiguity_set == "certain"]
    # Neither bound overlaps the outage, yet the span does: it is marked.
    assert h.headway.uncovered_s == 240  # [T0 + 120, T0 + 360) has no good fetch
    clean, *_ = _build(
        events, [_match(1), _match(2)], _cov("numbered", T0 - 600, T0 + 1200)
    )
    assert all(x.headway.uncovered_s in (0, None) for x in clean)


def _clock(
    states: Iterable[OpenState], stop: str = "103N", amb: str = "certain"
) -> OpenState:
    (s,) = [
        x
        for x in states
        if x.stop_id == stop and x.pattern_id == LOCAL_P and x.ambiguity_set == amb
    ]
    return s


def _states(
    events: Sequence[StopEvent],
    cov: Sequence[CoverageInterval],
    as_of: int,
    since_start: int | None = None,
) -> list[OpenState]:
    _, schedule, uncovered, by_series = _build(events, [_match(1), _match(2)], cov)
    start = service_day_window(DAY, TZ)[0] if since_start is None else since_start
    return open_states(by_series, as_of, start, "raw", schedule, uncovered)


def test_endpoint_propagation_without_an_outage() -> None:
    # §10 slice 6: last passing in (100, 160] seen from t = 200 gives [40, 99].
    base = T0 - 100
    events = [_event(1, "103N", base + 100, base + 160)]
    s = _clock(_states(events, _cov("numbered", base - 600, base + 600), base + 200))
    assert s.kind == "open_headway"
    assert (s.current_gap.lo, s.current_gap.hi) == (40, 99)
    assert (s.eventual.lo, s.eventual.hi, s.eventual.censoring) == (40, None, "right")
    assert s.since == base + 160
    assert s.uncovered_until is None
    assert s.flags == []


def test_an_outage_after_the_last_passing_lowers_only_lo() -> None:
    base = T0 - 1000
    events = [_event(1, "103N", base + 100, base + 160)]
    # A 10-minute outage that ends at e = base + 840 (fetches fail meanwhile).
    kinds: dict[int, FetchKind] = {
        base + 240 + 60 * k: "fetch_failed" for k in range(10)
    }
    cov = _cov("numbered", base - 600, base + 1800, kinds)
    t = base + 1200
    s = _clock(_states(events, cov, t))
    e = s.uncovered_until
    assert e is not None
    assert base + 160 < e <= t
    assert s.flags == ["uncovered_since"]
    assert (s.current_gap.lo, s.current_gap.hi) == (
        t - max(base + 160, e),
        t - base - 101,
    )
    # Not closed, not dropped: the same last passing.
    assert s.last_event == events[0].departure
    # While the feed is still uncovered, lo is 0 and the clock still runs.
    during = _clock(_states(events, cov, base + 600))
    assert during.uncovered_until == base + 600
    assert (during.current_gap.lo, during.current_gap.hi) == (0, 600 - 101)


def test_an_outage_overlapping_the_last_bound() -> None:
    # Last passing in (100, 160], an outage ending at e = 120, t = 200: lo 40.
    base = T0 - 100
    events = [_event(1, "103N", base + 100, base + 160)]
    spans: list[tuple[int, int, CoverageState]] = [
        (base - 600, base + 90, "covered"),
        (base + 90, base + 120, "fetch_failed"),
        (base + 120, base + 600, "covered"),
    ]
    cov = [
        CoverageInterval(
            source="numbered",
            lineage="raw",
            interval=Interval(start=a, end=b),
            state=state,
            evidence_count=1,
        )
        for a, b, state in spans
    ]
    s = _clock(_states(events, cov, base + 200))
    assert s.uncovered_until == base + 120
    assert (s.current_gap.lo, s.current_gap.hi) == (40, 99)


def test_first_train_after_a_closure_and_an_absent_pattern() -> None:
    # 1-N-local reaches 103N at 06:04 ... 08:04 (every 10 min), then 24:05:
    # the gap 08:04 -> 24:05 is a closure.
    late = _at(f"{DAY}T08:05:00")
    night = _at(f"{DAY}T23:59:00") + 360  # 00:05 on the next calendar day
    events = [
        _event(1, "103N", late - 600, late - 540),
        _event(2, "103N", late, late + 60),
        _event(3, "103N", night, night + 60),
    ]
    matches = [_match(1), _match(2), _match(3)]
    cov = _cov("numbered", _at(f"{DAY}T05:00:00"), night + 3600)
    hws, schedule, uncovered, by_series = _build(events, matches, cov)
    mine = [h for h in hws if h.ambiguity_set == "certain"]
    assert [h.spans_no_service for h in mine] == [False, False, True]
    assert mine[2].leader_run_id == _rid(2)  # paired, and flagged
    # Inside the closure no clock is in force at 103N.
    noon = _at(f"{DAY}T12:00:00")
    assert not [
        s
        for s in open_states(by_series, noon, 0, "raw", schedule, uncovered)
        if s.stop_id == "103N" and s.pattern_id == LOCAL_P
    ]
    # The next spell starts fresh: before its first train passes, the clock
    # is scheduled_no_observation from the spell's first scheduled passing,
    # never a gap since 08:05.
    first = schedule.in_force(LOCAL_P, "103N", night)
    assert first is not None
    assert first.closure_before is not None
    states = open_states(by_series, first.first + 30, 0, "raw", schedule, uncovered)
    s = _clock(states)
    assert (s.kind, s.since, s.last_event) == (
        "scheduled_no_observation",
        first.first,
        None,
    )
    assert (s.current_gap.lo, s.current_gap.hi) == (30, None)
    # The 2-N pattern (201N, 202N, 203N; terminals keep no clock) never saw
    # a train: absent from its first scheduled minute, 06:02 at 202N.
    t = _at(f"{DAY}T06:03:00")
    absent = [
        x
        for x in open_states(by_series, t, 0, "raw", schedule, uncovered)
        if x.pattern_id == "2-N"
    ]
    assert {
        (x.stop_id, x.kind, x.since) for x in absent if x.ambiguity_set == "certain"
    } == {("202N", "scheduled_no_observation", _at(f"{DAY}T06:02:00"))}


def test_a_next_day_train_can_lead_a_late_one() -> None:
    # A D + 1 train passes 103N between two D trains (a late D train behind
    # it): the late train's leader is the D + 1 train, not the one before.
    nxt = (date.fromisoformat(DAY) + timedelta(days=1)).isoformat()
    events = [
        _event(1, "103N", T0, T0 + 60),
        _event(2, "103N", T0 + 300, T0 + 360, service_date=nxt),
        _event(3, "103N", T0 + 600, T0 + 660),
    ]
    hws, *_ = _build(events, [_match(1), _match(2), _match(3)])
    (late,) = [
        h for h in hws if h.follower_run_id == _rid(3) and h.ambiguity_set == "certain"
    ]
    assert (late.leader_run_id, late.leader_service_date) == (_rid(2), nxt)
    assert (late.headway.lo, late.headway.hi) == (240, 360)
    assert all(h.service_date == DAY for h in hws)  # D + 1 follows nothing here


def test_next_family_terminals_keep_no_clock() -> None:
    # 1-N-local runs 101N ... 105N on the numbered feed ("next"): at its
    # first stop trains are not yet in the feed, at its last none departs.
    t = _at(f"{DAY}T06:30:00")
    states = _states([], _cov("numbered", t - 600, t + 60), t)
    assert {s.stop_id for s in states if s.pattern_id == LOCAL_P} == {
        "102N",
        "103N",
        "104N",
    }


def test_the_clock_starts_no_earlier_than_the_input() -> None:
    t = _at(f"{DAY}T06:40:00")
    s = _clock(_states([], [], t, since_start=t - 120))
    assert (s.kind, s.since) == ("scheduled_no_observation", t - 120)


def test_ambiguity_series_diverge_when_a_run_flips_to_a_unique_fit() -> None:
    # Live, run 2 fits both patterns; once it reaches 101N only the local
    # pattern fits (slice 5: 17 of 1,492 closed events flip this way).
    events_live = [
        _event(1, "103N", T0, T0 + 60),
        _event(2, "103N", T0 + 120, T0 + 180, attribution="ambiguous"),
        _event(3, "103N", T0 + 360, T0 + 420),
    ]
    live = [
        _match(1),
        _match(2, attribution="ambiguous", compatible=(LOCAL_P, SHORT_P)),
        _match(3),
    ]
    events_final = [
        *events_live[:1],
        _event(2, "103N", T0 + 120, T0 + 180, attribution="unique_fit"),
        events_live[2],
    ]
    final = [_match(1), _match(2, attribution="unique_fit"), _match(3)]
    hw_live, *_ = _build(events_live, live)
    hw_final, *_ = _build(events_final, final)
    assert _pairs(hw_live, LOCAL_P, "certain") == [(None, 1), (1, 3)]
    assert _pairs(hw_final, LOCAL_P, "certain") == [(None, 1), (1, 2), (2, 3)]
    # with_ambiguous held run 2 all along on the local pattern ...
    assert _pairs(hw_live, LOCAL_P, "with_ambiguous") == _pairs(
        hw_final, LOCAL_P, "with_ambiguous"
    )
    # ... and drops it from the short pattern's series.
    assert _pairs(hw_live, SHORT_P, "with_ambiguous") == [(None, 2)]
    assert _pairs(hw_final, SHORT_P, "with_ambiguous") == []


# --- DST nights, through runs, matching and stop events -----------------------------------


def _pipeline_events(
    rows: Sequence[Row], feed: GtfsRtSource = "numbered"
) -> tuple[list[StopEvent], list[TripMatch], list[CoverageInterval]]:
    runs = _runs(rows)
    matches = trip_matches(runs, Matcher(_index, TZ), "")
    t0, t1 = min(r.at for r in rows), max(r.at for r in rows)
    cov = _cov(feed, t0 - 600, t1 + 600)
    out: list[StopEvent] = []
    for day in sorted({m.service_date for m in matches}):
        ix = _index(day)
        assert ix is not None
        out += stop_events(
            runs, [m for m in matches if m.service_date == day], ix, CoverageIndex(cov)
        )
    return out, matches, cov


def test_fall_back_repeated_hour_headways_are_an_hour_not_zero() -> None:
    # 009000 runs at the first 01:30 (05:30 UTC), 009001 marks the same trip
    # at the second 01:30 (06:30 UTC): same wall times, one hour apart.
    rows = [
        *_walk("009000_1..N01R", _utc("2026-11-01T05:30:00"), LOCAL),
        *_walk("009001_1..N01R", _utc("2026-11-01T06:30:00"), LOCAL),
    ]
    events, matches, cov = _pipeline_events(rows)
    assert {m.service_date for m in matches} == {"2026-11-01"}
    hws, *_ = _build(events, matches, cov, day="2026-11-01")
    known = [h for h in hws if not h.leader_unknown and h.ambiguity_set == "certain"]
    assert {h.stop_id for h in known} == set(
        LOCAL[:-1]
    )  # the last stop has no departure
    for h in known:
        assert h.headway.hi is not None
        assert 3600 - 120 <= h.headway.lo <= h.headway.hi <= 3600 + 120


def test_spring_forward_headway_across_service_days() -> None:
    # 25:30 of 2027-03-13 (wrapped 009000, 01:30 EST = 06:30 UTC), then the
    # 02:30 trip of 03-14 (which does not exist, matched by id) at 07:30 UTC.
    rows = [
        *_walk("009000_1..N01R", _utc("2027-03-14T06:30:00"), LOCAL),
        *_walk("015000_1..N01R", _utc("2027-03-14T07:30:00"), LOCAL),
    ]
    events, matches, cov = _pipeline_events(rows)
    assert sorted(m.service_date for m in matches) == ["2027-03-13", "2027-03-14"]
    hws, *_ = _build(events, matches, cov, day="2027-03-14")
    known = [h for h in hws if not h.leader_unknown and h.ambiguity_set == "certain"]
    assert known
    for h in known:
        # Filed under the follower's day, the leader's day kept.
        assert (h.service_date, h.leader_service_date) == ("2027-03-14", "2027-03-13")
        assert h.headway.hi is not None
        assert 3600 - 120 <= h.headway.lo <= h.headway.hi <= 3600 + 120


@pytest.mark.parametrize(
    ("day", "utc"),
    [
        ("2026-06-01", "2026-06-02T02:00:00"),  # 22:00 EDT
        ("2026-10-31", "2026-11-01T02:00:00"),  # 22:00 EDT, before the change
        ("2026-11-01", "2026-11-02T03:00:00"),  # 22:00 EST
        ("2027-03-13", "2027-03-14T03:00:00"),  # 22:00 EST, before the gap
        ("2027-03-14", "2027-03-15T02:00:00"),  # 22:00 EDT
    ],
)
def test_the_open_state_file_instant_is_the_next_windows_start(
    day: str, utc: str
) -> None:
    assert checkpoint_as_of(day) == _utc(utc)


# --- recorded hour: prefix replay and rebuild ----------------------------------------------


def _replay(
    rows: list[Row],
    polls: dict[GtfsRtSource, list[tuple[int, str]]],
    ix: MatchIndex,
    start: int,
    until: int,
) -> tuple[list[Run], dict[str, TripMatch], list[StopEvent], list[CoverageInterval]]:
    """Runs, matches, events and coverage from what was seen up to ``until``."""
    seen = [r for r in rows if r.at <= until]
    runs = build_runs("raw", seen, [], dict.fromkeys(polls, until), PatternBook(ix))
    matches = trip_matches(runs, Matcher(_recorded_index, TZ), ix.build_id)
    evidence = Evidence(
        "raw",
        (start, until + 1),
        [],
        {
            f: [Poll(at, "good") for at, _ in ps if at <= until]
            for f, ps in polls.items()
        },
    )
    records, _ = coverage_intervals(evidence)
    events = stop_events(runs, matches, ix, CoverageIndex(records))
    return runs, {m.run_id: m for m in matches}, events, records


def _recorded_schedule() -> Schedule:
    ixs = [_recorded_index(d) for d in ("2026-10-19", RECORDED_DAY, "2026-10-21")]
    return Schedule(ix for ix in ixs if ix is not None)


Settled = dict[tuple[Any, ...], tuple[Any, ...]]


def _settled(
    hws: Iterable[Headway], runs: Sequence[Run], until: int, margin: int
) -> Settled:
    """Headways whose follower passed at least ``margin`` before ``until``
    and whose ends are closed events (a later block of the run exists)."""
    last_block = {r.run_id: len(r.blocks()) - 1 for r in runs}
    return {
        (h.ambiguity_set, h.stop_id, h.pattern_id, h.follower_run_id, h.follower_seq): (
            h.leader_run_id,
            h.leader_seq,
            h.leader_passing,
            h.follower_passing,
            h.headway,
            h.spans_no_service,
        )
        for h in hws
        if h.follower_passing.by <= until - margin
        and h.follower_seq < last_block[h.follower_run_id]
    }


def _attribution(m: TripMatch) -> tuple[str, str | None, tuple[str, ...]]:
    return (m.pattern_attribution, m.pattern_id, tuple(m.compatible_pattern_ids))


def test_prefix_replay_agrees_with_the_rebuild_and_open_gaps_carry_on(
    recorded: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(match_build, "RECORDER_CUTOVER", 0)
    table, digest = load_route_feed()
    start = _utc(f"{RECORDED_DAY}T14:00:00")
    inputs = read_window(
        LocalStorage(recorded), "raw", start, start + 3600, table, digest
    )
    ix = _recorded_index(RECORDED_DAY)
    assert ix is not None
    assert inputs.rows
    schedule = _recorded_schedule()
    instants = sorted({r.at for r in inputs.rows})

    def build(
        until: int, frozen: dict[str, TripMatch] | None = None
    ) -> tuple[list[Run], dict[str, TripMatch], list[Headway], list[OpenState]]:
        runs, matches, events, cov = _replay(
            inputs.rows, inputs.polls, ix, start, until
        )
        if frozen is not None:
            # The final pattern attribution and fit of every run, as if the
            # live matcher already knew them.
            matches = {r: frozen[r] for r in matches}
            events = [_attributed(e, frozen[e.run_id]) for e in events]
        by_series = series(passings(events, matches, start), schedule)
        uncovered = Uncovered(cov)
        hws = headways(by_series, RECORDED_DAY, "raw", schedule, uncovered)
        states = open_states(by_series, until, start, "raw", schedule, uncovered)
        return runs, matches, hws, states

    full_runs, final_matches, full, _ = build(instants[-1])
    assert len([h for h in full if not h.leader_unknown]) > 20
    final = _settled(full, full_runs, instants[-1] + 10**6, 0)
    agreed = differed = 0
    previous: list[OpenState] | None = None
    for until in instants:
        # With the final attributions, every settled pair is the rebuild's.
        runs, _, hws, _ = build(until, final_matches)
        frozen_live = _settled(hws, runs, until, 180)
        assert all(final.get(k) == v for k, v in frozen_live.items())
        agreed += len(frozen_live)
        # Live, a pair differs only where an attribution has yet to move.
        runs, matches, hws, states = build(until)
        live = _settled(hws, runs, until, 180)
        changed = {
            r
            for r, m in matches.items()
            if _attribution(m) != _attribution(final_matches[r])
        }
        differs = {k for k, v in live.items() if final.get(k) != v}
        assert not differs or changed
        differed += len(differs)
        if previous is not None:
            _assert_carries_on(previous, states, changed)
        previous = states
    assert agreed > 1000
    assert differed  # the recorded hour holds attribution moves (slice 5)


def _attributed(e: StopEvent, m: TripMatch) -> StopEvent:
    fixed = m.pattern_attribution in ("scheduled_trip", "unique_fit")
    return e.model_copy(
        update={
            "pattern_attribution": m.pattern_attribution,
            "pattern_id": m.pattern_id if fixed else None,
        }
    )


def _assert_carries_on(
    before: Sequence[OpenState], after: Sequence[OpenState], changed: set[str]
) -> None:
    """Each clock at one prefix continues at the next: the same last passing
    with a gap grown by the elapsed time, or a later passing that closed it."""
    nxt = {(s.stop_id, s.pattern_id, s.ambiguity_set): s for s in after}
    for s in before:
        n = nxt.get((s.stop_id, s.pattern_id, s.ambiguity_set))
        if n is None:
            continue  # the spell ended
        dt = n.as_of - s.as_of
        if s.last_event is not None and n.last_event == s.last_event:
            assert n.current_gap.hi == (
                None if s.current_gap.hi is None else s.current_gap.hi + dt
            )
            assert n.current_gap.lo >= s.current_gap.lo or n.uncovered_until is not None
        elif s.last_event is None:
            assert n.kind == "open_headway" or n.since == s.since
        else:
            assert n.last_event is not None
            later = passing_order(n.last_event) >= passing_order(s.last_event)
            assert later or changed, (s, n)


def test_headway_files_rebuild_byte_identically_and_validate(
    recorded: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(match_build, "RECORDER_CUTOVER", 0)
    monkeypatch.setattr(coverage_module, "RECORDER_CUTOVER", 0)
    network = _network_root(tmp_path)
    events = tmp_path / "events"
    common = ["--network", str(network), "--service-date", RECORDED_DAY]
    common += ["--lineage", "raw", "--build-id", BASE_BUILD, "--partial"]
    for cmd in ("trip-match", "stop-events"):
        argv = [cmd, "--root", str(recorded), "--out", str(events), *common]
        assert events_main(argv) == 0
    assert (
        events_main(
            [
                "coverage",
                "--root",
                str(recorded),
                "--out",
                str(events),
                "--day",
                RECORDED_DAY,
                "--lineage",
                "raw",
            ]
        )
        == 0
    )
    capsys.readouterr()
    keys = [
        f"model/events/s1/raw/{r}/{RECORDED_DAY}.parquet"
        for r in ("headway", "open_state")
    ]
    built: list[list[bytes]] = []
    for n in range(2):
        out = tmp_path / f"out{n}"
        argv = ["headways", "--root", str(events), "--out", str(out), *common]
        assert events_main(argv[:-1]) == 1  # the day before is missing
        capsys.readouterr()
        for outcome in ("written", "unchanged"):
            assert events_main(argv) == 0
            report = json.loads(capsys.readouterr().out)["reports"][0]
            assert (report["outcome"], report["open_state_outcome"]) == (
                outcome,
                outcome,
            )
            assert report["inputs_left_out"]
        built.append([(out / k).read_bytes() for k in keys])
    assert built[0] == built[1]
    hws, meta = read_records(built[0][0], Headway)  # every record validates
    states, os_meta = read_records(built[0][1], OpenState)
    assert hws
    assert states
    assert meta.row_count == len(hws)
    assert os_meta.row_count == len(states)
    assert meta.provenance.period_start == RECORDED_DAY
    assert any("/stop_event/" in k for k in meta.provenance.inputs)
    assert {s.as_of for s in states} == {checkpoint_as_of(RECORDED_DAY)}
    assert all(h.scope == "pattern" and h.evidence == "service" for h in hws)
    assert {h.ambiguity_set for h in hws} == {"certain", "with_ambiguous"}
    stops, _ = read_records(
        (
            events / f"model/events/s1/raw/stop_event/{RECORDED_DAY}.parquet"
        ).read_bytes(),
        StopEvent,
    )
    held = {(e.run_id, e.seq) for e in stops if "held_old_timestamp" in e.flags}
    ends = {(h.follower_run_id, h.follower_seq) for h in hws} | {
        (h.leader_run_id, h.leader_seq) for h in hws if h.leader_run_id
    }
    assert not ends & held
    bounds: dict[tuple[str, int], EventBound] = {}
    for e in stops:
        bounds[(e.run_id, e.seq)] = e.departure if e.family == "next" else e.arrival  # type: ignore[assignment]
    for h in hws:
        assert h.follower_passing == bounds[(h.follower_run_id, h.follower_seq)]
