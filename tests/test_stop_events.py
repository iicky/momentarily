"""Layer 3, slice 5: stop events with arrival bounds and "next"-family
departures (docs/model-events.md §3, §10 slice 5, minimal-detector path).

Synthetic runs on slice 4's synthetic network (``tests.test_trip_match``)
pin the per-family bound rules; coverage comes from slice 3's rule on
scripted fetches. The recorded-hour fixture drives the prefix replay and the
byte-identical rebuild through the CLI.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Iterable, Sequence
from dataclasses import replace
from functools import cache
from pathlib import Path
from typing import Any

import blake3
import pytest

from momentarily.model.conventions import Unknown
from momentarily.model.events import coverage as coverage_module
from momentarily.model.events import match_build
from momentarily.model.events.__main__ import main as events_main
from momentarily.model.events.contracts import (
    EventBound,
    StopEvent,
    TripMatch,
)
from momentarily.model.events.coverage import (
    Evidence,
    FetchKind,
    Poll,
    RowKey,
    coverage_intervals,
)
from momentarily.model.events.files import read_records
from momentarily.model.events.match_build import read_window
from momentarily.model.events.match_index import (
    BuildChoice,
    IndexInputs,
    MatchIndex,
    build_match_index,
)
from momentarily.model.events.matching import Matcher, trip_matches
from momentarily.model.events.route_feed import load_route_feed
from momentarily.model.events.runs import PatternBook, Row, Run, build_runs
from momentarily.model.events.stop_events import (
    END_DEPARTURE,
    LAST_DEPARTURE,
    CoverageIndex,
    stop_events,
)
from momentarily.model.observations.contracts import GtfsRtSource
from momentarily.model.observations.derive.run import derive
from momentarily.model.observations.derive.storage import LocalStorage
from tests.test_trip_match import (
    BASE_BUILD,
    DAY,
    LOCAL,
    RECORDED,
    RECORDED_DAY,
    TZ,
    _at,  # pyright: ignore[reportPrivateUsage]
    _base,  # pyright: ignore[reportPrivateUsage]
    _index,  # pyright: ignore[reportPrivateUsage]
    _network_root,  # pyright: ignore[reportPrivateUsage]
    _row,  # pyright: ignore[reportPrivateUsage]
    _runs,  # pyright: ignore[reportPrivateUsage]
    _utc,  # pyright: ignore[reportPrivateUsage]
    _walk,  # pyright: ignore[reportPrivateUsage]
)

TRIP = "037000_1..N01R"  # SYN-Daily_037000_1..N01R departs 101N at 06:10


@pytest.fixture(scope="module")
def recorded(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The recorded hour with its layer-2 files derived beside the recorder
    objects, so coverage reads the ticks as a store root holds them."""
    root = tmp_path_factory.mktemp("recorded") / "store"
    shutil.copytree(RECORDED, root)
    derive(
        LocalStorage(root), LocalStorage(root), RECORDED_DAY, "test", False, cutover=0
    )
    return root


def _coverage(
    feed: GtfsRtSource,
    start: int,
    end: int,
    kinds: dict[int, FetchKind] | None = None,
    rows: dict[int, frozenset[RowKey]] | None = None,
    lineage: str = "raw",
) -> CoverageIndex:
    """Slice 3's rule on one fetch a minute from ``start`` to ``end``."""
    polls = [
        Poll(t, (kinds or {}).get(t, "good"), (rows or {}).get(t, frozenset()))
        for t in range(start, end + 1, 60)
    ]
    evidence = Evidence(
        "raw" if lineage == "raw" else "legacy", (start, end + 1), [], {feed: polls}
    )
    records, _ = coverage_intervals(evidence)
    return CoverageIndex(records)


def _events(
    rows: Iterable[Row],
    cov: CoverageIndex,
    *,
    lineage: str = "raw",
    last_poll: int | None = None,
) -> list[StopEvent]:
    """Events of every service date the runs match to, as one build per
    date would file them."""
    runs = _runs(rows, lineage=lineage, last_poll=last_poll)
    matches = trip_matches(runs, Matcher(_index, TZ), "")
    out: list[StopEvent] = []
    for day in sorted({m.service_date for m in matches}):
        ix = _index(day)
        assert ix is not None
        mine = [m for m in matches if m.service_date == day]
        out += stop_events(runs, mine, ix, cov)
    return out


def _stopped(at: int, stop: str, vts: int | None = None, **kw: Any) -> Row:
    return _row(at, TRIP, stop, vts=vts, **kw)


def _incoming(at: int, stop: str, **kw: Any) -> Row:
    return replace(_row(at, TRIP, stop, **kw), status=0)


def _bound(b: object) -> EventBound:
    assert isinstance(b, EventBound)
    return b


# --- per-family bound rules --------------------------------------------------------


def _next_rows(t0: int, feed: GtfsRtSource = "numbered") -> list[Row]:
    return [
        _stopped(t0, "101N", vts=t0 - 5, feed=feed),
        _stopped(t0 + 60, "101N", feed=feed),
        _incoming(t0 + 120, "102N", feed=feed),
        _stopped(t0 + 180, "102N", vts=t0 + 170, feed=feed),
        _stopped(t0 + 240, "102N", feed=feed),
        _stopped(t0 + 300, "103N", vts=t0 + 290, feed=feed),
    ]


def test_next_family_arrival_and_departure_from_the_vehicle_rows() -> None:
    t0 = _at(f"{DAY}T06:10:00")
    cov = _coverage("numbered", t0 - 600, t0 + 900)
    events = _events(_next_rows(t0), cov, last_poll=t0 + 900)
    assert [(e.seq, e.stop_id, e.service_evidence) for e in events] == [
        (0, "101N", "stopped"),
        (1, "102N", "stopped"),
        (2, "103N", "stopped"),
    ]
    first, mid, last = events
    # The run's first stop is left-censored, its reported time kept.
    assert first.flags == ["first_of_run"]
    assert first.arrival == EventBound(
        after=None, by=t0, reported=t0 - 5, uncovered_s=None, suspect_s=None
    )
    assert _bound(first.departure) == EventBound(
        after=t0 + 60, by=t0 + 120, reported=None, uncovered_s=0, suspect_s=None
    )
    # Arrival: (the INCOMING_AT row, the first STOPPED_AT row].
    assert mid.flags == []
    assert mid.arrival == EventBound(
        after=t0 + 120, by=t0 + 180, reported=t0 + 170, uncovered_s=0, suspect_s=None
    )
    assert (_bound(mid.departure).after, _bound(mid.departure).by) == (
        t0 + 240,
        t0 + 300,
    )
    # The run's last stop: the departure was never seen.
    assert last.departure == Unknown(unknown=True, reason=END_DEPARTURE["left_feed"])
    assert all(e.departure_basis == "vehicle" for e in events)
    assert all(isinstance(e.dwell, Unknown) for e in events)
    assert [(e.pattern_id, e.pattern_index, e.pattern_attribution) for e in events] == [
        ("1-N-local", i, "scheduled_trip") for i in range(3)
    ]
    # Still in the feed's last poll: open at the window end.
    events = _events(_next_rows(t0), cov)
    assert events[-1].departure == Unknown(
        unknown=True, reason=END_DEPARTURE["window_end"]
    )


def test_l_rows_report_no_time() -> None:
    t0 = _at(f"{DAY}T06:10:00")
    events = _events(_next_rows(t0, "l"), _coverage("l", t0 - 600, t0 + 900))
    assert [e.arrival.reported for e in events if e.arrival] == [None, None, None]
    assert all(e.family == "next" and e.source == "l" for e in events)


def test_last_family_arrival_and_unknown_departure() -> None:
    t0 = _at(f"{DAY}T06:00:00")
    trip = "036000_G..N01R"
    rows = _walk(trip, t0, ["G22N", "G24N", "G26N"], feed="g")
    events = _events(rows, _coverage("g", t0 - 600, t0 + 900))
    assert [(e.seq, e.stop_id, e.service_evidence) for e in events] == [
        (0, "G22N", "reported_planned"),
        (1, "G24N", "reported_planned"),
        (2, "G26N", "reported_planned"),
    ]
    # (previous observation, first row at the stop], reported its timestamp.
    assert events[1].arrival == EventBound(
        after=t0 + 60, by=t0 + 120, reported=t0 + 120, uncovered_s=0, suspect_s=None
    )
    for e in events:
        assert e.departure == Unknown(unknown=True, reason=LAST_DEPARTURE)
        assert e.departure_basis == "next_arrival"
        assert isinstance(e.dwell, Unknown)


@pytest.mark.parametrize(
    ("vts", "after", "reported", "flags"),
    [
        (30, 29, 30, ["reported_widened_after"]),  # earlier: widened
        (60, 59, 60, ["reported_widened_after"]),  # equal to after: widened
        (100, 60, 100, []),  # inside
        (130, 60, None, ["reported_after_bound"]),  # after by: dropped
        (120 - 301, 60, None, ["held_old_timestamp"]),  # an old row: no report
    ],
)
def test_reported_times_widen_drop_or_stay(
    vts: int, after: int, reported: int | None, flags: list[str]
) -> None:
    t0 = _at(f"{DAY}T06:10:00")
    rows = [
        _stopped(t0, "101N"),
        _stopped(t0 + 60, "101N"),
        _stopped(t0 + 120, "102N", vts=t0 + vts),
        _stopped(t0 + 180, "103N"),
    ]
    (_, ev, _) = _events(rows, _coverage("numbered", t0 - 600, t0 + 900))
    arrival = ev.arrival
    assert arrival is not None
    assert arrival.after == t0 + after
    assert arrival.reported == (None if reported is None else t0 + reported)
    assert ev.flags == flags


def test_a_left_censored_arrival_keeps_its_reported_time_without_widening() -> None:
    t0 = _at(f"{DAY}T06:10:00")
    cov = _coverage("numbered", t0 - 600, t0 + 900)
    (first, _) = _events(
        [_stopped(t0, "101N", vts=t0 - 200), _stopped(t0 + 60, "102N")], cov
    )
    assert (first.arrival, first.flags) == (
        EventBound(
            after=None, by=t0, reported=t0 - 200, uncovered_s=None, suspect_s=None
        ),
        ["first_of_run"],
    )
    (first, _) = _events(
        [_stopped(t0, "101N", vts=t0 + 30), _stopped(t0 + 60, "102N")], cov
    )
    assert _bound(first.arrival).reported is None
    assert first.flags == ["first_of_run", "reported_after_bound"]


def test_blocks_that_emit_nothing_keep_their_ordinals() -> None:
    t0 = _at(f"{DAY}T06:10:00")
    rows = [
        _stopped(t0, "101N"),
        _incoming(t0 + 60, "102N"),  # never seen stopped: a passage, waits
        _stopped(t0 + 120, "R60N"),  # realtime-only stop id: no event
        _stopped(t0 + 180, "103N"),
        _stopped(t0 + 240, "102N"),  # a revisit
    ]
    events = _events(rows, _coverage("numbered", t0 - 600, t0 + 900))
    assert [(e.seq, e.stop_id) for e in events] == [
        (0, "101N"),
        (3, "103N"),
        (4, "102N"),
    ]
    first, third, revisit = events
    assert _bound(first.departure).by == t0 + 60  # left 101N for 102N
    # The realtime-only row is an observation of the train elsewhere.
    assert _bound(third.arrival).after == t0 + 120
    assert revisit.pattern_index == 1
    assert len({(e.run_id, e.seq) for e in events}) == 3


@pytest.mark.parametrize(
    ("feed", "trip", "stops"),
    [
        ("numbered", TRIP, LOCAL[:3]),
        ("g", "036000_G..N01R", ["G22N", "G24N", "G26N"]),
    ],
)
def test_a_stale_tail_censors_the_last_departure(
    feed: GtfsRtSource, trip: str, stops: list[str]
) -> None:
    t0 = _at(f"{DAY}T06:10:00")
    rows = _walk(trip, t0, stops[:2], feed=feed)
    tail = [
        _row(t0 + 240 + 60 * k, trip, stops[2], feed=feed, vts=t0 + 240)
        for k in range(10)
    ]
    events = _events([*rows, *tail], _coverage(feed, t0 - 600, t0 + 1200))
    *fresh, last = events
    assert last.stop_id == stops[2]
    assert "liveness_uncertain" in last.flags
    assert isinstance(last.departure, Unknown)
    if feed == "numbered":
        assert last.departure.reason == END_DEPARTURE["stale_tail"]
    assert all("liveness_uncertain" not in e.flags for e in fresh)


def test_an_outage_straddling_an_arrival_counts_its_uncovered_seconds() -> None:
    t0 = _at(f"{DAY}T06:10:00")
    # A failed fetch at +120; the train is next seen at 102N at +240.
    cov = _coverage("numbered", t0 - 600, t0 + 900, kinds={t0 + 120: "fetch_failed"})
    rows = [_stopped(t0, "101N"), _stopped(t0 + 60, "101N"), _stopped(t0 + 240, "102N")]
    first, second = _events(rows, cov)
    # [+60, +180) is fetch_failed, [+180, +240) covered.
    assert second.arrival == EventBound(
        after=t0 + 60, by=t0 + 240, reported=t0 + 240, uncovered_s=120, suspect_s=None
    )
    assert _bound(first.departure).uncovered_s == 120
    # An Unknown stretch (no fetch at all) is uncovered too.
    gap = _coverage("numbered", t0 + 200, t0 + 900)
    first, second = _events(rows, gap)
    assert _bound(second.arrival).uncovered_s == 140


def test_legacy_bounds_count_suspect_stale_seconds() -> None:
    t0 = _at(f"{DAY}T06:10:00")
    same: frozenset[RowKey] = frozenset({("x", "999N", 1)})
    rows = dict.fromkeys(range(t0, t0 + 241, 60), same)
    cov = _coverage("numbered", t0 - 600, t0 + 900, rows=rows, lineage="legacy")
    trip_rows = [
        _row(t0, TRIP, "101N", raw=False),
        _row(t0 + 60, TRIP, "101N", raw=False),
        _row(t0 + 120, TRIP, "102N", raw=False),
    ]
    first, second = _events(trip_rows, cov, lineage="legacy")
    assert second.arrival is not None
    assert (second.arrival.uncovered_s, second.arrival.suspect_s) == (0, 60)
    assert _bound(first.arrival).suspect_s is None
    assert second.source_basis == "route_feed_table"


# --- identity: split and joined runs ---------------------------------------------------


def test_a_joined_run_continues_its_events_and_split_tracks_each_start() -> None:
    t0 = _at(f"{DAY}T06:10:00")
    first = _walk("037000_1..N01R", t0, LOCAL[:2], train="T")
    rest = _walk("037000_1..N", t0 + 300, LOCAL[2:], train="T")
    cov = _coverage("numbered", t0 - 600, t0 + 1200)
    events = _events([*first, *rest], cov)
    assert {e.run_id for e in events} == {f"raw:numbered:037000_1..N01R@{t0}#0"}
    assert [e.seq for e in events] == [0, 1, 2, 3, 4]
    joined = events[2]
    assert joined.stop_id == "103N"
    assert _bound(joined.arrival).after == t0 + 180
    assert [e.flags for e in events].count(["first_of_run"]) == 1
    # Two trains under one trip id and first poll: two runs, each starting.
    trip = "036000_1..N01R"
    a = _walk(trip, t0, LOCAL[:3], train="01 0600+ 242/SFY")
    b = [
        _row(r.at, trip, s, entity=1, train="01 0601+ 242/SFY")
        for r, s in zip(a, ["101N"] * 4 + ["102N"] * 2, strict=True)
    ]
    events = _events([*a, *b], cov)
    runs = {e.run_id for e in events}
    assert len(runs) == 2
    for run_id in runs:
        mine = [e for e in events if e.run_id == run_id]
        assert mine[0].flags == ["first_of_run"]
        assert all(e.flags == [] for e in mine[1:])


# --- DST nights ------------------------------------------------------------------------


def _assert_utc_bounds(events: Sequence[StopEvent], service_date: str) -> None:
    assert events
    for e in events:
        assert e.service_date == service_date
        assert e.pattern_attribution == "scheduled_trip"
        arr = e.arrival
        assert arr is not None
        if arr.after is not None:
            assert arr.by - arr.after == 60  # never 3,660 s or negative
        if isinstance(e.departure, EventBound):
            assert e.departure.after is not None
            assert e.departure.by - e.departure.after == 60
    bys = [e.arrival.by for e in events if e.arrival]
    assert bys == sorted(bys)


def test_fall_back_repeated_hour_bounds_stay_in_utc() -> None:
    # 01:30 EDT (05:30 UTC) through the 02:00 EDT -> 01:00 EST change.
    t0 = _utc("2026-11-01T05:30:00")
    rows = _walk("009000_1..N01R", t0, LOCAL, step=600)
    cov = _coverage("numbered", t0 - 600, t0 + 3600)
    events = _events(rows, cov)
    assert [e.stop_id for e in events] == LOCAL
    _assert_utc_bounds(events, "2026-11-01")
    # The repeated hour's marker id (origin + 1) runs at the second 01:30.
    t1 = _utc("2026-11-01T06:30:00")
    rows = _walk("009001_1..N01R", t1, LOCAL)
    events = _events(rows, _coverage("numbered", t1 - 600, t1 + 1200))
    _assert_utc_bounds(events, "2026-11-01")


def test_spring_forward_bounds_stay_in_utc() -> None:
    # 25:30 of 2027-03-13 (01:30 EST, wrapped id 009000) runs on through
    # 02:00 EST -> 03:00 EDT; 60 s polls stay 60 s bounds.
    t0 = _utc("2027-03-14T06:30:00")
    rows = _walk("009000_1..N01R", t0, LOCAL, step=600)
    events = _events(rows, _coverage("numbered", t0 - 600, t0 + 3600))
    _assert_utc_bounds(events, "2027-03-13")
    # 02:30 on 03-14 does not exist: matched by id, untimed, filed there.
    t1 = _utc("2027-03-14T07:30:00")
    rows = _walk("015000_1..N01R", t1, LOCAL)
    events = _events(rows, _coverage("numbered", t1 - 600, t1 + 1200))
    _assert_utc_bounds(events, "2027-03-14")


def test_stale_only_runs_emit_nothing_and_held_arrivals_are_flagged() -> None:
    t0 = _at(f"{DAY}T06:10:00")
    cov = _coverage("numbered", t0 - 600, t0 + 1200)
    # Every row old (§2.2): the run keeps its TripMatch and emits nothing.
    frozen = [
        _row(t0 + 60 * k, TRIP, s, vts=t0 - 600)
        for k, s in enumerate(["101N", "101N", "102N", "102N", "103N"])
    ]
    (run,) = _runs(frozen)
    assert run.stale_only
    assert run.kept()  # block openers are kept, yet give no event
    assert _events(frozen, cov) == []
    # A held old block followed by movement stays a stop, flagged (§3.4).
    held = [_row(t0 + 60 * k, TRIP, "102N", vts=t0 - 400) for k in range(5)]
    moved = _walk(TRIP, t0 + 300, ["103N", "104N"])
    first, *rest = _events([*held, *moved], cov)
    assert first.stop_id == "102N"
    assert first.flags == ["first_of_run", "held_old_timestamp"]
    assert _bound(first.arrival).reported is None
    assert all("held_old_timestamp" not in e.flags for e in rest)


# --- recorded hour: prefix replay and rebuild ---------------------------------------------


@cache
def _recorded_index(service_date: str) -> MatchIndex | None:
    net = _base()
    if service_date not in {d.date for d in net.service_days}:
        return None
    table, digest = load_route_feed()
    doc = build_match_index(
        service_date,
        IndexInputs(
            network=net,
            network_digest=blake3.blake3(b"subset").hexdigest(),
            choice=BuildChoice(net.feed.feed_id, net.build_id, "explicit"),
            day_map_digest=None,
            route_feed=table,
            route_feed_digest=digest,
            code_sha="test",
            code_dirty=None,
        ),
    )
    return MatchIndex(doc)


def _replay(
    rows: list[Row],
    polls: dict[GtfsRtSource, list[tuple[int, str]]],
    ix: MatchIndex,
    start: int,
    until: int,
    stale: frozenset[tuple[GtfsRtSource, int]] = frozenset(),
) -> tuple[list[Run], list[StopEvent]]:
    """Runs and events from what was seen up to ``until``, live. ``stale``:
    fetches whose header was stale (a fetch's kind is decided from its own
    header when it is observed); their rows are dropped, as the reader
    drops them."""
    seen = [r for r in rows if r.at <= until and (r.feed, r.at) not in stale]
    last: dict[GtfsRtSource, int] = dict.fromkeys(polls, until)
    runs = build_runs("raw", seen, [], last, PatternBook(ix))
    matches: list[TripMatch] = trip_matches(
        runs, Matcher(_recorded_index, TZ), ix.build_id
    )
    evidence = Evidence(
        "raw",
        (start, until + 1),
        [],
        {
            f: [
                Poll(at, "stale_header" if (f, at) in stale else "good")
                for at, _ in ps
                if at <= until
            ]
            for f, ps in polls.items()
        },
    )
    records, _ = coverage_intervals(evidence)
    return runs, stop_events(runs, matches, ix, CoverageIndex(records))


def _closed(runs: list[Run], events: list[StopEvent]) -> dict[tuple[str, int], object]:
    """Events whose bounds are closed: a later stop block of the run exists,
    so the departure ("next") and the liveness are decided. Pattern fields
    and the service date stay provisional live (matching revises them)."""
    last_block = {r.run_id: len(r.blocks()) - 1 for r in runs}
    return {
        (e.run_id, e.seq): (
            e.stop_id,
            e.service_evidence,
            e.arrival,
            e.departure,
            e.flags,
        )
        for e in events
        if e.seq < last_block[e.run_id]
    }


def _recorded_inputs(
    recorded: Path,
) -> tuple[
    list[Row],
    dict[GtfsRtSource, list[tuple[int, str]]],
    list[tuple[GtfsRtSource, str, int]],
    int,
]:
    table, digest = load_route_feed()
    start = _utc(f"{RECORDED_DAY}T14:00:00")
    inputs = read_window(
        LocalStorage(recorded), "raw", start, start + 3600, table, digest
    )
    assert inputs.rows
    return inputs.rows, inputs.polls, inputs.placeholders, start


@pytest.mark.parametrize("outage", [False, True])
def test_prefix_replay_agrees_with_the_rebuild_on_closed_events(
    recorded: Path, monkeypatch: pytest.MonkeyPatch, outage: bool
) -> None:
    monkeypatch.setattr(match_build, "RECORDER_CUTOVER", 0)
    rows, polls, _, start = _recorded_inputs(recorded)
    ix = _recorded_index(RECORDED_DAY)
    assert ix is not None
    instants = sorted({r.at for r in rows})
    stale: frozenset[tuple[GtfsRtSource, int]] = frozenset()
    if outage:
        # Two mid-hour numbered fetches with a stuck header.
        ats = sorted(at for at, _ in polls["numbered"])
        stale = frozenset(("numbered", at) for at in ats[4:6])
    end = instants[-1]
    full_runs, full = _replay(rows, polls, ix, start, end, stale)
    final = _closed(full_runs, full)
    assert len(final) > 100
    # Numbered arrivals spanning a stale fetch count its seconds as uncovered.
    spanning = [
        b
        for e in full
        if e.source == "numbered"
        and (b := _bound(e.arrival)).after is not None
        and any(b.after < at <= b.by for _, at in stale)
    ]
    assert bool(spanning) == outage
    assert all((b.uncovered_s or 0) > 0 for b in spanning)
    compared = 0
    for until in instants:
        runs, events = _replay(rows, polls, ix, start, until, stale)
        live = _closed(runs, events)
        assert all(final.get(k) == v for k, v in live.items())
        compared += len(live)
    assert compared > 1000


def test_placeholder_only_trips_emit_nothing(
    recorded: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(match_build, "RECORDER_CUTOVER", 0)
    rows, polls, placeholders, start = _recorded_inputs(recorded)
    only = {t for _, t, _ in placeholders} - {r.trip_id for r in rows}
    assert only  # the reader removed these trips' every row
    ix = _recorded_index(RECORDED_DAY)
    assert ix is not None
    runs, events = _replay(rows, polls, ix, start, max(r.at for r in rows))
    trips = {r.run_id: r.trip_id for r in runs}
    assert events
    assert not {trips[e.run_id] for e in events} & only


def test_stop_event_files_rebuild_byte_identically_and_agree_with_trip_match(
    recorded: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(match_build, "RECORDER_CUTOVER", 0)
    monkeypatch.setattr(coverage_module, "RECORDER_CUTOVER", 0)
    network = _network_root(tmp_path)
    key = f"model/events/s1/raw/stop_event/{RECORDED_DAY}.parquet"
    built: list[bytes] = []
    for n in range(2):
        out = tmp_path / f"out{n}"
        argv = [
            "stop-events",
            "--root",
            str(recorded),
            "--network",
            str(network),
            "--out",
            str(out),
            "--service-date",
            RECORDED_DAY,
            "--lineage",
            "raw",
            "--build-id",
            BASE_BUILD,
        ]
        assert events_main(argv) == 1  # the window's other hours are missing
        capsys.readouterr()
        for outcome in ("written", "unchanged"):
            assert events_main([*argv, "--partial"]) == 0
            report = json.loads(capsys.readouterr().out)["reports"][0]
            assert report["outcome"] == outcome
            assert report["coverage_left_out"]  # the day's other hours
        built.append((out / key).read_bytes())
        match_argv = ["trip-match", *argv[1:], "--partial"]
        assert events_main(match_argv) == 0
        capsys.readouterr()
    assert built[0] == built[1]
    # Every record validates on read (``from_row``), and its pattern fields
    # are its TripMatch's.
    events, meta = read_records(built[0], StopEvent)
    assert events
    assert meta.row_count == len(events)
    assert meta.provenance.period_start == RECORDED_DAY
    assert any("/ticks/" in k for k in meta.provenance.inputs)
    matches, _ = read_records(
        (
            tmp_path / "out0" / f"model/events/s1/raw/trip_match/{RECORDED_DAY}.parquet"
        ).read_bytes(),
        TripMatch,
    )
    by_run = {m.run_id: m for m in matches}
    ix = _recorded_index(RECORDED_DAY)
    assert ix is not None
    for e in events:
        m = by_run[e.run_id]
        attributed = m.pattern_attribution in ("scheduled_trip", "unique_fit")
        assert e.pattern_attribution == m.pattern_attribution
        assert e.pattern_id == (m.pattern_id if attributed else None)
        assert e.pattern_index == (
            ix.stop_position(m.pattern_id, e.stop_id)
            if attributed and m.pattern_id
            else None
        )
