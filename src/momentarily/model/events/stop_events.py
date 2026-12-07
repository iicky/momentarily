"""Stop events: when each run reached a platform, as feed-supported bounds
(docs/model-events.md §3, §10 slice 5 on the minimal-detector path).

One ``StopEvent`` per stop block of a run (consecutive kept rows at one
stop, ``Run.kept``) that shows passenger service:

- "last" family (B division, SIR; the row's stop is the last stop reached):
  every block at a platform is ``reported_planned`` (Gate B verdict: these
  feeds do not report planned passes). Arrival ``(previous observation,
  first row at s]``, reported: that row's ``vehicle_timestamp``. The
  departure is ``Unknown``: only the next arrival bounds it (§3.1), and that
  bound waits.
- "next" family (numbered, L; the row's stop is the current or next stop):
  a block with a STOPPED_AT row is ``stopped``. Arrival ``(previous
  observation, first STOPPED_AT row at s]``, reported: that row's
  ``vehicle_timestamp`` on ``numbered`` only (``l`` stamps the poll).
  Departure ``(last observation at s, first observation past s]`` from the
  vehicle rows. It is ``Unknown`` at the run's last block. A block never seen
  stopped is a passage (``reported_not_stopped``), which waits, as do
  ``inferred_passage`` events between blocks.

"Previous observation" is the run's latest kept row strictly before the
bound's end (``contracts.bound_after``: two fetches in one second count as
one instant). With none, the arrival is left-censored and flagged
``first_of_run``. A reported time earlier than the bracket widens ``after``
to ``reported - 1`` (``reported_widened_after``). A reported time later than
``by`` is dropped (``reported_after_bound``). A left-censored arrival keeps
it when it is at most ``by``. An old row (``vehicle_timestamp`` more than
``OLD_TIMESTAMP_S`` before the poll, decision 6) reports nothing: its
timestamp is not this arrival's (on 2026-11-01, 1% of numbered arrivals
opened with timestamps up to 16 h old). The last block of a run that ended in a
``stale_tail`` carries ``liveness_uncertain``. An event whose arrival row is
old is flagged ``held_old_timestamp`` (§3.4), and a run whose every row is
old (``stale_only``) emits nothing (§2.2). Every ``dwell`` is ``Unknown``.

``seq`` is the block's ordinal among the run's kept stop blocks, counting
the blocks that emit nothing (realtime-only stops, "next"-family blocks never
seen stopped), so the passage events that wait can take their own ordinals
without renumbering these, and a replay prefix gives the same keys.

Pattern fields come from the run's ``TripMatch``: ``pattern_id`` and
``pattern_attribution`` as matched or fitted, and ``pattern_index`` the
stop's position in that pattern (null for ambiguous and off-pattern runs and
for a stop the pattern does not hold). ``uncovered_s`` counts the bound's
seconds that are neither ``covered`` nor ``suspect_stale`` (``Unknown`` and
seconds that no interval holds included). ``suspect_s`` counts its
``suspect_stale`` seconds.

``build_stop_events`` files one service day: the day's window (as
``build_trip_match``), the runs whose ``TripMatch`` names the day, and the
coverage of the window computed from the same layer-2 store per UTC day.
"""

# pyarrow-stubs leave some generics unknown: silence that noise in this file.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false

from __future__ import annotations

from bisect import bisect_left
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from momentarily.model.conventions import Unknown
from momentarily.model.events.contracts import (
    FAMILY_DEPARTURE_BASIS,
    FAMILY_SERVICE_EVIDENCE,
    FEED_FAMILY,
    LINEAGE_SOURCE_BASIS,
    CoverageInterval,
    EventBound,
    Lineage,
    StopEvent,
    TripMatch,
)
from momentarily.model.events.coverage import (
    COVERAGE_VERSION,
    ROUTE_FEED_INPUT,
    CoverageReport,
    coverage_intervals,
    coverage_window,
    legacy_evidence,
    raw_evidence,
)
from momentarily.model.events.files import (
    EventFileError,
    WriteOutcome,
    event_file_metadata,
    resolve_write,
)
from momentarily.model.events.keys import ServiceDayKey, UtcDayKey
from momentarily.model.events.match_build import (
    TZ,
    Indexes,
    lineage_window,
    match_window,
)
from momentarily.model.events.match_index import MatchIndex
from momentarily.model.events.matching import service_day_window
from momentarily.model.events.runs import Row, Run
from momentarily.model.observations.contracts import GtfsRtSource
from momentarily.model.observations.derive.run import InputProblem
from momentarily.model.observations.derive.storage import Storage
from momentarily.model.observations.keys import utc_day

STOP_EVENT_VERSION = 1
"""Builder version of StopEvent files."""

_DAY = 86400
_STOPPED_AT = 1
_CERTAIN = ("scheduled_trip", "unique_fit")

LAST_DEPARTURE = (
    "not observable on the 'last' family: only the next arrival bounds it "
    "(§3.1), and that bound is not emitted"
)
LAST_DWELL = "not observable on the 'last' family (decision 4)"
NEXT_DWELL = "not emitted: dwell waits (minimal-detector path)"
OPEN_DWELL = "the departure is Unknown"
END_DEPARTURE: dict[str, str] = {
    "stale_tail": "censored stale tail: the position stopped updating at this stop",
    "window_end": "the run is still at this stop at the end of the input window",
    "left_feed": "the run left the feed at this stop",
}


# --- coverage ---------------------------------------------------------------------


class CoverageIndex:
    """Seconds of a bound in each coverage state, per feed."""

    def __init__(self, records: Iterable[CoverageInterval]) -> None:
        by_feed: dict[GtfsRtSource, list[tuple[int, int, str]]] = defaultdict(list)
        for r in records:
            state = r.state if isinstance(r.state, str) else "unknown"
            by_feed[r.source].append((r.interval.start, r.interval.end, state))
        self._feeds = {f: sorted(v) for f, v in by_feed.items()}
        self._starts = {f: [s for s, _, _ in v] for f, v in self._feeds.items()}

    def seconds(self, feed: GtfsRtSource, after: int, by: int) -> tuple[int, int]:
        """(uncovered, suspect_stale) seconds of ``(after, by]``: every second
        that is neither ``covered`` nor ``suspect_stale`` is uncovered,
        ``Unknown`` and seconds no interval holds included."""
        covered = suspect = 0
        spans = self._feeds.get(feed, [])
        k = max(0, bisect_left(self._starts.get(feed, []), after) - 1)
        for start, end, state in spans[k:]:
            if start >= by:
                break
            overlap = min(end, by) - max(start, after)
            if overlap <= 0:
                continue
            if state == "covered":
                covered += overlap
            elif state == "suspect_stale":
                suspect += overlap
        return by - after - covered - suspect, suspect


# --- events of one run ------------------------------------------------------------


def _blocks(kept: Sequence[Row]) -> list[tuple[int, int]]:
    """``[i, j)`` row ranges of the kept rows' stop blocks."""
    out: list[tuple[int, int]] = []
    i = 0
    for j in range(1, len(kept) + 1):
        if j == len(kept) or kept[j].stop_id != kept[i].stop_id:
            out.append((i, j))
            i = j
    return out


def _before(instants: Sequence[int], by: int) -> int | None:
    """``bound_after`` on sorted instants."""
    k = bisect_left(instants, by)
    return instants[k - 1] if k else None


def _bound(
    lineage: Lineage,
    feed: GtfsRtSource,
    after: int | None,
    by: int,
    reported: int | None,
    coverage: CoverageIndex,
) -> EventBound:
    if after is None:
        uncovered = suspect = None
    else:
        uncovered, suspect_s = coverage.seconds(feed, after, by)
        suspect = suspect_s if lineage == "legacy" else None
    return EventBound(
        after=after,
        by=by,
        reported=reported,
        uncovered_s=uncovered,
        suspect_s=suspect,
    )


def run_events(
    run: Run,
    match: TripMatch,
    platforms: frozenset[str] | set[str],
    ix: MatchIndex | None,
    coverage: CoverageIndex,
) -> list[StopEvent]:
    """The StopEvents of one run, in ``seq`` order. ``ix`` resolves the
    pattern index of a run attributed to a pattern (its service date's
    index)."""
    if run.stale_only:
        return []  # §2.2: every row is old, so the run emits no events
    family = FEED_FAMILY[run.feed]
    kept = run.kept()
    instants = [r.at for r in kept]
    blocks = _blocks(kept)
    attributed = match.pattern_attribution in _CERTAIN
    out: list[StopEvent] = []
    for seq, (i, j) in enumerate(blocks):
        stop = kept[i].stop_id
        if stop not in platforms:
            continue  # a realtime-only stop id (§3.4): no event
        rows = kept[i:j]
        if family == "last":
            first: Row | None = rows[0]
        else:
            first = next((r for r in rows if r.status == _STOPPED_AT), None)
        if first is None:
            continue  # never seen stopped: a passage, which waits
        # §3.4: an old row's position was held, not newly observed. The
        # event stays, flagged, so a consumer can leave it out.
        flags: set[str] = {"held_old_timestamp"} if first.old else set()
        by = first.at
        after = _before(instants, by)
        # An old row's timestamp is no report of this arrival (decision 6:
        # it carries no new position), so only a fresh row's is kept.
        reports = family == "last" or run.feed == "numbered"
        reported = first.vts if reports and not first.old else None
        if reported is not None:
            if reported > by:
                reported = None
                flags.add("reported_after_bound")
            elif after is not None and reported <= after:
                after = reported - 1
                flags.add("reported_widened_after")
        if after is None:
            flags.add("first_of_run")
        arrival = _bound(run.lineage, run.feed, after, by, reported, coverage)
        last_block = j == len(kept)
        if last_block and run.end_state == "stale_tail":
            flags.add("liveness_uncertain")
        departure: EventBound | Unknown
        if family == "last":
            departure = Unknown(unknown=True, reason=LAST_DEPARTURE)
            dwell = Unknown(unknown=True, reason=LAST_DWELL)
        elif last_block:
            departure = Unknown(unknown=True, reason=END_DEPARTURE[run.end_state])
            dwell = Unknown(unknown=True, reason=OPEN_DWELL)
        else:
            nxt = kept[j].at
            departure = _bound(
                run.lineage, run.feed, _before(instants, nxt), nxt, None, coverage
            )
            dwell = Unknown(unknown=True, reason=NEXT_DWELL)
        pattern_index = (
            ix.stop_position(match.pattern_id, stop)
            if attributed and ix is not None and match.pattern_id is not None
            else None
        )
        out.append(
            StopEvent(
                run_id=run.run_id,
                seq=seq,
                service_date=match.service_date,
                lineage=run.lineage,
                source=run.feed,
                source_basis=LINEAGE_SOURCE_BASIS[run.lineage],
                family=family,
                stop_id=stop,
                pattern_id=match.pattern_id if attributed else None,
                pattern_index=pattern_index,
                pattern_attribution=match.pattern_attribution,
                service_evidence=FAMILY_SERVICE_EVIDENCE[family],
                arrival=arrival,
                departure=departure,
                passage=None,
                departure_basis=FAMILY_DEPARTURE_BASIS[family],
                dwell=dwell,
                flags=sorted(flags),  # pyright: ignore[reportArgumentType]
            )
        )
    return out


def stop_events(
    runs: Iterable[Run],
    matches: Iterable[TripMatch],
    ix: MatchIndex,
    coverage: CoverageIndex,
) -> list[StopEvent]:
    """The StopEvents of every run that has a match in ``matches``, sorted by
    natural key. ``ix``: the index of the matches' service date."""
    by_id = {m.run_id: m for m in matches}
    platforms = frozenset(ix.platforms)
    out: list[StopEvent] = []
    for run in sorted(runs, key=lambda r: r.run_id):
        m = by_id.get(run.run_id)
        if m is not None:
            out.extend(run_events(run, m, platforms, ix, coverage))
    return out


# --- coverage of a window ---------------------------------------------------------


@dataclass
class WindowCoverage:
    records: list[CoverageInterval]
    read: dict[str, tuple[str, int]]
    missing: list[InputProblem]
    inconsistent: list[InputProblem]


def window_coverage(
    storage: Storage, indexes: Indexes, lineage: Lineage, window: tuple[int, int]
) -> WindowCoverage:
    """Coverage of ``window`` with slice 3's rule, one UTC day's part at a
    time (an interval never crosses 00:00Z), each read with its neighbouring
    hours as the day files are."""
    out = WindowCoverage([], {}, [], [])
    w0, w1 = window
    if w0 >= w1:
        return out
    d0 = w0 - w0 % _DAY
    while d0 < w1:
        day = utc_day(d0)
        part = coverage_window(day, lineage)
        sub = (max(w0, part[0]), min(w1, part[1]))
        d0 += _DAY
        if sub[0] >= sub[1]:
            continue
        report = CoverageReport(
            day,
            lineage,
            UtcDayKey(lineage, "coverage", day).key,
            sub,
            COVERAGE_VERSION,
        )
        if lineage == "raw":
            evidence, read = raw_evidence(storage, day, report)
        else:
            evidence, read = legacy_evidence(
                storage, day, report, indexes.route_feed, indexes.route_feed_digest
            )
        records, _ = coverage_intervals(evidence)
        out.records += records
        out.read.update(read)
        out.missing += report.missing_inputs
        out.inconsistent += report.inconsistent_inputs
    return out


# --- the build --------------------------------------------------------------------


def quantiles(values: Sequence[int]) -> dict[str, float | int] | None:
    """p50 / p90 / p99 (nearest rank, as §3.3's tables) and the shares at
    most 60 s and 120 s."""
    if not values:
        return None
    xs = sorted(values)
    n = len(xs)
    return {
        "n": n,
        "p50": xs[min(n - 1, int(0.5 * n))],
        "p90": xs[min(n - 1, int(0.9 * n))],
        "p99": xs[min(n - 1, int(0.99 * n))],
        "share_le_60": round(sum(x <= 60 for x in xs) / n, 4),
        "share_le_120": round(sum(x <= 120 for x in xs) / n, 4),
    }


@dataclass
class StopEventReport:
    """What a build read and made."""

    lineage: Lineage
    service_date: str
    key: str
    window: tuple[int, int]
    builder_version: int = STOP_EVENT_VERSION
    runs: int = 0
    runs_with_events: int = 0
    events: int = 0
    events_by_feed: dict[str, int] = field(default_factory=dict[str, int])
    flags: dict[str, int] = field(default_factory=dict[str, int])
    pattern_attribution: dict[str, int] = field(default_factory=dict[str, int])
    departures_known_by_feed: dict[str, int] = field(default_factory=dict[str, int])
    """"next" family: events whose departure is a bound."""
    departure_before_arrival: int = 0
    """Events whose departure can precede the arrival's lower end (never
    expected): ``departure.after < arrival.after``."""
    arrival_width: dict[str, dict[str, float | int] | None] = field(
        default_factory=dict[str, dict[str, float | int] | None]
    )
    """Per family, arrivals with an ``after`` (``first_of_run`` excluded,
    as §3.3)."""
    departure_width: dict[str, float | int] | None = None
    arrivals_uncovered: int = 0
    """Arrival bounds with ``uncovered_s > 0``."""
    hours_left_out: list[int] = field(default_factory=list[int])
    coverage_left_out: list[InputProblem] = field(default_factory=list[InputProblem])
    """Coverage inputs missing under ``partial``; their seconds count as
    uncovered."""
    records: int = 0
    outcome: WriteOutcome | None = None
    missing_inputs: list[InputProblem] = field(default_factory=list[InputProblem])
    inconsistent_inputs: list[InputProblem] = field(default_factory=list[InputProblem])
    conflicts: list[InputProblem] = field(default_factory=list[InputProblem])

    @property
    def failed(self) -> bool:
        return bool(self.missing_inputs or self.inconsistent_inputs or self.conflicts)


def _tally(report: StopEventReport, events: Sequence[StopEvent]) -> None:
    report.events = len(events)
    report.runs_with_events = len({e.run_id for e in events})
    report.events_by_feed = dict(sorted(Counter(e.source for e in events).items()))
    report.flags = dict(sorted(Counter(f for e in events for f in e.flags).items()))
    report.pattern_attribution = dict(
        sorted(Counter(e.pattern_attribution for e in events).items())
    )
    known: Counter[str] = Counter()
    widths: dict[str, list[int]] = {"last": [], "next": []}
    departures: list[int] = []
    for e in events:
        arr = e.arrival
        assert arr is not None
        if arr.after is not None:
            widths[e.family].append(arr.by - arr.after)
        report.arrivals_uncovered += (arr.uncovered_s or 0) > 0
        dep = e.departure
        if isinstance(dep, EventBound):
            known[e.source] += 1
            if dep.after is not None:
                departures.append(dep.by - dep.after)
                report.departure_before_arrival += (
                    arr.after is not None and dep.after < arr.after
                )
    report.departures_known_by_feed = dict(sorted(known.items()))
    report.arrival_width = {f: quantiles(v) for f, v in widths.items()}
    report.departure_width = quantiles(departures)


def build_stop_events(
    storage: Storage,
    out: Storage,
    indexes: Indexes,
    service_date: str,
    lineage: Lineage,
    code_sha: str,
    code_dirty: bool | None,
    *,
    overwrite: bool = False,
    partial: bool = False,
) -> StopEventReport:
    """Build the ``lineage`` StopEvent file of ``service_date``. Nothing is
    written when an input is missing or inconsistent, or when the stored
    file conflicts."""
    start, end = service_day_window(service_date, TZ)
    window = lineage_window(lineage, start, end)
    key = ServiceDayKey(lineage, "stop_event", service_date).key
    report = StopEventReport(lineage, service_date, key, window)
    result = match_window(
        storage, indexes, lineage, start, end, service_date, partial=partial
    )
    inputs = result.inputs
    report.missing_inputs += inputs.missing
    report.inconsistent_inputs += inputs.inconsistent
    report.hours_left_out = inputs.hours_left_out
    ix = indexes(service_date)
    if ix is None:
        report.missing_inputs.append(
            InputProblem(
                f"match index {service_date}",
                indexes.problems.get(service_date, "no build"),
            )
        )
        return report
    cov = window_coverage(storage, indexes, lineage, window)
    report.inconsistent_inputs += cov.inconsistent
    if partial:
        report.coverage_left_out = cov.missing
    else:
        report.missing_inputs += cov.missing
    mine = [m for m in result.matches if m.service_date == service_date]
    report.runs = len(mine)
    events = stop_events(result.runs, mine, ix, CoverageIndex(cov.records))
    _tally(report, events)
    report.records = len(events)
    if report.failed or not events:
        return report
    read = dict(inputs.read)
    read.update(cov.read)
    read.update(indexes.used)
    retroactive = (
        [ROUTE_FEED_INPUT]
        if lineage == "legacy" and window[0] <= indexes.route_feed.source.observed_to
        else []
    )
    metadata = event_file_metadata(
        key, STOP_EVENT_VERSION, len(events), read, code_sha, code_dirty, retroactive
    )
    stored = out.get(key) if key in out.list(key) else None
    try:
        resolution = resolve_write(stored, events, metadata, overwrite)
    except EventFileError as err:
        report.inconsistent_inputs.append(InputProblem(key, str(err)))
        return report
    report.outcome = resolution.outcome
    if resolution.problem is not None:
        report.conflicts.append(InputProblem(key, resolution.problem))
    if resolution.data is not None:
        out.put(key, resolution.data)
    return report
