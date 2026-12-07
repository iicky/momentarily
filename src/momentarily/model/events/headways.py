"""Pattern-scope service headways and open gaps (docs/model-events.md §4,
§10 slice 6 on the minimal-detector path).

A **passing** is a service ``StopEvent`` (``stopped`` on the "next" family,
``reported_planned`` on the "last" family) timed by the bound
``EVIDENCE_BASIS`` names: the departure of a ``stopped`` event (owner call
2026-11-21), the arrival of a ``reported_planned`` one. Left out:

- events flagged ``held_old_timestamp``: a frozen report, not a train;
- events of ``stale_only`` runs (slice 5 emits none; counted to prove it);
- a ``stopped`` event whose departure is ``Unknown`` (the train has not
  been seen leaving: still at the stop, or the run ended there);
- events of ``off_pattern`` runs, which count at route scope only (waits).

A run counts toward a pattern when its ``TripMatch`` fixes the pattern
(``scheduled_trip``, ``unique_fit``), and an ``ambiguous`` run toward each
of its ``compatible_pattern_ids``, at the stops that pattern holds. Each
(stop, pattern) is built twice, as two series (``ambiguity_set``):
``certain`` from fixed runs only, ``with_ambiguous`` from both. Passings are
ordered by the middle of their bounds (``contracts.passing_order``, ties by
``by``, run id and seq), and each consecutive pair of a series is a
``Headway`` owned by the follower's service date.

The schedule of a (pattern, stop) is the match index's scheduled arrivals of
the service days around the build, merged; a "next"-family pattern's last
stop schedules none (a departure-timed passing cannot end a trip). A
scheduled gap longer than
``CLOSURE_S`` is a **closure**; between closures runs a **spell**, in force
from its first to its last scheduled passing. The closure's midpoint splits
it: a passing before it belongs to the spell before (a late train), one at
or after it to the spell after (an early train). A headway whose leader and
follower lie on the two sides of a closure midpoint has ``spans_no_service``
(only the first train after a closure, §10: the rule beyond it waits).

Day D's headways take leaders from the passings of D − 1, D and D + 1
inside D's build window (D 00:00 local − 2 h to D + 1 08:00, §4): a D + 1
train can pass a stop ahead of a late D one. A follower with no earlier
passing there gets ``leader_unknown`` (the D − 1 checkpoint carry-in waits),
with ``lo = 0`` and no upper bound.

``open_states`` gives the clocks at an instant ``as_of``: for each (stop,
pattern) whose spell is in force and each ambiguity series, the last
passing seen by ``as_of`` since the spell's closure midpoint
(``open_headway``), else ``scheduled_no_observation`` from the later of the
spell's first scheduled passing and the start of the input (§4
initialization). An uncovered stretch of the scope's feed after the last
passing's ``after`` sets ``uncovered_until`` (``as_of`` while still
uncovered) and lowers ``current_gap.lo`` (§4, across outages); nothing
closes or restarts the clock. Day D's ``open_state`` file holds the clocks
at D + 1's build-window start (D 22:00 local), the latest instant by which D
− 1's and D's files hold every passing.

Uncovered seconds: a second is uncovered when its feed's coverage is
neither ``covered`` nor ``suspect_stale`` (slice 5's rule, ``Unknown`` and
seconds no interval holds included). A headway's ``uncovered_s`` counts the
seconds of ``(leader.after, follower.by]`` uncovered on either end's feed
(a leader may come from another feed of the route's family), and never less
than its two bounds hold there (their own figures, from the stop-event
build).
"""

# pyarrow-stubs leave some generics unknown: silence that noise in this file.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false

from __future__ import annotations

import hashlib
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
from itertools import pairwise

from momentarily.model.events.contracts import (
    CERTAIN_ATTRIBUTIONS,
    EVIDENCE_BASIS,
    FEED_FAMILY,
    SERVICE_EVIDENCE,
    AmbiguitySet,
    CoverageInterval,
    Direction,
    DurationBound,
    EventBound,
    Family,
    GapInterval,
    Headway,
    Lineage,
    OpenState,
    PatternAttribution,
    ServiceEvidence,
    StopEvent,
    TripMatch,
    passing_order,
)
from momentarily.model.events.files import (
    EventFileError,
    WriteOutcome,
    event_file_metadata,
    read_records,
    resolve_write,
)
from momentarily.model.events.keys import ServiceDayKey, UtcDayKey
from momentarily.model.events.match_build import TZ, Indexes
from momentarily.model.events.match_index import MatchIndex
from momentarily.model.events.matching import service_day_window
from momentarily.model.observations.contracts import GtfsRtSource
from momentarily.model.observations.derive.run import InputProblem
from momentarily.model.observations.derive.storage import Storage
from momentarily.model.observations.keys import utc_day

HEADWAY_VERSION = 1
"""Builder version of Headway and OpenState files."""

CLOSURE_S = 3600
"""A scheduled gap at a (pattern, stop) longer than this is a closure. On
2026-10-22 (weekday) 2,347 of 232,646 scheduled gaps exceed it and 2,795
exceed 40 minutes; on 10-24 (Saturday) 958 of 166,687 exceed 30 minutes
and every one of them exceeds 3 hours. Overnight service (20 minutes) is
never a closure."""

AMBIGUITY_SETS: tuple[AmbiguitySet, ...] = ("certain", "with_ambiguous")
_DAY = 86400


# --- passings -------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Passing:
    """One service passing of a run at a stop."""

    run_id: str
    seq: int
    service_date: str
    source: GtfsRtSource
    stop_id: str
    bound: EventBound
    evidence: ServiceEvidence
    attribution: PatternAttribution
    patterns: tuple[str, ...]
    """The patterns the run counts toward."""

    @property
    def order(self) -> int:
        return passing_order(self.bound)

    @property
    def key(self) -> tuple[int, int, str, int]:
        return (self.order, self.bound.by, self.run_id, self.seq)


@dataclass
class PassingTally:
    events: int = 0
    passings: int = 0
    held_old_timestamp: int = 0
    stale_only: int = 0
    no_departure: int = 0
    off_pattern: int = 0
    outside_window: int = 0
    no_match: int = 0


def passings(
    events: Iterable[StopEvent],
    matches: Mapping[str, TripMatch],
    window_start: int,
    tally: PassingTally | None = None,
    window_end: int | None = None,
) -> list[Passing]:
    """The passings of ``events`` whose bound closes in ``[window_start,
    window_end]``. ``matches``: the runs' TripMatch records."""
    t = tally if tally is not None else PassingTally()
    out: list[Passing] = []
    for e in events:
        t.events += 1
        if e.service_evidence not in SERVICE_EVIDENCE:
            continue
        m = matches.get(e.run_id)
        if m is None:
            t.no_match += 1
            continue
        if m.stale_only:
            t.stale_only += 1
            continue
        if "held_old_timestamp" in e.flags:
            t.held_old_timestamp += 1
            continue
        bound = (
            e.departure
            if EVIDENCE_BASIS[e.service_evidence] == "departure"
            else e.arrival
        )
        if not isinstance(bound, EventBound):
            t.no_departure += 1
            continue
        if bound.by < window_start or (
            window_end is not None and bound.by > window_end
        ):
            t.outside_window += 1
            continue
        if e.pattern_attribution in CERTAIN_ATTRIBUTIONS:
            assert e.pattern_id is not None
            patterns: tuple[str, ...] = (e.pattern_id,)
        elif e.pattern_attribution == "ambiguous":
            patterns = tuple(m.compatible_pattern_ids)
        else:
            t.off_pattern += 1
            continue
        t.passings += 1
        out.append(
            Passing(
                run_id=e.run_id,
                seq=e.seq,
                service_date=e.service_date,
                source=e.source,
                stop_id=e.stop_id,
                bound=bound,
                evidence=e.service_evidence,
                attribution=e.pattern_attribution,
                patterns=patterns,
            )
        )
    return out


# --- schedule -------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PatternInfo:
    route_id: str
    direction: Direction | None
    stops: frozenset[str]
    feed: GtfsRtSource | None


@dataclass(frozen=True, slots=True)
class Spell:
    first: int
    last: int
    closure_before: int | None
    """Twice the midpoint of the closure before the spell, None for the
    first spell of the schedule read."""


class Schedule:
    """Scheduled passings per (pattern, stop), merged over the match indexes
    of the service days around a build, with their closures and spells.

    A passing is scheduled at a stop's arrival time (the index stores
    arrivals). On the "next" family a pattern's two terminals keep no clock
    (``clocked``): a passing is timed by its departure, and a train ending
    its trip at the last stop has none; at the first stop trains are mostly
    not in the feed before they leave (on 2026-10-22, 202 of 234 1-S runs
    first appear at 103S with no row before it). Either clock would read
    ``scheduled_no_observation`` all day. Their headways, when observed, are
    still built."""

    def __init__(self, indexes: Iterable[MatchIndex]) -> None:
        times: dict[tuple[str, str], set[int]] = defaultdict(set)
        info: dict[str, PatternInfo] = {}
        self.unclocked: set[tuple[str, str]] = set()
        for ix in indexes:
            for p in ix.document.patterns:
                feed = ix.feed_of(p.route_id)
                if p.pattern_id not in info:
                    info[p.pattern_id] = PatternInfo(
                        p.route_id, p.direction, frozenset(p.stops), feed
                    )
                if not p.trips:
                    continue
                if feed is not None and FEED_FAMILY[feed] == "next" and p.stops:
                    self.unclocked |= {
                        (p.pattern_id, p.stops[0]),
                        (p.pattern_id, p.stops[-1]),
                    }
                for stop in p.stops:
                    times[(p.pattern_id, stop)].update(
                        ix.stop_times(p.pattern_id, stop).instants
                    )
        self.info = info
        self._spells: dict[tuple[str, str], list[Spell]] = {}
        for scope in sorted(times):
            xs = sorted(times[scope])
            if not xs:
                continue
            spells: list[Spell] = []
            first, before = xs[0], None
            for a, b in pairwise(xs):
                if b - a > CLOSURE_S:
                    spells.append(Spell(first, a, before))
                    first, before = b, a + b
            spells.append(Spell(first, xs[-1], before))
            self._spells[scope] = spells
        self._firsts = {s: [x.first for x in v] for s, v in self._spells.items()}

    @property
    def scopes(self) -> list[tuple[str, str]]:
        """Every scheduled (pattern, stop), sorted."""
        return list(self._spells)

    def clocked(self, pattern_id: str, stop: str) -> bool:
        """Whether the scope keeps an open-gap clock (not a "next"-family
        terminal)."""
        return (pattern_id, stop) not in self.unclocked

    def closures(self, pattern_id: str, stop: str) -> list[int]:
        """Twice the midpoints of the closures, ascending."""
        return [
            s.closure_before
            for s in self._spells.get((pattern_id, stop), [])
            if s.closure_before is not None
        ]

    def spans_no_service(
        self, pattern_id: str, stop: str, leader: int, follower: int
    ) -> bool:
        """Whether a closure midpoint lies in ``(leader, follower]`` (orders)."""
        cs = self.closures(pattern_id, stop)
        k = bisect_right(cs, leader)
        return k < len(cs) and cs[k] <= follower

    def in_force(self, pattern_id: str, stop: str, at: int) -> Spell | None:
        """The spell in force at ``at``: from its first scheduled passing to
        its last."""
        firsts = self._firsts.get((pattern_id, stop))
        if not firsts:
            return None
        k = bisect_right(firsts, at) - 1
        if k < 0:
            return None
        spell = self._spells[(pattern_id, stop)][k]
        return spell if at <= spell.last else None

    def direction(self, pattern_id: str, stop: str) -> Direction | None:
        d = self.info[pattern_id].direction
        if d is not None:
            return d
        return "N" if stop.endswith("N") else "S" if stop.endswith("S") else None


# --- coverage -------------------------------------------------------------------------


class Uncovered:
    """Per feed, the stretches where coverage is good (``covered`` or
    ``suspect_stale``). Every other second is uncovered, including seconds
    no interval holds (slice 5's rule)."""

    def __init__(self, records: Iterable[CoverageInterval]) -> None:
        good: dict[GtfsRtSource, list[tuple[int, int]]] = defaultdict(list)
        for r in records:
            if r.state in ("covered", "suspect_stale"):
                good[r.source].append((r.interval.start, r.interval.end))
        self._good: dict[GtfsRtSource, list[tuple[int, int]]] = {}
        for feed, spans in good.items():
            merged: list[tuple[int, int]] = []
            for s, e in sorted(spans):
                if merged and s <= merged[-1][1]:
                    merged[-1] = (merged[-1][0], max(merged[-1][1], e))
                else:
                    merged.append((s, e))
            self._good[feed] = merged
        self._starts = {f: [s for s, _ in v] for f, v in self._good.items()}

    def _clip(self, feed: GtfsRtSource, a: int, b: int) -> list[tuple[int, int]]:
        spans = self._good.get(feed, [])
        k = max(0, bisect_left(self._starts.get(feed, []), a) - 1)
        out: list[tuple[int, int]] = []
        for s, e in spans[k:]:
            if s >= b:
                break
            lo, hi = max(s, a), min(e, b)
            if lo < hi:
                out.append((lo, hi))
        return out

    def seconds(self, feeds: Iterable[GtfsRtSource], a: int, b: int) -> int:
        """Seconds of ``[a, b)`` uncovered on any of ``feeds``."""
        common: list[tuple[int, int]] | None = None
        for feed in sorted(set(feeds)):
            spans = self._clip(feed, a, b)
            if common is None:
                common = spans
                continue
            both: list[tuple[int, int]] = []
            i = j = 0
            while i < len(common) and j < len(spans):
                lo = max(common[i][0], spans[j][0])
                hi = min(common[i][1], spans[j][1])
                if lo < hi:
                    both.append((lo, hi))
                if common[i][1] < spans[j][1]:
                    i += 1
                else:
                    j += 1
            common = both
        good = sum(e - s for s, e in common or [])
        return max(0, b - a) - good

    def last_uncovered_end(self, feed: GtfsRtSource, a: int, b: int) -> int | None:
        """The end of the last uncovered stretch of ``[a, b)``, capped at
        ``b`` (``b`` when ``b - 1`` is uncovered); None when it is all good."""
        if a >= b:
            return None
        spans = self._clip(feed, a, b)
        if not spans or spans[-1][1] < b:
            return b
        # The last good span reaches b: the stretch before it, if any.
        k = len(spans) - 1
        while k > 0 and spans[k - 1][1] == spans[k][0]:
            k -= 1
        return spans[k][0] if spans[k][0] > a else None


def _held(bound: EventBound, span: tuple[int, int]) -> int:
    """Uncovered seconds of ``bound`` that certainly lie in ``span``."""
    if bound.after is None or bound.uncovered_s is None:
        return 0
    inside = max(0, min(bound.by, span[1]) - max(bound.after, span[0]))
    return max(0, bound.uncovered_s - (bound.by - bound.after - inside))


def headway_bound(
    leader: EventBound | None,
    follower: EventBound,
    feeds: Iterable[GtfsRtSource],
    uncovered: Uncovered,
) -> DurationBound:
    """The headway from ``leader`` to ``follower`` (§3.2 duration rule)."""
    if leader is None:
        return DurationBound(
            lo=0, hi=None, censoring="right", reported=None, uncovered_s=None
        )
    lo = 0 if follower.after is None else max(0, follower.after - leader.by)
    reported = (
        None
        if leader.reported is None or follower.reported is None
        else follower.reported - leader.reported
    )
    if leader.after is None:
        return DurationBound(
            lo=lo, hi=None, censoring="right", reported=reported, uncovered_s=None
        )
    span = (leader.after, follower.by)
    s, e = _held(leader, span), _held(follower, span)
    shared = (
        0
        if follower.after is None
        else max(0, min(leader.by, follower.by) - max(leader.after, follower.after))
    )
    least = max(s, e, s + e - shared)
    seen = uncovered.seconds(feeds, *span)
    return DurationBound(
        lo=lo,
        hi=follower.by - leader.after,
        censoring="none",
        reported=reported,
        uncovered_s=max(least, seen),
    )


# --- series ---------------------------------------------------------------------------

SeriesKey = tuple[str, str, AmbiguitySet, Family]
"""(stop, pattern, ambiguity set, family)."""


def series(ps: Iterable[Passing], schedule: Schedule) -> dict[SeriesKey, list[Passing]]:
    """Each pattern-scope series, its passings in order."""
    out: dict[SeriesKey, list[Passing]] = defaultdict(list)
    for p in ps:
        family = FEED_FAMILY[p.source]
        for pattern in p.patterns:
            info = schedule.info.get(pattern)
            if info is None or p.stop_id not in info.stops:
                continue
            for amb in AMBIGUITY_SETS:
                if amb == "certain" and p.attribution not in CERTAIN_ATTRIBUTIONS:
                    continue
                out[(p.stop_id, pattern, amb, family)].append(p)
    for v in out.values():
        v.sort(key=lambda p: p.key)
    return dict(out)


def headways(
    by_series: Mapping[SeriesKey, list[Passing]],
    service_date: str,
    lineage: Lineage,
    schedule: Schedule,
    uncovered: Uncovered,
) -> list[Headway]:
    """The headways of ``service_date``'s followers in every series."""
    out: list[Headway] = []
    for (stop, pattern, amb, _family), ps in sorted(by_series.items()):
        info = schedule.info[pattern]
        direction = schedule.direction(pattern, stop)
        if direction is None:
            continue
        leader: Passing | None = None
        for f in ps:
            if f.service_date == service_date:
                hw = headway_bound(
                    None if leader is None else leader.bound,
                    f.bound,
                    [f.source] if leader is None else [f.source, leader.source],
                    uncovered,
                )
                out.append(
                    Headway(
                        service_date=service_date,
                        leader_service_date=None
                        if leader is None
                        else leader.service_date,
                        leader_unknown=leader is None,
                        lineage=lineage,
                        source=f.source,
                        stop_id=stop,
                        route_id=info.route_id,
                        direction=direction,
                        scope="pattern",
                        pattern_id=pattern,
                        evidence="service",
                        leader_run_id=None if leader is None else leader.run_id,
                        follower_run_id=f.run_id,
                        leader_pattern_attribution=None
                        if leader is None
                        else leader.attribution,
                        follower_pattern_attribution=f.attribution,
                        leader_seq=None if leader is None else leader.seq,
                        follower_seq=f.seq,
                        ambiguity_set=amb,
                        leader_passing=None if leader is None else leader.bound,
                        follower_passing=f.bound,
                        leader_service_evidence=None
                        if leader is None
                        else leader.evidence,
                        follower_service_evidence=f.evidence,
                        basis=EVIDENCE_BASIS[f.evidence],
                        headway=hw,
                        spans_no_service=leader is not None
                        and schedule.spans_no_service(
                            pattern, stop, leader.order, f.order
                        ),
                    )
                )
            leader = f
    return out


def open_states(
    by_series: Mapping[SeriesKey, list[Passing]],
    as_of: int,
    since_start: int,
    lineage: Lineage,
    schedule: Schedule,
    uncovered: Uncovered,
) -> list[OpenState]:
    """The pattern-scope service clocks in force at ``as_of`` (§4).
    ``since_start``: the start of the input, the earliest ``since``."""
    out: list[OpenState] = []
    for pattern, stop in schedule.scopes:
        if not schedule.clocked(pattern, stop):
            continue
        spell = schedule.in_force(pattern, stop, as_of)
        info = schedule.info[pattern]
        direction = schedule.direction(pattern, stop)
        if spell is None or info.feed is None or direction is None:
            continue
        feed = info.feed
        family = FEED_FAMILY[feed]
        for amb in AMBIGUITY_SETS:
            last: Passing | None = None
            for p in by_series.get((stop, pattern, amb, family), ()):
                if p.bound.by > as_of:
                    continue
                if spell.closure_before is not None and p.order < spell.closure_before:
                    continue
                if last is None or p.key > last.key:
                    last = p
            if last is None:
                since = max(spell.first, since_start)
                anchor, seen, hi = since, since, None
            else:
                since = last.bound.by
                anchor = (
                    last.bound.after if last.bound.after is not None else last.bound.by
                )
                seen, hi = (
                    last.bound.by,
                    None if last.bound.after is None else as_of - last.bound.after - 1,
                )
            until = uncovered.last_uncovered_end(feed, anchor, as_of)
            lo = max(0, as_of - max(seen, until if until is not None else seen))
            out.append(
                OpenState(
                    as_of=as_of,
                    lineage=lineage,
                    source=feed,
                    kind="scheduled_no_observation" if last is None else "open_headway",
                    run_id=None,
                    last_event_seq=None,
                    pattern_attribution=None,
                    compatible_pattern_ids=[],
                    last_event=None if last is None else last.bound,
                    last_event_evidence=None if last is None else last.evidence,
                    since=since,
                    uncovered_until=until,
                    stop_id=stop,
                    route_id=info.route_id,
                    direction=direction,
                    scope="pattern",
                    pattern_id=pattern,
                    evidence="service",
                    ambiguity_set=amb,
                    current_gap=GapInterval(lo=lo, hi=hi),
                    eventual=DurationBound(
                        lo=lo,
                        hi=None,
                        censoring="right",
                        reported=None,
                        uncovered_s=None,
                    ),
                    flags=["uncovered_since"] if until is not None else [],
                )
            )
    return out


# --- the build ------------------------------------------------------------------------


def _day(service_date: str, k: int) -> str:
    return (date.fromisoformat(service_date) + timedelta(days=k)).isoformat()


def checkpoint_as_of(service_date: str) -> int:
    """The instant of day D's open_state file: D + 1's build-window start
    (D 22:00 local), the latest by which D − 1's and D's files hold every
    passing."""
    return service_day_window(_day(service_date, 1), TZ)[0]


def quantiles(
    values: Sequence[int], ps: Sequence[int] = (10, 50, 90, 99)
) -> dict[str, int] | None:
    """Nearest-rank percentiles."""
    if not values:
        return None
    xs = sorted(values)
    n = len(xs)
    out = {"n": n}
    for p in ps:
        out[f"p{p}"] = xs[min(n - 1, int(p / 100 * n))]
    return out


@dataclass
class HeadwayReport:
    """What a build read and made."""

    lineage: Lineage
    service_date: str
    key: str
    open_state_key: str
    window: tuple[int, int]
    as_of: int
    builder_version: int = HEADWAY_VERSION
    passing_tally: dict[str, int] = field(default_factory=dict[str, int])
    headways: dict[str, int] = field(default_factory=dict[str, int])
    """Per "family/ambiguity_set"."""
    known_bounds: dict[str, int] = field(default_factory=dict[str, int])
    """Headways with both ends bounded (censoring none), per family/set."""
    bound_width: dict[str, dict[str, int] | None] = field(
        default_factory=dict[str, dict[str, int] | None]
    )
    """hi − lo of known-bound headways, per family/set."""
    leader_unknown: int = 0
    spans_no_service: int = 0
    uncovered: int = 0
    """Headways with uncovered_s > 0 (they span an uncovered stretch)."""
    open_states: dict[str, int] = field(default_factory=dict[str, int])
    """Per kind/ambiguity_set, and uncovered_since."""
    inputs_left_out: list[InputProblem] = field(default_factory=list[InputProblem])
    """Inputs missing under ``partial``."""
    records: int = 0
    open_state_records: int = 0
    outcome: WriteOutcome | None = None
    open_state_outcome: WriteOutcome | None = None
    missing_inputs: list[InputProblem] = field(default_factory=list[InputProblem])
    inconsistent_inputs: list[InputProblem] = field(default_factory=list[InputProblem])
    conflicts: list[InputProblem] = field(default_factory=list[InputProblem])

    @property
    def failed(self) -> bool:
        return bool(self.missing_inputs or self.inconsistent_inputs or self.conflicts)


def _tally(
    report: HeadwayReport, hws: Sequence[Headway], states: Sequence[OpenState]
) -> None:
    count: Counter[str] = Counter()
    known: Counter[str] = Counter()
    widths: dict[str, list[int]] = defaultdict(list)
    for h in hws:
        k = f"{FEED_FAMILY[h.source]}/{h.ambiguity_set}"
        count[k] += 1
        report.leader_unknown += h.leader_unknown
        report.spans_no_service += h.spans_no_service
        report.uncovered += (h.headway.uncovered_s or 0) > 0
        if h.headway.hi is not None:
            known[k] += 1
            widths[k].append(h.headway.hi - h.headway.lo)
    report.headways = dict(sorted(count.items()))
    report.known_bounds = dict(sorted(known.items()))
    report.bound_width = {k: quantiles(v) for k, v in sorted(widths.items())}
    kinds: Counter[str] = Counter()
    for s in states:
        kinds[f"{s.kind}/{s.ambiguity_set}"] += 1
        kinds["uncovered_since"] += "uncovered_since" in s.flags
    report.open_states = dict(sorted(kinds.items()))


Read = dict[str, tuple[str, int]]


def _read_file[M: (StopEvent, TripMatch, CoverageInterval)](
    storage: Storage, key: str, model: type[M], read: Read
) -> list[M] | None:
    if key not in storage.list(key):
        return None
    data = storage.get(key)
    records, meta = read_records(data, model)
    read[key] = (hashlib.sha256(data).hexdigest(), meta.provenance.built_at)
    return records


def build_headways(
    storage: Storage,
    out: Storage,
    indexes: Indexes | Callable[[str], MatchIndex | None],
    service_date: str,
    lineage: Lineage,
    code_sha: str,
    code_dirty: bool | None,
    *,
    overwrite: bool = False,
    partial: bool = False,
) -> HeadwayReport:
    """Build the ``lineage`` Headway and OpenState files of ``service_date``
    from the stored StopEvent and TripMatch files of D − 1, D and D + 1 and
    the coverage files of the window's UTC days. Nothing is written when an
    input is missing (unless ``partial``; D's own files are always needed)
    or inconsistent, or when a stored file conflicts."""
    window = service_day_window(service_date, TZ)
    as_of = checkpoint_as_of(service_date)
    key = ServiceDayKey(lineage, "headway", service_date).key
    os_key = ServiceDayKey(lineage, "open_state", service_date).key
    report = HeadwayReport(lineage, service_date, key, os_key, window, as_of)
    read: Read = {}

    def need(k: str, always: bool = False) -> None:
        problem = InputProblem(k, "not in the events store")
        if partial and not always:
            report.inputs_left_out.append(problem)
        else:
            report.missing_inputs.append(problem)

    events: list[StopEvent] = []
    matches: dict[str, TripMatch] = {}
    for day in (_day(service_date, -1), service_date, _day(service_date, 1)):
        ev_key = ServiceDayKey(lineage, "stop_event", day).key
        tm_key = ServiceDayKey(lineage, "trip_match", day).key
        got = _read_file(storage, ev_key, StopEvent, read)
        tms = _read_file(storage, tm_key, TripMatch, read)
        # D's own files are always needed. D − 1's give the early leaders;
        # D + 1's the trains that pass a stop ahead of D's late ones.
        for k, v in ((ev_key, got), (tm_key, tms)):
            if v is None:
                need(k, always=day == service_date)
        if got is not None and tms is not None:
            events += got
            matches.update({m.run_id: m for m in tms})
    coverage: list[CoverageInterval] = []
    d0 = window[0] - window[0] % _DAY
    while d0 < window[1]:
        cov_key = UtcDayKey(lineage, "coverage", utc_day(d0)).key
        got_cov = _read_file(storage, cov_key, CoverageInterval, read)
        if got_cov is None:
            need(cov_key)
        else:
            coverage += got_cov
        d0 += _DAY
    ixs: list[MatchIndex] = []
    for k in (-1, 0, 1):
        ix = indexes(_day(service_date, k))
        if ix is not None:
            ixs.append(ix)
        elif k == 0:
            report.missing_inputs.append(
                InputProblem(f"match index {service_date}", "no build")
            )
        else:
            report.inputs_left_out.append(
                InputProblem(
                    f"match index {_day(service_date, k)}",
                    "no build: its scheduled passings are left out",
                )
            )
    if report.failed:
        return report
    if isinstance(indexes, Indexes):
        read.update(indexes.used)
    schedule = Schedule(ixs)
    uncovered = Uncovered(coverage)
    tally = PassingTally()
    ps = passings(events, matches, window[0], tally, window[1])
    report.passing_tally = dict(vars(tally))
    by_series = series(ps, schedule)
    hws = headways(by_series, service_date, lineage, schedule, uncovered)
    states = open_states(by_series, as_of, window[0], lineage, schedule, uncovered)
    _tally(report, hws, states)
    report.records, report.open_state_records = len(hws), len(states)
    resolutions: list[tuple[str, bytes]] = []
    for file_key, records in ((key, hws), (os_key, states)):
        if not records:
            continue
        metadata = event_file_metadata(
            file_key, HEADWAY_VERSION, len(records), read, code_sha, code_dirty
        )
        stored = out.get(file_key) if file_key in out.list(file_key) else None
        try:
            resolution = resolve_write(stored, records, metadata, overwrite)
        except EventFileError as err:
            report.inconsistent_inputs.append(InputProblem(file_key, str(err)))
            continue
        if file_key == key:
            report.outcome = resolution.outcome
        else:
            report.open_state_outcome = resolution.outcome
        if resolution.problem is not None:
            report.conflicts.append(InputProblem(file_key, resolution.problem))
        if resolution.data is not None:
            resolutions.append((file_key, resolution.data))
    if not report.failed:  # the two files are written together or not at all
        for file_key, data in resolutions:
            out.put(file_key, data)
    return report
