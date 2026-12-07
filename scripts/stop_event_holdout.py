"""Stop-event checks against the old pipeline and slice 4 (docs/model-events.md
§3.5, §10 slice 5).

Reads StopEvent and TripMatch files that ``python -m momentarily.model.events
stop-events`` and ``trip-match`` wrote for the given service days, and
reports:

- **arrival containment** (§3.5) against ``archive/traversals`` of one UTC
  day: each old row (trip id, ``from_stop``, ``at`` = the old arrival there)
  is joined to the new arrival bounds of runs with that realtime trip id at
  that stop (nearest bound), and counted as inside ``(after, by]`` (a
  left-censored bound has no lower end), within 60 s of it, further, or with
  no new event at that (trip, stop). The ``at`` is the same
  ``vehicle_timestamp`` that layer 3 keeps as ``reported``, so this checks
  that the two pipelines pair the same rows, not the times;
- **pattern agreement**: every event's ``pattern_id``,
  ``pattern_attribution`` and ``service_date`` against its run's record in
  the written TripMatch file (the pattern only when attributed). The
  ``pattern_index`` check recomputes the builder's lookup in the match
  index, so it is a consistency check, not an independent one;
- **departures**: per feed, the "next"-family events with a known departure,
  and violations of ``departure.after >= arrival.after`` and
  ``departure.by >= arrival.by``. Equal ends (``same_second``) come from two
  fetches in one second, one showing the train stopped and the next past
  the stop (§3.2 tie rule); they are counted, not violations.

Usage (from the repo root):

    uv run python scripts/stop_event_holdout.py --events <events out dir> \\
        --network <layer-1 dir> --lineage legacy --service-date D-1 \\
        --service-date D [--traversals <archive/traversals dir> --day D] \\
        [--build-id ID]
"""

from __future__ import annotations

import argparse
import json
from bisect import bisect_left
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from momentarily.archive.traversals import decode_day
from momentarily.model.events.contracts import (
    FEED_FAMILY,
    EventBound,
    StopEvent,
    TripMatch,
)
from momentarily.model.events.files import read_records
from momentarily.model.events.keys import ServiceDayKey
from momentarily.model.events.match_build import Indexes

NEAR_S = 60


def _containment(
    events: list[StopEvent], trip_of: dict[str, str], traversals: Path, day: str
) -> dict[str, Any]:
    old, _ = decode_day((traversals / day / "traversals.json.gz").read_bytes())
    new: dict[tuple[str, str], list[tuple[float, int]]] = defaultdict(list)
    widened: set[tuple[str, str, int]] = set()
    for e in events:
        assert e.arrival is not None
        key = (trip_of[e.run_id], e.stop_id)
        lo = float("-inf") if e.arrival.after is None else e.arrival.after
        new[key].append((lo, e.arrival.by))
        if "reported_widened_after" in e.flags and e.arrival.reported is not None:
            widened.add((*key, e.arrival.reported))
    for v in new.values():
        v.sort(key=lambda b: b[1])
    trips = {t for t, _ in new}
    counts: Counter[str] = Counter()
    for t in old:
        bounds = new.get((t.trip_id, t.from_stop))
        if not bounds:
            counts[
                "no_event_trip_absent" if t.trip_id not in trips else "no_event_at_stop"
            ] += 1
            continue
        k = bisect_left([b for _, b in bounds], t.at)
        near = [bounds[i] for i in (k - 1, k) if 0 <= i < len(bounds)]

        def miss(b: tuple[float, int], at: int = t.at) -> float:
            lo, by = b
            return 0 if lo < at <= by else min(abs(at - lo), abs(at - by))

        d = min(miss(b) for b in near)
        counts["inside" if d == 0 else "within_60s" if d <= NEAR_S else "further"] += 1
        # Inside only because the reported time widened the bound (§3.2).
        counts["inside_by_widening"] += (
            d == 0 and (t.trip_id, t.from_stop, t.at) in widened
        )
    n = len(old)
    return {
        "day": day,
        "old_rows": n,
        "counts": dict(sorted(counts.items())),
        "share": {k: round(v / n, 4) for k, v in sorted(counts.items())},
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--events", type=Path, required=True)
    parser.add_argument("--network", type=Path, required=True)
    parser.add_argument("--lineage", choices=("raw", "legacy"), required=True)
    parser.add_argument("--service-date", action="append", required=True)
    parser.add_argument("--build-id")
    parser.add_argument("--traversals", type=Path)
    parser.add_argument("--day")
    args = parser.parse_args()
    indexes = Indexes(args.network, args.build_id)
    events: list[StopEvent] = []
    trip_of: dict[str, str] = {}
    pattern = Counter[str]()
    for d in args.service_date:
        root = args.events
        evs, _ = read_records(
            (root / ServiceDayKey(args.lineage, "stop_event", d).key).read_bytes(),
            StopEvent,
        )
        matches, _ = read_records(
            (root / ServiceDayKey(args.lineage, "trip_match", d).key).read_bytes(),
            TripMatch,
        )
        by_run = {m.run_id: m for m in matches}
        trip_of.update({m.run_id: m.realtime_trip_id for m in matches})
        ix = indexes(d)
        assert ix is not None
        for e in evs:
            m = by_run.get(e.run_id)
            if m is None:
                pattern["event_without_trip_match"] += 1
                continue
            attributed = m.pattern_attribution in ("scheduled_trip", "unique_fit")
            want_pattern = m.pattern_id if attributed else None
            want_index = (
                ix.stop_position(m.pattern_id, e.stop_id)
                if attributed and m.pattern_id is not None
                else None
            )
            pattern["events"] += 1
            pattern["attribution_differs"] += (
                e.pattern_attribution != m.pattern_attribution
            )
            pattern["pattern_id_differs"] += e.pattern_id != want_pattern
            pattern["pattern_index_differs"] += e.pattern_index != want_index
            pattern["service_date_differs"] += e.service_date != m.service_date
        events += evs
    known: dict[str, Counter[str]] = defaultdict(Counter)
    violations = Counter[str]()
    for e in events:
        if FEED_FAMILY[e.source] != "next":
            continue
        known[e.source]["events"] += 1
        dep, arr = e.departure, e.arrival
        assert arr is not None
        if isinstance(dep, EventBound):
            known[e.source]["departure_known"] += 1
            if arr.after is not None and (dep.after is None or dep.after < arr.after):
                violations["departure_after_below_arrival_after"] += 1
            if dep.by < arr.by:
                violations["departure_by_below_arrival_by"] += 1
            elif dep.by == arr.by:
                violations["same_second"] += 1
    report: dict[str, Any] = {
        "lineage": args.lineage,
        "service_dates": args.service_date,
        "events": len(events),
        "pattern_agreement": dict(sorted(pattern.items())),
        "departures": {
            f: {
                **dict(c),
                "share_known": round(c["departure_known"] / c["events"], 4),
            }
            for f, c in sorted(known.items())
        },
        "departure_violations": dict(violations),
    }
    if args.traversals is not None and args.day is not None:
        report["containment"] = _containment(events, trip_of, args.traversals, args.day)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
