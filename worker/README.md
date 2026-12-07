# Momentarily publisher (Cloudflare Worker)

The live publish path: a TypeScript Worker that fetches MTA GTFS-RT feeds on a
Cron Trigger, runs the HMM derivation, and writes the snapshot to R2.
[`src/momentarily/`](../src/momentarily/) is the offline reference implementation
of the same derivation logic.

## R2 object layout

The Worker's only state store is one R2 bucket. Keys fall under four prefixes.
Only `v1/` is served publicly — the Worker is the auth boundary and the R2
custom domain must NOT be bound directly to the bucket, so `state/`,
`archive/` and `model/` stay private ([`src/index.ts`](src/index.ts), `PUBLIC_PREFIX`).

The cron fires every minute ([`wrangler.toml`](wrangler.toml)); the full
derivation pipeline runs only when the minute is a 5-minute boundary, while the
1-minute trace, platform-wait, and headway carries run every fire. "Cadence"
below is the write rate, not the object count — the dated `archive/` and `v1/`
streams accumulate one object per write. `<run>` in a key is the writing run's
tick id, `<scheduled_at>-<started_at_ms>`: private `archive/` objects are named
by it, public grading-stream objects only in a collision fallback (below).

### `v1/` — public

| Key | Producer | Cadence |
| --- | --- | --- |
| `v1/snapshot.json` | [`snapshot.ts`](src/snapshot.ts) `publishSnapshot` | every 5-min tick |
| `v1/trains.json` | [`live.ts`](src/live.ts) → [`snapshot.ts`](src/snapshot.ts) `publishTrains` | every 15 s (live publisher alarm) |
| `v1/arrivals.json` | [`live.ts`](src/live.ts) → [`snapshot.ts`](src/snapshot.ts) `publishArrivals` | every 15 s (live publisher alarm) |
| `v1/predictions/<date>/<observed_at>.jsonl` | [`grading.ts`](src/grading.ts) `writePredictions` | every 5-min tick (skipped when no records) |
| `v1/regime_transitions/<date>/<observed_at>.jsonl` | [`grading.ts`](src/grading.ts) `writeTransitions` | every 5-min tick (only on a regime change) |
| `v1/movement_transitions/<date>/<ts>-<scope>.jsonl` | [`grading.ts`](src/grading.ts) `writeMovementTransitions` | every 5-min tick at route scope (`ts` = `observed_at`), every minute at segment scope (`ts` = the scheduled minute); only on a movement-regime change |
| `v1/<stream>/index/<date>.json` | [`grading.ts`](src/grading.ts) `publishCreateOnce` | only on a day a grading-stream name was taken (see below) |
| `v1/entrances.json` | [`entrances_static.ts`](src/entrances_static.ts) `publishEntrances` | daily |
| `v1/route_shapes.json` | weekly Python trainer ([`publish_params.py`](../training/publish_params.py) `write_route_shapes`) | weekly (on GTFS timetable change) |
| `v1/route_shapes/<feed_version>.json` | weekly Python trainer (immutable per feed_version) | once per feed_version |

The three dated grading streams keep their documented names: a public client
can only fetch an exact key (the Worker lists nothing), so the name must be
computable from the record's `ts`. Each write is create-once
(`If-None-Match: *`). Normally one run writes each name — the alpha CAS winner
of the 5-minute boundary, or for segment scope the `segment_flow` CAS winner of
the minute (segment names are unique outright, since that minute only
increases). Two alpha winners of different boundaries can still start in the
same second (a run five minutes late beside the next boundary's on-time run).
The second then finds the name taken and writes
`<date>/<name stem>-<run>.jsonl` in the same folder (e.g.
`v1/predictions/<date>/<observed_at>-<run>.jsonl`,
`v1/movement_transitions/<date>/<ts>-route-<run>.jsonl`), and appends it, by
etag compare-and-swap, to that stream's day index
`v1/<stream>/index/<date>.json`:

```json
{"day": "<date>", "objects": [{"key": "<fallback key>", "documented_key": "<name it found taken>"}]}
```

**Finding every record of a day:** fetch the documented names, then
`v1/<stream>/index/<date>.json`; a 404 means no record of that day moved, and
otherwise each listed `key` is fetchable. The index sits outside the date
folder, so a date-prefix listing (the Python grader) reads only records.

For a disrupted/suspended route **with a known onset (`condition_entered_at`) and
a primary alert type**, `v1/snapshot.json` publishes the **causal
recovery-duration climatology** (`recovery_source: "climatology"`): how long
incidents like this one have lasted, conditioned on how long this one already
has, read from `state/recovery_baseline.json` — not a fitted curve, so the
`PUBLISH_FITTED_RECOVERY` gate does not apply to it (it is the yardstick fitted
curves must beat). When the disruption has outlived its population the estimate
is withheld (`recovery_indeterminate`, `recovery_minutes` null) rather than
extrapolated. Where no climatology cell describes the route, curve-fitted
recovery is subject to the `PUBLISH_FITTED_RECOVERY` gate — withheld while it is
closed (today: nulled, with `recovery_withheld: "pending_validation"`), and
republished only if a fitted arm graduates — while the deterministic schedule
countdowns always publish; `v1/predictions` keeps the full fitted numbers for
grading. The gate is the `PUBLISH_FITTED_RECOVERY` constant in
[`snapshot.ts`](src/snapshot.ts); the climatology arm lives in
[`recovery.ts`](src/recovery.ts).

`route_status.condition` is the **severity-graded alert read** (the same
`derive_graded_mta_state` rule the review grades as truth, ported to
[`mapping.ts`](src/mapping.ts) and parity-pinned): `disrupted`/`suspended` only
for a severe-tier alert, `not_scheduled` for a planned no-service alert,
`"alerts"`/`"schedule"`/`"unknown"`, and `condition_entered_at` is the alert
regime's onset. The movement HMM and vehicle-movement classifiers no longer
decide it — they feed the `recovery` block (`route_status[].recovery`), `v1/predictions`, and the
descriptive `station_flow`/`segment_flow` surfaces only.

`deriveArrivals` ([`arrivals.ts`](src/arrivals.ts)) folds the decoded trip-update
stop times into a per-stop `arrivals` surface, and `buildArrivals`/`publishArrivals`
([`snapshot.ts`](src/snapshot.ts), beside `buildTrains`/`publishTrains`) wrap and
write it. Both `v1/arrivals.json` and `v1/trains.json` are published every 15 s
by the live publisher ([`live.ts`](src/live.ts)): one SQLite-backed Durable
Object, `LiveClock`, whose alarm re-arms itself on a 15 s grid, fetches each
GTFS-RT feed once per tick and builds both objects from one decode. A tick holds
a lease in the object, so a slow tick is never overlapped and one that outlives
its lease writes nothing more (a lease left by a tick that died in a restart
does not hold up the next wake); each write is an etag CAS that never replaces a
stored `observed_at` at or after its own. The minute cron re-arms a missing or
stale alarm. With the live publisher on, the minute run publishes neither
object; it still archives the per-minute arrivals sample (`archive/arrivals/`)
from its own decode. Which of the two writes them is the shared marker
`state/live_writer.json` (see "Turning the live publisher off"), and each object
names it: `writer` (`live_clock` or `minute_run`) and `writer_epoch`. Both
objects are self-describing: their own `observed_at`, `provenance`, and
`fresh_feeds`/`expected_feeds` per-feed liveness; each arrivals row is an
absolute `eta_epoch` a consumer recomputes against. Both carry
`Cache-Control: public, max-age=5`. The Worker serves every public read from R2
with no edge cache, so `s-maxage` has no effect anywhere. `buildSnapshot` can
still attach the arrivals surface inline when passed, but the cron leaves it off
`v1/snapshot.json`.

`stations` now carries `lat`/`lon` (nullable, from NYS Open Data 39hk-dx4f
`gtfs_latitude`/`gtfs_longitude`).

`v1/prov/v<trained_at>.json` also lives under the public prefix but is written by
the weekly Python trainer, not the Worker; the Worker only derives its public URL
([`params.ts`](src/params.ts) `publicProvUrl`).

`v1/entrances.json` is a standalone daily object with every subway entrance/exit
from NYS Open Data i9wp-a4ja, keyed by `gtfs_stop_id` in `entrances` (direct
match, ~97% of stations) and by `complex_id` in `complex_entrances` (shared
entrances in large complexes whose compound stop id doesn't match a single
station). A consumer joins `complex_entrances` via `Station.station_complex_id`.
The `coverage` block reports both direct and effective station coverage so a
consumer can see completeness without computing the join.

### `state/` — private, read-modify-write carry

Each is read at the start of a tick, mutated, and written back. `last_seen.json`,
`alpha.json`, and `headway.json` use a compare-and-swap conditional put
([`r2.ts`](src/r2.ts) `conditionalPut`) so an overlapping or retried cron cannot
clobber a concurrent writer; the rest are single-writer-per-tick plain puts.

| Key | Producer | Cadence |
| --- | --- | --- |
| `state/last_seen.json` | [`state.ts`](src/state.ts) `writeLastSeen` | every 5-min tick |
| `state/alpha.json` | [`alpha.ts`](src/alpha.ts) `writeAlphaState` | every 5-min tick |
| `state/vehicle_stops.json` | [`state.ts`](src/state.ts) `writeVehicleStops` | every 5-min tick |
| `state/movement_state.json` | [`state.ts`](src/state.ts) `writeMovementState` | every 5-min tick |
| `state/movement_metric.json` | [`state.ts`](src/state.ts) `writeMovementMetric` | every 5-min tick |
| `state/service_metric.json` | [`state.ts`](src/state.ts) `writeServiceMetric` | every 5-min tick |
| `state/segment_flow.json` | [`state.ts`](src/state.ts) `writeSegmentFlow` | every 5-min tick |
| `state/station_flow.json` | [`state.ts`](src/state.ts) `writeStationFlow` | every 5-min tick |
| `state/station_wait.json` | [`state.ts`](src/state.ts) `writeStationWait` (folded by [`crowding.ts`](src/crowding.ts)) | every minute |
| `state/headway.json` | [`state.ts`](src/state.ts) `writeHeadway` (folded by [`headway.ts`](src/headway.ts)) | every minute |
| `state/stations.json` | [`stations_static.ts`](src/stations_static.ts) `writeStationsCache` | daily |
| `state/live_writer.json` | [`writer.ts`](src/writer.ts) `takeWriter` (the cron's control step; etag CAS) | only when `LIVE_PUBLISHER` changes |

The remaining `state/` objects — `params.json` and `params/v<trained_at>.json`,
`prov/v<trained_at>.json`, `segment_params.json`, `segment_dwell.json`,
`scheduled_headway.json`, `service_baseline.json`, `ridership_baseline.json`,
`service_weight_baseline.json` — are written by the weekly trainer and only
read by the Worker.

### `archive/` — private, append-only corpus

The held-out record the offline HMM validation is graded against
([`archive.ts`](src/archive.ts)). Dated by UTC day. Alert versions, E&E hours
and trace minutes are keyed so an overlapping/retried run lands on the same
object; an object a run writes once is keyed by the run, `<run>` =
`<scheduled_at>-<started_at_ms>` (its tick id), so two runs never share one.
All are create-once except E&E. Objects written before per-run keys are named
`<observed_at>`; readers accept both.

| Key | Producer | Cadence |
| --- | --- | --- |
| `archive/alerts/<date>/<updated_at>-<alert_id>.json` | [`archive.ts`](src/archive.ts) `archiveNewAlerts` | every 5-min tick, one object per new `(alert_id, updated_at)` version |
| `archive/alerts_liveness/<date>/<run>.json` | [`archive.ts`](src/archive.ts) `archiveAlertsLiveness` | every 5-min tick |
| `archive/ene/<date>/HH0000-<source>.json` | [`archive.ts`](src/archive.ts) `archiveEneSnapshot` | hourly |
| `archive/trip_updates/<date>/<run>.json` | [`archive.ts`](src/archive.ts) `archiveTripUpdateMetric` | every 5-min tick |
| `archive/vehicles/<date>/<run>.json` | [`archive.ts`](src/archive.ts) `archiveVehicleMetric` | every 5-min tick |
| `archive/movement_census/<date>/<run>.json` | [`grading.ts`](src/grading.ts) `writeMovementCensus` | every 5-min tick |
| `archive/health/<date>/<run>.json` | [`archive.ts`](src/archive.ts) `archiveHealth` | every minute |
| `archive/arrivals/<date>/<run>.json.gz` | [`archive.ts`](src/archive.ts) `archiveArrivalsSample` | every minute, gzipped, first 4 upcoming trains per stop — grades the feed's own countdown ETAs against realized arrivals |
| `archive/trace/<date>/<scheduled_at>.json` | [`archive.ts`](src/archive.ts) `archiveTraceRows` | every minute |

### `model/observations/s1/` — private, raw observations

Written by the recorder ([`recorder.ts`](src/recorder.ts)) beside the pipeline
above, which it does not change: the untouched bytes of every upstream fetch
and one `CollectorTick` per invocation. Contracts, layout and retention are in
[`docs/model-observations.md`](../docs/model-observations.md) §3–4. Keys
carry `started_at_ms`, so overlapping invocations for one cron minute write
separate objects.

| Key | Producer | Cadence |
| --- | --- | --- |
| `ticks/<date>/<HH>/<scheduled_at>-<started_at_ms>.json` | `Recorder.finish` (in a `finally`) | every invocation |
| `raw/gtfsrt/<date>/<HH>/<scheduled_at>-<started_at_ms>.bin` | `Recorder.storeBundle`, before any decode | every invocation: a gzip `TickBundleIndex` member, then one gzip member per GTFS-RT body |
| `raw/blob/<date>/<sha256>.json.gz` | `Recorder` per JSON fetch | when the digest is new that UTC day: alerts (polled every minute), ENE, stations, entrances |

A failed bundle, blob or tick PUT is counted in that minute's `archive/health/`
record as `observations_bundle`, `observations_blob` or `observations_tick`.

## alert_type → status mapping

MTA's alerts feed uses an open-set string for `alert_type` (`Delays`,
`Service Change`, `Slow Speeds`, `Trains Rerouted`, `Planned – Multiple Changes`,
…). New values can appear without versioning, so the mapping is maintained by
hand and unknown values pass through as their own raw label rather than being
dropped or coerced.

Two axes come out of the mapping, both in [`src/mapping.ts`](src/mapping.ts):

- **`coarseStatus(alertType)`** — a short human label, chosen to preserve the
  entity vocabulary the `homeassistant-mta-subway` integration shipped before the
  Momentarily migration. First substring match wins, so the table is ordered
  most-specific first.
- **`categoryForLabel(label)`** — a stable token for the coarse label, the
  `category` axis on the snapshot. Derived from the label so there is one table to
  maintain, not two.

### Coarse status table

The live table matches by substring (first match wins):

| Substring                | Status         |
| ------------------------ | -------------- |
| `Planned -`              | `Planned Work` |
| `Suspend`                | `Suspended`    |
| `No Trains`              | `Suspended`    |
| `No Scheduled Service`   | `Suspended`    |
| `Severe Delays`          | `Delays`       |
| `Delays`                 | `Delays`       |
| `Reroute`                | `Service Change` |
| `Trains Rerouted`        | `Service Change` |
| `Stops Skipped`          | `Service Change` |
| `Express to Local`       | `Service Change` |
| `Local to Express`       | `Service Change` |
| `Service Change`         | `Service Change` |
| `Boarding Change`        | `Service Change` |
| `Slow Speeds`            | `Slow Speeds`  |
| `Station Notice`         | `Information`   |
| `Special Schedule`       | `Information`   |
| `Information`            | `Information`   |
| _no match_               | raw `alert_type` (passed through) |
| _null / empty_           | `Good Service` (`NO_ALERTS_FALLBACK`) |

### Label → category

| Coarse label   | Category             |
| -------------- | -------------------- |
| `Good Service` | `none`               |
| `Planned Work` | `planned_work`       |
| `Delays`       | `delays`             |
| `Service Change` | `service_change`   |
| `Suspended`    | `service_suspension` |
| `Slow Speeds`  | `slow_speeds`        |
| `Information`  | `information`        |
| _anything else_ | `other`             |

## Relationship to mapping.py

[`src/momentarily/mapping.py`](../src/momentarily/mapping.py) is the offline
reference. It matches `alert_type` by exact dict lookup (plus `Planned*` and
`No … Service` prefix rules); the Worker matches by substring and is the live,
more-complete table. They agree on every `alert_type` currently observed in
production. Known intentional divergences:

- `Slow Speeds` → `Delays` in Python (locked by `tests/test_mapping.py`) vs its
  own `Slow Speeds` label in the Worker, which has a dedicated `slow_speeds`
  category.
- Python carries railroad-only types (`Cancellations`, `Track Change`,
  `Weather`) and `Some Delays`, which the subway-only Worker does not need.

## Maintenance

Revisit this table on each publisher release. The unmapped-`alert_type` rate is
tracked by the offline drift job
([`training/drift.py`](../training/drift.py), via `is_known_alert_type`) over the
predictions stream the Worker writes — a rising rate is the signal that MTA added
a value that needs a row here. When that happens, add the mapping in both
`mapping.ts` and `mapping.py`, extend the table above, and ship a release.

## Turning the live publisher off

`wrangler.toml` migration `v2` created the `LiveClock` Durable Object class. A
Worker rollback cannot cross a Durable Object class lifecycle change, so once
it is deployed, `wrangler rollback` to a version before it is refused. If the
15 s publisher misbehaves, deploy forward with it switched off instead:

1. In `wrangler.toml`, set `LIVE_PUBLISHER = "off"` under `[vars]`. Leave the
   `LiveClock` binding and migration `v2` in place.
2. Deploy: `bun run deploy`.
3. Verify, within two minutes:
   - `curl -s https://feed.momentarily.nyc/v1/arrivals.json | jq '.observed_at, .writer'`
     shows `"minute_run"` and an `observed_at` that advances once a minute
     (not every 15 s); `v1/trains.json` names `"minute_run"` and advances on
     each 5-minute tick.
   - The newest `archive/health/` record says
     `"live_objects_writer": "minute_run"`, and its `live` block shows
     `ticks: 0` from the second record on.
   - `wrangler tail` shows `writer: live objects handed to minute_run` once,
     then `live: the minute run holds the writer marker; alarm deleted` at
     most once, and no `live: tick` lines after it.

To turn it back on, set `"on"` and deploy; the same checks should show
`live_clock` and `observed_at` advancing every 15 s.

**How the switch takes effect.** `LIVE_PUBLISHER` does not stop anything by
itself. Cloudflare defers a Durable Object's code update by up to 300 s after a
deploy, so an active `LiveClock` (and the watchdog `MinuteClock`, which can run
the minute body) may keep its old code and old `env` for that long. Wrangler
4.90.1, the version this repo pins, has no setting or flag for an immediate
Durable Object update. So the decision is a shared marker, `state/live_writer.json`
([`writer.ts`](src/writer.ts)), and only the cron changes it: a Cron Trigger
always runs the new code and `env`. Every minute the cron, before anything
else, compares `LIVE_PUBLISHER` with the marker. On a flip it hands the two
objects over (an etag CAS that bumps the marker's `epoch`) and rewrites both
objects for the new writer, then runs the minute and asks `LiveClock` to follow
the marker: re-arm its alarm (due at once) when it is the writer, delete it
when it is not. `LiveClock`, of any version, reads the marker before each wake
and stops when the minute run is named; the minute body, from the cron or the
watchdog, publishes only when it is named. Every publish checks the marker
again between a `head` and a put conditional on that head's etag, and the
handover rewrite moves the etag, so a publish that passed its check just
before a handover cannot land after it. After a flip either way, the new
writer takes over in the first cron minute after the deploy, and the old one
writes nothing once that minute's control step has run.
