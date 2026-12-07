# Momentarily

> "We are being held momentarily by the train's dispatcher."

A normalized snapshot of NYC MTA service status, alerts, and elevator/escalator state — published every few minutes to a public URL for downstream consumers.

The [homeassistant-mta-subway](https://github.com/iicky/homeassistant-mta-subway) integration is the canonical consumer; the snapshot URL is public so anyone (other HA users, custom dashboards, transit hackers) can use it.

**Not affiliated with or endorsed by the MTA.** Built from the official MTA developer gateway at `api-endpoint.mta.info` per the MTA developer agreement. The data may not be real time and is not guaranteed to be accurate, complete or timely — see [Data notice](#data-notice).

## Snapshot URL

```
https://feed.momentarily.nyc/v1/snapshot.json
```

Path-versioned. Breaking schema changes will publish to `/v2/`, `/v3/`, etc.

## Data notice

Every published object (`snapshot.json`, `trains.json`, `arrivals.json`,
`entrances.json` and `route_shapes.json`) carries a top-level **`disclaimer`**
string, as the [MTA data feed terms](https://www.mta.info/developers/terms-and-conditions)
require. The text is the same in every object:

> Momentarily obtains this data from MTA servers and redistributes it from its own servers. It may not be real time: it can lag the MTA's live data by more than a minute. It is not guaranteed to be accurate, complete or timely. Momentarily is not affiliated with or endorsed by the MTA.

The lag is real on every feed: the snapshot is built every five minutes, and
the 15-second trains and arrivals can fall behind when a run is late or an MTA
feed stalls. The field is additive within `v1`: `attribution` is unchanged.
If you show this data to people, show them this notice too.

## Trains URL

Aggregated train positions, for map overlays — published separately
from the snapshot so lightweight consumers never pay for it:

```
https://feed.momentarily.nyc/v1/trains.json
```

At ~700 concurrent trips this would add tens of kilobytes to every snapshot
fetch, and the canonical snapshot consumer (homeassistant-mta-subway) never
reads it. `positions` is one entry per (route, direction, stop, stopped)
tuple actually observed; `fresh_feeds`/`expected_feeds` say whether that set
is complete — a NYCT line-group feed can fail independently of the others,
and a consumer needs to tell "zero trains on that line" from "that line's
feed didn't decode this tick" apart. When every feed fails, the object is
left un-rewritten rather than published as a false empty read.

Republished every 15 s, from the same fetch as the arrivals below, with
`Cache-Control: public, max-age=5`. Both objects end with `writer` and
`writer_epoch`: which publisher wrote them (`live_clock`, the 15 s publisher,
or `minute_run`, the fallback that publishes arrivals every minute and trains
every five) and its handover count.

## Arrivals URL

Per-stop upcoming-train countdowns, keyed by GTFS stop id incl. direction
suffix (e.g. `Q05S`) — published separately from the snapshot and on a faster
clock, because a countdown up to five minutes stale is not a countdown:

```
https://feed.momentarily.nyc/v1/arrivals.json
```

Written every 15 s (the snapshot is every five minutes), with
`Cache-Control: public, max-age=5`, so a browser holds it 5 s at most. There is
no edge cache in front of the feed: the Worker serves every read from R2, so
`max-age` is the only cache that applies. Each row carries an absolute
`eta_epoch`, and a consumer recomputes
`seconds_away` against its own clock rather than trusting the publish-time
value. `fresh_feeds`/`expected_feeds` say whether the read is complete — a NYCT
line-group feed can fail or fail to decode independently of the others, so
`fresh_feeds` shorter than `expected_feeds` means the arrivals are a PARTIAL
read and must be treated as such. When every feed fails, the object is left
un-rewritten rather than published as a false "no trains due" read.
## Entrances URL

Every subway entrance and exit, refreshed daily from NYS Open Data i9wp-a4ja:

```
https://feed.momentarily.nyc/v1/entrances.json
```

`entrances` maps each `gtfs_stop_id` to its entrance list (~97% of stations).
`complex_entrances` maps by `complex_id` for shared entrances in large
complexes (Times Sq, W 4 St, Queensboro Plaza) whose compound stop id doesn't
match a single station — a consumer joins these via `Station.station_complex_id`.
The `coverage` block reports both `station_coverage` (direct only) and
`station_coverage_effective` (including the complex fallback) so a consumer can
see completeness without computing the join.
## Route shapes URL

Per-(route, direction) geographic polylines from GTFS static `shapes.txt`,
simplified with Ramer-Douglas-Peucker at 0.0001° (~8–11 m at NYC latitude).
Published by the weekly trainer, not the Worker:

```
https://feed.momentarily.nyc/v1/route_shapes.json
```

52 (route, direction) keys, ~70 KB. Keyed as `route|direction` (same
convention as `segment_flow` / `route_stops`). Each entry is a `[lat, lon]`
coordinate array. The envelope carries its own `provenance`, `tolerance_degrees`,
and `feed_version` so a consumer can trace the GTFS timetable and the
simplification parameters. Versioned copies live at
`v1/route_shapes/<feed_version>.json`.

## What's in the snapshot

- **`alerts`** — every currently-active GTFS-RT alert, with route/stop/direction filtering metadata. The atomic unit; everything else is derived from these.
- **`observations`** — raw measurements, peer to `alerts`. Populated with the observed subway headway per (route, direction): the seconds between the last two trains to serve that pair's canonical reference stop, measured off the GTFS-RT vehicle feed. Each entry carries the `stop_id` it was measured at and the `direction`. A measurement, not an inference — no baseline, no model, no grade. Absent for a pair that hasn't seen two trains, whose reading is stale, or whose interval spanned a feed gap; empty on a cold start or a vehicle-feed outage, never a fabricated zero. Travel times, ETAs and tolls are still unwired.
- **`routes`** — static per-route metadata (id, color, name)
- **`route_status`** — per-route derived view: active alerts, severity, primary alert_type, per-direction breakdown, the **severity-graded alert `condition`** (with `condition_source` and `condition_entered_at`), the recovery block (`route_status[].recovery`), and the trip-updates supply axis (`service_condition`, `service_ratio`, `service_percentile`). For a disrupted/suspended route **with a known onset and primary alert type** the published `recovery_minutes` is the **causal duration climatology** (`recovery_source: "climatology"`, with `recovery_baseline_n`/`recovery_baseline_level`); otherwise curve-fitted recovery stays withheld (`recovery_minutes` null, `recovery_withheld: "pending_validation"`, on `station_flow`/`segment_flow` too) and the deterministic schedule countdowns (`recovery_source: "schedule"`) are published. See **Recovery** below.
- **`stations`**, **`station_status`** — per-station metadata + derived view (alerts affecting the stop, ADA status, equipment outage counts)
- **`station_flow`** — per-station movement verdicts derived from the vehicle feed, one tick (~5 min) lagged
- **`segment_flow`** — per-segment movement verdicts, one tick (~5 min) lagged, keyed by the `route|direction|from_stop` cell id. Carries every judged cell, normal and disrupted alike, so a key absent from it was never judged this tick — never a healthy read by omission.
- **`platform_crowding`** — estimated riders waiting on each directional platform: the platform's share of its complex's usual entry rate for the hour, times how long since a train cleared it. An estimate on a stated assumption (see the surface's `method`), not a head count.
- **`arrivals`** — per-stop upcoming trains keyed by GTFS stop id incl. direction suffix (e.g. `Q05S`), each entry giving `route`, `eta_epoch`, `seconds_away` and `trip_id`, soonest first. Derived from the trip-update feeds with `freshness.trip_updates` dating the last decode. Optional/additive and not yet emitted by the cron — absent from today's published snapshot.
- **`equipment`** — elevator/escalator outage state
- **`system`** — top-of-dashboard rollup; one human-readable `overall_label`. `most_degraded_line` ranks lines reading disrupted/suspended by condition tier — suspended, then Severe Delays, then a plain delay alert — and only then by MTA alert `sort_order`. `by_mode.subway.severity_max` is the raw highest MTA `sort_order` among those lines; MTA sort order is a display order, not a severity scale (a Reroute, 32, sorts above Severe Delays, 30), so read the tier ranking from `most_degraded_line`, not from this number.
- **`compat`** — legacy surfaces derived from the canonical types above. `compat.subwaynow_routes` matches homeassistant-mta-subway's pre-Momentarily `Route` shape, so existing HA installs swap `API_URL` and read it with zero code changes.

Every snapshot also carries its envelope: **`generated_at`** (epoch seconds the snapshot was built), **`schema_version`** (the contract's path version, `1`), **`attribution`** (the MTA credit string), **`disclaimer`** (the MTA data notice, see [Data notice](#data-notice)), **`supported_modes`** (the transit modes this instance publishes), **`freshness`** (when each upstream source was last successfully fetched), and **`provenance`** (the git `code_sha`, `dirty` flag, and producer that built it — see the provenance discussion below).

Full schema in [`src/momentarily/schema.py`](src/momentarily/schema.py).

**What `condition` means now.** As of 2026-09-14, `route_status.condition` is the
**alert read**: an active non-planned suspension reads *suspended*; Severe
Delays or a plain delay alert (Delays, Some Delays, Slow Speeds) reads
*disrupted*; a planned "No Scheduled Service" alert reads *not_scheduled*; and
everything else — reroutes, skipped stops, express-to-local, planned work,
advisories such as "Expect Delays" — reads *normal*. Until the plain delay types
were added it was severe-only, the same truth the regime grading still uses; the
weekly review grades the published condition against its own rule, versioned as
`published_rule` on each `v1/predictions` row. It is *unknown* only
when the alert feed itself is stale or unparsed. `condition_source` is `"alerts"`
(or `"schedule"`/`"unknown"`), and `condition_entered_at` is the alert regime's
onset. The recovery climatology is only served while a Severe Delays or
suspension alert is active, timed from that severe onset: it is fitted on severe
incidents and has no population for ordinary delays. The train-movement HMM and
the vehicle-movement classifiers were retired
from this field after three vehicle-position primitives and the alert-shadow HMM
each graded as carrying no disruption signal against the independent supply
truth; they keep running into `v1/predictions` so they can still be graded, and
the movement surfaces (`station_flow`, `segment_flow`) stay as descriptive reads.
The independent supply axis (`service_condition`) is unchanged.
### Recovery

`recovery_minutes` (with its `recovery_minutes_low`/`recovery_minutes_high` band) is **how long disruptions like this one have actually lasted, conditioned on how long this one already has** — not a model: no curve, no fit, just the empirical distribution of past durations. Each fit, the trainer keys every uncensored severe-truth incident by `(route, alert_type)` (pooling to the alert type, then system-wide, when a cell is thin). It is served only for a route whose **severe-only** condition (an active Severe Delays or suspension alert, not a plain delay) is disrupted/suspended with a **known severe onset and the primary alert type at that onset**, and the elapsed time runs from that severe onset, not from the badge's `condition_entered_at`; the Worker then keeps the realized durations longer than the elapsed time and publishes the median and IQR of what remains (`recovery_source: "climatology"`, with `recovery_baseline_n`/`recovery_baseline_level` beside it). Otherwise recovery stays null, and a disruption that has outlived its population is withheld (`recovery_indeterminate`) rather than extrapolated. Every fitted recovery curve has lost to this climatology (negative causal skill), so it is published straight and is the **bar every fitted estimate must beat** — the fitted arms keep being graded against it in the shadow log, and until one wins the honest empirical number is what ships.

## Method

**Condition** is the read of the MTA alert feed: a non-planned suspension reads *suspended*, Severe Delays or a plain delay alert reads *disrupted*, a planned No Scheduled Service alert reads *not_scheduled*, and everything else (reroutes, skipped stops, planned work) reads *normal*. **Measured surfaces** — `station_flow`, `segment_flow`, `observations` (the observed headway at each route/direction's reference stop), and `platform_crowding` — derive from the vehicle-position feed and describe what trains are doing, independent of the condition call. **Recovery** is the empirical causal climatology: how long past disruptions of the same type on the same route actually lasted, conditioned on how long the current one has already run. Every fitted curve has lost to this number, so the climatology ships directly and is the bar any fitted estimate must beat. Grading is **event-based** — condition and recovery are scored per incident episode, not per tick — with weekly re-estimation of the training window.

User-facing fields graduate from a shadow-logging phase to the published snapshot only after review. Event-based grading criteria: onset-detection latency, recovery time as a full predicted distribution (CRPS/PIT against a causally-fitted duration-climatology skill baseline), and false-alarm episodes cross-checked against the independent train-movement signal. The older tick-level view (prequential Brier of `p_normal_in_H` against the model's own subsequently-published `condition`, with persistence/climatology baselines and reliability diagrams) is kept only as a secondary calibration read: on the sticky severe-only truth persistence is near-optimal on the no-event majority, so tick Brier vs persistence is a degenerate yardstick and no longer drives graduation. This is anchored to real MTA alerts but is not yet an independent measure of service recovery (e.g. against GTFS trip-updates).

The ground truth for regime grading (the confusion matrix, changepoint alignment, and the offline projection backtest) is **severity-graded**: a route-tick counts as disrupted only when an active alert reaches a severe tier — Severe Delays or a service suspension. Chronic minor alerts (ordinary delays, routine reroutes) and planned work read *normal*, so planned windows are a deterministic schedule overlay rather than stochastic disruption episodes. The legacy breadth truth (any active alert = disrupted) is kept only as a labeled sensitivity. Every eval, backtest, and review artifact records a `truth_version` so any metric traces back to the truth definition that produced it.

A field graduates only if it clears its event-based gate: `condition` (the nowcast) — now the alert read itself — graded as classification against the truth of the rule each row was published under (`published_rule` on `v1/predictions`; rule 1 = severe-only, rule 2 adds plain delay alerts), so the badge is never graded against a rule it was not published under; `recovery_minutes` and its band graded per episode with positive CRPS skill over a duration-climatology baseline fitted CAUSALLY, on a window before the graded episodes, over enough incidents. That qualifier is load-bearing: scoring against the graded window's own duration CDF is hindsight, a causally-fitted climatology loses to that reference by 0.1157 skill, and a gate stated against it would fail forecasts for being causal rather than for being wrong. The hindsight figure is still reported for comparability with pre-2026-09 numbers, and never decides. Onset latency is reported but not gated — the alert feed is coincident-to-lagging by construction, so the model cannot lead it and isn't penalized for that. Changepoint alignment is likewise reported, not gated: severe-truth changepoints are far sparser than filter transitions, so a low match rate is mostly arithmetic and is read alongside reverse detection recall.

`p_normal_in_H` is **shadow-only by decision, not pending one**. The deciding diagnostic — the `normal_now` backtest stratum, graded against fixed severity-graded truth rather than the model's own published condition — returned Brier 0.877 (geometric projection) and 0.886 (KM-residual) at 30 minutes against 0.0009 for persistence over 21,071 route-ticks, and the same shape at 60 and 120 minutes. That persistence score pins the outcome: truth stays *normal* through the next 30 minutes on 99.91% of normal-now ticks. A Brier of 0.877 against an outcome that near-certain is 88% of the worst score attainable on the stratum and roughly 3.5× worse than a flat uninformative 0.5 — confidently wrong, not merely unskilled, and far outside the small negative skill a near-certain base rate produces mechanically. Re-baselining does not rescue it: the per-route climatology of "normal at t+H" on this stratum is ~0.999 by construction, and a forecast that constant scores ~0.0009 arithmetically, the same yardstick persistence sets. The KM-residual normal branch scores slightly worse than the plain geometric projection, so that arm is not the fix either. Re-scoping the field means a different primitive (conditional residual survival, length-bias corrected, with abstention in sparse elapsed-time regimes) cleared against its own stated gate, not another run of this one.

**Shadow model.** Momentarily runs a per-line **Hidden Markov Model** with three regimes (normal / disrupted / suspended) against the GTFS-Realtime Mercury alerts stream. The forward algorithm filters per cron tick; Baum-Welch re-estimates transition matrices and emission parameters weekly from rolling history. This model was retired from `condition` on 2026-09-14 after three vehicle-position primitives and the alert-shadow HMM each graded as carrying no disruption signal against the independent supply truth. It runs into `v1/predictions` only, where it is still graded alongside the alert-read condition and the movement classifiers.

The live path runs on Cloudflare — a TypeScript Worker for per-tick inference, a weekly Python training container, R2 as the only state store. See [ADR 0001](docs/adr/0001-cloudflare-workers-r2-only-split-ts-python.md) for the full architecture and why.

Every published artifact records its own provenance. The snapshot, the eval/calibration outputs, and `params.json` each carry a `provenance` block — the git `code_sha` that produced them, a `dirty` flag, and the producer (worker / container / local). `params.json` additionally records the `hyperparams` it was fit with (resolved window, prior strength, min ticks) and a BLAKE3 hash of the exact input-manifest (the immutable alert-version objects that fed the fit). Together these make any model version traceable to a commit and re-derivable from the archive — "which build produced this?" is a one-field lookup, not an investigation.

## Upstream sources

All fetched from the MTA developer gateway (`api-endpoint.mta.info`):

| Source | URL | Cadence |
|---|---|---|
| Subway alerts | `…/camsys%2Fsubway-alerts.json` | every 5 min |
| Elevator/escalator (current) | `…/nyct%2Fnyct_ene.json` | hourly |
| Elevator/escalator (upcoming) | `…/nyct%2Fnyct_ene_upcoming.json` | hourly |
| Elevator/escalator (registry) | `…/nyct%2Fnyct_ene_equipments.json` | hourly |
| MTA Subway Stations | NYS Open Data `39hk-dx4f` | daily |
| MTA Subway Hourly Ridership | NYS Open Data `5wq4-mkjj` | weekly |

The ridership feed is entry-side only — it has no `exits` column — and is reduced offline (`training/ridership.py`) to a per-station-complex entry-rate baseline behind the live platform-crowding estimate; it publishes with roughly a 10-day lag, so the ingest resolves its own trailing window against the feed's own latest available hour rather than against today.

The protobuf GTFS-RT feeds (trip updates and vehicle positions) do reach the
public snapshot. Every tick still archives what it decodes — a per-route
service metric (assigned trips) and a movement metric (where trains are,
advancing vs stalled across ticks) — and those archives remain the held-out
truth the offline HMM validation is graded against. But they are no longer
only that:

- **vehicle positions** drive `observations` (the observed headway at each
  route/direction's reference stop), `station_flow`, `segment_flow`, and
  `platform_crowding`. They no longer drive `route_status.condition` (now the
  severity-graded alert read); the movement HMM they feed lives on as the `v1/predictions` grading stream.
- **trip updates** drive the supply axis in `route_status` —
  `service_condition`, `service_ratio` and `service_percentile`, all derived
  from assigned trips against that cell's own baseline.

Everything else in the snapshot is JSON-derived. The distinction that matters
is not JSON vs protobuf but measurement vs inference: `observations` entries
are raw readings, published with the stop they were measured at and no
baseline applied, while `service_condition` and the `recovery` block are model
output and carry their own provenance and grading, and `condition` is the
severity-graded read off the alert feed.

## Running it

### Local dev

```bash
uv sync
uv run pytest
```

Tests exercise the derivation logic against synthetic fixtures — no MTA key required.

### Live publish

The live publish path is a TypeScript Cloudflare Worker writing to R2 on a Workers Cron Trigger. The Worker is under active development; see the project tracker for status.

This Python package is the offline toolkit — used for HMM training (Baum-Welch EM), calibration notebooks, and as the reference implementation for the Worker's derivation logic. It is not the live publisher.

### Self-hosting

You can run your own publisher — your own snapshot URL on your own Cloudflare account, independent of the iicky-operated instance. No MTA API key needed. See [docs/self-hosting.md](docs/self-hosting.md).

### Operator tools

Manual grading, evaluation, and calibration CLIs that are not run by any workflow are catalogued in [docs/ops-tools.md](docs/ops-tools.md).

## Status mapping

MTA's alerts feed uses an open-set `alert_type` string. Momentarily maps observed values to a coarse status bucket so downstream consumers have a stable vocabulary; unknown values pass through as their raw label rather than being dropped. The live table is documented in [`worker/README.md`](worker/README.md); [`src/momentarily/mapping.py`](src/momentarily/mapping.py) is the offline reference implementation.

When a new `alert_type` is seen in production, add a mapping and ship a release. The offline drift job tracks the unmapped-`alert_type` rate so new values get noticed.

## License & data attribution

**Code:** Apache License 2.0 — see [LICENSE](LICENSE). You can fork, modify, and redistribute the publisher (commercial use included). You must preserve the [NOTICE](NOTICE) file in your distribution so credit follows the code, and you must indicate any significant modifications. Matches the license used by [home-assistant/core](https://github.com/home-assistant/core) and [iicky/homeassistant-mta-subway](https://github.com/iicky/homeassistant-mta-subway).

**Data:** The snapshot content is derived from MTA-operated APIs. MTA owns the data and governs its use through the [MTA developer agreement](https://api.mta.info/#/DataFeedAgreement). MTA's terms are independent of this Apache 2.0 license — if you run any Momentarily instance, you're bound by MTA's terms (you need your own API key, your own attribution to MTA in your snapshot, the lag and no-accuracy notice in every object you serve, etc.). See [NOTICE](NOTICE) for the full breakdown.

Momentarily is not affiliated with, endorsed by, or licensed by the MTA.
