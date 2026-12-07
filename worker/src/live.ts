/**
 * Live publisher: `v1/arrivals.json` and `v1/trains.json` every 15 s.
 *
 * The two live-position objects used to ride the minute run (arrivals every
 * minute, trains every fifth), so a reader could see data up to ~70 s (arrivals)
 * or ~5 min (trains) behind MTA's own. A Cron Trigger cannot fire more often
 * than once a minute, so one SQLite-backed Durable Object, `LiveClock`, keeps
 * an alarm that re-arms itself on a 15 s grid (:00, :15, :30, :45) and runs one
 * tick per wake: fetch each of the eight NYCT GTFS-RT feeds once, decode each
 * once, and publish both objects from that one decode with the builders the
 * minute run used (`buildArrivals`, `buildTrains`), so the bytes are what the
 * minute run would have written for the same feeds and instant.
 *
 * Nothing else moved. The minute run (index.ts `runMinute`) keeps every other
 * write, including the per-minute arrivals sample (`archiveArrivalsSample`)
 * built from its own decode, and keeps its own fetches. This tick's fetches are
 * not recorded by the raw-observation recorder: the recorder writes one tick
 * record and bundle per minute-run invocation, keyed by the scheduled minute
 * (recorder.ts, docs/model-observations.md §3-4), and the minute run still
 * fetches and records every feed every minute, so the raw record is unchanged.
 *
 * Overlap and fencing. A tick claims a lease in the object before it fetches
 * (`LEASE_MS`); a wake that finds another run's lease live does nothing, so a
 * slow tick is never overlapped. The tick asks the lease before each publish
 * and stops at the first no (the lease expired, or a later wake took it over),
 * and each publish is itself an etag CAS that never replaces a stored
 * `observed_at` at or after its own (writer.ts `publishLive`), so a tick that
 * stalled past its lease can never put an older reading over a newer one.
 * Each claim, check and release is a storage `get` then `put`/`delete` with no
 * other I/O between them; the input gate makes the pair atomic. A lease names
 * the object instance that took it: a restart (a deploy, an eviction) kills
 * the instance and its tick, so a lease from another instance is dead and the
 * next wake takes it at once instead of waiting it out.
 *
 * Keeping it armed. The alarm re-arms itself first thing on every wake. Every
 * cron minute also asks the object to re-arm (`ensureLiveClock`) when its alarm
 * is missing or more than `STALE_ALARM_MS` overdue (a first deploy, a lost
 * alarm, a switch back on, or local workerd keeping a stored alarm across a
 * restart without firing it). It re-arms for now, not the next grid instant,
 * so a lost alarm costs at most a minute of live updates. The alarm catches
 * every error, so Cloudflare's alarm retries never run a tick twice.
 *
 * Who writes. The object does not read `LIVE_PUBLISHER` from its own `env`:
 * after a deploy Cloudflare can keep an active object on its old code and old
 * `env` for up to 300 s. It follows the shared writer marker (writer.ts),
 * which only the cron's control step changes. A wake or a re-arm request that
 * finds the minute run named deletes the alarm and publishes nothing, and
 * every publish checks the marker again at the write, fenced by etag.
 */

import { z } from 'zod';

import type { Env } from './index';
import { TRIP_UPDATE_FEEDS, TRIP_UPDATE_FEED_NAMES, fetchProtobuf } from './fetch';
import type { TripLite, VehicleLite } from './gtfsrt';
import { decodeTripUpdates, decodeVehicles } from './gtfsrt';
import { buildArrivals, buildTrains, publishArrivals, publishTrains } from './snapshot';
import { trainPositions } from './vehicles';
import type { LivePublish } from './writer';
import { readWriter } from './writer';

/** The one live publisher object's name. */
export const LIVE_CLOCK_NAME = 'live';
/** Publish interval: the alarm grid. */
export const TICK_MS = 15_000;
/**
 * How long a tick's lease holds. Three intervals: a tick is a parallel fetch
 * (10 s timeout each, fetch.ts) plus a few R2 calls, so a live tick ends well
 * inside it; a tick still going past it is fenced and the next wake runs.
 */
export const LEASE_MS = 3 * TICK_MS;
/** A stored alarm this far in the past is treated as lost. */
export const STALE_ALARM_MS = 2 * TICK_MS;
/** How long the cron or a minute run waits on the object before giving up. */
const CALL_TIMEOUT_MS = 3_000;
const LEASE_KEY = 'lease';
const STATS_KEY = 'stats';

/** The first grid instant strictly after `now`. */
export function nextTickAt(now: number): number {
  return (Math.floor(now / TICK_MS) + 1) * TICK_MS;
}

/** The run holding the tick, until when, and the object instance that took it. */
export interface LiveLease {
  run: string;
  until: number;
  instance?: string;
}

/** One tick's decode, shared by both outputs. */
export interface LiveDecode {
  vehicles: VehicleLite[];
  trips: TripLite[];
  /** Feeds whose vehicle side decoded: trains.json's liveness. */
  vehicleFreshFeeds: string[];
  /** Feeds whose trip-update side decoded: arrivals.json's liveness. */
  tripUpdateFreshFeeds: string[];
}

/**
 * Decode each fetched feed once, per side. A side that throws drops only that
 * feed from that side's liveness: a malformed buffer must not take the other
 * output, or the other feeds, with it.
 */
export function decodeLiveFeeds(results: readonly PromiseSettledResult<Uint8Array>[]): LiveDecode {
  const out: LiveDecode = { vehicles: [], trips: [], vehicleFreshFeeds: [], tripUpdateFreshFeeds: [] };
  for (let i = 0; i < results.length; i++) {
    const r = results[i]!;
    const name = TRIP_UPDATE_FEEDS[i]![0];
    if (r.status === 'rejected') {
      console.error(`live: ${name} fetch failed:`, r.reason);
      continue;
    }
    try {
      out.vehicles.push(...decodeVehicles(r.value));
      out.vehicleFreshFeeds.push(name);
    } catch (err) {
      console.error(`live: ${name} vehicle decode failed; excluded from trains this tick:`, err);
    }
    try {
      out.trips.push(...decodeTripUpdates(r.value));
      out.tripUpdateFreshFeeds.push(name);
    } catch (err) {
      console.error(`live: ${name} trip-update decode failed; excluded from arrivals this tick:`, err);
    }
  }
  return out;
}

/** What a tick did with one object. */
export type PublishOutcome = LivePublish | 'no_feed' | 'fenced' | 'failed';

export interface LiveTickResult {
  observedAt: number;
  arrivals: PublishOutcome;
  trains: PublishOutcome;
}

const OutcomeCountsAnswer = z.object({
  published: z.number(),
  newer_stored: z.number(),
  not_writer: z.number().default(0),
  no_feed: z.number(),
  fenced: z.number(),
  failed: z.number(),
});

/** Ticks per outcome, for one object. */
export type OutcomeCounts = Record<PublishOutcome, number>;

const LiveStatsAnswer = z.object({
  ticks: z.number(),
  skipped: z.number(),
  errors: z.number(),
  arrivals: OutcomeCountsAnswer,
  trains: OutcomeCountsAnswer,
  last_arrivals_at: z.number().nullable(),
  last_trains_at: z.number().nullable(),
});

/**
 * The object's wake counts since the last report, and the `observed_at` of the
 * last tick that published each object (kept across reports).
 */
export interface LiveStats {
  /** Wakes that ran a tick. */
  ticks: number;
  /** Wakes that found another tick's lease live and did nothing. */
  skipped: number;
  /** Ticks that threw. */
  errors: number;
  arrivals: OutcomeCounts;
  trains: OutcomeCounts;
  last_arrivals_at: number | null;
  last_trains_at: number | null;
}

/** The `live` block of a minute run's health record. */
export interface LiveHealth {
  ticks: number;
  skipped: number;
  errors: number;
  arrivals: OutcomeCounts;
  trains: OutcomeCounts;
  /** Seconds from the last successful publish to the minute run's observed_at; null before the first. */
  arrivals_age_s: number | null;
  trains_age_s: number | null;
}

function emptyCounts(): OutcomeCounts {
  return { published: 0, newer_stored: 0, not_writer: 0, no_feed: 0, fenced: 0, failed: 0 };
}

/** Stored stats with a count for every outcome (stats stored by an older version lack some). */
function withAllOutcomes(stored: LiveStats | undefined): LiveStats {
  if (stored === undefined) return emptyStats();
  return {
    ...stored,
    arrivals: { ...emptyCounts(), ...stored.arrivals },
    trains: { ...emptyCounts(), ...stored.trains },
  };
}

function emptyStats(): LiveStats {
  return {
    ticks: 0,
    skipped: 0,
    errors: 0,
    arrivals: emptyCounts(),
    trains: emptyCounts(),
    last_arrivals_at: null,
    last_trains_at: null,
  };
}

/**
 * One tick: fetch every feed once, decode once, publish both objects. `hold`
 * says whether the tick still owns its lease; it is asked before each publish.
 * Never throws for a feed or publish failure: each object fails soft alone.
 */
export async function runLiveTick(
  env: Pick<Env, 'MOMENTARILY'>,
  observedAt: number,
  hold: () => Promise<boolean>,
): Promise<LiveTickResult> {
  const results = await Promise.allSettled(TRIP_UPDATE_FEEDS.map(([, url]) => fetchProtobuf(url)));
  const decoded = decodeLiveFeeds(results);

  const publish = async (
    label: string,
    fresh: readonly string[],
    write: () => Promise<LivePublish>,
  ): Promise<PublishOutcome> => {
    // With no feed decoded the object is left as it is: an empty read
    // published as fresh would claim "no trains", which nobody observed.
    if (fresh.length === 0) {
      console.warn(`live: no feed decoded for ${label}; v1/${label}.json left as it is`);
      return 'no_feed';
    }
    if (!(await hold())) {
      console.warn(`live: tick ${observedAt} lost its lease; v1/${label}.json not written`);
      return 'fenced';
    }
    try {
      const outcome = await write();
      if (outcome === 'newer_stored') {
        console.warn(`live: v1/${label}.json already holds a newer or concurrent observation; left as it is`);
      } else if (outcome === 'not_writer') {
        console.warn(`live: the minute run holds the writer marker; v1/${label}.json not written`);
      }
      return outcome;
    } catch (err) {
      console.error(`live: v1/${label}.json publish failed:`, err);
      return 'failed';
    }
  };

  const arrivals = await publish('arrivals', decoded.tripUpdateFreshFeeds, () =>
    publishArrivals(
      env.MOMENTARILY,
      buildArrivals(observedAt, decoded.trips, decoded.tripUpdateFreshFeeds, TRIP_UPDATE_FEED_NAMES),
      'live_clock',
    ));
  const trains = await publish('trains', decoded.vehicleFreshFeeds, () =>
    publishTrains(
      env.MOMENTARILY,
      buildTrains(observedAt, trainPositions(decoded.vehicles), decoded.vehicleFreshFeeds, TRIP_UPDATE_FEED_NAMES),
      'live_clock',
    ));
  return { observedAt, arrivals, trains };
}

export class LiveClock implements DurableObject {
  /** This instance; a lease taken by another one died with it. */
  private readonly instance = crypto.randomUUID();

  constructor(
    protected readonly state: DurableObjectState,
    protected readonly env: Env,
  ) {}

  /** The object's clock for alarms and leases; a seam for tests. */
  protected now(): number {
    return Date.now();
  }

  async fetch(request: Request): Promise<Response> {
    const url = new URL(request.url);
    if (request.method === 'POST' && url.pathname === '/ensure') {
      if ((await readWriter(this.env.MOMENTARILY)).marker.writer !== 'live_clock') {
        await this.standDown();
        return Response.json({ rearmed: false });
      }
      return Response.json({ rearmed: await this.rearmIfLost() });
    }
    if (request.method === 'POST' && url.pathname === '/report') {
      return Response.json(await this.report());
    }
    return new Response('Not Found', { status: 404 });
  }

  async alarm(): Promise<void> {
    // Before re-arming: a wake that finds the minute run named stops for good.
    // A marker that cannot be read does not stop the loop; every publish
    // checks it again and fails closed.
    let minuteRunWrites = false;
    try {
      minuteRunWrites = (await readWriter(this.env.MOMENTARILY)).marker.writer !== 'live_clock';
    } catch (err) {
      console.error('live: writer marker read failed; publishes check it again:', err);
    }
    if (minuteRunWrites) {
      await this.standDownQuietly();
      return;
    }
    try {
      // First, so nothing below can end the loop.
      await this.state.storage.setAlarm(nextTickAt(this.now()));
    } catch (err) {
      console.error('live: re-arm failed; the next cron re-arms:', err);
    }
    let run: string | null = null;
    try {
      run = await this.claim();
    } catch (err) {
      console.error('live: lease claim failed; tick skipped:', err);
    }
    if (run === null) {
      await this.count((stats) => {
        stats.skipped += 1;
      });
      return;
    }
    const started = Date.now();
    try {
      const result = await this.tick(run);
      console.log(
        `live: tick ${result.observedAt} arrivals=${result.arrivals} trains=${result.trains} `
        + `wall=${Date.now() - started}ms`,
      );
      await this.count((stats) => {
        stats.ticks += 1;
        stats.arrivals[result.arrivals] += 1;
        stats.trains[result.trains] += 1;
        if (result.arrivals === 'published') stats.last_arrivals_at = result.observedAt;
        if (result.trains === 'published') stats.last_trains_at = result.observedAt;
      });
      if (result.arrivals === 'not_writer' || result.trains === 'not_writer') await this.standDownQuietly();
    } catch (err) {
      console.error('live: tick failed (not retried):', err);
      await this.count((stats) => {
        stats.ticks += 1;
        stats.errors += 1;
      });
    } finally {
      try {
        await this.release(run);
      } catch (err) {
        console.error('live: lease release failed; it expires on its own:', err);
      }
    }
  }

  /** The tick body; a seam for tests. */
  protected tick(run: string): Promise<LiveTickResult> {
    return runLiveTick(this.env, Math.floor(Date.now() / 1000), () => this.holds(run));
  }

  /** Take the lease for a new run, unless another run holds a live one. */
  private async claim(): Promise<string | null> {
    const now = this.now();
    const held = await this.state.storage.get<LiveLease>(LEASE_KEY);
    if (held !== undefined && held.until > now && held.instance === this.instance) {
      console.warn(`live: a tick (${held.run}) is still running; this wake skips`);
      return null;
    }
    const lease: LiveLease = { run: crypto.randomUUID(), until: now + LEASE_MS, instance: this.instance };
    await this.state.storage.put(LEASE_KEY, lease);
    return lease.run;
  }

  /** Whether `run` still holds an unexpired lease. */
  private async holds(run: string): Promise<boolean> {
    const held = await this.state.storage.get<LiveLease>(LEASE_KEY);
    return held?.run === run && held.until > this.now();
  }

  private async release(run: string): Promise<void> {
    const held = await this.state.storage.get<LiveLease>(LEASE_KEY);
    if (held?.run === run) await this.state.storage.delete(LEASE_KEY);
  }

  /** Fold one wake into the stored stats. Never throws: stats are not worth a tick. */
  private async count(update: (stats: LiveStats) => void): Promise<void> {
    try {
      const stats = withAllOutcomes(await this.state.storage.get<LiveStats>(STATS_KEY));
      update(stats);
      await this.state.storage.put(STATS_KEY, stats);
    } catch (err) {
      console.error('live: stats update failed:', err);
    }
  }

  /**
   * The stats since the last report, then reset them. The last successful
   * publish of each object is kept across reports.
   */
  private async report(): Promise<LiveStats> {
    const stats = withAllOutcomes(await this.state.storage.get<LiveStats>(STATS_KEY));
    await this.state.storage.put(STATS_KEY, {
      ...emptyStats(),
      last_arrivals_at: stats.last_arrivals_at,
      last_trains_at: stats.last_trains_at,
    });
    return stats;
  }

  private async rearmIfLost(): Promise<boolean> {
    const now = this.now();
    const at = await this.state.storage.getAlarm();
    if (at !== null && at >= now - STALE_ALARM_MS) return false;
    await this.state.storage.setAlarm(now);
    console.log(`live: alarm ${at === null ? 'missing' : `stale (${at})`}; re-armed to fire now`);
    return true;
  }

  /** The minute run is the writer: delete the alarm, so nothing wakes the object again. */
  private async standDown(): Promise<void> {
    if ((await this.state.storage.getAlarm()) === null) return;
    await this.state.storage.deleteAlarm();
    console.log('live: the minute run holds the writer marker; alarm deleted');
  }

  private async standDownQuietly(): Promise<void> {
    try {
      await this.standDown();
    } catch (err) {
      console.error('live: deleting the alarm failed:', err);
    }
  }
}

/** POST `path` to the live publisher, failing after `CALL_TIMEOUT_MS`. */
async function callLiveClock(ns: DurableObjectNamespace, path: string): Promise<Response> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  const timeout = new Promise<never>((_, reject) => {
    timer = setTimeout(() => reject(new Error(`no answer in ${CALL_TIMEOUT_MS} ms`)), CALL_TIMEOUT_MS);
  });
  try {
    const stub = ns.get(ns.idFromName(LIVE_CLOCK_NAME), { locationHint: 'enam' });
    const res = await Promise.race([stub.fetch(`https://live-clock${path}`, { method: 'POST' }), timeout]);
    if (!res.ok) throw new Error(`live clock answered ${res.status}`);
    return res;
  } finally {
    clearTimeout(timer);
  }
}

/**
 * Ask the live publisher to follow the writer marker: re-arm a missing or
 * stale alarm when it is the writer, delete its alarm when it is not. Called
 * every cron minute, after the control step; never throws and never waits
 * more than `CALL_TIMEOUT_MS`. Without a binding it does nothing.
 */
export async function ensureLiveClock(env: Env): Promise<void> {
  const ns = env.LIVE_CLOCK;
  if (ns === undefined) return;
  try {
    await callLiveClock(ns, '/ensure');
  } catch (err) {
    console.warn('live: re-arm check failed; the next cron retries:', err);
  }
}

/**
 * The live publisher's state for a minute run's health record
 * (archive/health/): its wakes and per-object publish outcomes since the
 * previous record, and how old the last successful publish of each object was
 * at `observedAt` (null before the first). Undefined without a binding; null
 * when the object did not answer within `CALL_TIMEOUT_MS`, itself a signal.
 * Never throws. Reading resets the counters, so a record that is then lost (a
 * failed or fenced health write) loses that interval's counts; the ages are
 * never lost.
 */
export async function readLiveHealth(env: Env, observedAt: number): Promise<LiveHealth | null | undefined> {
  const ns = env.LIVE_CLOCK;
  if (ns === undefined) return undefined;
  try {
    const stats = LiveStatsAnswer.parse(await (await callLiveClock(ns, '/report')).json());
    const age = (at: number | null): number | null => (at === null ? null : Math.max(0, observedAt - at));
    return {
      ticks: stats.ticks,
      skipped: stats.skipped,
      errors: stats.errors,
      arrivals: stats.arrivals,
      trains: stats.trains,
      arrivals_age_s: age(stats.last_arrivals_at),
      trains_age_s: age(stats.last_trains_at),
    };
  } catch (err) {
    console.warn('live: state read failed; the health record says so (live: null):', err);
    return null;
  }
}
