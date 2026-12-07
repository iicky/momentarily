/**
 * Pins the per-tick write-failure counter (archive/health/) added in
 * archive.ts/index.ts. Every archive/state write in `scheduled` already
 * degrades fail-soft (log and move on) on its own — correct for a single
 * tick, but it means a PERSISTENT failure on one prefix (say, a bad R2
 * object wedging one write path) never fails a tick or pages anyone: the
 * live snapshot stays fresh from the writes that DO succeed while that one
 * training-input stream quietly stops accruing. These tests exercise the
 * real `scheduled` handler end to end against a fake R2 bucket that can be
 * told to fail puts under a chosen prefix, and assert the failure shows up
 * as a count in that tick's archive/health/ record.
 */

import { beforeEach, describe, expect, test, vi } from 'vitest';

const fetchState = vi.hoisted(() => ({
  jsonByUrl: new Map<string, unknown>(),
  protobufByUrl: new Map<string, Uint8Array>(),
  protobufFailUrls: new Set<string>(),
  jsonFailUrls: new Set<string>(),
}));

vi.mock('../src/fetch', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../src/fetch')>();
  return {
    ...actual,
    fetchJson: async (url: string) => {
      if (fetchState.jsonFailUrls.has(url)) throw new Error(`mock fetch failure: ${url}`);
      return fetchState.jsonByUrl.get(url) ?? {};
    },
    fetchProtobuf: async (url: string) => {
      if (fetchState.protobufFailUrls.has(url)) throw new Error(`mock fetch failure: ${url}`);
      return fetchState.protobufByUrl.get(url) ?? new Uint8Array();
    },
  };
});

import { FEEDS, STATIONS_FEED, TRIP_UPDATE_FEEDS } from '../src/fetch';
import worker from '../src/index';
import type { Env } from '../src/index';
import type { LiveStats, OutcomeCounts } from '../src/live';

// --- fake R2 bucket with etag CAS support (matches r2.ts's conditionalPut),
// plus a `failPrefixes` set a test can populate to force `put` to reject for
// any key starting with one of those prefixes — same convention as
// index.test.ts's fakeBucket, extended with the one thing this suite needs
// that no existing test does: a forceable write failure.
interface StoredObject {
  body: string;
  etag: string;
  httpMetadata?: R2HTTPMetadata;
  customMetadata?: Record<string, string>;
}

function fakeBucket() {
  const store = new Map<string, StoredObject>();
  const failPrefixes = new Set<string>();
  let seq = 0;
  const bucket = {
    async get(key: string) {
      const rec = store.get(key);
      if (!rec) return null;
      return {
        etag: rec.etag,
        httpEtag: rec.etag,
        json: async () => JSON.parse(rec.body) as unknown,
        text: async () => rec.body,
        body: rec.body,
        writeHttpMetadata(headers: Headers) {
          if (rec.httpMetadata?.contentType) headers.set('content-type', rec.httpMetadata.contentType);
        },
      };
    },
    async put(
      key: string,
      body: string,
      opts?: { httpMetadata?: R2HTTPMetadata; onlyIf?: R2Conditional | Headers; customMetadata?: Record<string, string> },
    ) {
      for (const prefix of failPrefixes) {
        if (key.startsWith(prefix)) throw new Error(`forced put failure: ${key}`);
      }
      const existing = store.get(key);
      const onlyIf = opts?.onlyIf;
      if (onlyIf) {
        if (onlyIf instanceof Headers) {
          if (onlyIf.get('If-None-Match') === '*' && existing) return null;
        } else if ('etagMatches' in onlyIf && onlyIf.etagMatches !== undefined) {
          if (!existing || existing.etag !== onlyIf.etagMatches) return null;
        }
      }
      const etag = `etag-${++seq}`;
      store.set(key, {
        body,
        etag,
        ...(opts?.httpMetadata ? { httpMetadata: opts.httpMetadata } : {}),
        ...(opts?.customMetadata ? { customMetadata: opts.customMetadata } : {}),
      });
      return { etag };
    },
    async head(key: string) {
      const rec = store.get(key);
      return rec ? { etag: rec.etag, customMetadata: rec.customMetadata ?? {} } : null;
    },
  };
  return { bucket: bucket as unknown as R2Bucket, store, failPrefixes };
}

function keysWithPrefix(store: Map<string, StoredObject>, prefix: string): string[] {
  return [...store.keys()].filter((k) => k.startsWith(prefix));
}

function jsonAt(store: Map<string, StoredObject>, key: string): unknown {
  const rec = store.get(key);
  return rec ? JSON.parse(rec.body) : undefined;
}

/** The run's record: these ticks are scheduled for, and start at, `observedAt`. */
function healthKey(observedAt: number): string {
  const date = new Date(observedAt * 1000).toISOString().slice(0, 10);
  return `archive/health/${date}/${observedAt}-${observedAt * 1000}.json`;
}

function scheduledAt(epochSec: number): ScheduledController {
  return { cron: '* * * * *', scheduledTime: epochSec * 1000 } as unknown as ScheduledController;
}
const execCtx = {} as unknown as ExecutionContext;

async function runTick(env: Env, observedAt: number): Promise<void> {
  const nowSpy = vi.spyOn(Date, 'now').mockReturnValue(observedAt * 1000);
  try {
    await worker.scheduled(scheduledAt(observedAt), env, execCtx);
  } finally {
    nowSpy.mockRestore();
  }
}

beforeEach(() => {
  fetchState.jsonByUrl.clear();
  fetchState.protobufByUrl.clear();
  fetchState.protobufFailUrls.clear();
  fetchState.jsonFailUrls.clear();
});

describe('scheduled: write-failure counter (archive/health/)', () => {
  const BOUNDARY_AT = 1_704_067_200; // 2024-01-01T00:00:00Z, minute 0
  const NEXT_BOUNDARY_AT = BOUNDARY_AT + 300; // +5 minutes

  test('a clean tick archives an empty write_failures record', async () => {
    const { bucket, store } = fakeBucket();
    const env: Env = { MOMENTARILY: bucket };
    fetchState.jsonByUrl.set(FEEDS.alerts, { entity: [] });
    fetchState.jsonByUrl.set(STATIONS_FEED, []);

    await runTick(env, BOUNDARY_AT);

    expect(jsonAt(store, healthKey(BOUNDARY_AT))).toEqual({
      observed_at: BOUNDARY_AT,
      write_failures: {},
      live_objects_writer: 'live_clock',
    });
  });

  test('a forced put failure on the predictions prefix shows up as a count in the health record', async () => {
    const { bucket, store, failPrefixes } = fakeBucket();
    const env: Env = { MOMENTARILY: bucket };
    fetchState.jsonByUrl.set(FEEDS.alerts, { entity: [] });
    fetchState.jsonByUrl.set(STATIONS_FEED, []);
    // v1/predictions/ is written by writePredictions (grading.ts), gated
    // behind the alpha CAS winner — forcing it to fail exercises index.ts's
    // predictions-write catch block without touching any other write path.
    failPrefixes.add('v1/predictions/');

    await runTick(env, BOUNDARY_AT);

    // The forced prefix never landed...
    expect(keysWithPrefix(store, 'v1/predictions/')).toHaveLength(0);
    // ...but the tick otherwise completed normally: snapshot and last_seen,
    // on different R2 objects, are untouched by the predictions failure.
    expect(store.has('v1/snapshot.json')).toBe(true);
    expect(store.has('state/last_seen.json')).toBe(true);
    // And the failure is now visible as a count, not just a swallowed log line.
    expect(jsonAt(store, healthKey(BOUNDARY_AT))).toEqual({
      observed_at: BOUNDARY_AT,
      write_failures: { predictions_write: 1 },
      live_objects_writer: 'live_clock',
    });
  });

  test('a persistent failure across ticks shows up as a count on every tick, not just the first — the corpus-rot signal this record exists to surface', async () => {
    const { bucket, store, failPrefixes } = fakeBucket();
    const env: Env = { MOMENTARILY: bucket };
    fetchState.jsonByUrl.set(FEEDS.alerts, { entity: [] });
    fetchState.jsonByUrl.set(STATIONS_FEED, []);
    failPrefixes.add('v1/predictions/');

    await runTick(env, BOUNDARY_AT);
    await runTick(env, NEXT_BOUNDARY_AT);

    expect(jsonAt(store, healthKey(BOUNDARY_AT))).toEqual({
      observed_at: BOUNDARY_AT,
      write_failures: { predictions_write: 1 },
      live_objects_writer: 'live_clock',
    });
    expect(jsonAt(store, healthKey(NEXT_BOUNDARY_AT))).toEqual({
      observed_at: NEXT_BOUNDARY_AT,
      write_failures: { predictions_write: 1 },
      live_objects_writer: 'live_clock',
    });
    // The rest of the pipeline kept publishing fresh data both ticks — this
    // is precisely the "feed stays fresh while training inputs quietly stop
    // accruing" failure mode: without this record it would be invisible.
    expect(jsonAt(store, 'v1/snapshot.json')).toMatchObject({ generated_at: NEXT_BOUNDARY_AT });
  });

  test('a failure on a different prefix (alerts liveness) is counted under its own key, independent of predictions', async () => {
    const { bucket, store, failPrefixes } = fakeBucket();
    const env: Env = { MOMENTARILY: bucket };
    fetchState.jsonByUrl.set(FEEDS.alerts, { entity: [] });
    fetchState.jsonByUrl.set(STATIONS_FEED, []);
    failPrefixes.add('archive/alerts_liveness/');

    await runTick(env, BOUNDARY_AT);

    expect(keysWithPrefix(store, 'archive/alerts_liveness/')).toHaveLength(0);
    expect(jsonAt(store, healthKey(BOUNDARY_AT))).toEqual({
      observed_at: BOUNDARY_AT,
      write_failures: { alerts_liveness: 1 },
      live_objects_writer: 'live_clock',
    });
    // Predictions, on an unrelated prefix, still wrote fine.
    expect(keysWithPrefix(store, 'v1/predictions/').length).toBeGreaterThan(0);
  });

  test('a forced stations cache write failure is counted as stations_cache_write', async () => {
    const { bucket, store, failPrefixes } = fakeBucket();
    const env: Env = { MOMENTARILY: bucket };
    fetchState.jsonByUrl.set(FEEDS.alerts, { entity: [] });
    // Return a parseable station row so parseStationsFeed yields a non-empty
    // array and writeStationsCache is actually reached (an empty feed skips
    // the write entirely — see index.ts step 8c).
    fetchState.jsonByUrl.set(STATIONS_FEED, [
      { gtfs_stop_id: '101', stop_name: 'Test Station' },
    ]);
    failPrefixes.add('state/stations.json');

    await runTick(env, BOUNDARY_AT);

    // The stations object was never written...
    expect(store.has('state/stations.json')).toBe(false);
    // ...and the failure is visible in the health record.
    const health = jsonAt(store, healthKey(BOUNDARY_AT)) as {
      write_failures: Record<string, number>;
    };
    expect(health.write_failures.stations_cache_write).toBe(1);
  });

  test('an OFF-BOUNDARY arrivals sample archive failure is still counted — the per-minute path archives its own health record before returning', async () => {
    const { bucket, store, failPrefixes } = fakeBucket();
    const env: Env = { MOMENTARILY: bucket };
    // Minute 3: the 5-minute pipeline (and its step-10 health archive) is
    // skipped. The per-minute arrivals sample is still archived every minute,
    // so its failure must reach a health record via the early-return epilogue —
    // otherwise a persistent 1-minute archive failure is invisible on 4 of
    // every 5 ticks.
    const NON_BOUNDARY_AT = BOUNDARY_AT + 180;
    failPrefixes.add('archive/arrivals/');

    const err = vi.spyOn(console, 'error').mockImplementation(() => {});
    try {
      await runTick(env, NON_BOUNDARY_AT);
    } finally {
      err.mockRestore();
    }

    // The 5-minute pipeline did not run this tick...
    expect(store.has('v1/snapshot.json')).toBe(false);
    // ...but the off-boundary tick still archived its health record, and the
    // arrivals archive failure is counted in it.
    expect(jsonAt(store, healthKey(NON_BOUNDARY_AT))).toEqual({
      observed_at: NON_BOUNDARY_AT,
      write_failures: { arrivals_archive: 1 },
      live_objects_writer: 'live_clock',
    });
  });
});

describe('scheduled: the live publisher\'s state in the health record', () => {
  const NON_BOUNDARY_AT = 1_704_067_380; // minute 3: the per-minute path only
  const BOUNDARY_AT = 1_704_067_200;

  const counts = (over: Partial<OutcomeCounts> = {}): OutcomeCounts => ({
    published: 0, newer_stored: 0, not_writer: 0, no_feed: 0, fenced: 0, failed: 0, ...over,
  });

  /** A LIVE_CLOCK binding whose object answers /report with `report`. */
  function liveClock(report: (() => Promise<Response>)): { ns: DurableObjectNamespace; reports: () => number } {
    let reports = 0;
    const stub = {
      async fetch(url: string) {
        if (url.endsWith('/report')) {
          reports += 1;
          return report();
        }
        return Response.json({ rearmed: false });
      },
    };
    const ns = { idFromName: () => ({}), get: () => stub } as unknown as DurableObjectNamespace;
    return { ns, reports: () => reports };
  }

  const stats: LiveStats = {
    ticks: 4,
    skipped: 1,
    errors: 0,
    arrivals: counts({ published: 2, failed: 2 }),
    trains: counts({ published: 3, failed: 1 }),
    last_arrivals_at: NON_BOUNDARY_AT - 20,
    last_trains_at: NON_BOUNDARY_AT - 5,
  };

  test.each([NON_BOUNDARY_AT, BOUNDARY_AT])('the record carries the ticks, outcomes and publish ages since the last one, failures also as write_failures (minute %i)', async (at) => {
    const { bucket, store } = fakeBucket();
    const live = liveClock(async () => Response.json({ ...stats, last_arrivals_at: at - 20, last_trains_at: at - 5 }));
    const env: Env = { MOMENTARILY: bucket, LIVE_CLOCK: live.ns };
    fetchState.jsonByUrl.set(FEEDS.alerts, { entity: [] });
    fetchState.jsonByUrl.set(STATIONS_FEED, []);

    await runTick(env, at);

    expect(live.reports()).toBe(1);
    expect(jsonAt(store, healthKey(at))).toEqual({
      observed_at: at,
      write_failures: { arrivals_publish: 2, trains_publish: 1 },
      live_objects_writer: 'live_clock',
      live: {
        ticks: 4,
        skipped: 1,
        errors: 0,
        arrivals: counts({ published: 2, failed: 2 }),
        trains: counts({ published: 3, failed: 1 }),
        arrivals_age_s: 20,
        trains_age_s: 5,
      },
    });
  });

  test('a publisher that never published reports null ages', async () => {
    const { bucket, store } = fakeBucket();
    const live = liveClock(async () => Response.json({
      ...stats, arrivals: counts(), trains: counts(), last_arrivals_at: null, last_trains_at: null,
    }));
    await runTick({ MOMENTARILY: bucket, LIVE_CLOCK: live.ns }, NON_BOUNDARY_AT);

    const record = jsonAt(store, healthKey(NON_BOUNDARY_AT)) as { live: { arrivals_age_s: unknown; trains_age_s: unknown } };
    expect(record.live.arrivals_age_s).toBeNull();
    expect(record.live.trains_age_s).toBeNull();
  });

  test.each([
    ['an error answer', async () => new Response('down', { status: 500 })],
    ['a malformed answer', async () => Response.json({ ticks: 'many' })],
    ['an unreachable object', async () => { throw new Error('unreachable'); }],
  ])('%s: the minute still runs and its record says live: null', async (_label, answer) => {
    const { bucket, store } = fakeBucket();
    const live = liveClock(answer);
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    try {
      await runTick({ MOMENTARILY: bucket, LIVE_CLOCK: live.ns }, NON_BOUNDARY_AT);
    } finally {
      warn.mockRestore();
    }

    expect(jsonAt(store, healthKey(NON_BOUNDARY_AT))).toEqual({
      observed_at: NON_BOUNDARY_AT,
      write_failures: {},
      live_objects_writer: 'live_clock',
      live: null,
    });
  });
});
