/**
 * The live publisher (live.ts) in real workerd through Miniflare: the
 * production Worker and Durable Object, bundled with test hooks
 * (live_harness.ts), a SQLite-backed object, an R2 bucket, and upstream feeds
 * answered from the 2026-10-20 captured minute (test/fixtures/observations/).
 *
 * The object's clock runs an hour ahead of the real one, so every alarm it
 * sets is in the real future and none fires by itself during a test; wakes are
 * run through the handler directly. A slow tick is a real wake held on one
 * upstream answer (`holdFirst`) while the test fires another.
 */

/// <reference types="node" />

import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { gunzipSync } from 'node:zlib';

import { build } from 'esbuild';
import { Miniflare } from 'miniflare';
import { afterEach, beforeAll, describe, expect, test } from 'vitest';

import { FEEDS, TRIP_UPDATE_FEEDS } from '../src/fetch';
import type { LiveHealth, LiveLease } from '../src/live';
import { LEASE_MS, TICK_MS } from '../src/live';

const HERE = dirname(fileURLToPath(import.meta.url));
const fixture = (name: string): Uint8Array =>
  new Uint8Array(gunzipSync(readFileSync(join(HERE, 'fixtures', 'observations', `${name}.gz`))));
const GTFSRT: Map<string, Uint8Array> = new Map(TRIP_UPDATE_FEEDS.map(([name, url]) => [url, fixture(`${name}.pb`)]));
const ALERTS = fixture('alerts.json');
const LIVE_KEYS = ['v1/arrivals.json', 'v1/trains.json'] as const;

/** Upstream state: GTFS-RT requests answered so far, and one request to hold. */
const upstream: {
  gtfsrtRequests: number;
  held: { url: string; used: boolean; enter: () => void; answer: Promise<void> } | null;
} = { gtfsrtRequests: 0, held: null };

/** Hold the first request to `url` until `release`. */
function holdFirst(url: string): { entered: Promise<void>; release: () => void } {
  let enter = (): void => {};
  const entered = new Promise<void>((resolve) => {
    enter = resolve;
  });
  let release = (): void => {};
  const answer = new Promise<void>((resolve) => {
    release = resolve;
  });
  upstream.held = { url, used: false, enter, answer };
  return { entered, release };
}

async function answerUpstream(request: Request): Promise<Response> {
  const headers = { date: new Date().toUTCString() };
  if (request.method === 'HEAD') return new Response(null, { headers: { ...headers, etag: '"static"' } });
  const gtfsrt = GTFSRT.get(request.url);
  if (gtfsrt) {
    upstream.gtfsrtRequests += 1;
    const held = upstream.held;
    if (held !== null && !held.used && request.url === held.url) {
      held.used = true;
      held.enter();
      await held.answer;
    }
    return new Response(gtfsrt, { headers });
  }
  if (request.url === FEEDS.alerts) return new Response(ALERTS, { headers: { ...headers, 'content-type': 'application/json' } });
  return new Response('[]', { headers });
}

let script = '';
beforeAll(async () => {
  const out = await build({
    entryPoints: [join(HERE, 'live_harness.ts')],
    bundle: true,
    format: 'esm',
    platform: 'browser',
    target: 'es2022',
    write: false,
    logLevel: 'error',
  });
  script = out.outputFiles[0]!.text;
});

let mf: Miniflare | null = null;
afterEach(async () => {
  upstream.gtfsrtRequests = 0;
  upstream.held = null;
  await mf?.dispose();
  mf = null;
});

/** A grid instant an hour ahead of the real clock. */
const BASE = (Math.floor(Date.now() / TICK_MS) + 240) * TICK_MS;

async function start(): Promise<Miniflare> {
  mf = new Miniflare({
    modules: true,
    script,
    // The newest date this Miniflare's workerd knows; production is 2026-05-13.
    compatibilityDate: '2024-12-30',
    durableObjects: { LIVE_CLOCK: { className: 'HarnessLiveClock', useSQLite: true } },
    r2Buckets: ['MOMENTARILY'],
    outboundService: answerUpstream,
  });
  await harness(mf, `offset?ms=${BASE + 4_000 - Date.now()}`);
  return mf;
}

async function harness<T = Record<string, unknown>>(m: Miniflare, path: string): Promise<T> {
  const res = await m.dispatchFetch(`http://worker/harness/${path}`);
  expect(res.status, path).toBe(200);
  return (await res.json()) as T;
}

interface LiveState {
  now: number;
  alarm: number | null;
  lease: LiveLease | null;
}

const state = (m: Miniflare): Promise<LiveState> => harness<LiveState>(m, 'state');

interface Published {
  etag: string;
  observedAt: number;
  cacheControl: string | undefined;
}

/** Each live object's etag, observed_at stamp and Cache-Control. */
async function published(m: Miniflare): Promise<Record<string, Published | null>> {
  const r2 = await m.getR2Bucket('MOMENTARILY');
  const out: Record<string, Published | null> = {};
  for (const key of LIVE_KEYS) {
    const head = await r2.head(key);
    out[key] = head === null
      ? null
      : { etag: head.etag, observedAt: Number(head.customMetadata?.observed_at), cacheControl: head.httpMetadata?.cacheControl };
  }
  return out;
}

// Real waits, only to let work in the workerd process land (the 1 s resolution
// of observed_at, the cron's re-arm): no fake timer reaches that clock.
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

describe('LiveClock', () => {
  test('a wake re-arms for the next 15 s grid instant, then publishes both objects from one fetch per feed', async () => {
    const m = await start();

    await harness(m, 'alarm');

    const after = await state(m);
    expect(after.alarm).toBe(BASE + TICK_MS);
    expect(after.lease).toBeNull();
    expect(upstream.gtfsrtRequests).toBe(TRIP_UPDATE_FEEDS.length);
    const objects = await published(m);
    for (const key of LIVE_KEYS) {
      expect(objects[key], key).toMatchObject({ cacheControl: 'public, max-age=5' });
      expect(Math.abs(objects[key]!.observedAt - Date.now() / 1000), key).toBeLessThan(10);
    }
  });

  test('the next wake keeps the grid and replaces both objects with its newer observation', async () => {
    const m = await start();
    await harness(m, 'alarm');
    const first = await published(m);

    await sleep(1_100); // observed_at has 1 s resolution
    await harness(m, `offset?ms=${BASE + TICK_MS + 2_000 - Date.now()}`);
    await harness(m, 'alarm');

    expect((await state(m)).alarm).toBe(BASE + 2 * TICK_MS);
    const second = await published(m);
    for (const key of LIVE_KEYS) {
      expect(second[key]!.etag, key).not.toBe(first[key]!.etag);
      expect(second[key]!.observedAt, key).toBeGreaterThan(first[key]!.observedAt);
    }
  });

  test('the cron restores a missing or stale alarm and leaves a live one alone', async () => {
    const m = await start();
    const worker = await m.getWorker();
    const cron = async (): Promise<void> => {
      await worker.scheduled({ scheduledTime: new Date(), cron: '* * * * *' });
    };
    /** The cron's re-arm runs in waitUntil; wait for it to land. */
    const alarmBecomes = async (want: number): Promise<void> => {
      for (let i = 0; i < 50 && (await state(m)).alarm !== want; i++) await sleep(100);
      expect((await state(m)).alarm).toBe(want);
    };

    await harness(m, 'delete-alarm');
    await cron();
    await alarmBecomes(BASE + TICK_MS);

    await harness(m, `set-alarm?at=${BASE - 60_000}`); // a minute overdue
    await cron();
    await alarmBecomes(BASE + TICK_MS);

    const live = BASE + 11_000; // due in 7 s: left as it is
    await harness(m, `set-alarm?at=${live}`);
    await cron();
    await sleep(500);
    expect((await state(m)).alarm).toBe(live);
  }, 60_000);

  test('a slow tick is not overlapped: a wake while it runs fetches and writes nothing', async () => {
    const m = await start();
    const { entered, release } = holdFirst(TRIP_UPDATE_FEEDS[0]![1]);
    const slow = harness(m, 'alarm');
    await entered;
    const lease = (await state(m)).lease;
    expect(lease).not.toBeNull();

    await harness(m, `offset?ms=${BASE + TICK_MS + 1_000 - Date.now()}`); // the next wake, lease still live
    const requestsBefore = upstream.gtfsrtRequests;
    await harness(m, 'alarm');

    expect(upstream.gtfsrtRequests).toBe(requestsBefore);
    expect(await published(m)).toEqual({ 'v1/arrivals.json': null, 'v1/trains.json': null });
    expect((await state(m)).lease).toEqual(lease);

    release();
    await slow;
    const objects = await published(m);
    for (const key of LIVE_KEYS) expect(objects[key], key).not.toBeNull();
    expect((await state(m)).lease).toBeNull();
  });

  test('a tick that outlives its lease is fenced: the next wake publishes, and the slow tick writes nothing after it', async () => {
    const m = await start();
    const { entered, release } = holdFirst(TRIP_UPDATE_FEEDS[0]![1]);
    const slow = harness(m, 'alarm');
    await entered;

    await harness(m, `offset?ms=${BASE + 4_000 + LEASE_MS + 1_000 - Date.now()}`);
    await harness(m, 'alarm');
    const taken = await published(m);
    for (const key of LIVE_KEYS) expect(taken[key], key).not.toBeNull();

    release();
    await slow;
    expect(await published(m)).toEqual(taken);
    expect((await state(m)).lease).toBeNull();
  });

  test('each minute run\'s health record carries the wakes and publishes since the previous one, and the publish ages', async () => {
    const m = await start();
    const worker = await m.getWorker();
    const r2 = await m.getR2Bucket('MOMENTARILY');
    /** Run the cron for `minute` and return the `live` block of its health record. */
    const cronLive = async (minute: number): Promise<LiveHealth> => {
      const scheduledAt = minute * 60_000 + 19_000;
      await worker.scheduled({ scheduledTime: new Date(scheduledAt), cron: '* * * * *' });
      const listed = await r2.list({ prefix: 'archive/health/' });
      const key = listed.objects.map((o) => o.key).find((k) => k.includes(`/${scheduledAt / 1000}-`));
      expect(key, `health record of ${scheduledAt}`).toBeDefined();
      return (JSON.parse(await (await r2.get(key!))!.text()) as { live: LiveHealth }).live;
    };
    // One tick that publishes both objects, and one wake that skips because
    // that tick is still running.
    const { entered, release } = holdFirst(TRIP_UPDATE_FEEDS[0]![1]);
    const slow = harness(m, 'alarm');
    await entered;
    await harness(m, 'alarm');
    release();
    await slow;
    const minute = Math.floor(Date.now() / 60_000);

    const first = await cronLive(minute);
    const once = { published: 1, newer_stored: 0, no_feed: 0, fenced: 0, failed: 0 };
    expect(first).toMatchObject({ ticks: 1, skipped: 1, errors: 0, arrivals: once, trains: once });
    for (const age of [first.arrivals_age_s, first.trains_age_s]) {
      expect(age).toBeGreaterThanOrEqual(0);
      expect(age).toBeLessThan(10);
    }

    // The counters restart at each record; the last publish is still dated.
    const none = { published: 0, newer_stored: 0, no_feed: 0, fenced: 0, failed: 0 };
    const second = await cronLive(minute + 1);
    expect(second).toMatchObject({ ticks: 0, skipped: 0, errors: 0, arrivals: none, trains: none });
    expect(second.arrivals_age_s).toEqual(expect.any(Number));
  }, 60_000);
});
