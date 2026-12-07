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

import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { gunzipSync } from 'node:zlib';

import { build } from 'esbuild';
import { Miniflare } from 'miniflare';
import type { MiniflareOptions } from 'miniflare';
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

/** Miniflare options for the harness: `vars` are the Worker's [vars]; `persist`, a directory, keeps storage across `setOptions`. */
function options(vars: Record<string, string>, persist?: string): MiniflareOptions {
  return {
    modules: true,
    script,
    // The newest date this Miniflare's workerd knows; production is 2026-05-13.
    compatibilityDate: '2024-12-30',
    durableObjects: { LIVE_CLOCK: { className: 'HarnessLiveClock', useSQLite: true } },
    r2Buckets: ['MOMENTARILY'],
    bindings: vars,
    outboundService: answerUpstream,
    ...(persist !== undefined ? { durableObjectsPersist: persist, r2Persist: persist } : {}),
  };
}

async function start(vars: Record<string, string> = {}, persist?: string): Promise<Miniflare> {
  mf = new Miniflare(options(vars, persist));
  await harness(mf, `offset?ms=${BASE + 4_000 - Date.now()}`);
  return mf;
}

/** Deploy the same code with other [vars]: workerd restarts, persisted storage stays. */
async function redeploy(m: Miniflare, vars: Record<string, string>, persist: string): Promise<void> {
  await m.setOptions(options(vars, persist));
  await harness(m, `offset?ms=${BASE + 4_000 - Date.now()}`);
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

  test('the cron restores a missing or stale alarm, due at once, and leaves a live one alone', async () => {
    const m = await start();
    const worker = await m.getWorker();
    const cron = async (): Promise<void> => {
      await worker.scheduled({ scheduledTime: new Date(), cron: '* * * * *' });
    };
    /** The cron awaits its re-arm call, so the alarm has landed when it returns. */
    const expectDueNow = async (): Promise<void> => {
      const after = await state(m);
      expect(after.alarm).toBeGreaterThanOrEqual(BASE + 4_000);
      expect(after.alarm).toBeLessThanOrEqual(after.now);
    };

    await harness(m, 'delete-alarm');
    await cron();
    await expectDueNow();

    await harness(m, `set-alarm?at=${BASE - 60_000}`); // a minute overdue
    await cron();
    await expectDueNow();

    const live = BASE + 11_000; // due in 7 s: left as it is
    await harness(m, `set-alarm?at=${live}`);
    await cron();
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

describe('LIVE_PUBLISHER: the forward-revert switch', () => {
  const OFF = { LIVE_PUBLISHER: 'off' };
  const ON = { LIVE_PUBLISHER: 'on' };
  /** A 5-minute boundary's cron instant near the real clock, and a minute off it. */
  const BOUNDARY_MS = Math.floor(Date.now() / 300_000) * 300_000 + 19_000;
  const OFF_BOUNDARY_MS = BOUNDARY_MS + 60_000;

  let dir: string | null = null;
  afterEach(() => {
    if (dir !== null) rmSync(dir, { recursive: true, force: true });
    dir = null;
  });
  const persistDir = (): string => {
    dir = mkdtempSync(join(tmpdir(), 'live-switch-'));
    return dir;
  };

  /** Run the cron for `scheduledMs` and return its health record's writer. */
  async function cron(m: Miniflare, scheduledMs: number): Promise<string> {
    await (await m.getWorker()).scheduled({ scheduledTime: new Date(scheduledMs), cron: '* * * * *' });
    const r2 = await m.getR2Bucket('MOMENTARILY');
    const listed = await r2.list({ prefix: 'archive/health/' });
    const key = listed.objects.map((o) => o.key).find((k) => k.includes(`/${scheduledMs / 1000}-`));
    expect(key, `health record of ${scheduledMs}`).toBeDefined();
    return (JSON.parse(await (await r2.get(key!))!.text()) as { live_objects_writer: string }).live_objects_writer;
  }

  /** Whether each live object changed since `before`. */
  async function rewritten(m: Miniflare, before: Record<string, Published | null>): Promise<Record<string, boolean>> {
    const after = await published(m);
    return Object.fromEntries(LIVE_KEYS.map((key) => [key, after[key]?.etag !== before[key]?.etag]));
  }

  test('off: the minute run writes both objects on their old cadence; the live publisher writes nothing, clears its alarm, and the cron does not re-arm it', async () => {
    const m = await start(OFF);
    await harness(m, `set-alarm?at=${BASE + 11_000}`);
    await harness(m, 'alarm');
    expect((await state(m)).alarm).toBeNull();
    expect(upstream.gtfsrtRequests).toBe(0);
    expect(await published(m)).toEqual({ 'v1/arrivals.json': null, 'v1/trains.json': null });

    expect(await cron(m, BOUNDARY_MS)).toBe('minute_run');
    expect((await state(m)).alarm).toBeNull();
    const boundary = await published(m);
    for (const key of LIVE_KEYS) expect(boundary[key], key).toMatchObject({ cacheControl: 'public, max-age=5' });

    await sleep(1_100); // observed_at has 1 s resolution
    expect(await cron(m, OFF_BOUNDARY_MS)).toBe('minute_run');
    // Arrivals every minute, trains on the 5-minute boundary only.
    expect(await rewritten(m, boundary)).toEqual({ 'v1/arrivals.json': true, 'v1/trains.json': false });
    expect((await state(m)).alarm).toBeNull();
  }, 60_000);

  test('on: the minute run writes neither object and says the live publisher is the writer', async () => {
    const m = await start(ON);
    expect(await cron(m, BOUNDARY_MS)).toBe('live_clock');
    expect(await published(m)).toEqual({ 'v1/arrivals.json': null, 'v1/trains.json': null });
  }, 60_000);

  test('flipped off: the next wake writes nothing and stops, and the first minute run after the deploy writes both', async () => {
    const persist = persistDir();
    const m = await start(ON, persist);
    await harness(m, 'alarm');
    const before = await published(m);
    for (const key of LIVE_KEYS) expect(before[key], key).not.toBeNull();
    expect((await state(m)).alarm).not.toBeNull();

    await redeploy(m, OFF, persist);
    const requests = upstream.gtfsrtRequests;
    await harness(m, 'alarm'); // the stored alarm fires once more, on the new code
    expect(upstream.gtfsrtRequests).toBe(requests);
    expect(await rewritten(m, before)).toEqual({ 'v1/arrivals.json': false, 'v1/trains.json': false });
    expect((await state(m)).alarm).toBeNull();

    await sleep(1_100);
    expect(await cron(m, BOUNDARY_MS)).toBe('minute_run');
    expect(await rewritten(m, before)).toEqual({ 'v1/arrivals.json': true, 'v1/trains.json': true });
  }, 60_000);

  test('flipped on: the first minute run after the deploy writes neither object and arms an alarm due at once, whose wake writes both', async () => {
    const persist = persistDir();
    const m = await start(OFF, persist);
    expect(await cron(m, BOUNDARY_MS)).toBe('minute_run');
    const before = await published(m);
    for (const key of LIVE_KEYS) expect(before[key], key).not.toBeNull();

    await redeploy(m, ON, persist);
    expect(await cron(m, OFF_BOUNDARY_MS)).toBe('live_clock');
    expect(await rewritten(m, before)).toEqual({ 'v1/arrivals.json': false, 'v1/trains.json': false });
    const armed = await state(m);
    expect(armed.alarm).not.toBeNull();
    expect(armed.alarm).toBeLessThanOrEqual(armed.now);

    await sleep(1_100);
    await harness(m, 'alarm');
    expect(await rewritten(m, before)).toEqual({ 'v1/arrivals.json': true, 'v1/trains.json': true });
  }, 60_000);
});
