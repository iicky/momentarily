/**
 * The live publisher's tick (live.ts `runLiveTick`) against a fake R2 bucket
 * and mocked feed fetches: what it publishes, from how many fetches, and what
 * it leaves alone. The lease, the alarm and the cron re-arm run in real workerd
 * in live.test.ts.
 *
 * The golden tests pin both writers: test/fixtures/live_golden/ holds the
 * v1/arrivals.json and v1/trains.json bytes the minute run (index.ts
 * `runMinute`, before the live publisher) published for the 2026-10-20
 * captured minute (test/fixtures/observations/) on a 5-minute boundary whose
 * clock read `OBSERVED_AT`. The tick, and the minute run with
 * LIVE_PUBLISHER = "off", must write the same bytes from the same feeds, plus
 * the MTA notice added since.
 */

/// <reference types="node" />

import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { gunzipSync } from 'node:zlib';

import { beforeEach, describe, expect, test, vi } from 'vitest';

const fetchState = vi.hoisted(() => ({
  byUrl: new Map<string, Uint8Array>(),
  failUrls: new Set<string>(),
  calls: [] as string[],
}));

vi.mock('../src/fetch', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../src/fetch')>();
  return {
    ...actual,
    // As when the golden objects were captured: every JSON feed answers {}.
    fetchJson: async () => ({}),
    fetchProtobuf: async (url: string) => {
      fetchState.calls.push(url);
      if (fetchState.failUrls.has(url)) throw new Error(`mock fetch failure: ${url}`);
      return fetchState.byUrl.get(url) ?? new Uint8Array();
    },
  };
});

import { TRIP_UPDATE_FEEDS, TRIP_UPDATE_FEED_NAMES } from '../src/fetch';
import worker, { runMinute } from '../src/index';
import { runLiveTick } from '../src/live';
import { ALWAYS_HELD } from '../src/watchdog';
import { WRITER_KEY, takeWriter } from '../src/writer';
import { DISCLAIMER } from '../../shared/notice';
import type { Env } from '../src/index';

const HERE = dirname(fileURLToPath(import.meta.url));
/** The capture's `numbered` header timestamp: the instant the golden run's clock read. */
const OBSERVED_AT = 1_792_519_106;
const HELD = async (): Promise<boolean> => true;

const gunzipFile = (...parts: string[]): Buffer => gunzipSync(readFileSync(join(HERE, 'fixtures', ...parts)));

/**
 * A golden object as published today: the minute run's bytes plus the
 * `disclaimer` envelope field added after the cutover, right after
 * `provenance`, and the writer fence fields (writer.ts) last. Everything else
 * must still match byte for byte.
 */
function goldenWithNotice(file: string, writer: string, epoch: number): string {
  const { observed_at: observedAt, provenance, ...body } = JSON.parse(
    gunzipFile('live_golden', file).toString(),
  ) as Record<string, unknown>;
  return JSON.stringify({ observed_at: observedAt, provenance, disclaimer: DISCLAIMER, ...body, writer, writer_epoch: epoch });
}

interface StoredObject {
  body: string;
  etag: string;
  httpMetadata?: R2HTTPMetadata;
  customMetadata?: Record<string, string>;
}

/**
 * A fake R2 bucket whose etags are, as in R2, the MD5 of the body, so a
 * rewrite with the same bytes keeps its etag. `pause(key)` holds the next put
 * to `key` before it applies (its condition is checked after the pause, as R2
 * checks it at the write), until `release`; `pause(key, 'head')` holds the next
 * head of `key` the same way, before it reads the object.
 */
function fakeBucket() {
  const store = new Map<string, StoredObject>();
  const pauses = new Map<string, { reached: () => void; released: Promise<void> }>();
  const hold = async (op: string): Promise<void> => {
    const paused = pauses.get(op);
    if (paused === undefined) return;
    pauses.delete(op);
    paused.reached();
    await paused.released;
  };
  const pause = (key: string, op: 'put' | 'head' = 'put'): { reached: Promise<void>; release: () => void } => {
    let reach = (): void => {};
    let release = (): void => {};
    const reached = new Promise<void>((resolve) => {
      reach = resolve;
    });
    const released = new Promise<void>((resolve) => {
      release = resolve;
    });
    pauses.set(`${op} ${key}`, { reached: reach, released });
    return { reached, release };
  };
  const bucket = {
    async get(key: string) {
      const rec = store.get(key);
      if (!rec) return null;
      return {
        etag: rec.etag,
        httpEtag: rec.etag,
        customMetadata: rec.customMetadata ?? {},
        json: async () => JSON.parse(rec.body) as unknown,
        text: async () => rec.body,
        body: rec.body,
      };
    },
    async head(key: string) {
      await hold(`head ${key}`);
      const rec = store.get(key);
      return rec ? { etag: rec.etag, customMetadata: rec.customMetadata ?? {} } : null;
    },
    async list() {
      return { objects: [], truncated: false };
    },
    async delete() {},
    async put(
      key: string,
      body: string,
      opts?: { httpMetadata?: R2HTTPMetadata; customMetadata?: Record<string, string>; onlyIf?: R2Conditional | Headers },
    ) {
      await hold(`put ${key}`);
      const existing = store.get(key);
      const onlyIf = opts?.onlyIf;
      if (onlyIf instanceof Headers && onlyIf.get('If-None-Match') === '*' && existing) return null;
      if (onlyIf !== undefined && !(onlyIf instanceof Headers) && onlyIf.etagMatches !== existing?.etag) return null;
      const etag = createHash('md5').update(body).digest('hex');
      store.set(key, {
        body,
        etag,
        ...(opts?.httpMetadata ? { httpMetadata: opts.httpMetadata } : {}),
        ...(opts?.customMetadata ? { customMetadata: opts.customMetadata } : {}),
      });
      return { etag };
    },
  };
  return { env: { MOMENTARILY: bucket as unknown as R2Bucket }, store, pause };
}

function loadCapture(): void {
  for (const [name, url] of TRIP_UPDATE_FEEDS) {
    fetchState.byUrl.set(url, new Uint8Array(gunzipFile('observations', `${name}.pb.gz`)));
  }
}

beforeEach(() => {
  fetchState.byUrl.clear();
  fetchState.failUrls.clear();
  fetchState.calls = [];
  vi.spyOn(console, 'error').mockImplementation(() => {});
  vi.spyOn(console, 'warn').mockImplementation(() => {});
});

describe('runLiveTick', () => {
  test('publishes the bytes the minute run published for the same feeds and instant', async () => {
    loadCapture();
    const { env, store } = fakeBucket();

    const result = await runLiveTick(env, OBSERVED_AT, HELD);

    expect(result).toEqual({ observedAt: OBSERVED_AT, arrivals: 'published', trains: 'published' });
    expect(store.get('v1/arrivals.json')!.body).toBe(goldenWithNotice('arrivals.json.gz', 'live_clock', 0));
    expect(store.get('v1/trains.json')!.body).toBe(goldenWithNotice('trains.json.gz', 'live_clock', 0));
  });

  test('fetches each feed once and stamps both objects for the 15 s cadence', async () => {
    loadCapture();
    const { env, store } = fakeBucket();

    await runLiveTick(env, OBSERVED_AT, HELD);

    expect([...fetchState.calls].sort()).toEqual(TRIP_UPDATE_FEEDS.map(([, url]) => url).sort());
    for (const key of ['v1/arrivals.json', 'v1/trains.json']) {
      const rec = store.get(key)!;
      expect(rec.httpMetadata).toEqual({ contentType: 'application/json', cacheControl: 'public, max-age=5' });
      expect(rec.customMetadata).toEqual({ observed_at: String(OBSERVED_AT) });
    }
  });

  test('a partial outage publishes both objects, each naming only the feeds that decoded', async () => {
    loadCapture();
    const si = TRIP_UPDATE_FEEDS.find(([name]) => name === 'si')![1];
    fetchState.failUrls.add(si);
    const { env, store } = fakeBucket();

    await runLiveTick(env, OBSERVED_AT, HELD);

    const expected = TRIP_UPDATE_FEED_NAMES.filter((name) => name !== 'si');
    for (const key of ['v1/arrivals.json', 'v1/trains.json']) {
      const doc = JSON.parse(store.get(key)!.body) as { fresh_feeds: string[]; expected_feeds: string[] };
      expect(doc.fresh_feeds, key).toEqual(expected);
      expect(doc.expected_feeds, key).toEqual([...TRIP_UPDATE_FEED_NAMES]);
    }
  });

  test('a total outage leaves both last-good objects as they are, never an empty read', async () => {
    for (const [, url] of TRIP_UPDATE_FEEDS) fetchState.failUrls.add(url);
    const { env, store } = fakeBucket();
    const prior = { body: '{"observed_at":1}', etag: 'prior' };
    store.set('v1/arrivals.json', { ...prior });
    store.set('v1/trains.json', { ...prior });

    const result = await runLiveTick(env, OBSERVED_AT, HELD);

    expect(result).toMatchObject({ arrivals: 'no_feed', trains: 'no_feed' });
    expect(store.get('v1/arrivals.json')).toEqual(prior);
    expect(store.get('v1/trains.json')).toEqual(prior);
  });

  test('a tick never replaces a newer observed_at', async () => {
    loadCapture();
    const { env, store } = fakeBucket();
    const newer = {
      body: '{"observed_at":"newer"}',
      etag: 'newer',
      customMetadata: { observed_at: String(OBSERVED_AT + 15) },
    };
    store.set('v1/arrivals.json', { ...newer });
    store.set('v1/trains.json', { ...newer });

    const result = await runLiveTick(env, OBSERVED_AT, HELD);

    expect(result).toMatchObject({ arrivals: 'newer_stored', trains: 'newer_stored' });
    expect(store.get('v1/arrivals.json')).toEqual(newer);
    expect(store.get('v1/trains.json')).toEqual(newer);
  });

  test('a tick that lost its lease writes nothing', async () => {
    loadCapture();
    const { env, store } = fakeBucket();

    const result = await runLiveTick(env, OBSERVED_AT, async () => false);

    expect(result).toMatchObject({ arrivals: 'fenced', trains: 'fenced' });
    expect(store.size).toBe(0);
  });
});

describe('the minute run with LIVE_PUBLISHER = "off"', () => {
  /** Run the minute scheduled at `scheduledAt` with the clock at `at`. */
  async function minute(env: Env, scheduledAt: number, at: number): Promise<void> {
    vi.stubGlobal('fetch', vi.fn(async () => {
      throw new Error('network disabled');
    }));
    const nowSpy = vi.spyOn(Date, 'now').mockReturnValue(at * 1000);
    try {
      await worker.scheduled(
        { cron: '* * * * *', scheduledTime: scheduledAt * 1000 } as unknown as ScheduledController,
        env,
        { waitUntil: () => {} } as unknown as ExecutionContext,
      );
    } finally {
      nowSpy.mockRestore();
      vi.unstubAllGlobals();
    }
  }
  const BOUNDARY = Math.floor(OBSERVED_AT / 300) * 300;

  test('a boundary minute publishes the golden bytes of both objects, with the notice', async () => {
    loadCapture();
    const { env, store } = fakeBucket();

    await minute({ ...env, LIVE_PUBLISHER: 'off' }, BOUNDARY, OBSERVED_AT);

    expect(store.get('v1/arrivals.json')!.body).toBe(goldenWithNotice('arrivals.json.gz', 'minute_run', 1));
    expect(store.get('v1/trains.json')!.body).toBe(goldenWithNotice('trains.json.gz', 'minute_run', 1));
    for (const key of ['v1/arrivals.json', 'v1/trains.json']) {
      expect(store.get(key)!.customMetadata).toEqual({ observed_at: String(OBSERVED_AT) });
    }
  });

  test('arrivals every minute, trains on the 5-minute boundary only, and only when off', async () => {
    loadCapture();
    const off = fakeBucket();
    const on = fakeBucket();
    for (let m = 0; m < 5; m++) {
      await minute({ ...off.env, LIVE_PUBLISHER: 'off' }, BOUNDARY + m * 60, OBSERVED_AT + m * 60);
      await minute({ ...on.env, LIVE_PUBLISHER: 'on' }, BOUNDARY + m * 60, OBSERVED_AT + m * 60);
      const arrivals = JSON.parse(off.store.get('v1/arrivals.json')!.body) as { observed_at: number };
      const trains = JSON.parse(off.store.get('v1/trains.json')!.body) as { observed_at: number };
      expect(arrivals.observed_at).toBe(OBSERVED_AT + m * 60);
      expect(trains.observed_at).toBe(OBSERVED_AT);
    }
    expect(on.store.has('v1/arrivals.json')).toBe(false);
    expect(on.store.has('v1/trains.json')).toBe(false);
  });

  test('a total outage leaves both last-good objects as they are', async () => {
    for (const [, url] of TRIP_UPDATE_FEEDS) fetchState.failUrls.add(url);
    const { env, store } = fakeBucket();
    const prior = { body: '{"observed_at":1}', etag: 'prior' };
    store.set('v1/arrivals.json', { ...prior });
    store.set('v1/trains.json', { ...prior });

    await minute({ ...env, LIVE_PUBLISHER: 'off' }, BOUNDARY, OBSERVED_AT);

    // Not rewritten with an empty read: the control step's handover only
    // re-stamps the last-good copies for the new writer (writer.ts).
    for (const key of ['v1/arrivals.json', 'v1/trains.json']) {
      expect(JSON.parse(store.get(key)!.body), key).toEqual({ observed_at: 1, writer: 'minute_run', writer_epoch: 1 });
    }
  });
});

describe('the writer marker: handovers fenced at the write', () => {
  const BOUNDARY = Math.floor(OBSERVED_AT / 300) * 300;
  const ctx = { waitUntil: () => {} } as unknown as ExecutionContext;

  /** Run `body` with the clock at `at` and the network off. */
  async function at<T>(epochSec: number, body: () => Promise<T>): Promise<T> {
    vi.stubGlobal('fetch', vi.fn(async () => {
      throw new Error('network disabled');
    }));
    const nowSpy = vi.spyOn(Date, 'now').mockReturnValue(epochSec * 1000);
    try {
      return await body();
    } finally {
      nowSpy.mockRestore();
      vi.unstubAllGlobals();
    }
  }
  const cron = (env: Env, scheduledAt: number): Promise<void> =>
    worker.scheduled({ cron: '* * * * *', scheduledTime: scheduledAt * 1000 } as unknown as ScheduledController, env, ctx);
  const doc = (store: Map<string, StoredObject>, key: string): Record<string, unknown> =>
    JSON.parse(store.get(key)!.body) as Record<string, unknown>;
  const OFF = { LIVE_PUBLISHER: 'off' };

  test('a live tick paused after its marker check cannot land once the off minute run has taken the marker, even with newer data', async () => {
    loadCapture();
    const { env, store, pause } = fakeBucket();
    await runLiveTick(env, OBSERVED_AT - 15, HELD);
    // The tick reads the marker (live_clock) and stops just before its put.
    const paused = pause('v1/arrivals.json');
    const tick = runLiveTick(env, OBSERVED_AT + 10, HELD);
    await paused.reached;

    await at(OBSERVED_AT, () => cron({ ...env, ...OFF }, BOUNDARY));
    expect(doc(store, WRITER_KEY)).toMatchObject({ writer: 'minute_run', epoch: 1, fenced: true });

    paused.release();
    expect(await tick).toMatchObject({ arrivals: 'not_writer', trains: 'not_writer' });
    expect(store.get('v1/arrivals.json')!.body).toBe(goldenWithNotice('arrivals.json.gz', 'minute_run', 1));
    expect(store.get('v1/trains.json')!.body).toBe(goldenWithNotice('trains.json.gz', 'minute_run', 1));
  });

  test('a live tick paused at its head cannot land after the handover: its marker check comes after the head', async () => {
    loadCapture();
    const { env, store, pause } = fakeBucket();
    await runLiveTick(env, OBSERVED_AT - 15, HELD);
    const paused = pause('v1/trains.json', 'head');
    const tick = runLiveTick(env, OBSERVED_AT + 70, HELD);
    await paused.reached;

    await at(OBSERVED_AT + 60, () => cron({ ...env, ...OFF }, BOUNDARY + 60));
    paused.release();

    expect(await tick).toMatchObject({ trains: 'not_writer' });
    expect(doc(store, 'v1/trains.json')).toMatchObject({ observed_at: OBSERVED_AT - 15, writer: 'minute_run', writer_epoch: 1 });
  });

  test('off the 5-minute boundary, where the minute run publishes no trains, the handover fence alone stops a paused trains put', async () => {
    loadCapture();
    const { env, store, pause } = fakeBucket();
    await runLiveTick(env, OBSERVED_AT - 15, HELD);
    const paused = pause('v1/trains.json');
    const tick = runLiveTick(env, OBSERVED_AT + 70, HELD);
    await paused.reached;

    await at(OBSERVED_AT + 60, () => cron({ ...env, ...OFF }, BOUNDARY + 60));
    paused.release();

    expect(await tick).toMatchObject({ arrivals: 'published', trains: 'not_writer' });
    expect(doc(store, 'v1/trains.json')).toMatchObject({ observed_at: OBSERVED_AT - 15, writer: 'minute_run', writer_epoch: 1 });
  });

  test('flipped back on: a minute run paused after its marker check cannot land once the live publisher holds the marker, even with newer data', async () => {
    loadCapture();
    const { env, store, pause } = fakeBucket();
    await at(OBSERVED_AT, () => cron({ ...env, ...OFF }, BOUNDARY));
    // An old "off" watchdog minute, observing later than the live tick below.
    const paused = pause('v1/arrivals.json');
    let stale: Promise<void> = Promise.resolve();
    await at(OBSERVED_AT + 50, async () => {
      stale = runMinute((BOUNDARY + 60) * 1000, { ...env, ...OFF }, ctx, 'alarm', ALWAYS_HELD);
      await paused.reached;
      // The "on" deploy's cron control step, then the live publisher's tick.
      await takeWriter(env.MOMENTARILY, 'live_clock', OBSERVED_AT + 20);
      expect(await runLiveTick(env, OBSERVED_AT + 20, HELD)).toMatchObject({ arrivals: 'published', trains: 'published' });
      paused.release();
      await stale;
    });

    for (const key of ['v1/arrivals.json', 'v1/trains.json']) {
      expect(doc(store, key), key).toMatchObject({ observed_at: OBSERVED_AT + 20, writer: 'live_clock', writer_epoch: 2 });
    }
  });

  test('an old "off" watchdog minute after the "on" handover neither takes the marker nor publishes', async () => {
    loadCapture();
    const { env, store } = fakeBucket();
    await at(OBSERVED_AT, () => cron({ ...env, ...OFF }, BOUNDARY));
    await takeWriter(env.MOMENTARILY, 'live_clock', OBSERVED_AT + 20);
    await runLiveTick(env, OBSERVED_AT + 20, HELD);
    const before = ['v1/arrivals.json', 'v1/trains.json', WRITER_KEY].map((key) => store.get(key)!.body);

    await at(OBSERVED_AT + 60, () => runMinute((BOUNDARY + 60) * 1000, { ...env, ...OFF }, ctx, 'alarm', ALWAYS_HELD));

    expect(['v1/arrivals.json', 'v1/trains.json', WRITER_KEY].map((key) => store.get(key)!.body)).toEqual(before);
  });

  test('two minute runs racing on one flip hand over once', async () => {
    loadCapture();
    const { env, store } = fakeBucket();
    await runLiveTick(env, OBSERVED_AT - 15, HELD);

    await at(OBSERVED_AT, () => Promise.all([cron({ ...env, ...OFF }, BOUNDARY), cron({ ...env, ...OFF }, BOUNDARY)]));

    expect(doc(store, WRITER_KEY)).toMatchObject({ writer: 'minute_run', epoch: 1, fenced: true });
    for (const key of ['v1/arrivals.json', 'v1/trains.json']) {
      expect(doc(store, key), key).toMatchObject({ observed_at: OBSERVED_AT, writer: 'minute_run', writer_epoch: 1 });
    }
  });

  test('a handover whose fence did not finish is fenced by the next control step; the rewrite moves each etag and keeps the data', async () => {
    loadCapture();
    const { env, store } = fakeBucket();
    await runLiveTick(env, OBSERVED_AT - 15, HELD);
    const before = new Map(['v1/arrivals.json', 'v1/trains.json'].map((key) => [key, store.get(key)!]));
    // A control step that died between its marker write and its fence.
    store.set(WRITER_KEY, { body: JSON.stringify({ writer: 'minute_run', epoch: 1, at: OBSERVED_AT, fenced: false }), etag: 'm1' });

    expect(await takeWriter(env.MOMENTARILY, 'minute_run', OBSERVED_AT)).toMatchObject({ epoch: 1, fenced: true });

    for (const [key, old] of before) {
      const now = store.get(key)!;
      expect(now.etag, key).not.toBe(old.etag);
      expect(now.customMetadata, key).toEqual(old.customMetadata);
      const { writer, writer_epoch: epoch, ...data } = JSON.parse(now.body) as Record<string, unknown>;
      const { writer: _w, writer_epoch: _e, ...oldData } = JSON.parse(old.body) as Record<string, unknown>;
      expect({ writer, epoch }, key).toEqual({ writer: 'minute_run', epoch: 1 });
      expect(data, key).toEqual(oldData);
    }
  });
});
