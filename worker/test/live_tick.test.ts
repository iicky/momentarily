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
import worker from '../src/index';
import { runLiveTick } from '../src/live';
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
 * `provenance`. Everything else must still match byte for byte.
 */
function goldenWithNotice(file: string): string {
  const { observed_at: observedAt, provenance, ...body } = JSON.parse(
    gunzipFile('live_golden', file).toString(),
  ) as Record<string, unknown>;
  return JSON.stringify({ observed_at: observedAt, provenance, disclaimer: DISCLAIMER, ...body });
}

interface StoredObject {
  body: string;
  etag: string;
  httpMetadata?: R2HTTPMetadata;
  customMetadata?: Record<string, string>;
}

function fakeBucket() {
  const store = new Map<string, StoredObject>();
  let seq = 0;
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
      const existing = store.get(key);
      const onlyIf = opts?.onlyIf;
      if (onlyIf instanceof Headers && onlyIf.get('If-None-Match') === '*' && existing) return null;
      if (onlyIf !== undefined && !(onlyIf instanceof Headers) && onlyIf.etagMatches !== existing?.etag) return null;
      store.set(key, {
        body,
        etag: `etag-${++seq}`,
        ...(opts?.httpMetadata ? { httpMetadata: opts.httpMetadata } : {}),
        ...(opts?.customMetadata ? { customMetadata: opts.customMetadata } : {}),
      });
      return { etag: `etag-${seq}` };
    },
  };
  return { env: { MOMENTARILY: bucket as unknown as R2Bucket }, store };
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
    expect(store.get('v1/arrivals.json')!.body).toBe(goldenWithNotice('arrivals.json.gz'));
    expect(store.get('v1/trains.json')!.body).toBe(goldenWithNotice('trains.json.gz'));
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

    expect(store.get('v1/arrivals.json')!.body).toBe(goldenWithNotice('arrivals.json.gz'));
    expect(store.get('v1/trains.json')!.body).toBe(goldenWithNotice('trains.json.gz'));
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

    expect(store.get('v1/arrivals.json')).toEqual(prior);
    expect(store.get('v1/trains.json')).toEqual(prior);
  });
});
