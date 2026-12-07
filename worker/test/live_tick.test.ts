/**
 * The live publisher's tick (live.ts `runLiveTick`) against a fake R2 bucket
 * and mocked feed fetches: what it publishes, from how many fetches, and what
 * it leaves alone. The lease, the alarm and the cron re-arm run in real workerd
 * in live.test.ts.
 *
 * The golden test pins the cutover: test/fixtures/live_golden/ holds the
 * v1/arrivals.json and v1/trains.json bytes the minute run (index.ts
 * `runMinute`, before the cutover) published for the 2026-10-20 captured
 * minute (test/fixtures/observations/) on a 5-minute boundary whose clock read
 * `OBSERVED_AT`. The tick must write the same bytes from the same feeds.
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
    fetchProtobuf: async (url: string) => {
      fetchState.calls.push(url);
      if (fetchState.failUrls.has(url)) throw new Error(`mock fetch failure: ${url}`);
      return fetchState.byUrl.get(url) ?? new Uint8Array();
    },
  };
});

import { TRIP_UPDATE_FEEDS, TRIP_UPDATE_FEED_NAMES } from '../src/fetch';
import { runLiveTick } from '../src/live';
import { DISCLAIMER } from '../../shared/notice';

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
    async head(key: string) {
      const rec = store.get(key);
      return rec ? { etag: rec.etag, customMetadata: rec.customMetadata ?? {} } : null;
    },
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
