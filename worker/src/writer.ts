/**
 * Who writes v1/arrivals.json and v1/trains.json, and the fence that keeps it
 * to one writer across deploys.
 *
 * Two code paths can publish the two live objects: the live publisher
 * (live.ts, a Durable Object alarm every 15 s) and, with `LIVE_PUBLISHER =
 * "off"`, the minute run (index.ts). Cloudflare defers Durable Object code
 * updates by up to 300 s after a deploy, and the minute body also runs from
 * the watchdog Durable Object (watchdog.ts) with that object's own, possibly
 * old, `env`. So no publisher may decide from its own `env`. The decision is
 * one shared, durable marker in R2, `state/live_writer.json`:
 *
 *   { writer: 'live_clock' | 'minute_run', epoch, at, fenced }
 *
 * Only the cron's control step (`takeWriter`, from index.ts `scheduled`)
 * changes it, because a Cron Trigger invocation always runs the newly deployed
 * code and `env`. Each change bumps `epoch` with an etag CAS, so two control
 * steps racing on one flip make one change. An absent marker reads as
 * `live_clock` at epoch 0, the default writer.
 *
 * The fence at the write. A marker check followed by a separate put is a
 * check-then-act race: a publisher can read "mine" just before a handover and
 * put just after it. So every publish (`publishLive`) is:
 *
 *   1. head the object (its etag X);
 *   2. read the marker; stop unless it names this writer;
 *   3. put the object only if its etag is still X.
 *
 * and every handover is: CAS the marker to the new writer, then rewrite each
 * object (`fenceLiveObjects`) so its bytes, and therefore its etag, change.
 * Each published body carries `writer` and `writer_epoch`, so the rewrite
 * changes the bytes even when the data is the same (an R2 etag is the body's
 * MD5; metadata alone would not move it). Why that is enough: a put by the old
 * writer that lands after the rewrite must have read the marker before the
 * handover (else it stops at step 2), so its head (step 1) came before the
 * rewrite, so its etag X is no longer current and the put fails. A put that
 * lands before the rewrite only moves the etag again, and the rewrite retries
 * on the newer copy. Once both objects are rewritten (`fenced: true`), the old
 * writer can land nothing more on either. The new writer's own first publish
 * fences the same way. One gap: an object that does not exist yet cannot be
 * fenced (create-only puts have no etag to hold), which only matters before
 * the first publish ever.
 */

import type { Env } from './index';

export const ARRIVALS_KEY = 'v1/arrivals.json';
export const TRAINS_KEY = 'v1/trains.json';
export const LIVE_OBJECT_KEYS = [ARRIVALS_KEY, TRAINS_KEY] as const;
export const WRITER_KEY = 'state/live_writer.json';

/** Which writer owns v1/arrivals.json and v1/trains.json. */
export type LiveObjectsWriter = 'live_clock' | 'minute_run';

/** arrivals.json and trains.json are republished every 15 s: a browser may hold either 5 s at most. */
export const LIVE_CACHE_CONTROL = 'public, max-age=5';
/** R2 custom metadata on the live objects: the `observed_at` of the run that wrote it. */
const OBSERVED_AT_METADATA = 'observed_at';
/** Attempts when a concurrent write lands between a head and its put. */
const ATTEMPTS = 3;

export interface WriterMarker {
  writer: LiveObjectsWriter;
  /** Bumped on every handover. */
  epoch: number;
  /** Epoch seconds of the handover. */
  at: number;
  /** Whether both live objects have been rewritten for this epoch. */
  fenced: boolean;
}

const ABSENT: WriterMarker = { writer: 'live_clock', epoch: 0, at: 0, fenced: true };

/** The writer `env` asks for. Only the cron's control step may act on it. */
export function desiredWriter(env: Pick<Env, 'LIVE_PUBLISHER'>): LiveObjectsWriter {
  return env.LIVE_PUBLISHER === 'off' ? 'minute_run' : 'live_clock';
}

function isMarker(value: unknown): value is WriterMarker {
  if (typeof value !== 'object' || value === null) return false;
  const v = value as Record<string, unknown>;
  return (v.writer === 'live_clock' || v.writer === 'minute_run')
    && Number.isSafeInteger(v.epoch)
    && typeof v.at === 'number'
    && typeof v.fenced === 'boolean';
}

/** The marker and its etag (null when absent). Throws on a read failure or a malformed marker. */
export async function readWriter(bucket: R2Bucket): Promise<{ marker: WriterMarker; etag: string | null }> {
  const obj = await bucket.get(WRITER_KEY);
  if (obj === null) return { marker: ABSENT, etag: null };
  const value: unknown = JSON.parse(await obj.text());
  if (!isMarker(value)) throw new Error(`${WRITER_KEY} is malformed`);
  return { marker: value, etag: obj.etag };
}

/** CAS-write the marker; its new etag, or null when the CAS lost. */
async function putMarker(bucket: R2Bucket, marker: WriterMarker, etag: string | null): Promise<string | null> {
  const written = await bucket.put(WRITER_KEY, JSON.stringify(marker), {
    httpMetadata: { contentType: 'application/json', cacheControl: 'no-store' },
    onlyIf: etag === null ? new Headers({ 'If-None-Match': '*' }) : { etagMatches: etag },
  });
  return written?.etag ?? null;
}

/**
 * The cron's control step: make the marker name `desired`, fencing both live
 * objects on a handover. Idempotent and safe to run concurrently: a lost CAS
 * re-reads, and a marker whose fence did not finish (a step that died
 * midway) is fenced again. Returns the marker it leaves; throws on an R2
 * failure, leaving the marker for the next minute's step.
 */
export async function takeWriter(bucket: R2Bucket, desired: LiveObjectsWriter, nowSec: number): Promise<WriterMarker> {
  for (let attempt = 0; attempt < ATTEMPTS; attempt++) {
    let { marker, etag } = await readWriter(bucket);
    if (marker.writer !== desired) {
      const next: WriterMarker = { writer: desired, epoch: marker.epoch + 1, at: nowSec, fenced: false };
      const nextEtag = await putMarker(bucket, next, etag);
      if (nextEtag === null) continue;
      console.log(`writer: live objects handed to ${desired} (epoch ${next.epoch})`);
      marker = next;
      etag = nextEtag;
    }
    if (marker.fenced) return marker;
    await fenceLiveObjects(bucket, marker);
    const fenced: WriterMarker = { ...marker, fenced: true };
    // A lost CAS here means a later handover; the next step fences that one.
    return (await putMarker(bucket, fenced, etag)) !== null ? fenced : marker;
  }
  throw new Error('writer: marker CAS lost repeatedly');
}

/**
 * Rewrite each live object for `marker`'s epoch, unless it already carries
 * that epoch or a later one. Keeps the data, the stored Cache-Control and the
 * `observed_at` stamp; changes only `writer`/`writer_epoch`, hence the etag.
 */
export async function fenceLiveObjects(bucket: R2Bucket, marker: WriterMarker): Promise<void> {
  for (const key of LIVE_OBJECT_KEYS) {
    for (let attempt = 0; ; attempt++) {
      const obj = await bucket.get(key);
      if (obj === null) break;
      const doc = JSON.parse(await obj.text()) as Record<string, unknown>;
      const epoch = doc.writer_epoch;
      if (typeof epoch === 'number' && epoch >= marker.epoch) break;
      const written = await bucket.put(key, JSON.stringify(stampWriter(doc, marker.writer, marker.epoch)), {
        httpMetadata: { contentType: 'application/json', cacheControl: LIVE_CACHE_CONTROL },
        customMetadata: obj.customMetadata ?? {},
        onlyIf: { etagMatches: obj.etag },
      });
      if (written !== null) break;
      if (attempt + 1 >= ATTEMPTS) throw new Error(`writer: fence of ${key} lost repeatedly`);
    }
  }
}

/** `doc` with `writer` and `writer_epoch` as its last two fields. */
function stampWriter(doc: Record<string, unknown>, writer: LiveObjectsWriter, epoch: number): Record<string, unknown> {
  const { writer: _writer, writer_epoch: _epoch, ...rest } = doc;
  return { ...rest, writer, writer_epoch: epoch };
}

/** What a publish did. */
export type LivePublish = 'published' | 'newer_stored' | 'not_writer';

/**
 * Publish `doc` at `key` as `writer`: head, then the marker, then a put
 * conditional on the head's etag (see the file header for why the order
 * matters). Skipped when the marker names another writer (`not_writer`) or the
 * stored copy's `observed_at` is at or after this one's (`newer_stored`: a run
 * that fetched earlier but finished later). A stored copy without the stamp
 * counts as older. Throws on an R2 failure, a marker read included.
 */
export async function publishLive(
  bucket: R2Bucket,
  key: string,
  doc: { observed_at: number },
  writer: LiveObjectsWriter,
): Promise<LivePublish> {
  for (let attempt = 0; attempt < ATTEMPTS; attempt++) {
    const stored = await bucket.head(key);
    const { marker } = await readWriter(bucket);
    if (marker.writer !== writer) return 'not_writer';
    const storedAt = Number(stored?.customMetadata?.[OBSERVED_AT_METADATA]);
    if (Number.isSafeInteger(storedAt) && storedAt >= doc.observed_at) return 'newer_stored';
    const body = JSON.stringify(stampWriter({ ...doc }, writer, marker.epoch));
    const written = await bucket.put(key, body, {
      httpMetadata: { contentType: 'application/json', cacheControl: LIVE_CACHE_CONTROL },
      customMetadata: { [OBSERVED_AT_METADATA]: String(doc.observed_at) },
      onlyIf: stored === null ? new Headers({ 'If-None-Match': '*' }) : { etagMatches: stored.etag },
    });
    if (written !== null) return 'published';
  }
  return 'newer_stored';
}
