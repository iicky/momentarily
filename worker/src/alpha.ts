/**
 * Rolling HMM posterior per route, persisted in R2.
 *
 * Lives at r2://momentarily/state/alpha.json. Read at the start of each tick,
 * advanced through the forward filter for every observed route, written back
 * at the end.
 */

import type { FilterState, PublishedState } from './hmm';
import { conditionalPut } from './r2';
import type { VersionedRead } from './r2';

const ALPHA_KEY = 'state/alpha.json';

export interface RouteRoll {
  filter: FilterState;
  published: PublishedState;
  // primary_alert_type observed at the moment filter.regime_entered_at was last
  // advanced. null when no alert was active then. Threaded into TransitionRecord
  // so the trainer can segment dwell distributions by cause.
  alert_type_at_entry: string | null;
  // The published route condition this tick and the epoch second it began — the
  // alert read (snapshot.resolveAlertCondition) and its own regime clock.
  // published_condition is carried so the next tick can detect a change and
  // back-date condition_entered_at to the onset; condition_entered_at is what
  // route_status.condition_entered_at publishes on the alerts arm. Both
  // optional for back-compat with alpha.json written before they shipped and for
  // hand-built test rolls; the Worker populates them every tick.
  published_condition?: string;
  condition_entered_at?: number | null;
  // LEGACY, read-only: the onset primary alert type of the published clock,
  // written by deploys whose published condition was the severe-only grade and
  // served the climatology off it. Nothing writes it now; severeClock() reads it
  // once to seed severe_alert_type_at_entry on such a roll.
  condition_alert_type_at_entry?: string | null;
  // The same clock over the canonical SEVERE-ONLY grade (snapshot.
  // resolveAlertCondition's severe_condition), which is what the recovery
  // climatology serves on. The published condition also reads plain delays as
  // disrupted, but the climatology is fitted on severe-truth episodes only,
  // timed from the severe onset and keyed by the primary alert type there — so
  // a Delays -> Severe Delays escalation must restart this clock even though
  // the published condition stays disrupted throughout. Absent on rolls
  // written before the published rule took plain delays in; severeClock()
  // seeds them from the published fields, which were the severe grade then.
  severe_condition?: string;
  severe_entered_at?: number | null;
  severe_alert_type_at_entry?: string | null;
}

export interface AlphaState {
  /** Which params.json trained_at produced these posteriors (for audit). */
  params_version: number;
  /** Last tick when alpha was advanced. */
  updated_at: number;
  /** filter + published state per route_id */
  routes: Record<string, RouteRoll>;
}

export function emptyAlphaState(): AlphaState {
  return { params_version: 0, updated_at: 0, routes: {} };
}

/** One alert-condition clock: the state, when it began, its onset alert type. */
export interface ConditionClock {
  condition: string | undefined;
  entered_at: number | null | undefined;
  alert_type_at_entry: string | null | undefined;
}

/** The published-condition clock a roll carries. */
export function publishedClock(prev: RouteRoll | undefined): ConditionClock | undefined {
  if (!prev) return undefined;
  return {
    condition: prev.published_condition,
    entered_at: prev.condition_entered_at,
    alert_type_at_entry: prev.condition_alert_type_at_entry,
  };
}

/**
 * The severe-only clock a roll carries. A roll written before severe_condition
 * existed was written under the severe-only published rule, so its published
 * fields ARE the severe clock — seeding from them keeps an in-flight severe
 * incident's onset across the deploy instead of restarting it.
 */
export function severeClock(prev: RouteRoll | undefined): ConditionClock | undefined {
  if (!prev) return undefined;
  if (prev.severe_condition === undefined) return publishedClock(prev);
  return {
    condition: prev.severe_condition,
    entered_at: prev.severe_entered_at,
    alert_type_at_entry: prev.severe_alert_type_at_entry,
  };
}

/**
 * An alert-condition clock's onset: back-date to when the current graded state
 * began. Only the alerts arm carries an honest clock — 'not_scheduled'
 * (schedule) and 'unknown' have no onset, so null there. On the alerts arm the
 * clock holds while the graded state is unchanged from the previous tick, and
 * restarts at `observedAt` on a state change, on a route's first tick (no prev
 * clock), or on return from a null-clock tick. Named because the back-dating
 * rule is not obvious from the inlined expression, and it is a test seam for
 * the alpha-loop behavior. Used for both the published and the severe clock.
 */
export function alertConditionOnset(
  prev: ConditionClock | undefined,
  condition: string,
  observedAt: number,
): number | null {
  if (condition === 'not_scheduled' || condition === 'unknown') return null;
  return prev?.condition === condition && prev?.entered_at != null
    ? prev.entered_at
    : observedAt;
}

/**
 * The primary alert type at the moment a clock (alertConditionOnset) last
 * restarted — the ONSET primary alert type. Keyed to the SAME restart predicate
 * so the type and the clock move together: captured when a new graded condition
 * begins (or there is no prior clock), carried while the condition holds, null
 * on schedule/unknown. On the severe clock this is what the recovery
 * climatology serves on, matching the (route, alert_type) key the trainer fit
 * each episode's duration under at its onset.
 *
 * A LEGACY in-flight clock — entered_at present (from an earlier deploy) but
 * no onset type recorded — hits the carry branch and returns null: the true
 * onset type was never recorded, so the climatology withholds
 * (correct-or-nothing, its ethos everywhere) rather than guess the drifting
 * current primary. It self-heals on the next clock restart, which captures the
 * current primary as the new onset type.
 */
export function alertConditionTypeAtOnset(
  prev: ConditionClock | undefined,
  condition: string,
  primaryAlertType: string | null,
): string | null {
  if (condition === 'not_scheduled' || condition === 'unknown') return null;
  return prev?.condition === condition && prev?.entered_at != null
    ? (prev.alert_type_at_entry ?? null)
    : primaryAlertType;
}

/** The alert-condition clock fields a tick writes onto a route's roll. */
export type AlertClockFields = Pick<
  RouteRoll,
  | 'published_condition'
  | 'condition_entered_at'
  | 'severe_condition'
  | 'severe_entered_at'
  | 'severe_alert_type_at_entry'
>;

/**
 * Advance both alert-condition clocks one tick: the published one (the badge's
 * condition_entered_at) and the severe-only one the recovery climatology serves
 * on. `publishedCondition`/`severeCondition` are this tick's
 * snapshot.resolveAlertCondition outputs; `primaryAlertType` is this tick's
 * primary. The two clocks restart independently, so a Delays -> Severe Delays
 * escalation restarts the severe clock while the badge clock holds.
 */
export function advanceAlertClocks(
  prev: RouteRoll | undefined,
  publishedCondition: string,
  severeCondition: string,
  primaryAlertType: string | null,
  observedAt: number,
): AlertClockFields {
  const prevSevere = severeClock(prev);
  return {
    published_condition: publishedCondition,
    condition_entered_at: alertConditionOnset(
      publishedClock(prev),
      publishedCondition,
      observedAt,
    ),
    severe_condition: severeCondition,
    severe_entered_at: alertConditionOnset(prevSevere, severeCondition, observedAt),
    severe_alert_type_at_entry: alertConditionTypeAtOnset(
      prevSevere,
      severeCondition,
      primaryAlertType,
    ),
  };
}

// Posterior weight placed on the old argmax when reseeding across a params
// swap. High enough that the predict step doesn't flip the regime on its own,
// low enough that one tick of contrary evidence can.
const RESEED_PROB = 0.7;

/**
 * Reseed a roll for freshly published params: the posterior numbers are stale
 * (filtered under the old emissions) and get replaced with a soft one-hot on
 * the old argmax, but the regime clock and its cause are observation-derived
 * facts and carry over. Recovery predictions condition on regime age, so
 * zeroing the clock on every retrain would reset long-running regimes to
 * fresh-regime optimism.
 */
export function reseedForNewParams(roll: RouteRoll): RouteRoll {
  const probs = roll.filter.probabilities;
  let argmax = 0;
  for (let i = 1; i < probs.length; i += 1) {
    if (probs[i]! > probs[argmax]!) argmax = i;
  }
  const rest = (1 - RESEED_PROB) / (probs.length - 1);
  const reseeded = probs.map((_p, i) => (i === argmax ? RESEED_PROB : rest)) as [
    number,
    number,
    number,
  ];
  return {
    filter: {
      probabilities: reseeded,
      regime_entered_at: roll.filter.regime_entered_at,
      last_updated_at: roll.filter.last_updated_at,
    },
    published: roll.published,
    alert_type_at_entry: roll.alert_type_at_entry,
    // The alert-derived condition clock is observation-derived, like the regime
    // clock above — carry it across the params swap rather than resetting onset.
    // Spread conditionally so an older roll without these fields stays absent
    // (exactOptionalPropertyTypes forbids an explicit undefined here).
    ...(roll.published_condition !== undefined
      ? { published_condition: roll.published_condition }
      : {}),
    ...(roll.condition_entered_at !== undefined
      ? { condition_entered_at: roll.condition_entered_at }
      : {}),
    ...(roll.condition_alert_type_at_entry !== undefined
      ? { condition_alert_type_at_entry: roll.condition_alert_type_at_entry }
      : {}),
    ...(roll.severe_condition !== undefined
      ? { severe_condition: roll.severe_condition }
      : {}),
    ...(roll.severe_entered_at !== undefined
      ? { severe_entered_at: roll.severe_entered_at }
      : {}),
    ...(roll.severe_alert_type_at_entry !== undefined
      ? { severe_alert_type_at_entry: roll.severe_alert_type_at_entry }
      : {}),
  };
}

/**
 * R2 custom metadata on alpha.json: the tick (`scheduled_at`, epoch seconds)
 * whose run wrote it. Metadata rather than a body field, so the object's bytes
 * are what they were before the field existed.
 */
const TICK_METADATA = 'tick';

export interface AlphaRead extends VersionedRead<AlphaState> {
  /**
   * The tick that last advanced the filter, or null when unknown (absent,
   * or written before the metadata existed).
   */
  tick: number | null;
}

export async function readAlphaState(bucket: R2Bucket): Promise<AlphaRead> {
  const obj = await bucket.get(ALPHA_KEY);
  if (!obj) return { state: emptyAlphaState(), etag: null, tick: null };
  const stamp = Number(obj.customMetadata?.[TICK_METADATA]);
  const tick = Number.isSafeInteger(stamp) ? stamp : null;
  try {
    return { state: (await obj.json()) as AlphaState, etag: obj.etag, tick };
  } catch (err) {
    console.error('alpha.json parse failed; resetting:', err);
    return { state: emptyAlphaState(), etag: obj.etag, tick };
  }
}

/**
 * Write alpha.json with compare-and-swap on `etag` (from readAlphaState),
 * stamped with `tick`, the `scheduled_at` this write advanced the filter for.
 * Returns false when a concurrent tick already advanced the object.
 */
export async function writeAlphaState(
  bucket: R2Bucket,
  state: AlphaState,
  etag: string | null,
  tick: number,
): Promise<boolean> {
  return conditionalPut(
    bucket,
    ALPHA_KEY,
    JSON.stringify(state),
    etag,
    { contentType: 'application/json', cacheControl: 'no-store' },
    { [TICK_METADATA]: String(tick) },
  );
}
