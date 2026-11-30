/**
 * The published snapshot withholds curve-fitted recovery; the grading stream
 * does not.
 *
 * Decision 2026-09-08: the 2026-09-04 review
 * (docs/review/2026-09-04-shadow-hmm/memo.md) graded recovery_minutes wrong —
 * causal skill -1.70 against a pre-window duration climatology, PIT 0.17, IQR
 * coverage 0.03-0.06 — so an estimate off a fitted dwell curve is not
 * published. What IS published is the deterministic schedule countdown, and
 * the fact that something was withheld.
 *
 * These tests pin the observable contract on both surfaces of one tick: the
 * document a consumer fetches, and the JSONL row the grader reads.
 */

import Ajv2020 from 'ajv/dist/2020';
import { describe, expect, test } from 'vitest';

import schema from '../../schema/snapshot.schema.json';
import type { RouteRoll } from '../src/alpha';
import { advanceAlertClocks } from '../src/alpha';
import { deriveRouteSnapshots } from '../src/derive';
import { buildPredictionRows, writePredictions } from '../src/grading';
import { PUBLISHED_RULE_VERSION } from '../src/mapping';
import type { RecoveryBaselineDoc, TrainedParams } from '../src/params';
import { parseTrainedParams } from '../src/params';
import type { Inference, Snapshot } from '../src/snapshot';
import { TICK_SECONDS, buildSnapshot, projectInference, resolveAlertCondition } from '../src/snapshot';

const ajv = new Ajv2020({ allErrors: true, strict: false });
const validate = ajv.compile(schema);

const NOW = 1_700_000_000;
const MIN = 60;
const HOUR = 3600;

// Heavy-tailed movement dwell fixtures, as in movement_recovery.test.ts.
const DISRUPTED_CURVE = Array.from({ length: 21 }, (_, i) => Math.round(120 * 1.35 ** i));
const NORMAL_CURVE = Array.from({ length: 21 }, (_, i) => Math.round(600 * 1.55 ** i));

function trained(routeIds: string[]): TrainedParams | null {
  const routes: Record<string, unknown> = {};
  const dwell_movement: Record<string, unknown> = {};
  for (const id of routeIds) {
    routes[id] = {
      transition: [
        [0.95, 0.04, 0.01],
        [0.08, 0.9, 0.02],
        [0.02, 0.1, 0.88],
      ],
      initial: [0.9, 0.08, 0.02],
      emissions: {
        poisson_lambda: [0.3, 4.0, 12.0],
        gamma_alpha: [1.0, 3.0, 6.0],
        gamma_beta: [2.0, 0.4, 0.2],
        bernoulli_p: [0.001, 0.05, 0.95],
        bernoulli_p_delays: [0.02, 0.6, 0.35],
        bernoulli_p_service_change: [0.02, 0.6, 0.4],
      },
    };
    dwell_movement[id] = {
      normal: { n: 40, q25_sec: 5368, median_sec: 48025, q75_sec: 429662, curve_sec: NORMAL_CURVE },
      disrupted: { n: 30, q25_sec: 538, median_sec: 2413, q75_sec: 10819, curve_sec: DISRUPTED_CURVE },
    };
  }
  return parseTrainedParams({
    schema_version: '1',
    trained_at: NOW,
    routes,
    dwell_movement,
  });
}

function alertEntity(opts: {
  id: string;
  alertType: string;
  route: string;
  periods: Array<{ start: number; end?: number }>;
}): unknown {
  return {
    id: opts.id,
    alert: {
      active_period: opts.periods,
      informed_entity: [
        {
          agency_id: 'MTASBWY',
          route_id: opts.route,
          'transit_realtime.mercury_entity_selector': { sort_order: `MTASBWY:${opts.route}:10` },
        },
      ],
      header_text: { translation: [{ text: `${opts.alertType} on ${opts.route}`, language: 'en' }] },
      'transit_realtime.mercury_alert': { alert_type: opts.alertType },
    },
  };
}

function disruptedRoll(): RouteRoll {
  return {
    filter: {
      probabilities: [0.000004, 0.999992, 0.000004],
      regime_entered_at: NOW - 3 * HOUR,
      last_updated_at: NOW,
    },
    published: { label: 'disrupted', pending_state: 'disrupted', pending_streak: 5, last_updated_at: NOW },
    alert_type_at_entry: 'Delays',
  };
}

/**
 * One tick carrying both arms at once: J is movement-sourced (a fitted curve)
 * and M is schedule-sourced (a real-time alert plus an announced resume 20
 * minutes out, the shape scheduleRecovery keys off).
 */
function tick(): { snapshot: Snapshot; full: Map<string, Inference> } {
  const full = new Map<string, Inference>();
  const snapshot = buildSnapshot({
    generatedAt: NOW,
    alertsFreshness: NOW,
    routeSnapshots: deriveRouteSnapshots(
      {
        entity: [
          alertEntity({
            id: 'lmm:alert:535417',
            alertType: 'Delays',
            route: 'J',
            periods: [{ start: NOW - 2 * HOUR }],
          }),
          alertEntity({
            id: 'lmm:planned_work:19830',
            alertType: 'Planned - Part Suspended',
            route: 'M',
            periods: [{ start: NOW - 3 * HOUR, end: NOW + 20 * MIN }],
          }),
        ],
      },
      NOW,
    ),
    rolls: { J: disruptedRoll(), M: disruptedRoll() },
    trainedParams: trained(['J', 'M']),
    tickSeconds: TICK_SECONDS,
    movementStates: {
      observed_at: NOW - 300,
      regimes: {
        J: { state: 'disrupted', entered_at: NOW - 30 * MIN },
        M: { state: 'disrupted', entered_at: NOW - 40 * MIN },
      },
    },
    vehicleFreshFeeds: [],
    vehicleExpectedFeeds: [],
    fullInferences: full,
  });
  return { snapshot, full };
}

describe('published snapshot withholds fitted recovery, grading stream keeps it', () => {
  test('a movement-sourced inference publishes no recovery numbers, and says so', () => {
    const { snapshot, full } = tick();
    const inf = snapshot.route_status.J!.recovery!;

    expect(inf.recovery_source).toBe('movement');
    expect(inf.recovery_minutes).toBeNull();
    expect(inf.recovery_minutes_low).toBeNull();
    expect(inf.recovery_minutes_high).toBeNull();
    expect(inf.recovery_withheld).toBe('pending_validation');

    // Withheld, not absent: the estimate existed this tick.
    const graded = full.get('J')!;
    expect(graded.recovery_minutes).toBeGreaterThan(0);

    // And the document is still a valid published snapshot.
    expect(validate(snapshot), JSON.stringify(validate.errors, null, 2)).toBe(true);
  });

  test('a schedule-sourced inference is untouched: a countdown carries no fit', () => {
    const { snapshot, full } = tick();
    const inf = snapshot.route_status.M!.recovery!;
    const graded = full.get('M')!;

    expect(inf.recovery_source).toBe('schedule');
    expect(inf.recovery_withheld).toBeNull();
    expect(inf.recovery_minutes).toBe(20);
    expect(inf.recovery_minutes_low).toBe(graded.recovery_minutes_low);
    expect(inf.recovery_minutes_high).toBe(graded.recovery_minutes_high);
    expect(inf.resumes_at).toBe(NOW + 20 * MIN);
  });

  test('the same tick grades on the full numbers: they reach the JSONL row', async () => {
    const { snapshot, full } = tick();
    const rows = buildPredictionRows({
      ts: NOW,
      routeStatuses: snapshot.route_status,
      inferences: full,
      paramsVersion: NOW,
      movementRegimes: { J: { entered_at: NOW - 30 * MIN } },
      movementCounts: new Map(),
    });

    const puts: Array<{ key: string; body: string }> = [];
    const bucket = {
      put: async (key: string, body: string) => {
        puts.push({ key, body });
      },
    } as unknown as R2Bucket;
    await writePredictions(bucket, NOW, `${NOW}-${NOW * 1000}`, rows);

    expect(puts).toHaveLength(1);
    const written = puts[0]!.body
      .split('\n')
      .map((line) => JSON.parse(line) as Record<string, unknown>);
    const jRow = written.find((r) => r.route === 'J')!;
    const jGraded = full.get('J')!;

    // The grader sees the numbers the public block withheld — this is the whole
    // point of the projection being a projection.
    expect(jRow.recovery_source).toBe('movement');
    expect(jRow.recovery_minutes).toBe(jGraded.recovery_minutes);
    expect(jRow.recovery_minutes_low).toBe(jGraded.recovery_minutes_low);
    expect(jRow.recovery_minutes_high).toBe(jGraded.recovery_minutes_high);
    expect(typeof jRow.recovery_minutes).toBe('number');
    expect(jRow.p_normal_in_30min).toBe(jGraded.p_normal_in_30min);
    // No withheld marker on the grading contract: the row is never partial.
    expect('recovery_withheld' in jRow).toBe(false);
    // The published context it is graded against comes from the same tick.
    expect(jRow.published_condition).toBe(snapshot.route_status.J!.condition);
    // Every row names the published-condition rule it was produced under, so
    // the review grades a window straddling a rule change per row.
    expect(written.every((r) => r.published_rule === PUBLISHED_RULE_VERSION)).toBe(true);
  });

  test('graduation republishes the fitted numbers; withholding nulls them', () => {
    const { snapshot, full } = tick();
    const graded = full.get('J')!;
    // What buildSnapshot attaches with PUBLISH_FITTED_RECOVERY flipped on: the
    // fitted recovery numbers come back verbatim.
    const graduated = projectInference(graded, null, true);
    expect(graduated.recovery_minutes).toBe(graded.recovery_minutes);
    expect(graduated.recovery_minutes_low).toBe(graded.recovery_minutes_low);
    expect(graduated.recovery_minutes_high).toBe(graded.recovery_minutes_high);
    expect(graduated.recovery_source).toBe(graded.recovery_source);
    // No withheld marker once the numbers publish.
    expect('recovery_withheld' in graduated).toBe(false);
    // The climatology fields are null on a non-climatology row.
    expect(graduated.recovery_baseline_n).toBeNull();
    expect(graduated.recovery_baseline_level).toBeNull();

    // Withholding is the difference: the fitted numbers go null and the marker
    // says why.
    const withheld = projectInference(graded, null, false);
    expect(withheld.recovery_minutes).toBeNull();
    expect(withheld.recovery_withheld).toBe('pending_validation');

    // A schedule row keeps every recovery number either way — it had no fit to
    // withhold; the gate only decides whether it carries the marker.
    const scheduleGraded = full.get('M')!;
    const scheduleWithheld = projectInference(scheduleGraded, null, false);
    expect(scheduleWithheld.recovery_minutes).toBe(scheduleGraded.recovery_minutes);
    expect(scheduleWithheld.recovery_withheld).toBeNull();
    expect(projectInference(scheduleGraded, null, true).recovery_minutes).toBe(
      scheduleGraded.recovery_minutes,
    );
    expect(snapshot.route_status.M!.recovery!.recovery_withheld).toBeNull();
  });

  test('a scrubbed route is not graded: the publish path refused those numbers', () => {
    const { snapshot, full } = tick();
    // What publishSnapshot does to a route carrying a non-finite posterior
    // (scrubCorruptInferences), which runs before the grading write.
    snapshot.route_status.J!.recovery = null;
    const rows = buildPredictionRows({
      ts: NOW,
      routeStatuses: snapshot.route_status,
      inferences: full,
      paramsVersion: NOW,
      movementRegimes: undefined,
      movementCounts: new Map(),
    });
    expect(rows.map((r) => r.route)).not.toContain('J');
    expect(rows.map((r) => r.route)).toContain('M');
  });
});

describe('recovery climatology is served on the ONSET alert type, not the drifting current primary', () => {
  test('a route whose primary changed mid-incident still serves its onset cell', () => {
    const ENTERED = NOW - 5 * MIN;
    const win = { window_start: NOW - 100_000, window_end: NOW };
    // Two route cells with deliberately far-apart durations: the onset "Delays"
    // cell clears in tens of minutes; the current-primary "Severe Delays" cell
    // would say hours. Serving the wrong key is therefore observable.
    const baseline: RecoveryBaselineDoc = {
      schema_version: '1',
      trained_at: NOW,
      min_samples: 5,
      ...win,
      severity_floor: 2,
      n_episodes: 20,
      cells: {
        R: {
          Delays: { n: 10, level: 'route', ...win, samples_min: [10, 15, 20, 25, 30, 35, 40, 45, 50, 55] },
          'Severe Delays': { n: 10, level: 'route', ...win, samples_min: [200, 210, 220, 230, 240, 250, 260, 270, 280, 290] },
        },
      },
      by_alert_type: {},
      system: { n: 20, level: 'system', ...win, samples_min: [10, 55, 200, 290, 20, 30, 40, 50, 210, 250, 15, 25, 35, 45, 220, 240, 260, 270, 280, 230] },
    };
    // The onset key is the SORT_ORDER primary at onset, not the tier — so
    // "Delays" is a real onset key on a disrupted route whenever a co-active
    // "Severe Delays" drove the condition while "Delays" outranked it (the
    // measured-common case: onset primary is "Delays" on most severe episodes).
    // Here that "Delays" has since cleared, leaving "Severe Delays" as the
    // current primary — a mid-incident primary drift with the condition held.
    const roll: RouteRoll = {
      ...disruptedRoll(),
      published_condition: 'disrupted',
      condition_entered_at: ENTERED,
      condition_alert_type_at_entry: 'Delays',
    };
    const full = new Map<string, Inference>();
    const snapshot = buildSnapshot({
      generatedAt: NOW,
      alertsFreshness: NOW,
      routeSnapshots: deriveRouteSnapshots(
        {
          entity: [
            alertEntity({
              id: 'lmm:alert:99',
              alertType: 'Severe Delays',
              route: 'R',
              periods: [{ start: ENTERED }],
            }),
          ],
        },
        NOW,
      ),
      rolls: { R: roll },
      trainedParams: trained(['R']),
      tickSeconds: TICK_SECONDS,
      recoveryBaseline: baseline,
      vehicleFreshFeeds: [],
      vehicleExpectedFeeds: [],
      fullInferences: full,
    });
    const rs = snapshot.route_status.R!;
    // The published current primary drifted to "Severe Delays"…
    expect(rs.primary_alert_type).toBe('Severe Delays');
    const inf = rs.recovery!;
    // …but recovery is served off the ONSET "Delays" cell: tens of minutes, not
    // the "Severe Delays" cell's hundreds.
    expect(inf.recovery_source).toBe('climatology');
    expect(inf.recovery_baseline_level).toBe('route');
    expect(inf.recovery_baseline_n).toBe(10);
    expect(inf.recovery_minutes).not.toBeNull();
    expect(inf.recovery_minutes!).toBeLessThan(100);
  });

  test('a route disrupted only by a plain Delays alert is not served the severe climatology', () => {
    // The published condition now reads disrupted on an ordinary Delays alert,
    // but the climatology is fitted on severe-truth episodes, and its "Delays"
    // cell is the onset key of SEVERE incidents. Serving it here would quote
    // severe-incident durations for an ordinary delay, so recovery stays withheld.
    const win = { window_start: NOW - 100_000, window_end: NOW };
    const baseline: RecoveryBaselineDoc = {
      schema_version: '1',
      trained_at: NOW,
      min_samples: 5,
      ...win,
      severity_floor: 2,
      n_episodes: 10,
      cells: {
        R: { Delays: { n: 10, level: 'route', ...win, samples_min: [10, 15, 20, 25, 30, 35, 40, 45, 50, 55] } },
      },
      by_alert_type: {},
      system: { n: 10, level: 'system', ...win, samples_min: [10, 15, 20, 25, 30, 35, 40, 45, 50, 55] },
    };
    const roll: RouteRoll = {
      ...disruptedRoll(),
      published_condition: 'disrupted',
      condition_entered_at: NOW - 30 * MIN,
      severe_condition: 'normal',
      severe_entered_at: NOW - 30 * MIN,
      severe_alert_type_at_entry: 'Delays',
    };
    const snapshot = buildSnapshot({
      generatedAt: NOW,
      alertsFreshness: NOW,
      routeSnapshots: deriveRouteSnapshots(
        {
          entity: [
            alertEntity({ id: 'lmm:alert:98', alertType: 'Delays', route: 'R', periods: [{ start: NOW - 30 * MIN }] }),
          ],
        },
        NOW,
      ),
      rolls: { R: roll },
      trainedParams: trained(['R']),
      tickSeconds: TICK_SECONDS,
      recoveryBaseline: baseline,
      vehicleFreshFeeds: [],
      vehicleExpectedFeeds: [],
    });
    const rs = snapshot.route_status.R!;
    expect(rs.condition).toBe('disrupted');
    expect(rs.condition_entered_at).toBe(NOW - 30 * MIN);
    expect(rs.recovery!.recovery_source).not.toBe('climatology');
    expect(rs.recovery!.recovery_minutes).toBeNull();
  });
});

describe('severe clock wiring across ticks (advanceAlertClocks -> buildSnapshot)', () => {
  const win = { window_start: NOW - 100_000, window_end: NOW };
  // Route cells far apart, so which cell (and which elapsed time) served is
  // observable: the onset "Severe Delays" cell runs 100-190 min.
  const baseline: RecoveryBaselineDoc = {
    schema_version: '1',
    trained_at: NOW,
    min_samples: 5,
    ...win,
    severity_floor: 2,
    n_episodes: 10,
    cells: {
      R: {
        'Severe Delays': {
          n: 10,
          level: 'route',
          ...win,
          samples_min: [100, 110, 120, 130, 140, 150, 160, 170, 180, 190],
        },
      },
    },
    by_alert_type: {},
    system: { n: 10, level: 'system', ...win, samples_min: [100, 110, 120, 130, 140, 150, 160, 170, 180, 190] },
  };

  /** Run the route through one tick per alert-type list, as runMinute does:
   * resolve both conditions, advance the roll's clocks, publish. */
  function run(typesByTick: string[][]) {
    let roll: RouteRoll | undefined;
    const out = [];
    for (const [i, types] of typesByTick.entries()) {
      const t = NOW + i * TICK_SECONDS;
      const snaps = deriveRouteSnapshots(
        {
          entity: types.map((alertType, j) =>
            alertEntity({ id: `lmm:alert:${700 + j}`, alertType, route: 'R', periods: [{ start: NOW - HOUR }] }),
          ),
        },
        t,
      );
      const rs = snaps.get('R');
      const { condition, severe_condition } = resolveAlertCondition(
        rs?.disruptive_types ?? [],
        rs?.is_not_scheduled ?? false,
        true,
      );
      roll = {
        ...disruptedRoll(),
        ...advanceAlertClocks(roll, condition, severe_condition, rs?.primary_alert_type ?? null, t),
      };
      const snapshot = buildSnapshot({
        generatedAt: t,
        alertsFreshness: t,
        routeSnapshots: snaps,
        rolls: { R: roll },
        trainedParams: trained(['R']),
        tickSeconds: TICK_SECONDS,
        recoveryBaseline: baseline,
        vehicleFreshFeeds: [],
        vehicleExpectedFeeds: [],
      });
      out.push({ t, rs: snapshot.route_status.R! });
    }
    return out;
  }

  test('plain delays only, over many ticks, never serve the climatology', () => {
    for (const { rs } of run(Array.from({ length: 6 }, () => ['Delays']))) {
      expect(rs.condition).toBe('disrupted');
      expect(rs.recovery!.recovery_source).not.toBe('climatology');
    }
  });

  test('Delays -> Severe Delays: badge clock holds, climatology times from the severe onset', () => {
    const ticks = run([['Delays'], ['Delays'], ['Severe Delays'], ['Severe Delays'], ['Severe Delays']]);
    for (const { rs } of ticks) expect(rs.condition_entered_at).toBe(NOW);
    expect(ticks[1]!.rs.recovery!.recovery_source).not.toBe('climatology');
    const severeOnset = ticks[2]!.t;
    const last = ticks[4]!;
    expect(last.rs.recovery!.recovery_source).toBe('climatology');
    // Remaining duration off the onset cell at elapsed = last - severe onset
    // (10 min), not at elapsed since the badge onset (20 min): median of
    // [90..180] is 135.
    expect((last.t - severeOnset) / 60).toBe(10);
    expect(last.rs.recovery!.recovery_minutes).toBe(135);
  });

  test('severe clearing while a plain delay stays: badge holds, climatology stops', () => {
    const ticks = run([['Severe Delays', 'Delays'], ['Severe Delays', 'Delays'], ['Delays'], ['Delays']]);
    for (const { rs } of ticks) {
      expect(rs.condition).toBe('disrupted');
      expect(rs.condition_entered_at).toBe(NOW);
    }
    expect(ticks[1]!.rs.recovery!.recovery_source).toBe('climatology');
    expect(ticks[2]!.rs.recovery!.recovery_source).not.toBe('climatology');
    expect(ticks[3]!.rs.recovery!.recovery_source).not.toBe('climatology');
  });
});
