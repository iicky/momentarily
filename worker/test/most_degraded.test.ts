/**
 * system.most_degraded_line ranks by condition tier before MTA sort_order.
 *
 * MTA sort_order is a display order, not a severity scale (Delays 26, Stops
 * Skipped 29, Severe Delays 30, Reroute 32, Part Suspended 34), so a line on
 * plain Delays with a reroute must not outrank a line in Severe Delays.
 * Routes run through the real derive -> resolveAlertCondition -> buildSnapshot
 * path with the sort orders observed in the alerts archive.
 */

import { describe, expect, test } from 'vitest';

import { advanceAlertClocks, type RouteRoll } from '../src/alpha';
import { deriveRouteSnapshots } from '../src/derive';
import { TICK_SECONDS, buildSnapshot, resolveAlertCondition } from '../src/snapshot';

const NOW = 1_790_290_000;

function alert(id: string, type: string, route: string, sortOrder: number) {
  return {
    id,
    alert: {
      active_period: [{ start: NOW - 600, end: NOW + 3600 }],
      informed_entity: [
        {
          agency_id: 'MTASBWY',
          route_id: route,
          'transit_realtime.mercury_entity_selector': {
            sort_order: `MTASBWY:${route}:${sortOrder}`,
          },
        },
      ],
      header_text: { translation: [{ text: type, language: 'en' }] },
      'transit_realtime.mercury_alert': { alert_type: type },
    },
  };
}

type AlertSpec = [id: string, type: string, route: string, sortOrder: number];

function system(specs: AlertSpec[]) {
  const snaps = deriveRouteSnapshots({ entity: specs.map((a) => alert(...a)) }, NOW);
  const rolls: Record<string, RouteRoll> = {};
  for (const [routeId, s] of snaps) {
    const { condition, severe_condition } = resolveAlertCondition(
      s.disruptive_types ?? [],
      false,
      true,
    );
    rolls[routeId] = {
      filter: {
        probabilities: [0.9, 0.09, 0.01],
        regime_entered_at: NOW - 600,
        last_updated_at: NOW,
      },
      published: {
        label: 'normal',
        pending_state: 'normal',
        pending_streak: 5,
        last_updated_at: NOW,
      },
      alert_type_at_entry: null,
      ...advanceAlertClocks(undefined, condition, severe_condition, s.primary_alert_type, NOW - 600),
    } as RouteRoll;
  }
  const snap = buildSnapshot({
    generatedAt: NOW,
    alertsFreshness: NOW,
    routeSnapshots: snaps,
    rolls,
    trainedParams: null,
    tickSeconds: TICK_SECONDS,
    vehicleFreshFeeds: [],
    vehicleExpectedFeeds: [],
    alertsFeedUsable: true,
  });
  return { conditions: snap.route_status, system: snap.system };
}

describe('system.most_degraded_line: condition tier before MTA sort_order', () => {
  test('Severe Delays beats plain Delays plus a higher-sorting Reroute', () => {
    const { conditions, system: sys } = system([
      ['lmm:alert:1', 'Delays', 'N', 26],
      ['lmm:alert:2', 'Reroute', 'N', 32],
      ['lmm:alert:3', 'Severe Delays', 'A', 30],
    ]);
    expect(conditions['N']!.condition).toBe('disrupted');
    expect(conditions['A']!.condition).toBe('disrupted');
    expect(sys.lines_disrupted_count).toBe(2);
    expect(sys.most_degraded_line).toBe('A');
    // severity_max stays the raw MTA max over disrupted lines, not the winner's.
    expect(sys.by_mode.subway!.severity_max).toBe(32);
  });

  test('a suspension beats Severe Delays with a higher-sorting Reroute', () => {
    const { conditions, system: sys } = system([
      ['lmm:alert:1', 'Severe Delays', 'A', 30],
      ['lmm:alert:2', 'Reroute', 'A', 32],
      // Sorted below A's Reroute on purpose: only the tier can rank G first.
      ['lmm:alert:3', 'Suspended', 'G', 31],
    ]);
    expect(conditions['G']!.condition).toBe('suspended');
    expect(conditions['A']!.condition).toBe('disrupted');
    expect(sys.most_degraded_line).toBe('G');
  });

  test('two plain-delay lines on the same tier rank by MTA sort_order', () => {
    const { system: sys } = system([
      ['lmm:alert:1', 'Delays', 'F', 26],
      ['lmm:alert:2', 'Delays', 'Q', 26],
      ['lmm:alert:3', 'Stops Skipped', 'Q', 29],
    ]);
    expect(sys.lines_disrupted_count).toBe(2);
    expect(sys.most_degraded_line).toBe('Q');
    expect(sys.by_mode.subway!.severity_max).toBe(29);
  });
});
