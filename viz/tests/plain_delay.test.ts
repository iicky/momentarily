// A line disrupted only by a plain delay alert has no recovery estimate
// population; the drawer must say so instead of claiming the estimate was
// checked and withheld. Severe Delays keeps the old path.

import { test } from "node:test";
import assert from "node:assert/strict";
import { isPlainDelayOnly } from "../lib/feed.ts";
import type { RouteStatus, Snapshot } from "../lib/types.ts";

function alert(id: string, alert_type: string) {
  return {
    id,
    alert_type,
    source: "subway",
    sort_order: 0,
    active_period: [],
    header_text: null,
    informed_entities: [{ route_id: "A" }],
  };
}

const snap = {
  alerts: [alert("d", "Delays"), alert("s", "Severe Delays"), alert("r", "Reroute")],
} as unknown as Snapshot;

function route(condition: string, alerts: string[]): RouteStatus {
  return { route_id: "A", condition, alerts } as unknown as RouteStatus;
}

test("a line disrupted only by plain delays is plain-delay only", () => {
  assert.equal(isPlainDelayOnly(snap, route("disrupted", ["d"])), true);
  assert.equal(isPlainDelayOnly(snap, route("disrupted", ["d", "r"])), true);
});

test("Severe Delays, suspensions and normal lines are not", () => {
  assert.equal(isPlainDelayOnly(snap, route("disrupted", ["d", "s"])), false);
  assert.equal(isPlainDelayOnly(snap, route("suspended", ["d"])), false);
  assert.equal(isPlainDelayOnly(snap, route("normal", ["r"])), false);
});
