"""MTA alert_type → coarse HA status string mapping.

Maintained as MTA's alerts feed adds new alert_type values over time. Unknown
values pass through as their own label rather than being silently dropped.

Status buckets are chosen to preserve the entity vocabulary the
homeassistant-mta-subway integration shipped before the Momentarily migration:
Good Service / Delays / Service Change / Suspended / Planned Work / Information.

Source of alert_type values: observed in production subway-alerts feed. See
also https://www.mta.info/developers/service-status-box for primitives.
"""

from __future__ import annotations

# When no active alerts apply to a route, this is the label we emit.
# Preserves backwards-compatible UX for users of homeassistant-mta-subway 0.x.
NO_ALERTS_FALLBACK = "Good Service"

# Coarse buckets the HA integration's entity state should resolve to.
COARSE_STATUSES = {
    "Good Service",
    "Delays",
    "Service Change",
    "Suspended",
    "Planned Work",
    "Information",
}

# Direct mappings from MTA alert_type strings to coarse buckets.
ALERT_TYPE_TO_STATUS: dict[str, str] = {
    # Delays family
    "Delays": "Delays",
    "Some Delays": "Delays",
    "Severe Delays": "Delays",
    "Slow Speeds": "Delays",
    # Service Change family (anything that alters routing)
    "Service Change": "Service Change",
    "Part Suspended": "Service Change",
    "Trains Rerouted": "Service Change",
    "Reroute": "Service Change",
    "Stations Skipped": "Service Change",
    "Stops Skipped": "Service Change",
    "Local to Express": "Service Change",
    "Express to Local": "Service Change",
    "Reduced Service": "Service Change",
    "Boarding Change": "Service Change",
    # Information family
    "Station Notice": "Information",
    "Special Schedule": "Information",
    # Suspended family
    "Suspended": "Suspended",
    "No Trains": "Suspended",
    # Information family
    "Information": "Information",
    "Other": "Information",
    # Railroad-specific (LIRR / MNR)
    "Cancellations": "Service Change",
    "Track Change": "Service Change",
    "Weather": "Service Change",
}


def coarse_status(alert_type: str | None) -> str:
    """Map a raw MTA alert_type string to one of the coarse status buckets.

    Rules:
      - None → fallback (Good Service)
      - exact match → that bucket
      - starts with "Planned" → "Planned Work"
      - "No <Direction> Service" → "Suspended"
      - unknown → pass through raw string so consumers see something
    """
    if alert_type is None:
        return NO_ALERTS_FALLBACK

    if alert_type in ALERT_TYPE_TO_STATUS:
        return ALERT_TYPE_TO_STATUS[alert_type]

    if alert_type.startswith("Planned"):
        return "Planned Work"

    if alert_type.startswith("No ") and "Service" in alert_type:
        return "Suspended"

    return alert_type


# The `category` axis — cause/kind of disruption in our own stable vocabulary,
# orthogonal to `condition` (severity). Derived from the coarse label so there's
# one mapping table to maintain, not two.
LABEL_TO_CATEGORY: dict[str, str] = {
    "Good Service": "none",
    "Planned Work": "planned_work",
    "Delays": "delays",
    "Service Change": "service_change",
    "Suspended": "service_suspension",
    "Slow Speeds": "slow_speeds",
    "Information": "information",
}


def category_for_label(label: str) -> str:
    """Coarse status label → stable category token. Unknown → 'other'."""
    return LABEL_TO_CATEGORY.get(label, "other")


def severity_tier(alert_type: str | None) -> int:
    """Severity rank for an MTA alert_type, for grading ground truth:

      3 — service suspension (Suspended / No Trains / No <Direction> Service)
      2 — major degradation (Severe Delays)
      1 — minor/moderate (ordinary Delays, Slow Speeds, reroutes, skips)
      0 — non-disruptive (Planned work, Information, Good Service, unknown)

    Lets the review judge the condition classifier on like-for-like severity
    rather than lumping a minor reroute in with a full suspension.
    """
    if alert_type is None:
        return 0
    if alert_type.startswith("Planned"):
        return 0
    status = coarse_status(alert_type)
    if status == "Suspended":
        return 3
    if status in ("Delays", "Service Change"):
        return 2 if "Severe" in alert_type else 1
    return 0


# --- Canonical ground-truth definition ---------------------------------------
# The canonical MTA-derived truth grades a route-tick "disrupted" only when an
# active alert reaches severity tier >= CANONICAL_SEVERITY_FLOOR. At floor 2
# (Severe Delays / suspension) chronic minor alerts and planned work (tier 0)
# read "normal", so planned windows are a deterministic schedule overlay rather
# than stochastic disruption episodes. floor=1 is the legacy breadth truth,
# retained only as a labeled sensitivity. Bump TRUTH_VERSION on any change here.
#
# This is the MODEL truth: the regime confusion, the HMM severity diagnostics,
# and the recovery-climatology population all grade or fit against it. It is no
# longer what the public route_status.condition publishes — see
# PUBLISHED_RULE_VERSION below. The published rule moved (plain delay alerts now
# read disrupted) without this truth moving, and TRUTH_VERSION stays 2 on
# purpose: the journal's 2026-09-03 and 2026-09-05 entries measured that folding
# tier-1 alerts into the regime truth lets EM re-discover ordinary Delays (~17x
# the severe mass) and hides the genuine severe under-call behind deliberate
# filtering. Neither finding depends on what the badge shows, so the model truth
# keeps its floor and the published arm is graded against its own rule instead.
CANONICAL_SEVERITY_FLOOR = 2
TRUTH_VERSION = 2

# --- Published-condition rule --------------------------------------------------
# The public route_status.condition reads "disrupted" for any active non-planned
# alert of tier >= CANONICAL_SEVERITY_FLOOR (Severe Delays) OR of one of these
# plain delay types, and "suspended" at tier 3; everything else reads "normal".
# Exact alert_type match, so these are deliberately NOT here:
#   - service changes (Reroute, Stops Skipped, Express to Local, Part Suspended,
#     Reduced Service, ...): no published state describes a reroute, so they
#     keep reading normal and carry only on the category axis;
#   - planned work (lmm:planned_work:*, "Planned - ..."): excluded upstream from
#     disruptive_types, and tier 0 regardless;
#   - advisory-only types such as "Expect Delays" (the seasonal Staten Island
#     leaf notice, posted as planned work): a warning, not a reported delay.
# worker/src/mapping.ts DELAY_ALERT_TYPES is the hand-ported other half, pinned
# by tests/fixtures/parity_graded_state.json. Bump PUBLISHED_RULE_VERSION on any
# change to the rule: the Worker stamps it on every v1/predictions row so a
# review window straddling a rule change is labelled rather than graded as one.
#   1 — severe-only (the canonical model truth at floor 2), 2026-09-14 onward
#   2 — 1 plus the plain delay types below
DELAY_ALERT_TYPES: frozenset[str] = frozenset({"Delays", "Some Delays", "Slow Speeds"})
PUBLISHED_RULE_VERSION = 2

# The floor the SERVING path applies to the alerts it counts into the HMM
# observation: 1, i.e. none — every non-planned alert counts, tier-1 included.
# Named so the train/serve gap is checkable rather than implicit: a trainer that
# counts alerts under a different floor fits an emission distribution the Worker
# does not produce, and must not publish those params. worker/src/derive.ts is
# the other half of this contract.
LEGACY_SEVERITY_FLOOR = 1


def coarse_condition(category: str) -> str:
    """Non-model severity fallback for the Python publisher.

    The live (Worker) publisher sets `condition` from the HMM's hysteresis-stable
    published label. The Python path has no model, so it derives a coarse
    severity from the category: no alert → normal, an unplanned suspension →
    suspended, anything else → disrupted.
    """
    if category == "none":
        return "normal"
    if category == "service_suspension":
        return "suspended"
    return "disrupted"


def is_known_alert_type(alert_type: str) -> bool:
    """True if we have an explicit mapping for this alert_type.

    Use this in publisher logs/metrics to detect new MTA alert_type values
    that should be added to the table.
    """
    if alert_type in ALERT_TYPE_TO_STATUS:
        return True
    if alert_type.startswith("Planned"):
        return True
    return alert_type.startswith("No ") and "Service" in alert_type


def is_planned_work_id(alert_id: str) -> bool:
    """True for planned/scheduled work alerts (lmm:planned_work:*) — planned
    changes, reroutes, stops-skipped, and reduced/special/no-scheduled/extra
    service. These drop out of the HMM disruption observation (planned work isn't
    a disruption to recover from); everything else — real-time lmm:alert:*
    disruptions and any unrecognized id — is counted, so a real disruption is
    never silently dropped. Mirrors worker/src/derive.ts isPlannedWorkId."""
    return alert_id.startswith("lmm:planned_work:")


def is_planned_or_scheduled_type(alert_type: str) -> bool:
    """Type-based counterpart to is_planned_work_id for callers that only have
    the alert_type string (drift metrics on prediction records): planned work,
    reduced/special schedules, and scheduled non-service. Kept aligned with the
    lmm:planned_work id namespace as closely as type strings allow."""
    if alert_type.startswith("Planned"):
        return True
    scheduled = (
        "Extra Service",
        "No Scheduled Service",
        "Reduced Service",
        "Special Schedule",
    )
    return any(t in alert_type for t in scheduled)
