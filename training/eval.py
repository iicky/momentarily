"""Self-grading job: reliability + dwell accuracy from R2 streams.

Reads:
    v1/predictions/<date>/<ts>.jsonl
    v1/regime_transitions/<date>/<ts>.jsonl

    A run that found <ts>.jsonl taken by another run wrote
    <ts>-<scheduled_at>-<started_at_ms>.jsonl beside it; listing is by date
    and the records carry their own ts, so both load. (The stream's day
    index, v1/<stream>/index/<date>.json, lists those names for public
    clients; it is outside the date folder, so the listing never reads it.)

Computes:
    Calibration  — Brier score + 10-bin reliability table for
                   p_normal_in_30/60/120min, grading against the published
                   `condition` k minutes later (snapped to the 5-min tick grid).
    Recovery     — MAE, RMSE, IQR coverage of recovery_minutes against actual
                   remaining-time-in-regime for every prediction made during a
                   regime that subsequently ended.

Emits:
    v1/eval.json — public, R2 custom-domain readable, max-age=300.

Run with:
    murk exec -- python -m training.eval [--days 7]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from typing import TYPE_CHECKING, Any

from momentarily.mapping import TRUTH_VERSION
from momentarily.provenance import code_provenance
from training.drift import unmapped_alert_type_drift
from training.eval_common import snap_tick
from training.r2_client import R2Config, get_object_bytes, load_config, make_client

if TYPE_CHECKING:
    from mypy_boto3_s3 import S3Client

    # load_r2 no longer imports eval (it uses a PredictionLike Protocol), so this
    # is no longer a cycle.
    from training.load_r2 import Disruption

TICK_SECONDS = 300  # publisher cron grid
HORIZONS_MIN = (30, 60, 120)
BIN_COUNT = 10  # 0.0-0.1, ..., 0.9-1.0
STATES = ("normal", "disrupted", "suspended")  # transition-matrix row/col order
EVAL_KEY = "v1/eval.json"
CALIBRATION_KEY = "v1/calibration.json"
PARAMS_KEY = "state/params.json"


# --- Records mirror the JSONL written by worker/src/grading.ts ---


def _opt_float(value: Any) -> float | None:
    """float(value), or None for a withheld/absent field.

    Deliberately not `float(value or 0.0)`: a withheld forecast is not a
    prediction of zero. Coercing it would score as a confident "will not
    recover" and quietly drag every calibration bin it lands in.
    """
    return None if value is None else float(value)


def _opt_int(value: Any) -> int | None:
    """int(value), or None for an absent field.

    Same reasoning as _opt_float: the movement trip counts are None when the
    channel did not fire, and 0 means it fired on zero advanced trips — a real
    observation of frozen trains. Coercing absent to 0 would merge "no evidence"
    into "strong evidence of a stall".
    """
    return None if value is None else int(value)


@dataclass(frozen=True)
class PredictionRecord:
    ts: int
    route: str
    condition: str
    regime_entered_at: int
    p_normal: float
    p_disrupted: float
    p_suspended: float
    # None when withheld: the forecast came from a different arm than the one
    # that produced the published condition (movement vs. alert-HMM). Mixing
    # the two arms scored AUC 0.084 against the condition published 30
    # minutes later — worse than either arm alone (movement 0.856, hmm
    # 0.261) — because the combined ranking then tracks which arm answered
    # rather than the risk. Older JSONL, written before the gate, carries
    # whichever arm answered and still grades.
    p_normal_in_30min: float | None
    # None when withheld. The 60/120-minute forecasts measured worse than naive
    # persistence (BSS -0.00 to -1.30) so the publisher stopped emitting them
    # for fitted-curve rows; only deterministic schedule rows carry a value.
    # Older JSONL, written before the gate, carries real numbers here and still
    # grades — which is the point of keeping the field rather than deleting it.
    p_normal_in_60min: float | None
    p_normal_in_120min: float | None
    recovery_minutes: int
    recovery_minutes_low: int
    recovery_minutes_high: int
    # True when the dwell estimate saturated the clamp; recovery_minutes is not
    # a real prediction for these rows. Defaults False so older JSONL still parses.
    recovery_indeterminate: bool = False
    # primary_alert_type at this tick. Defaults None for older JSONL. Lets the grader
    # segment calibration by cause.
    primary_alert_type: str | None = None
    # trained_at of the params.json active when this prediction was made.
    # 0 for bootstrap params or older JSONL.
    # Predictions are prequential (params are always trained on data strictly
    # before the prediction), so this is a version tag for segmentation, not a
    # leakage guard.
    params_version: int = 0
    # "schedule" rows are deterministic planned-resume lookups, not HMM dwell
    # estimates — excluded from calibration/recovery grading (graded for
    # schedule adherence elsewhere). None for JSONL written before schedule
    # recovery shipped; treated as "hmm".
    recovery_source: str | None = None
    # The published current-state condition + its source at this tick (the
    # alert-shadow HMM read is `condition` above). As of the 2026-09-14 retirement
    # this is the ALERT read (condition_source 'alerts'); rows before then are
    # movement-sourced. None for JSONL written before published-arm grading
    # shipped. The review's published-arm graders read it directly, so they
    # follow the definition change without a code change; condition_source records
    # which arm produced each row so a straddling window is never graded as one.
    published_condition: str | None = None
    condition_source: str | None = None
    # mapping.PUBLISHED_RULE_VERSION that produced an alerts-sourced
    # published_condition. None on rows written before the Worker stamped it,
    # which on the alerts arm means rule 1 (severe-only).
    published_rule: int | None = None
    # When the published movement regime was entered. 0 for JSONL written before
    # the movement regime clock shipped. Elapsed time in the regime is what the
    # movement dwell curve is conditioned on, so a grader cannot reconstruct the
    # published forecast without it.
    movement_regime_entered_at: int = 0
    # Trip counts the binomial movement channel was evaluated at on this tick.
    # None for JSONL written before they shipped, and None whenever the channel
    # did not fire — the Worker gates these on the same predicate logEmission
    # uses, so a non-None pair means the binomial really contributed. Its
    # log-likelihood ratio is the only one that scales with the tick's trip
    # count, so this is what makes the saturated posterior attributable rather
    # than inferred.
    matched_n: int | None = None
    advanced_n: int | None = None

    @classmethod
    def from_json(cls, raw: dict[str, Any]) -> PredictionRecord:
        return cls(
            ts=int(raw["ts"]),
            route=str(raw["route"]),
            condition=str(raw["condition"]),
            regime_entered_at=int(raw["regime_entered_at"]),
            p_normal=float(raw["p_normal"]),
            p_disrupted=float(raw["p_disrupted"]),
            p_suspended=float(raw["p_suspended"]),
            p_normal_in_30min=_opt_float(raw.get("p_normal_in_30min")),
            p_normal_in_60min=_opt_float(raw.get("p_normal_in_60min")),
            p_normal_in_120min=_opt_float(raw.get("p_normal_in_120min")),
            recovery_minutes=int(raw["recovery_minutes"]),
            recovery_minutes_low=int(raw["recovery_minutes_low"]),
            recovery_minutes_high=int(raw["recovery_minutes_high"]),
            recovery_indeterminate=bool(raw.get("recovery_indeterminate", False)),
            primary_alert_type=raw.get("primary_alert_type"),
            params_version=int(raw.get("params_version") or 0),
            recovery_source=raw.get("recovery_source"),
            published_condition=raw.get("published_condition"),
            condition_source=raw.get("condition_source"),
            published_rule=_opt_int(raw.get("published_rule")),
            movement_regime_entered_at=int(raw.get("movement_regime_entered_at") or 0),
            matched_n=_opt_int(raw.get("matched_n")),
            advanced_n=_opt_int(raw.get("advanced_n")),
        )


@dataclass(frozen=True)
class TransitionRecord:
    ts: int
    route: str
    prev_state: str
    new_state: str
    regime_entered_at: int
    exited_at: int
    dwell_sec: int
    # primary_alert_type when prev_state began. None for older records or when no alert
    # was active at regime start. Phase 2 segments dwell quantiles on this.
    alert_type_at_entry: str | None = None

    @classmethod
    def from_json(cls, raw: dict[str, Any]) -> TransitionRecord:
        return cls(
            ts=int(raw["ts"]),
            route=str(raw["route"]),
            prev_state=str(raw["prev_state"]),
            new_state=str(raw["new_state"]),
            regime_entered_at=int(raw["regime_entered_at"]),
            exited_at=int(raw["exited_at"]),
            dwell_sec=int(raw["dwell_sec"]),
            alert_type_at_entry=raw.get("alert_type_at_entry"),
        )


@dataclass(frozen=True)
class MovementTransitionRecord:
    """A committed movement-regime change, at route or segment scope.

    Mirrors the Worker's MovementTransitionRecord. The clock fields carry the
    same names as TransitionRecord so both streams feed one dwell-fitting path;
    `scope` and `key` say which cell moved.
    """

    ts: int
    scope: str
    key: str
    route: str
    prev_state: str
    new_state: str
    regime_entered_at: int
    exited_at: int
    dwell_sec: int

    @classmethod
    def from_json(cls, raw: dict[str, Any]) -> MovementTransitionRecord:
        return cls(
            ts=int(raw["ts"]),
            scope=str(raw["scope"]),
            key=str(raw["key"]),
            route=str(raw["route"]),
            prev_state=str(raw["prev_state"]),
            new_state=str(raw["new_state"]),
            regime_entered_at=int(raw["regime_entered_at"]),
            exited_at=int(raw["exited_at"]),
            dwell_sec=int(raw["dwell_sec"]),
        )


# --- R2 I/O ---


def _date_range(start: date, end: date) -> Iterator[date]:
    d = start
    while d <= end:
        yield d
        d += timedelta(days=1)


def _list_keys(client: S3Client, bucket: str, prefix: str) -> list[str]:
    keys: list[str] = []
    token: str | None = None
    while True:
        if token:
            resp = client.list_objects_v2(
                Bucket=bucket, Prefix=prefix, MaxKeys=1000, ContinuationToken=token
            )
        else:
            resp = client.list_objects_v2(Bucket=bucket, Prefix=prefix, MaxKeys=1000)
        for obj in resp.get("Contents") or []:
            key = obj.get("Key")
            if key:
                keys.append(key)
        if not resp.get("IsTruncated"):
            return keys
        token = resp.get("NextContinuationToken")
        if not token:
            return keys


def _read_jsonl(client: S3Client, bucket: str, key: str) -> list[dict[str, Any]]:
    body = get_object_bytes(client, bucket, key).decode()
    return [json.loads(line) for line in body.splitlines() if line.strip()]


def _read_listed_jsonl(
    client: S3Client,
    bucket: str,
    prefixes: Iterable[str],
) -> list[dict[str, Any]]:
    """Read every key listed under the prefixes, in parallel."""
    keys: list[str] = []
    for prefix in prefixes:
        keys.extend(_list_keys(client, bucket, prefix))

    def fetch(k: str) -> list[dict[str, Any]]:
        return _read_jsonl(client, bucket, k)

    out: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=16) as pool:
        for rows in pool.map(fetch, keys):
            out.extend(rows)
    return out


def load_predictions(
    client: S3Client,
    bucket: str,
    start_date: date,
    end_date: date,
) -> list[PredictionRecord]:
    rows = _read_listed_jsonl(
        client,
        bucket,
        (f"v1/predictions/{d.isoformat()}/" for d in _date_range(start_date, end_date)),
    )
    return [PredictionRecord.from_json(r) for r in rows]


def load_transitions(
    client: S3Client,
    bucket: str,
    start_date: date,
    end_date: date,
) -> list[TransitionRecord]:
    rows = _read_listed_jsonl(
        client,
        bucket,
        (
            f"v1/regime_transitions/{d.isoformat()}/"
            for d in _date_range(start_date, end_date)
        ),
    )
    return [TransitionRecord.from_json(r) for r in rows]


def load_movement_transitions(
    client: S3Client,
    bucket: str,
    start_date: date,
    end_date: date,
    *,
    scope: str | None = None,
) -> list[MovementTransitionRecord]:
    """Committed movement-regime changes over the window. `scope` filters to
    'route' or 'segment'; None returns both.

    Three key shapes can appear under these date prefixes and all must load.
    Unscoped `<ts>.jsonl` objects hold one scope each — whichever of the
    Worker's two per-tick writes landed last, since they collided on the key
    (journal.md 2026-09-03). Scoped `<ts>-<scope>.jsonl` objects are one per
    scope, so both survive. `<ts>-<scope>-<scheduled_at>-<started_at_ms>.jsonl`
    objects hold a second run's records when it found `<ts>-<scope>.jsonl`
    already written, so two runs observed in one second both survive too.
    Which shape a given day holds depends on what the
    deployed Worker was writing that day, so treat none as current and do
    not infer a cutover date from here. Nothing in this function parses the
    key: listing is by date prefix and the filter below reads each record's own
    `scope` field, so the shapes may mix freely within a window and within a
    day.
    """
    rows = _read_listed_jsonl(
        client,
        bucket,
        (
            f"v1/movement_transitions/{d.isoformat()}/"
            for d in _date_range(start_date, end_date)
        ),
    )
    out = [MovementTransitionRecord.from_json(r) for r in rows]
    return [r for r in out if scope is None or r.scope == scope]


@dataclass(frozen=True)
class MovementCensusRow:
    """One route's per-tick census entry."""

    state: str
    open_state: str | None
    open_since: int | None

    @classmethod
    def from_json(cls, raw: dict[str, Any]) -> MovementCensusRow:
        return cls(
            state=str(raw["state"]),
            open_state=raw.get("open_state"),
            open_since=(
                int(raw["open_since"]) if raw.get("open_since") is not None else None
            ),
        )


@dataclass(frozen=True)
class MovementCensusRecord:
    """One tick's census: observed_at plus a per-route row."""

    observed_at: int
    regimes: dict[str, MovementCensusRow]

    @classmethod
    def from_json(cls, raw: dict[str, Any]) -> MovementCensusRecord:
        return cls(
            observed_at=int(raw["observed_at"]),
            regimes={
                k: MovementCensusRow.from_json(v)
                for k, v in raw.get("regimes", {}).items()
            },
        )


def load_movement_census(
    client: S3Client,
    bucket: str,
    start_date: date,
    end_date: date,
) -> list[MovementCensusRecord]:
    """Per-tick movement census over the window.

    Each R2 object is a single JSON document (not JSONL) under
    ``archive/movement_census/YYYY-MM-DD/<name>.json``, ``<name>`` the
    writing run's ``<scheduled_at>-<started_at_ms>`` or, for older objects,
    ``<observed_at>``; both load. Days before the
    feature was deployed simply have no keys and are silently skipped.
    """
    keys: list[str] = []
    for d in _date_range(start_date, end_date):
        keys.extend(
            _list_keys(client, bucket, f"archive/movement_census/{d.isoformat()}/")
        )

    def fetch(key: str) -> MovementCensusRecord:
        body = get_object_bytes(client, bucket, key).decode()
        return MovementCensusRecord.from_json(json.loads(body))

    with ThreadPoolExecutor(max_workers=16) as pool:
        return list(pool.map(fetch, keys))


def open_regimes_from_predictions(
    predictions: list[PredictionRecord],
    *,
    window_end: int | None = None,
) -> dict[str, tuple[str, int]]:
    """Each route's regime still open at the end of the window, read off its
    newest prediction row: {route: (state, regime_entered_at)}.

    Keyed on the filter's own condition and regime clock, because these censored
    observations feed the dwell curves that same filter projects forward. The
    prediction stream carries every live route every tick, so unlike the
    transition stream it also covers routes that never changed state.

    `window_end` is the censoring boundary. Rows after it are ignored, because
    predictions load by whole-day prefix: a backdated run would otherwise read
    the regime open *now* rather than the one open at the boundary, and a route
    that flipped in between would be dropped instead of censored.

    Routes off the timetable are dropped: `not_scheduled` is not a regime the
    filter dwells in, and banking scheduled downtime as a long healthy run would
    inflate exactly the curve this is meant to correct. Rows with no regime clock
    (bootstrap ticks before the filter had state) are dropped for the same
    reason — a zero would censor from the epoch.
    """
    newest: dict[str, PredictionRecord] = {}
    for p in predictions:
        if window_end is not None and p.ts > window_end:
            continue
        prev = newest.get(p.route)
        if prev is None or p.ts > prev.ts:
            newest[p.route] = p
    return {
        route: (p.condition, p.regime_entered_at)
        for route, p in newest.items()
        if p.condition != "not_scheduled" and p.regime_entered_at > 0
    }


# Conditions that count as a live disruption. Everything else — `normal`,
# `not_scheduled`, and the movement arm's `unknown` — is not a disruption to
# grade: `unknown` in particular is an absence of reading, not evidence of calm.
NOT_NORMAL = ("disrupted", "suspended")


def published_arm(p: PredictionRecord) -> str:
    """The published condition consumers actually read — the severity-graded
    alert state as of the 2026-09-14 retirement, movement-sourced before then.

    Falls back to the alert-shadow `condition` for rows archived before the
    published field shipped. Which arm a metric grades is a load-bearing choice
    (the pre/post-cutover arms disagree materially), so every graded_arm block
    carries its condition_source composition — see published_arm_label."""
    return p.published_condition or p.condition


# Conditions the published arm can actually grade. `unknown` is excluded on
# purpose: it means the deciding channel had no answer (no movement reading
# pre-cutover; a stale/unparsed alert feed after), an absence of evidence rather
# than evidence of calm. `not_scheduled` is likewise off-timetable, not judged.
GRADEABLE_ARM = ("normal", "disrupted", "suspended")


def movement_truth_by_key(
    predictions: list[PredictionRecord],
) -> dict[tuple[str, int], str]:
    """(route, tick) -> the published condition, over the ticks the arm could
    actually call (GRADEABLE_ARM).

    Dense over gradeable ticks rather than sparse-over-disruptions, so pair it
    with `truth_default=None`: an `unknown` tick then drops out of the sample
    instead of scoring as a recovery the forecast never earned.
    """
    out: dict[tuple[str, int], str] = {}
    for p in predictions:
        arm = published_arm(p)
        if arm in GRADEABLE_ARM:
            out[(p.route, snap_tick(p.ts))] = arm
    return out


def published_condition_coverage(
    predictions: list[PredictionRecord],
) -> dict[str, Any]:
    """How much of the window the published arm could actually call.

    A tick with no movement reading publishes `unknown`; it is neither a
    detection opportunity nor evidence of calm, so any rate computed over a
    window that is largely unknown is not what it appears to be.

    `gradeable_share` counts only GRADEABLE_ARM, so an off-timetable route is
    excluded alongside `unknown`: a line that is not running is not a line the
    arm judged healthy, and folding it into the denominator's complement would
    overstate how much of the window was actually under test.
    """
    n = len(predictions)
    counts = Counter(published_arm(p) for p in predictions)
    gradeable = sum(counts.get(c, 0) for c in GRADEABLE_ARM)
    return {
        "n_ticks": n,
        "by_condition": dict(counts),
        "unknown_share": counts.get("unknown", 0) / n if n else None,
        "gradeable_share": gradeable / n if n else None,
    }


def published_arm_source_composition(
    predictions: Sequence[PredictionRecord],
) -> dict[str, int]:
    """condition_source mix over the gradeable published-arm rows — the evidence
    behind `published_arm_label`. 'movement' rows predate the 2026-09-14 retirement
    of the movement/HMM arms from the published condition; 'alerts' rows are the
    severity-graded read consumers see after it. Reported beside every graded_arm
    block so a window straddling the cutover never hides a mixed arm behind one
    name (mirrors published_condition_coverage's by_condition)."""
    return dict(
        Counter(
            p.condition_source or "unknown"
            for p in predictions
            if published_arm(p) in GRADEABLE_ARM
        )
    )


def published_arm_label(predictions: Sequence[PredictionRecord]) -> str:
    """Honest name for the published arm, derived from its condition_source mix
    and, on the alerts arm, the published rule that produced it, rather than
    hard-coded. The published route_status.condition is the ALERT read as of
    the 2026-09-14 retirement; a window straddling that date still carries
    movement-sourced rows from before it, and one straddling a rule change
    carries alerts rows of both rules, so a single-arm name over a mixed window
    would misdescribe the number under it."""
    sources = {
        s
        for s, c in published_arm_source_composition(predictions).items()
        if c and s in ("alerts", "movement")
    }
    if sources == {"alerts"}:
        rules = {
            p.published_rule or 1
            for p in predictions
            if p.condition_source == "alerts" and published_arm(p) in GRADEABLE_ARM
        }
        if rules == {1}:
            return "published_condition (alerts-primary)"
        if 1 in rules:
            return (
                "published_condition (alerts-primary, mixed severe-only and "
                "plain-delay rules across a published-rule change)"
            )
        return "published_condition (alerts-primary, plain delays included)"
    if sources == {"movement"}:
        return "published_condition (movement-primary)"
    if sources == {"alerts", "movement"}:
        return (
            "published_condition (mixed alerts/movement across the 2026-09-14 cutover)"
        )
    return "published_condition"


def feed_clearance_gradeable(
    predictions: Sequence[PredictionRecord],
) -> tuple[list[PredictionRecord], int]:
    """Rows the alert-feed-clearance recovery grade may use, plus the count it
    must exclude. On condition_source=='alerts' the published condition IS the
    alert feed, so grading it against feed clearance is tautological — those rows
    are dropped and counted. Empty post-2026-09-14 -> the block reports n=0, never
    a self-graded skill number. (The independent assigned_n confusion grade shares
    no input with alerts and is not filtered.)"""
    graded = [p for p in predictions if p.condition_source != "alerts"]
    return graded, len(predictions) - len(graded)


# Fleet-wide movement 'unknown' ceiling for the daily job. The movement arm
# publishes `unknown` when it has no reading, so an empty advance-baseline in
# published params (or a dead vehicle feed) turns almost every tick unknown.
# That once ran ~100% unknown for 22 days unnoticed: the share already rode in
# eval.json under calibration_movement.coverage and nothing read it. Above this
# the job exits non-zero so the daily workflow emails a page. Healthy windows
# run ~0.25 unknown; a dark movement channel approaches 1.0.
MOVEMENT_UNKNOWN_CEILING = 0.75
# Below this many ticks the window is too thin to trust the share (a freshly
# deployed feed), so the ceiling is not enforced. The outage this guards ran
# tens of thousands of ticks.
MOVEMENT_COVERAGE_MIN_TICKS = 2000


def movement_coverage_alarm(coverage: dict[str, Any]) -> str | None:
    """A page-worthy message when the movement arm has gone dark over the window,
    else None.

    Fleet-wide `unknown` is the signature of an empty advance-baseline in
    published params (or a dead vehicle feed): movement can judge nothing, so
    almost every tick publishes `unknown`. `not_scheduled` comes from a schedule
    alert rather than movement and so stays readable through the outage, which is
    why the ceiling is on the unknown share and not on gradeable coverage — a
    week heavy with planned work lowers coverage without going dark."""
    n = coverage.get("n_ticks") or 0
    unknown_share = coverage.get("unknown_share")
    if n < MOVEMENT_COVERAGE_MIN_TICKS or unknown_share is None:
        return None
    if unknown_share > MOVEMENT_UNKNOWN_CEILING:
        return (
            f"movement 'unknown' share {unknown_share:.3f} over {n} ticks exceeds "
            f"ceiling {MOVEMENT_UNKNOWN_CEILING:.2f}: the movement arm is publishing "
            "almost entirely 'unknown' -- check the advance baseline in "
            "state/params.json and the vehicle feed"
        )
    return None


# --- Calibration math ---


@dataclass
class ReliabilityBin:
    bin_lo: float
    bin_hi: float
    n: int = 0
    sum_pred: float = 0.0
    sum_outcome: float = 0.0

    @property
    def mean_pred(self) -> float | None:
        return self.sum_pred / self.n if self.n else None

    @property
    def mean_outcome(self) -> float | None:
        return self.sum_outcome / self.n if self.n else None


@dataclass
class StratumStats:
    """Calibration sliced to one subset of matched samples — used to localize
    where the persistence baseline beats the model. mean_pred vs mean_outcome is
    the sharpness/bias view: a forecast that under-shoots a near-certain outcome
    (low mean_pred, high mean_outcome) is exactly what loses to a hard
    persistence call on a sticky regime."""

    n: int
    brier: float | None
    brier_persistence: float | None
    bss_persistence: float | None
    mean_pred: float | None  # average forecast (sharpness)
    mean_outcome: float | None  # realized P(normal at T+horizon) in this subset
    # Rank discrimination within the stratum. The normal_now slice is the one
    # that matters: persistence is pinned at 1.0 there and cannot discriminate at
    # all, so this is the only number that says whether the model's p_normal
    # actually falls ahead of a route leaving normal.
    auc: float | None = None


def _empty_strata() -> dict[str, StratumStats]:
    return {}


@dataclass
class CalibrationResult:
    horizon_min: int
    n: int
    brier: float | None  # None when n=0 — distinguishes "no data" from "perfect"
    # Reference forecasts on the same matched samples. Persistence predicts the
    # current condition holds at T+horizon (the baseline to beat for a sticky
    # process on short horizons); climatology predicts the per-route base rate
    # of normal over the eval window (in-sample, the standard reference).
    # A raw Brier score is uninterpretable without these.
    brier_persistence: float | None
    brier_climatology: float | None
    # Brier skill scores: 1 − brier/brier_ref. Positive = beats the baseline.
    # None when the reference is 0 (baseline already perfect) or n=0.
    bss_persistence: float | None
    bss_climatology: float | None
    bins: list[ReliabilityBin]
    # Rank discrimination over all matched samples. Brier answers "how close are
    # the numbers"; this answers "are they pointed the right way at all". A
    # forecast can post a competitive Brier against a rare outcome while ranking
    # backwards, so neither number is interpretable without the other.
    # 0.5 = none, < 0.5 = anti-predictive.
    auc: float | None = None
    # Persistence loss decomposed by the current condition at T: "normal_now"
    # (persistence predicts 1.0 — the sticky-regime case that dominates the
    # corpus) vs "not_normal_now" (persistence predicts 0.0 — the recovery
    # forecast). Isolates which slice drags the overall BSS negative.
    by_current: dict[str, StratumStats] = field(default_factory=_empty_strata)
    # Schedule-recovery rows skipped as predictors — they're deterministic resume
    # lookups, not HMM forecasts, so grading them would flatter the model.
    excluded_schedule: int = 0


def _skill(brier: float | None, reference: float | None) -> float | None:
    if brier is None or reference is None or reference == 0.0:
        return None
    return 1.0 - brier / reference


def _auc(samples: list[tuple[float, float]]) -> float | None:
    """Rank-based AUC over (pred, outcome): P(pred | stayed > pred | left), ties
    counted as half. None when one class is absent — discrimination is undefined
    without both.

    This is the metric Brier cannot supply. When the outcome is rare (normal
    routes stay normal ~99.8% of the time over these horizons) Brier is dominated
    by the calibration-to-1 term, so a forecast that is *anti*-predictive — one
    that reads p_normal higher right before a route leaves normal — can score
    close to a well-behaved one and better than a hedged one. AUC separates them:
    0.5 is no discrimination, below 0.5 is backwards.

    Mann-Whitney U with midranks, so tied forecasts (a constant predictor, say)
    land exactly at 0.5 rather than being scored by input order.
    """
    pos = [pred for pred, outcome in samples if outcome == 1.0]
    neg = [pred for pred, outcome in samples if outcome != 1.0]
    if not pos or not neg:
        return None
    ordered = sorted(pos + neg)
    midrank: dict[float, float] = {}
    i = 0
    while i < len(ordered):
        j = i
        while j + 1 < len(ordered) and ordered[j + 1] == ordered[i]:
            j += 1
        # 1-based ranks; ties share the average of the positions they span.
        midrank[ordered[i]] = (i + j) / 2.0 + 1.0
        i = j + 1
    rank_sum = sum(midrank[pred] for pred in pos)
    n_pos, n_neg = len(pos), len(neg)
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def _stratum(samples: list[tuple[float, float, float]]) -> StratumStats:
    """Brier/persistence/sharpness/discrimination over (pred, persistence, outcome)."""
    n = len(samples)
    if n == 0:
        return StratumStats(0, None, None, None, None, None)
    brier = sum((pred - out) ** 2 for pred, _per, out in samples) / n
    persistence = sum((per - out) ** 2 for _pred, per, out in samples) / n
    return StratumStats(
        n=n,
        brier=brier,
        brier_persistence=persistence,
        bss_persistence=_skill(brier, persistence),
        mean_pred=sum(pred for pred, _per, _out in samples) / n,
        mean_outcome=sum(out for _pred, _per, out in samples) / n,
        auc=_auc([(pred, out) for pred, _per, out in samples]),
    )


def calibrate(
    predictions: list[PredictionRecord],
    horizon_min: int,
    *,
    truth_by_key: dict[tuple[str, int], str] | None = None,
    coverage_predictions: list[PredictionRecord] | None = None,
    truth_default: str | None = "normal",
) -> CalibrationResult:
    """Pair each prediction at T with the realized state at T + horizon_min.

    By default the outcome and persistence come from the model's own published
    condition — self-consistency. With `truth_by_key` (a (route, tick) -> state
    map) they come from that held-out truth instead, turning this into a temporal
    forecast-skill test.

    `truth_default` decides what a route-tick missing from that map means:

      - `"normal"` — absent is calm. Right for alert-clearance truth, which is
        sparse by construction: no alert on file *is* the evidence of calm.
      - `None` — absent is not gradeable, and the sample is dropped. Right for
        the movement arm, where a missing reading is `unknown`. Scoring those as
        calm would credit the forecast for every tick movement could not judge
        and make the arm look far calmer than the evidence supports.

    `coverage_predictions` supplies the T+horizon lookup index; it defaults to
    `predictions`. Pass the full stream when segmenting `predictions` (e.g. by
    params_version) so a forecast whose T+horizon lands in another segment isn't
    dropped for lack of a same-segment future row — the outcome is external."""
    # Index by (route, snapped_ts) so T+horizon lookup is O(1).
    by_key: dict[tuple[str, int], PredictionRecord] = {}
    for p in coverage_predictions if coverage_predictions is not None else predictions:
        by_key[(p.route, snap_tick(p.ts))] = p

    bins = [
        ReliabilityBin(bin_lo=i / BIN_COUNT, bin_hi=(i + 1) / BIN_COUNT)
        for i in range(BIN_COUNT)
    ]

    horizon_sec = horizon_min * 60
    pred_field = f"p_normal_in_{horizon_min}min"

    # (model_pred, persistence_pred, outcome, route) per matched sample. Two
    # passes: climatology needs the per-route outcome base rate first.
    matched: list[tuple[float, float, float, str]] = []
    route_outcome_sum: dict[str, float] = {}
    route_outcome_n: dict[str, int] = {}
    excluded_schedule = 0

    use_truth = truth_by_key is not None
    for p in predictions:
        # Deterministic planned-resume lookup, not an HMM forecast — skip as a
        # predictor (it can still be a future outcome; condition is HMM-derived).
        if p.recovery_source == "schedule":
            excluded_schedule += 1
            continue
        cur = snap_tick(p.ts)
        future_key = (p.route, cur + horizon_sec)
        future = by_key.get(future_key)
        if future is None:
            continue
        if use_truth:
            assert truth_by_key is not None
            truth_future = truth_by_key.get(future_key, truth_default)
            truth_now = truth_by_key.get((p.route, cur), truth_default)
            if truth_future is None or truth_now is None:
                continue
            outcome = 1.0 if truth_future == "normal" else 0.0
            persistence = 1.0 if truth_now == "normal" else 0.0
        else:
            outcome = 1.0 if future.condition == "normal" else 0.0
            persistence = 1.0 if p.condition == "normal" else 0.0
        pred: float | None = getattr(p, pred_field)
        # A withheld horizon is not a prediction, so it cannot be scored. Skip it
        # the same way a "schedule" row is skipped above, rather than treating the
        # absence as a forecast of zero.
        if pred is None:
            continue
        matched.append((pred, persistence, outcome, p.route))
        route_outcome_sum[p.route] = route_outcome_sum.get(p.route, 0.0) + outcome
        route_outcome_n[p.route] = route_outcome_n.get(p.route, 0) + 1

    base_rate = {
        route: route_outcome_sum[route] / route_outcome_n[route]
        for route in route_outcome_n
    }

    n = len(matched)
    brier_sum = 0.0
    persistence_sum = 0.0
    climatology_sum = 0.0
    for pred, persistence, outcome, route in matched:
        brier_sum += (pred - outcome) ** 2
        persistence_sum += (persistence - outcome) ** 2
        climatology_sum += (base_rate[route] - outcome) ** 2
        idx = min(int(pred * BIN_COUNT), BIN_COUNT - 1)
        b = bins[idx]
        b.n += 1
        b.sum_pred += pred
        b.sum_outcome += outcome

    brier = brier_sum / n if n else None
    brier_persistence = persistence_sum / n if n else None
    brier_climatology = climatology_sum / n if n else None

    # Split by current condition: persistence == 1.0 iff the route is normal now.
    samples = [(pred, per, out) for pred, per, out, _route in matched]
    by_current = {
        "normal_now": _stratum([s for s in samples if s[1] == 1.0]),
        "not_normal_now": _stratum([s for s in samples if s[1] != 1.0]),
    }

    return CalibrationResult(
        horizon_min=horizon_min,
        n=n,
        brier=brier,
        brier_persistence=brier_persistence,
        brier_climatology=brier_climatology,
        bss_persistence=_skill(brier, brier_persistence),
        bss_climatology=_skill(brier, brier_climatology),
        auc=_auc([(pred, out) for pred, _per, out, _route in matched]),
        bins=bins,
        by_current=by_current,
        excluded_schedule=excluded_schedule,
    )


def prequential_calibration(
    predictions: list[PredictionRecord],
    truth_by_key: dict[tuple[str, int], str],
    *,
    severity_floor: int,
    min_samples: int = 200,
) -> dict[str, Any]:
    """Temporal forecast skill against held-out alert-clearance truth: p_normal_in_H
    made at T graded vs the alert state at T+H, across every horizon. The truth map
    is whatever `truth_by_key` carries; `severity_floor` only labels the output.

    This is the primary yardstick once movement (and, later, assigned_n) feed the
    HMM — instantaneous agreement is no longer independent, but a forecast made H
    ticks early is still out-of-sample in time. The truth is alert clearance, which
    is itself a model input, so the independence here is temporal only, not signal.

    Segmented by params_version so a pre-movement fit is never pooled with the
    post-movement one; a version with fewer than `min_samples` matched pairs at the
    primary (shortest) horizon is reported but flagged low_sample, not diluted.
    """

    def _blocks(preds: list[PredictionRecord]) -> list[CalibrationResult]:
        # Coverage against the full stream so a forecast whose T+H lands in another
        # params-version segment is still graded (its outcome is external truth).
        return [
            calibrate(
                preds, h, truth_by_key=truth_by_key, coverage_predictions=predictions
            )
            for h in HORIZONS_MIN
        ]

    by_version: dict[str, Any] = {}
    for version in sorted({p.params_version for p in predictions}):
        seg = [p for p in predictions if p.params_version == version]
        cals = _blocks(seg)
        primary_n = cals[0].n if cals else 0
        by_version[str(version)] = {
            "n_predictions": len(seg),
            "n_matched_primary": primary_n,
            "low_sample": primary_n < min_samples,
            "calibration": _calibration_as_dicts(cals),
        }

    return {
        "truth_source": "alert_feed_clearance",
        "severity_floor": severity_floor,
        "independence": (
            "temporal only — alert truth is a model input, so a forecast H ticks "
            "ahead is out-of-sample but instantaneous agreement is not"
        ),
        "horizons_min": list(HORIZONS_MIN),
        "min_samples": min_samples,
        "overall": _calibration_as_dicts(_blocks(predictions)),
        "by_params_version": by_version,
    }


# --- Recovery / dwell math ---


@dataclass
class RecoveryStats:
    n: int
    mae_min: float | None
    rmse_min: float | None
    iqr_coverage: (
        float | None
    )  # fraction of predictions whose [low,high] contained actual


@dataclass
class RecoveryResult:
    overall: RecoveryStats
    # Macro-average with one sample per regime (each regime's per-tick errors
    # are averaged first, then regimes weighted equally). The per-tick view
    # weights a 6-hour regime ~72x a 30-minute one, so a couple of marathon
    # planned-work regimes dominate MAE. n = number of regimes.
    per_regime: RecoveryStats = field(
        default_factory=lambda: RecoveryStats(
            n=0, mae_min=None, rmse_min=None, iqr_coverage=None
        )
    )
    by_route: dict[str, RecoveryStats] = field(
        default_factory=lambda: {}  # noqa: PIE807
    )
    # Recovery accuracy segmented by the prediction-tick's primary_alert_type. Surfaces
    # whether cause-conditioned dwell quantiles are actually tightening the interval per
    # cause. Predictions with no alert type are omitted from this breakdown.
    by_alert_type: dict[str, RecoveryStats] = field(
        default_factory=lambda: {}  # noqa: PIE807
    )
    # Schedule-recovery rows skipped — deterministic resume lookups graded for
    # adherence elsewhere, not against HMM dwell.
    excluded_schedule: int = 0
    # Rows whose recovery_source names an arm this grade does not describe. A
    # movement-sourced recovery_minutes=0 graded against the alert-shadow clock
    # scores instant recovery on a route the shadow calls disrupted; the two are
    # different arms and must not be crossed. Counted and reported, never
    # silently dropped, so the support this grade actually rests on stays visible.
    excluded_cross_arm: int = 0


# Resolve a prediction to (actual_recovery_tick | None, regime_key). This is the
# ONLY thing that differs between the HMM-argmax truth (recovery_metrics) and the
# independent trip-updates truth (independent_recovery_metrics).
ExitResolver = Callable[["PredictionRecord"], tuple[int | None, tuple[str, int]]]

# Which condition stream decides a route is disrupted at a given tick. The arm
# has to match the truth's frame: HMM-argmax truth is keyed on the filter's own
# regimes, so it must gate on the filter's condition or the regime key it looks
# up will describe a different regime than the one being graded. A truth derived
# outside the model carries no such coupling and gates on the published movement
# arm, which is what consumers actually read.
ConditionArm = Callable[["PredictionRecord"], str]

# recovery_source values each grade may read. recovery_minutes is produced by the
# arm recovery_source names, so a grade must only score the sources whose clock it
# supplies — otherwise it crosses arms (a movement 0 vs. the shadow's disrupted
# clock reads as instant recovery). None normalizes to `hmm` (pre-source JSONL).
SHADOW_RECOVERY_SOURCES = frozenset({"hmm"})
MOVEMENT_RECOVERY_SOURCES = frozenset({"movement"})


def _grade_recovery(
    predictions: list[PredictionRecord],
    exit_for: ExitResolver,
    *,
    arm: ConditionArm,
    graded_sources: frozenset[str],
) -> RecoveryResult:
    """Shared recovery grading: for every prediction made during a disruption that
    subsequently ended, compare recovery_minutes against actual remaining time and
    check IQR coverage. Each prediction-tick is one grading sample. `exit_for`
    supplies the actual recovery time and the regime key to group by; `arm`
    supplies the condition stream that decides which ticks are disruptions.

    `graded_sources` names the recovery_source arms this grade may read.
    recovery_minutes comes from whichever arm recovery_source names, which is not
    necessarily the arm `exit_for`/`arm` describe: a movement-sourced 0 graded
    against the alert-shadow clock scores instant recovery on a route the shadow
    still calls disrupted. Rows whose source is not in `graded_sources` are
    excluded and counted (excluded_cross_arm), so the grade only ever compares an
    arm's prediction against that arm's own clock. (None normalizes to `hmm`.)"""
    abs_errors: list[float] = []
    sq_errors: list[float] = []
    covered = 0
    excluded_schedule = 0
    excluded_cross_arm = 0
    by_route_abs: dict[str, list[float]] = {}
    by_route_sq: dict[str, list[float]] = {}
    by_route_cov: dict[str, list[int]] = {}
    by_alert_abs: dict[str, list[float]] = {}
    by_alert_sq: dict[str, list[float]] = {}
    by_alert_cov: dict[str, list[int]] = {}
    by_regime: dict[tuple[str, int], list[tuple[float, float, int]]] = {}

    for p in predictions:
        # Recovery time is only meaningful during a disruption. A route that is
        # already normal isn't "recovering" — it predicts recovery_minutes=0, and
        # grading that against time-until-the-next-disruption (the end of the
        # current normal regime) swamps MAE and pins IQR coverage near zero. Skip
        # them so the metric reflects actual recoveries. `unknown` and
        # `not_scheduled` are skipped for a different reason: they are the absence
        # of a reading, so there is no disruption to time.
        if arm(p) not in NOT_NORMAL:
            continue
        # Indeterminate rows are clamped, not predicted — including them would
        # bias MAE toward the clamp ceiling.
        if p.recovery_indeterminate:
            continue
        # Schedule recoveries are deterministic resume lookups, graded for
        # adherence elsewhere — not against HMM dwell.
        if p.recovery_source == "schedule":
            excluded_schedule += 1
            continue
        # recovery_minutes was produced by the arm recovery_source names. Grade
        # only the rows whose source this grade's clock actually describes;
        # crossing arms (e.g. a movement 0 vs. the shadow clock) is the bug this
        # gate closes. Count the drop rather than hiding it.
        if (p.recovery_source or "hmm") not in graded_sources:
            excluded_cross_arm += 1
            continue
        exited_at, regime_key = exit_for(p)
        if exited_at is None or exited_at <= p.ts:
            continue
        actual_remaining_min = (exited_at - p.ts) / 60.0
        err = abs(p.recovery_minutes - actual_remaining_min)
        sq_err = (p.recovery_minutes - actual_remaining_min) ** 2
        within = (
            p.recovery_minutes_low <= actual_remaining_min <= p.recovery_minutes_high
        )
        abs_errors.append(err)
        sq_errors.append(sq_err)
        covered += 1 if within else 0
        by_regime.setdefault(regime_key, []).append((err, sq_err, 1 if within else 0))
        by_route_abs.setdefault(p.route, []).append(err)
        by_route_sq.setdefault(p.route, []).append(sq_err)
        by_route_cov.setdefault(p.route, []).append(1 if within else 0)
        if p.primary_alert_type is not None:
            by_alert_abs.setdefault(p.primary_alert_type, []).append(err)
            by_alert_sq.setdefault(p.primary_alert_type, []).append(sq_err)
            by_alert_cov.setdefault(p.primary_alert_type, []).append(1 if within else 0)

    overall = _stats_from(abs_errors, sq_errors, covered)
    by_route = {
        route: _stats_from(
            by_route_abs[route], by_route_sq[route], sum(by_route_cov[route])
        )
        for route in by_route_abs
    }
    by_alert_type = {
        at: _stats_from(by_alert_abs[at], by_alert_sq[at], sum(by_alert_cov[at]))
        for at in by_alert_abs
    }

    # Macro-average: collapse each regime to its mean error/coverage first,
    # then average regimes equally.
    n_regimes = len(by_regime)
    if n_regimes:
        regime_maes: list[float] = []
        regime_mses: list[float] = []
        regime_covs: list[float] = []
        for ticks in by_regime.values():
            k = len(ticks)
            regime_maes.append(sum(e for e, _sq, _w in ticks) / k)
            regime_mses.append(sum(sq for _e, sq, _w in ticks) / k)
            regime_covs.append(sum(w for _e, _sq, w in ticks) / k)
        per_regime = RecoveryStats(
            n=n_regimes,
            mae_min=sum(regime_maes) / n_regimes,
            rmse_min=(sum(regime_mses) / n_regimes) ** 0.5,
            iqr_coverage=sum(regime_covs) / n_regimes,
        )
    else:
        per_regime = RecoveryStats(n=0, mae_min=None, rmse_min=None, iqr_coverage=None)

    return RecoveryResult(
        overall=overall,
        per_regime=per_regime,
        by_route=by_route,
        by_alert_type=by_alert_type,
        excluded_schedule=excluded_schedule,
        excluded_cross_arm=excluded_cross_arm,
    )


def recovery_metrics(
    predictions: list[PredictionRecord],
    transitions: list[TransitionRecord],
) -> RecoveryResult:
    """Grade recovery_minutes against the HMM's OWN regime transitions (the
    filter's argmax flips). Self-consistent — a sanity check, not an independent
    validation. See independent_recovery_metrics.

    Gates on the alert-shadow `condition`, not the published movement arm,
    because the exit lookup is keyed on the filter's own regime clock: gating on
    a different arm would select ticks whose regime key describes an unrelated
    regime. This grades the shadow, and only the shadow."""
    exits: dict[tuple[str, int], int] = {}
    for t in transitions:
        exits[(t.route, t.regime_entered_at)] = t.exited_at

    def exit_for(p: PredictionRecord) -> tuple[int | None, tuple[str, int]]:
        key = (p.route, p.regime_entered_at)
        return exits.get(key), key

    # The shadow clock only describes HMM-dwell forecasts. A movement-sourced
    # recovery_minutes belongs to the movement arm and is graded there, not here.
    return _grade_recovery(
        predictions,
        exit_for,
        arm=lambda p: p.condition,
        graded_sources=SHADOW_RECOVERY_SOURCES,
    )


def independent_recovery_metrics(
    predictions: list[PredictionRecord],
    disruptions: Sequence[Disruption],
) -> RecoveryResult:
    """Grade recovery_minutes against trip-updates-derived actual recovery — an
    INDEPENDENT truth (real trains running), unlike recovery_metrics which grades
    against the model's own argmax. A prediction is matched to the disruption
    interval [start_tick, recovered_tick) covering its tick. Truth is service
    LEVEL, a strong proxy, not service quality.

    Gates on the published movement arm: the truth is derived outside the model,
    so nothing forces the shadow's frame here, and the movement arm is the one
    consumers read.

    Note the two sides measure different things. This truth counts trains in
    service; the movement arm times how fast they advance between stations. A
    line running a full fleet at crawl speed moves the arm and not the truth, and
    a thinned but free-flowing line does the reverse."""
    by_route: dict[str, list[Disruption]] = {}
    for d in disruptions:
        by_route.setdefault(d.route, []).append(d)
    for lst in by_route.values():
        lst.sort(key=lambda d: d.start_tick)

    def exit_for(p: PredictionRecord) -> tuple[int | None, tuple[str, int]]:
        for d in by_route.get(p.route, []):
            if d.start_tick <= p.ts < d.recovered_tick:
                return d.recovered_tick, (p.route, d.start_tick)
        return None, ("", 0)

    # The movement arm is what consumers read; grade only movement-sourced
    # recovery estimates against it. HMM-sourced rows are graded by the shadow.
    return _grade_recovery(
        predictions,
        exit_for,
        arm=published_arm,
        graded_sources=MOVEMENT_RECOVERY_SOURCES,
    )


def _stats_from(
    abs_errors: list[float], sq_errors: list[float], covered: int
) -> RecoveryStats:
    n = len(abs_errors)
    if n == 0:
        return RecoveryStats(n=0, mae_min=None, rmse_min=None, iqr_coverage=None)
    mae = sum(abs_errors) / n
    rmse = (sum(sq_errors) / n) ** 0.5
    return RecoveryStats(n=n, mae_min=mae, rmse_min=rmse, iqr_coverage=covered / n)


# --- Eval assembly + publish ---


def _calibration_as_dicts(
    calibrations: list[CalibrationResult],
) -> list[dict[str, Any]]:
    return [
        {
            "horizon_min": c.horizon_min,
            "n": c.n,
            "brier": c.brier,
            "brier_persistence": c.brier_persistence,
            "brier_climatology": c.brier_climatology,
            "bss_persistence": c.bss_persistence,
            "bss_climatology": c.bss_climatology,
            "auc": c.auc,
            "excluded_schedule": c.excluded_schedule,
            "by_current": {
                stratum: {
                    "n": s.n,
                    "brier": s.brier,
                    "brier_persistence": s.brier_persistence,
                    "bss_persistence": s.bss_persistence,
                    "mean_pred": s.mean_pred,
                    "mean_outcome": s.mean_outcome,
                    "auc": s.auc,
                }
                for stratum, s in c.by_current.items()
            },
            "bins": [
                {
                    "bin_lo": b.bin_lo,
                    "bin_hi": b.bin_hi,
                    "n": b.n,
                    "mean_pred": b.mean_pred,
                    "mean_outcome": b.mean_outcome,
                }
                for b in c.bins
            ],
        }
        for c in calibrations
    ]


def recovery_as_dict(recovery: RecoveryResult, *, graded_arm: str) -> dict[str, Any]:
    """Serialize a recovery result, tagged with the condition arm it graded.

    `graded_arm` is required rather than defaulted: the alert-shadow and the
    movement arm produce materially different numbers, and an untagged block
    reads as the product grade whichever one it happens to be.
    """
    return {
        "graded_arm": graded_arm,
        "overall": _stats_as_dict(recovery.overall),
        "per_regime": _stats_as_dict(recovery.per_regime),
        "by_route": {r: _stats_as_dict(s) for r, s in recovery.by_route.items()},
        "by_alert_type": {
            at: _stats_as_dict(s) for at, s in recovery.by_alert_type.items()
        },
        "excluded_schedule": recovery.excluded_schedule,
        "excluded_cross_arm": recovery.excluded_cross_arm,
    }


# Arm labels for the published eval doc.
SHADOW_ARM_LABEL = "condition (alert-shadow)"
MOVEMENT_ARM_LABEL = "published_condition (movement-primary)"


def build_by_line(
    predictions: list[PredictionRecord],
    transitions: list[TransitionRecord],
    *,
    movement_truth: dict[tuple[str, int], str] | None = None,
    window: tuple[int, int] | None = None,
    min_predictions: int = 50,
) -> dict[str, dict[str, Any]]:
    """Per-route reliability + recovery summary, so the Models tab can filter by
    line straight off the static feed — no credentialed R2 recompute, and the
    filter works on the public (credential-less) deploy where the streams path is
    unavailable. Same estimators as the window-aggregate blocks, sliced per
    route; routes below `min_predictions` over the window are omitted as too thin
    to chart. Per-POINT drilldowns (scatter, swimlane) are deliberately NOT here
    — those stay on the credentialed streams recompute.

    `movement_truth` grades the same forecast against the published
    movement-primary arm, mirroring the window-aggregate pair. Passed in rather
    than derived per route so the truth map is identical to the aggregate's:
    built once over the whole stream, then sliced by the (route, tick) key.

    `window` (start, end) enables per-route effective support. Required for it,
    not optional-with-a-guess: the incident count is meaningless without the span
    it covers, and the aggregate count is NOT a substitute — the line filter
    swaps the adjacent prediction count to this route's, so showing the
    system-wide incident count beside it would claim those incidents support this
    line."""
    preds_by_route: dict[str, list[PredictionRecord]] = defaultdict(list)
    for p in predictions:
        preds_by_route[p.route].append(p)
    trans_by_route: dict[str, list[TransitionRecord]] = defaultdict(list)
    for t in transitions:
        trans_by_route[t.route].append(t)
    out: dict[str, dict[str, Any]] = {}
    for route, preds in sorted(preds_by_route.items()):
        if len(preds) < min_predictions:
            continue
        rec = recovery_metrics(preds, trans_by_route.get(route, []))
        out[route] = {
            "n_predictions": len(preds),
            "calibration": _calibration_as_dicts(
                [calibrate(preds, h) for h in HORIZONS_MIN]
            ),
            # Same forecast, graded against the arm consumers read. Omitted (not
            # empty) when no truth map was supplied, so a caller that skips it is
            # distinguishable from a route with nothing gradeable.
            #
            # Every input here is this route's slice. Coverage especially: the
            # window-aggregate unknown_share is not a per-route rate — a shuttle
            # movement can never judge and a trunk line it always can average to
            # a number true of neither — and the viz renders it as the selected
            # line's own coverage, so the aggregate would be a false claim.
            #
            # No `coverage_predictions` override, unlike the params_version
            # segmentation in build_eval. The T+horizon index is keyed
            # (route, tick), so a route's own rows already contain every outcome
            # its forecasts can look up; passing the whole stream is provably a
            # no-op here and only invites the reader to wonder whether the
            # aggregate leaks into a per-route number.
            **(
                {
                    "calibration_movement": _calibration_as_dicts(
                        [
                            calibrate(
                                preds,
                                h,
                                truth_by_key=movement_truth,
                                truth_default=None,
                            )
                            for h in HORIZONS_MIN
                        ]
                    ),
                    "movement_coverage": published_condition_coverage(preds),
                }
                if movement_truth is not None
                else {}
            ),
            # This route's own incident count, so the line filter never shows the
            # system-wide figure beside a route-scoped prediction count.
            **(
                {
                    "episode_support": episode_support(
                        preds, window_start=window[0], window_end=window[1]
                    )
                }
                if window is not None
                else {}
            ),
            "recovery": recovery_as_dict(rec, graded_arm=SHADOW_ARM_LABEL),
        }
    return out


def episode_support(
    predictions: list[PredictionRecord], *, window_start: int, window_end: int
) -> dict[str, Any]:
    """Effective sample support: how many independent incidents back the window.

    Every per-tick `n` in this document counts 5-minute ticks, and ticks inside
    one regime are almost perfectly autocorrelated — a route sitting disrupted
    for two hours contributes 24 rows and one incident. Reporting only the tick
    count implies a statistical power the window does not have.

    Measured on the published arm over 2026-07-11..08-23, six consecutive 7-day
    windows carried 56k-58k tick-rows each (indistinguishable) and 5, 8, 8, 16,
    26 and 89 episodes — a 17.8x spread in real support behind a flat advertised
    n. That is why this ships next to the tick counts rather than in a CLI report.

    Restricted to rows that actually carry `published_condition`. `model_episodes`
    resolves the arm through `published_arm`, which falls back to the alert-shadow
    `condition` for rows written before the published field shipped (2026-07-11) —
    so feeding it the raw window silently mixes arms as soon as the window reaches
    back past that date. Measured: the full 91-day archive scores 1,781 episodes
    that way against 153 on the published arm alone, a 12x inflation from the
    shadow arm's flapping. Legacy rows are excluded and counted, and the covered
    span is reported, so a widened `--days` cannot quietly restate the arm.
    """
    # Imported here, not at module scope: scorecard and episodes both import this
    # module, so a top-level import would be circular. Same pattern as
    # load_transition_matrices' cap import.
    from training.episodes import episodes_summary
    from training.scorecard import model_episodes

    on_arm = [p for p in predictions if p.published_condition is not None]
    if not on_arm:
        return {
            "graded_arm": published_arm_label(predictions),
            "source_composition": published_arm_source_composition(predictions),
            "n_episodes": 0,
            "n_left_censored": 0,
            "n_right_censored": 0,
            "n_standing": 0,
            "standing_tick_share": 0.0,
            "tick_rows": 0,
            "excluded_pre_arm_rows": len(predictions),
            "covered": None,
        }
    # The support describes the span the arm actually covers, not the requested
    # window: asking for 90 days when the field is 43 days old must not read as
    # 43 days' worth of incidents spread over 90.
    covered_start = max(window_start, min(p.ts for p in on_arm))
    episodes = model_episodes(on_arm, window_start=covered_start, window_end=window_end)
    s = episodes_summary(episodes)
    return {
        "graded_arm": published_arm_label(on_arm),
        "source_composition": published_arm_source_composition(on_arm),
        "n_episodes": s["n"],
        # Censored episodes have an unobserved endpoint, so they cannot support a
        # duration or recovery claim even though they are real incidents.
        "n_left_censored": s["n_left_censored"],
        "n_right_censored": s["n_right_censored"],
        # Standing advisories (>=24h) are single incidents that dominate a tick
        # count outright; held out of acute grading, reported here.
        "n_standing": s["n_standing"],
        "standing_tick_share": s["standing_tick_share"],
        "tick_rows": len(on_arm),
        "excluded_pre_arm_rows": len(predictions) - len(on_arm),
        "covered": {"start": covered_start, "end": window_end},
    }


# Independent incidents a params-version segment needs before its recovery
# numbers stand on their own. Counted in regimes, not ticks: ticks inside one
# regime are almost perfectly autocorrelated, so a 900-tick segment can rest on
# a handful of incidents.
#
# 20 is the floor at which a segment's MAE stops being a statement about which
# incidents happened to land in it. The measurement behind that: six
# consecutive 7-day windows on this archive carried 5, 8, 8, 16, 26 and 89
# incidents — a 17.8x swing behind an almost flat tick count — so anything in
# single or low double digits is inside that noise band.
MIN_RECOVERY_REGIMES = 20


def recovery_by_params_version(
    predictions: list[PredictionRecord],
    transitions: list[TransitionRecord],
    *,
    window_start: int,
    window_end: int,
) -> dict[str, Any]:
    """Recovery metrics segmented by the params version that produced them.

    Mirrors `prequential_calibration`'s segmentation for the same reason: the
    window spans several weekly retrains, so the pooled recovery block grades a
    mixture of models and no number in it belongs to the model now running. A
    week-over-week move in the pooled MAE can be composition alone.

    `transitions` is passed whole to every segment. The outcome a forecast is
    graded against is external truth, so an outcome landing after the next
    retrain is still that forecast's outcome — segmenting the truth as well
    would drop every forecast made near a retrain boundary.

    `low_sample` is advisory, not a filter: a thin segment ships with the flag
    rather than being dropped, because "the current model has four graded
    incidents" is itself the finding the pooled block was hiding.

    It is sized on `per_regime.n` — regimes graded on the shadow arm, the same
    arm these metrics grade. Deliberately not `episode_support.n_episodes`,
    which is computed on the published movement arm: that count describes a
    different arm's incidents and cannot establish the sample size for a
    shadow-arm metric, however tempting the adjacency.
    """
    by_version: dict[str, Any] = {}
    for version in sorted({p.params_version for p in predictions if p.params_version}):
        seg = [p for p in predictions if p.params_version == version]
        rec = recovery_metrics(seg, transitions)
        # The segment's own end, not the window's: an older version's evidence
        # stops at its last prediction, and reporting the window end would
        # spread its incidents over a span it never covered.
        seg_end = min(window_end, max(p.ts for p in seg))
        by_version[str(version)] = {
            "n_predictions": len(seg),
            # Ticks that survived into a graded pair, then the incident count
            # behind them. Both ship: the tick count is what every other n in
            # this document means, and the regime count is the one that says how
            # much independent evidence the segment carries.
            "n_graded": rec.overall.n,
            "n_regimes": rec.per_regime.n,
            "low_sample": rec.per_regime.n < MIN_RECOVERY_REGIMES,
            "recovery": recovery_as_dict(rec, graded_arm=SHADOW_ARM_LABEL),
            "episode_support": episode_support(
                seg, window_start=window_start, window_end=seg_end
            ),
        }
    return by_version


def build_eval(
    predictions: list[PredictionRecord],
    transitions: list[TransitionRecord],
    *,
    window_start: int,
    window_end: int,
) -> dict[str, Any]:
    calibrations = [calibrate(predictions, h) for h in HORIZONS_MIN]
    # The same forecast graded against the arm consumers actually read. The
    # shadow block above answers "does the filter predict its own alert-driven
    # label"; this one answers "does it predict what movement will say", which is
    # the question the product surface poses.
    movement_truth = movement_truth_by_key(predictions)
    movement_calibrations = [
        calibrate(predictions, h, truth_by_key=movement_truth, truth_default=None)
        for h in HORIZONS_MIN
    ]
    recovery = recovery_metrics(predictions, transitions)

    # Per-params-version segment: the full-window metrics mix every params
    # version active during the window, which dilutes (or masks) the effect of
    # the latest retrain. The pipeline is prequential — params are always
    # trained on data strictly before the prediction — so this is isolation of
    # the current model's performance, not a leakage guard. Empty/None when no
    # prediction carries a version tag (older JSONL).
    recovery_versions = recovery_by_params_version(
        predictions, transitions, window_start=window_start, window_end=window_end
    )
    latest_version = max((p.params_version for p in predictions), default=0)
    current_params: dict[str, Any] | None = None
    if latest_version > 0:
        current = [p for p in predictions if p.params_version == latest_version]
        seg = recovery_versions[str(latest_version)]
        current_params = {
            "trained_at": latest_version,
            "n_predictions": len(current),
            # How much of that segment survived into a graded pair, the incident
            # count behind it, and whether that is enough to read. Thin by
            # construction — weekly retrain, 28-day window — so the verdict
            # ships with the numbers rather than leaving a reader to infer the
            # segment's weight from n_predictions.
            "n_graded": seg["n_graded"],
            "n_regimes": seg["n_regimes"],
            "low_sample": seg["low_sample"],
            "min_regimes": MIN_RECOVERY_REGIMES,
            # `coverage_predictions` is the whole stream, not the segment: a
            # forecast made just before a retrain has its T+horizon outcome
            # written under the next version, and grading it only against
            # same-version rows would drop every forecast at the boundary.
            "calibration": _calibration_as_dicts(
                [
                    calibrate(current, h, coverage_predictions=predictions)
                    for h in HORIZONS_MIN
                ]
            ),
            "recovery": seg["recovery"],
            "episode_support": seg["episode_support"],
        }

    return {
        "generated_at": int(datetime.now(UTC).timestamp()),
        "provenance": code_provenance(),
        # Truth-definition version in effect. `calibration` and `recovery` grade
        # the alert-shadow `condition` against itself — self-consistency, not the
        # severity truth. `calibration_movement` and `recovery_independent` grade
        # the movement arm consumers actually read; every block carries the arm
        # it graded, because the two disagree materially.
        "truth_version": TRUTH_VERSION,
        "window": {"start": window_start, "end": window_end},
        "predictions_seen": len(predictions),
        "transitions_seen": len(transitions),
        # Effective sample support behind every per-tick n above. Ticks inside one
        # regime are autocorrelated, so the episode count is the number that says
        # how much independent evidence the window carries.
        "episode_support": episode_support(
            predictions, window_start=window_start, window_end=window_end
        ),
        "current_params": current_params,
        # Every version in the window, not just the current one. A single
        # current-model number still hides that the previous retrain scored
        # twice as well on three times the support, which is the difference
        # between a real improvement and a thin sample.
        "recovery_by_params_version": recovery_versions,
        "calibration": _calibration_as_dicts(calibrations),
        "calibration_arm": SHADOW_ARM_LABEL,
        "calibration_movement": {
            "graded_arm": published_arm_label(predictions),
            "source_composition": published_arm_source_composition(predictions),
            "coverage": published_condition_coverage(predictions),
            "horizons": _calibration_as_dicts(movement_calibrations),
        },
        "recovery": recovery_as_dict(recovery, graded_arm=SHADOW_ARM_LABEL),
        "drift": {"unmapped_alert_type": unmapped_alert_type_drift(predictions)},
        # Per-route reliability + recovery so the Models tab filters by line off
        # the static feed (see build_by_line); the compact subset lands in
        # calibration.json too.
        "by_line": build_by_line(
            predictions,
            transitions,
            movement_truth=movement_truth,
            window=(window_start, window_end),
        ),
    }


def _stats_as_dict(s: RecoveryStats) -> dict[str, Any]:
    return {
        "n": s.n,
        "mae_min": s.mae_min,
        "rmse_min": s.rmse_min,
        "iqr_coverage": s.iqr_coverage,
    }


def publish_eval(client: S3Client, bucket: str, eval_doc: dict[str, Any]) -> None:
    client.put_object(
        Bucket=bucket,
        Key=EVAL_KEY,
        Body=json.dumps(eval_doc).encode(),
        ContentType="application/json",
        CacheControl="public, max-age=300, s-maxage=900",
    )


def load_transition_matrices(client: S3Client, bucket: str) -> dict[str, Any]:
    """Pull the per-route 3x3 transition matrices out of state/params.json.

    Bundled into calibration.json so a browser-only viz can draw the transition
    heatmap without LIST/credentialed access to state/. trained_at is the params
    version the matrices came from; routes maps route -> matrix in STATES order.
    Empty (trained_at=None) before the first weekly train.

    `self_loop_cap` carries the per-state ceiling the fit was clamped to
    (train_em.MAX_SELF_LOOP), because a diagonal sitting exactly on its ceiling
    is a hyperparameter, not a learned rate, and the heatmap must be able to say
    so. On the 2026-08-13 params that is 23/28 routes for normal and effectively
    28/28 and 27/28 for disrupted and suspended — so most of what the panel
    presents as this line's dynamics is the cap.
    """
    # Imported here, not at module scope: train_em imports training.dwell, which
    # imports this module for TransitionRecord, so a top-level import would be
    # circular. Same pattern as planned_work's archive_read import.
    from training.train_em import MAX_SELF_LOOP

    try:
        body = client.get_object(Bucket=bucket, Key=PARAMS_KEY)["Body"].read()
        params: dict[str, Any] = json.loads(body)
    except Exception:
        return {
            "trained_at": None,
            "states": list(STATES),
            "routes": {},
            "self_loop_cap": list(MAX_SELF_LOOP),
        }
    raw_routes: dict[str, Any] = params.get("routes") or {}
    routes: dict[str, Any] = {
        route: p["transition"]
        for route, p in raw_routes.items()
        if isinstance(p.get("transition"), list) and len(p["transition"]) == len(STATES)
    }
    return {
        "trained_at": params.get("trained_at"),
        "states": list(STATES),
        "routes": routes,
        "self_loop_cap": list(MAX_SELF_LOOP),
    }


def build_calibration(
    eval_doc: dict[str, Any], transition_matrices: dict[str, Any]
) -> dict[str, Any]:
    """Compact public subset of eval.json for the hosted viz Models tab.

    Keeps the window-aggregate reliability bins, Brier/skill per horizon, and
    overall + per-regime recovery, plus the transition matrices. Drops the heavy
    breakdowns (recovery.by_route, recovery.by_alert_type, the full per-version
    index) that multiply by route/alert-type/params-version — those stay in
    eval.json.

    `current_params` ships trimmed to the same overall/per-regime shape. The
    window is 28 days and retrains are weekly, so the pooled recovery block is
    a mixture over three or four models and none of its numbers describe the
    one now running — a page that reads only the pooled block cannot say
    whether a retrain helped. The segment carries its own support and a
    low_sample flag because at a quarter of the window it is often too thin to
    stand alone, and the surface has to be able to say which it is.

    Both graded arms ship, each with its label. Publishing only the shadow block
    is what made the Models page report AUC 0.406 for a forecast that scores
    0.961 against the arm it actually forecasts: p_normal_in_H comes from the
    movement arm (worker/src/snapshot.ts gates it to recovery_source movement or
    schedule), while the shadow block grades it against the alert regime. Neither
    number is the answer on its own — the movement arm carries far thinner
    not-normal support and loses to climatology — so the surface gets both plus
    the coverage that says how much of the window movement could judge at all.
    """
    return {
        "generated_at": eval_doc["generated_at"],
        "truth_version": eval_doc["truth_version"],
        "provenance": eval_doc["provenance"],
        "window": eval_doc["window"],
        "predictions_seen": eval_doc["predictions_seen"],
        "transitions_seen": eval_doc["transitions_seen"],
        # Small and load-bearing: without it the page advertises a tick count that
        # overstates independent evidence by three orders of magnitude.
        "episode_support": eval_doc["episode_support"],
        "calibration": eval_doc["calibration"],
        "calibration_arm": eval_doc["calibration_arm"],
        "calibration_movement": eval_doc["calibration_movement"],
        # `graded_arm` rides along: trimming it off left the page showing a
        # shadow-arm MAE with nothing to say so, next to a movement-arm
        # reliability chart. Both blocks below grade the shadow — the exit
        # lookup in recovery_metrics is keyed on the filter's own regime clock,
        # so it cannot grade another arm — and the label is what keeps that
        # readable instead of implied.
        "recovery": {
            "graded_arm": eval_doc["recovery"]["graded_arm"],
            "overall": eval_doc["recovery"]["overall"],
            "per_regime": eval_doc["recovery"]["per_regime"],
        },
        # The running model's own grade, trimmed to the pooled block's shape so
        # the surface can show them side by side. `low_sample` is the whole
        # point: without it a thin segment reads as an improvement.
        "current_params": (
            {
                "trained_at": cp["trained_at"],
                "n_predictions": cp["n_predictions"],
                "n_graded": cp["n_graded"],
                "low_sample": cp["low_sample"],
                "n_regimes": cp["n_regimes"],
                "min_regimes": cp["min_regimes"],
                "calibration": cp["calibration"],
                "episode_support": cp["episode_support"],
                "recovery": {
                    "graded_arm": cp["recovery"]["graded_arm"],
                    "overall": cp["recovery"]["overall"],
                    "per_regime": cp["recovery"]["per_regime"],
                },
            }
            if (cp := eval_doc.get("current_params"))
            else None
        ),
        "drift": eval_doc["drift"],
        "transition_matrices": transition_matrices,
        # Per-route reliability + recovery for the line filter, trimmed to what
        # the Models tab draws (bins/brier/skill + overall & per-regime recovery)
        # — the per-route/per-alert recovery breakdowns stay in eval.json.
        "by_line": {
            route: {
                "n_predictions": v["n_predictions"],
                "calibration": v["calibration"],
                "calibration_movement": v.get("calibration_movement"),
                # This route's own movement coverage, so the line view never
                # renders the window-aggregate rate as a route-specific one.
                "movement_coverage": v.get("movement_coverage"),
                "episode_support": v.get("episode_support"),
                "recovery": {
                    "overall": v["recovery"]["overall"],
                    "per_regime": v["recovery"]["per_regime"],
                },
            }
            for route, v in eval_doc.get("by_line", {}).items()
        },
    }


def publish_calibration(
    client: S3Client, bucket: str, calibration_doc: dict[str, Any]
) -> None:
    client.put_object(
        Bucket=bucket,
        Key=CALIBRATION_KEY,
        Body=json.dumps(calibration_doc).encode(),
        ContentType="application/json",
        CacheControl="public, max-age=300, s-maxage=900",
    )


# --- CLI ---


def independent_recovery_report(
    predictions: list[PredictionRecord],
    series: dict[tuple[str, int], int],
    baseline: dict[tuple[str, Any], float],
) -> dict[str, Any]:
    """Grade recovery_minutes against disruptions derived from the trip-updates
    service metric — a recovery truth independent of the HMM's own argmax.
    `series`/`baseline` come from load_r2.build_service_series/compute_baseline
    so a caller that already built them for another truth need not rebuild.

    Binned by degradation_label.BIN_FN, not tod_bin: this is the same
    degrade/recover call that module reports on, and a truth that fires at
    every wide-bin edge would grade the arm against the clock."""
    from training.degradation_label import BIN_FN
    from training.load_r2 import derive_actual_recovery

    disruptions = derive_actual_recovery(series, baseline, bin_fn=BIN_FN)
    result = independent_recovery_metrics(predictions, disruptions)
    return {
        **recovery_as_dict(result, graded_arm=published_arm_label(predictions)),
        "source_composition": published_arm_source_composition(predictions),
        "truth_source": "trip_updates_service_level",
        "n_disruptions": len(disruptions),
        "n_baseline_cells": len(baseline),
        # A zero graded n against a non-zero n_disruptions is the diagnostic
        # case: the arm and the truth never overlapped on the same route-tick.
        # Coverage separates "movement had no reading" from genuine disagreement.
        "coverage": published_condition_coverage(list(predictions)),
    }


def build_independent_recovery(
    client: S3Client,
    predictions: list[PredictionRecord],
    start_date: date,
    end_date: date,
) -> dict[str, Any] | None:
    """Fetch the trip-updates archive and grade recovery against it. Returns
    None until the archive accumulates (the metric ships archive-first; ~2 weeks
    before the baseline is trustworthy). A load failure is non-fatal."""
    from training.degradation_label import BIN_FN
    from training.load_r2 import (
        build_service_series,
        compute_baseline,
        fetch_trip_update_metrics,
    )

    try:
        bodies = fetch_trip_update_metrics(
            start_date=start_date, end_date=end_date, client=client
        )
    except Exception as exc:
        print(f"recovery_independent: trip-updates load failed ({exc})")
        return None
    if not bodies:
        return None
    series = build_service_series(bodies)
    baseline = compute_baseline(series, bin_fn=BIN_FN)
    return independent_recovery_report(predictions, series, baseline)


def build_emission_drift(
    client: S3Client,
    bucket: str,
    predictions: Sequence[PredictionRecord],
    start: date,
    end: date,
) -> dict[str, Any]:
    """Drift of the emission channels vs the training reference in params.json.

    Builds the current window's per-(route, tod_bin) profile the same way the
    trainer built the stored reference (same masking), then scores PSI + flag
    deltas. Returns {available: False} when params predate the stored profile."""
    from training.drift import build_input_profile, emission_channel_drift
    from training.load_r2 import (
        build_tick_observations,
        fetch_objects,
        list_alert_keys,
        presence_mask_from_predictions,
    )

    try:
        body = client.get_object(Bucket=bucket, Key=PARAMS_KEY)["Body"].read()
        params: dict[str, Any] = json.loads(body)
        reference: dict[str, Any] = params.get("input_profile") or {}
    except Exception as exc:
        print(f"emission-drift: params load failed ({exc})")
        return {"available": False}
    if not reference:
        return {"available": False}

    keys = list_alert_keys(client, bucket, start, end)
    bodies = fetch_objects(client, bucket, keys)
    mask = presence_mask_from_predictions(predictions)
    ticks = build_tick_observations(bodies, active_mask=mask)
    current = build_input_profile(ticks)
    return {"available": True, **emission_channel_drift(reference, current)}


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Self-grading job")
    parser.add_argument("--days", type=int, default=7, help="window length in days")
    parser.add_argument(
        "--no-publish",
        action="store_true",
        help="print eval doc instead of writing to R2",
    )
    args = parser.parse_args(argv)

    cfg: R2Config = load_config()
    client = make_client(cfg)

    today = datetime.now(UTC).date()
    start_date = today - timedelta(days=args.days - 1)
    window_end = int(datetime.now(UTC).timestamp())
    window_start = int(
        datetime(
            start_date.year, start_date.month, start_date.day, tzinfo=UTC
        ).timestamp()
    )

    predictions = load_predictions(client, cfg.bucket, start_date, today)
    transitions = load_transitions(client, cfg.bucket, start_date, today)
    eval_doc = build_eval(
        predictions, transitions, window_start=window_start, window_end=window_end
    )
    eval_doc["recovery_independent"] = build_independent_recovery(
        client, predictions, start_date, today
    )
    eval_doc["drift"]["emission_channels"] = build_emission_drift(
        client, cfg.bucket, predictions, start_date, today
    )
    transition_matrices = load_transition_matrices(client, cfg.bucket)
    calibration_doc = build_calibration(eval_doc, transition_matrices)

    if args.no_publish:
        print(json.dumps(eval_doc, indent=2))
        print(json.dumps(calibration_doc, indent=2))
    else:
        publish_eval(client, cfg.bucket, eval_doc)
        publish_calibration(client, cfg.bucket, calibration_doc)
        print(
            f"published {EVAL_KEY} + {CALIBRATION_KEY}: "
            f"{len(predictions)} predictions, {len(transitions)} transitions"
        )

    # Page on a dark movement channel. Published (or printed) first so the number
    # is on record either way; the non-zero exit is what the daily workflow turns
    # into a failure email.
    alarm = movement_coverage_alarm(eval_doc["calibration_movement"]["coverage"])
    if alarm is not None:
        print(f"::error::{alarm}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
