"""Unit tests for the per-route trainer (training/train_em.py).

Covers pooling + prior anchoring, the self-loop cap, and the R2 write paths
(live pointer + versioned snapshot) via a fake S3 client — no real R2.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from typing import TYPE_CHECKING, Any, cast
from zoneinfo import ZoneInfo

import pytest
from botocore.exceptions import ClientError

from momentarily.gtfs.static import RoutePattern
from momentarily.hmm import EmissionParams, HMMParams, Observation, schedule_bin
from training.dwell import DwellQuantiles
from training.eval import MovementTransitionRecord, PredictionRecord, TransitionRecord
from training.load_r2 import (
    MIN_MATCHED_TRIPS,
    MIN_SCHEDULE_TICKS,
    P0_FLOOR,
    SERVICE_MIN_NIGHTS,
    ServiceQuantiles,
    compute_schedule_rate,
    schedule_rate_to_json,
)
from training.prov import ArtifactFacts, FeedFacts
from training.publish_params import (
    DWELL_WINDOW_DAYS,
    PARAMS_KEY,
    PROV_KEY,
    PUBLIC_PROV_KEY,
    PUBLIC_PROV_PREFIX,
    SCHEMA_VERSION,
    SERVICE_SIDECAR_WINDOW_DAYS,
    VERSIONED_PARAMS_PREFIX,
    VERSIONED_PROV_PREFIX,
    CorpusStats,
    params_to_json,
    write_params,
    write_prov,
    write_segment_dwell,
    write_segment_params,
)
from training.r2_client import R2Config
from training.train_em import (
    MAX_SELF_LOOP,
    MIN_DATA_DAYS,
    MovementInputs,
    ServiceInputs,
    _apply_advance_prior,  # pyright: ignore[reportPrivateUsage]
    _cap_self_loops,  # pyright: ignore[reportPrivateUsage]
    _movement_baseline,  # pyright: ignore[reportPrivateUsage]
    _movement_dwell,  # pyright: ignore[reportPrivateUsage]
    _service_baseline,  # pyright: ignore[reportPrivateUsage]
    compute_advance_baseline_by_route,
    main,
    train,
)

if TYPE_CHECKING:
    from mypy_boto3_s3 import S3Client


# A two-hop skeleton: A01N is a source, A03N a sink, so through_stops names only
# A02N. Stubbed in for main's one static-timetable fetch — the unit tests must
# not reach the network, and the through set has to be a real one so the
# published stop set is exercised rather than defaulted away.
_STATIC_SUCCESSORS: dict[tuple[str, str, str], list[tuple[str, int]]] = {
    ("A", "north", "A01N"): [("A02N", 5)],
    ("A", "north", "A02N"): [("A03N", 5)],
}

# The stopping patterns the same fixture would publish: the A-north chain as one
# ordered run, so a stubbed static topology carries route_stops like a real one.
_STATIC_PATTERNS: dict[tuple[str, str], list[RoutePattern]] = {
    ("A", "north"): [RoutePattern(stops=("A01N", "A02N", "A03N"), n_trips=5)],
}


def _approx(expected: float) -> object:
    """Typed wrapper around ``pytest.approx``.

    pytest's ``approx`` leaks ``Unknown`` through its ``ApproxBase`` return type
    under strict mode, so we pin the boundary to ``object`` once here.
    """
    return pytest.approx(expected)  # pyright: ignore[reportUnknownMemberType]


def _quiet(n: int) -> list[Observation]:
    return [
        Observation(
            alert_count=0,
            severity_sum=0,
            has_suspended_alert=False,
            has_delays=False,
            has_service_change=False,
            tod_bin=0,
        )
    ] * n


def _noisy(n: int) -> list[Observation]:
    return [
        Observation(
            alert_count=8,
            severity_sum=40,
            has_suspended_alert=False,
            has_delays=True,
            has_service_change=False,
            tod_bin=0,
        )
    ] * n


def test_train_assigns_global_prior_to_thin_routes() -> None:
    series = {
        "FAT": _quiet(200) + _noisy(200) + _quiet(200),  # rich enough
        "THIN": _quiet(5),  # under MIN_TICKS — should fall back to prior
    }
    global_prior, per_route = train(series, min_ticks=100, prior_strength=10.0)
    assert per_route["THIN"] == global_prior
    assert per_route["FAT"] is not global_prior  # was actually fitted


def test_train_pools_observations_for_global() -> None:
    """The global prior should reflect both routes — neither extreme."""
    series = {
        "QUIET": _quiet(500),
        "NOISY": _noisy(500),
    }
    global_prior, _per_route = train(series, min_ticks=100, prior_strength=10.0)
    # Global λ in the "active" state should sit somewhere between pure quiet (0)
    # and pure noisy (~8) — i.e. it actually learned from both.
    active_lams = sorted(global_prior.emissions.poisson_lambda)
    assert active_lams[-1] > 1.0, f"top λ unrealistically low: {active_lams}"


def test_train_advance_priors_anchor_fitted_route_normal_state() -> None:
    """A fitted route with a measured baseline anchors advance_rate[0] to the
    fed rate. Observations carry has_movement=False, so EM never updates
    advance_rate from data — this is a pure pass-through of the fed prior."""
    fed_rate = 0.42
    series = {
        "OTHER": _quiet(200) + _noisy(200) + _quiet(200),
        "FED": _quiet(150),
    }
    _global_prior, per_route = train(
        series, min_ticks=100, prior_strength=10.0, advance_priors={"FED": fed_rate}
    )
    fitted = per_route["FED"]
    assert abs(fitted.emissions.advance_rate[0] - fed_rate) < 1e-9
    assert fitted.emissions.advance_rate[1] == _approx(0.3)
    assert fitted.emissions.advance_rate[2] == _approx(0.02)


def test_train_without_advance_priors_keeps_default_advance_rate() -> None:
    """A fitted route with no measured baseline keeps the hardcoded 0.6 default."""
    series = {
        "OTHER": _quiet(200) + _noisy(200) + _quiet(200),
        "FED": _quiet(150),
    }
    _global_prior, per_route = train(series, min_ticks=100, prior_strength=10.0)
    assert per_route["FED"].emissions.advance_rate == (0.6, 0.3, 0.02)


def test_train_advance_priors_thin_route_inherits_global_but_carries_fed_rate() -> None:
    """A thin route (< min_ticks) with a measured baseline inherits the global
    prior's shape but is a distinct object carrying the fed advance rate."""
    fed_rate = 0.42
    series = {
        "FAT": _quiet(200) + _noisy(200) + _quiet(200),
        "THIN": _quiet(5),
    }
    global_prior, per_route = train(
        series, min_ticks=100, prior_strength=10.0, advance_priors={"THIN": fed_rate}
    )
    thin = per_route["THIN"]
    assert thin is not global_prior
    assert abs(thin.emissions.advance_rate[0] - fed_rate) < 1e-9
    assert thin.transition == global_prior.transition
    assert thin.initial == global_prior.initial
    assert thin.emissions.advance_rate[1:] == global_prior.emissions.advance_rate[1:]


def _params_with_transition(
    transition: tuple[tuple[float, float, float], ...],
) -> HMMParams:
    return HMMParams(
        transition=transition,
        initial=(0.9, 0.08, 0.02),
        emissions=EmissionParams(
            poisson_lambda=(0.3, 4.0, 12.0),
            gamma_alpha=(1.0, 3.0, 6.0),
            gamma_beta=(2.0, 0.4, 0.2),
            bernoulli_p=(0.001, 0.05, 0.95),
        ),
    )


def test_cap_self_loops_clamps_and_renormalizes() -> None:
    params = _params_with_transition(
        ((0.999, 0.0008, 0.0002), (0.08, 0.9, 0.02), (0.003, 0.002, 0.995))
    )
    capped = _cap_self_loops(params)
    for s in range(3):
        row = capped.transition[s]
        assert row[s] <= MAX_SELF_LOOP[s] + 1e-9, f"row {s} self-loop not capped: {row}"
        assert abs(sum(row) - 1.0) < 1e-9, f"row {s} not normalized: {row}"
    # Untouched row passes through unchanged (0.9 is below the disrupted cap).
    assert capped.transition[1] == (0.08, 0.9, 0.02)
    # Off-diagonal proportions are preserved when redistributing freed mass.
    assert capped.transition[0][1] / capped.transition[0][2] == _approx(4.0)


def test_cap_self_loops_handles_zero_off_diagonal() -> None:
    # A degenerate row [0, 0, 1] has no off-diagonal mass to scale — freed mass
    # must spread evenly instead of dividing by zero.
    capped = _cap_self_loops(
        _params_with_transition(
            ((0.95, 0.03, 0.02), (0.05, 0.93, 0.02), (0.0, 0.0, 1.0))
        )
    )
    row = capped.transition[2]
    assert row[2] == _approx(MAX_SELF_LOOP[2])
    assert row[0] == _approx((1.0 - MAX_SELF_LOOP[2]) / 2)
    assert row[1] == _approx((1.0 - MAX_SELF_LOOP[2]) / 2)


def test_apply_advance_prior_overrides_only_normal_state() -> None:
    """Only the normal (index 0) advance_rate changes; disrupted/suspended and
    every other emission channel pass through untouched."""
    params = _params_with_transition(
        ((0.95, 0.04, 0.01), (0.08, 0.90, 0.02), (0.02, 0.10, 0.88))
    )
    updated = _apply_advance_prior(params, 0.42)
    assert updated.emissions.advance_rate == (0.42, 0.3, 0.02)
    assert updated.emissions.poisson_lambda == params.emissions.poisson_lambda
    assert updated.emissions.gamma_alpha == params.emissions.gamma_alpha
    assert updated.emissions.gamma_beta == params.emissions.gamma_beta
    assert updated.emissions.bernoulli_p == params.emissions.bernoulli_p
    assert updated.transition == params.transition


def test_apply_advance_prior_overrides_every_bin_when_present() -> None:
    """emissions_by_bin, when present, gets the same normal-only override in
    every bin — the prior survives a TOD-conditioned model."""
    base = _params_with_transition(
        ((0.95, 0.04, 0.01), (0.08, 0.90, 0.02), (0.02, 0.10, 0.88))
    )
    by_bin = (
        replace(base.emissions, advance_rate=(0.5, 0.25, 0.01)),
        replace(base.emissions, advance_rate=(0.7, 0.35, 0.03)),
    )
    params = replace(base, emissions_by_bin=by_bin)
    updated = _apply_advance_prior(params, 0.42)
    assert updated.emissions_by_bin is not None
    assert [e.advance_rate for e in updated.emissions_by_bin] == [
        (0.42, 0.25, 0.01),
        (0.42, 0.35, 0.03),
    ]


def test_apply_advance_prior_leaves_missing_emissions_by_bin_as_none() -> None:
    """emissions_by_bin is None (no per-bin fit yet) stays None."""
    params = _params_with_transition(
        ((0.95, 0.04, 0.01), (0.08, 0.90, 0.02), (0.02, 0.10, 0.88))
    )
    updated = _apply_advance_prior(params, 0.42)
    assert updated.emissions_by_bin is None


def test_params_to_json_round_trip_shape() -> None:
    params = HMMParams(
        transition=((0.9, 0.08, 0.02), (0.1, 0.85, 0.05), (0.02, 0.13, 0.85)),
        initial=(0.8, 0.15, 0.05),
        emissions=EmissionParams(
            poisson_lambda=(0.3, 4.0, 12.0),
            gamma_alpha=(1.0, 3.0, 6.0),
            gamma_beta=(2.0, 0.4, 0.2),
            bernoulli_p=(0.001, 0.05, 0.95),
        ),
    )
    body = params_to_json(params)
    assert body["transition"] == [
        [0.9, 0.08, 0.02],
        [0.1, 0.85, 0.05],
        [0.02, 0.13, 0.85],
    ]
    assert body["initial"] == [0.8, 0.15, 0.05]
    assert body["emissions"]["poisson_lambda"] == (0.3, 4.0, 12.0)
    # emissions_by_bin omitted when params.emissions_by_bin is None
    assert "emissions_by_bin" not in body
    # The service Gaussian is DROPPED from published params (2026-08-31 fit-or-drop
    # verdict): omitting it turns the live service channel off via the Worker's
    # optional-param gate, no Worker deploy. Alert + movement channels stay.
    assert "service_mu" not in body["emissions"]
    assert "service_sigma" not in body["emissions"]
    assert "advance_rate" in body["emissions"]
    assert "bernoulli_p" in body["emissions"]


def test_params_to_json_drops_service_gaussian_in_every_bin() -> None:
    """The drop applies to the per-TOD-bin emissions too, not just the top-level
    set — a bin that still shipped service_mu would re-enable the channel for that
    bin live."""
    em = EmissionParams(
        poisson_lambda=(0.3, 4.0, 12.0),
        gamma_alpha=(1.0, 3.0, 6.0),
        gamma_beta=(2.0, 0.4, 0.2),
        bernoulli_p=(0.001, 0.05, 0.95),
        service_mu=(1.0, 0.6, 0.05),
        service_sigma=(0.3, 0.3, 0.15),
    )
    params = HMMParams(
        transition=((0.9, 0.08, 0.02), (0.1, 0.85, 0.05), (0.02, 0.13, 0.85)),
        initial=(0.8, 0.15, 0.05),
        emissions=em,
        emissions_by_bin=tuple(em for _ in range(5)),
    )
    body = params_to_json(params)
    assert "service_mu" not in body["emissions"]
    for binned in body["emissions_by_bin"]:
        assert "service_mu" not in binned
        assert "service_sigma" not in binned


class _FakeS3:
    """Minimal stand-in for the boto3 S3 client — captures put_object calls."""

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        # Per-key CacheControl as written, so a test can assert the cache policy
        # the public objects carry, not just their bytes.
        self.cache_control: dict[str, str | None] = {}

    def put_object(
        self,
        *,
        Bucket: str,
        Key: str,
        Body: bytes,
        CacheControl: str | None = None,
        **_: object,
    ) -> None:
        self.objects[Key] = Body
        self.cache_control[Key] = CacheControl

    def list_objects_v2(self, **_: object) -> dict[str, object]:
        # An empty prefix: R2 listings (e.g. the recovery-recalibration shadow
        # window) see no history and degrade exactly as an empty bucket would.
        return {"Contents": [], "IsTruncated": False}


def _two_route_params() -> dict[str, HMMParams]:
    return {
        "1": _params_with_transition(
            ((0.9, 0.08, 0.02), (0.1, 0.85, 0.05), (0.02, 0.13, 0.85))
        ),
        "A": _params_with_transition(
            ((0.92, 0.06, 0.02), (0.12, 0.83, 0.05), (0.03, 0.12, 0.85))
        ),
    }


def test_write_params_writes_live_and_versioned_keys() -> None:
    fake = _FakeS3()
    corpus = CorpusStats(
        start_tick=1_700_000_000, end_tick=1_701_209_600, n_observations=512
    )
    versioned_key = write_params(
        cast("S3Client", fake),
        "test-bucket",
        _two_route_params(),
        corpus=corpus,
        n_routes_trained=2,
        trained_at=1_701_300_000,
    )
    assert versioned_key == f"{VERSIONED_PARAMS_PREFIX}v1701300000.json"
    assert set(fake.objects) == {PARAMS_KEY, versioned_key}
    # Live pointer and versioned snapshot are byte-identical.
    assert fake.objects[PARAMS_KEY] == fake.objects[versioned_key]


def test_write_params_doc_shape_round_trips() -> None:
    fake = _FakeS3()
    corpus = CorpusStats(
        start_tick=100,
        end_tick=200,
        n_observations=7,
        n_input_versions=5,
        input_blake3="deadbeef",
    )
    hyperparams = {
        "window_start": "2026-06-01",
        "window_end": "2026-06-14",
        "prior_strength": 100.0,
        "min_ticks": 288,
        "routes": None,
    }
    schedule_rate = {"A": {"wd06": 0.5}}
    write_params(
        cast("S3Client", fake),
        "test-bucket",
        _two_route_params(),
        corpus=corpus,
        n_routes_trained=1,
        hyperparams=hyperparams,
        schedule_rate=schedule_rate,
        trained_at=42,
    )
    doc = json.loads(fake.objects[PARAMS_KEY])
    assert doc["schema_version"] == SCHEMA_VERSION
    assert doc["trained_at"] == 42
    assert doc["hyperparams"] == hyperparams
    assert doc["training_corpus"] == {
        "start_tick": 100,
        "end_tick": 200,
        "n_routes_trained": 1,
        "n_observations": 7,
        "n_input_versions": 5,
        "n_vehicle_keys": 0,
        "input_manifest_version": 2,
        "input_blake3": "deadbeef",
    }
    assert set(doc["routes"]) == {"1", "A"}
    # Each route round-trips to the loose HMMParams shape the Worker reads.
    route = doc["routes"]["1"]
    assert len(route["transition"]) == 3
    assert len(route["initial"]) == 3
    assert "poisson_lambda" in route["emissions"]
    assert doc["schedule_rate"] == schedule_rate


def test_compute_advance_baseline_by_route_pools_direction_and_tod() -> None:
    """Two directions collapse into one per-route median, distinct from either
    direction's own median — confirms pooling, not per-direction grain."""
    series: dict[tuple[str, str, int], dict[str, int]] = {}
    for t in range(15):
        series[("A", "north", t * 300)] = {"advanced_n": 9, "stalled_n": 1}
    for t in range(15):
        series[("A", "south", t * 300 + 500_000)] = {"advanced_n": 5, "stalled_n": 5}
    # north medians 0.9, south medians 0.5 -- pooled median is 0.7, neither.
    rates = compute_advance_baseline_by_route(series)
    assert set(rates) == {"A"}
    assert rates["A"] == _approx(0.7)


def test_compute_advance_baseline_by_route_drops_route_below_min_samples() -> None:
    """Fewer than min_samples qualifying ticks -> route omitted, no fabricated prior."""
    series: dict[tuple[str, str, int], dict[str, int]] = {
        ("THIN", "north", t * 300): {"advanced_n": 9, "stalled_n": 1} for t in range(19)
    }
    assert compute_advance_baseline_by_route(series) == {}


def test_compute_advance_baseline_by_route_clamps_to_p0_floor() -> None:
    """A route where every matched trip advanced clamps below 1.0, not exactly 1.0."""
    series: dict[tuple[str, str, int], dict[str, int]] = {
        ("PERFECT", "north", t * 300): {"advanced_n": 10, "stalled_n": 0}
        for t in range(20)
    }
    rates = compute_advance_baseline_by_route(series)
    assert set(rates) == {"PERFECT"}
    assert rates["PERFECT"] == _approx(1.0 - P0_FLOOR)


def test_compute_advance_baseline_by_route_ignores_ticks_below_min_matched() -> None:
    """Ticks with fewer than min_matched cross-tick matches are excluded from
    the median, even though they'd otherwise skew it toward 1.0."""
    series: dict[tuple[str, str, int], dict[str, int]] = {}
    for t in range(20):
        series[("A", "north", t * 300)] = {
            "advanced_n": 5,
            "stalled_n": 5,
        }  # matched=10
    for t in range(20, 40):
        # matched = MIN_MATCHED_TRIPS - 1 < min_matched — must not count.
        series[("A", "north", t * 300)] = {
            "advanced_n": MIN_MATCHED_TRIPS - 1,
            "stalled_n": 0,
        }
    rates = compute_advance_baseline_by_route(series)
    assert set(rates) == {"A"}
    assert rates["A"] == _approx(0.5)


def _r2_config() -> R2Config:
    return R2Config(
        account_id="acct",
        access_key_id="key",
        secret_access_key="secret",
        bucket="test-bucket",
    )


def test_movement_baseline_uses_explicit_window_and_threads_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_movement_baseline must fetch the *explicit* training window (not
    fetch_vehicle_metrics' yesterday..today default) and thread the
    build/compute/serialize chain's output straight through."""
    fetch_calls: list[dict[str, Any]] = []
    bodies_seen: list[list[dict[str, Any]]] = []
    series_seen: list[dict[tuple[str, str, int], dict[str, int]]] = []
    baseline_seen: list[dict[tuple[str, str, int], object]] = []
    route_series_seen: list[dict[tuple[str, str, int], dict[str, int]]] = []
    filters_seen: list[object] = []

    sentinel_bodies: list[dict[str, Any]] = [{"marker": "body"}]
    sentinel_series: dict[tuple[str, str, int], dict[str, int]] = {
        ("A", "north", 0): {"vehicles_n": 1}
    }
    sentinel_baseline: dict[tuple[str, str, int], object] = {
        ("A", "north", 0): object(),
        ("A", "south", 300): object(),
    }
    sentinel_json: dict[str, Any] = {"A": {"north": {"0": {"p0": 0.9}}}}
    sentinel_route_rates: dict[str, float] = {"A": 0.9}

    def _fake_fetch(
        cfg: R2Config,
        *,
        start_date: date,
        end_date: date,
        client: object,
    ) -> list[dict[str, Any]]:
        fetch_calls.append(
            {"start_date": start_date, "end_date": end_date, "client": client}
        )
        return sentinel_bodies

    def _fake_build_series(
        bodies: list[dict[str, Any]],
        *,
        counts_from_stop: object = None,
    ) -> dict[tuple[str, str, int], dict[str, int]]:
        bodies_seen.append(bodies)
        filters_seen.append(counts_from_stop)
        return sentinel_series

    def _fake_compute_baseline(
        series: dict[tuple[str, str, int], dict[str, int]],
    ) -> dict[tuple[str, str, int], object]:
        series_seen.append(series)
        return sentinel_baseline

    def _fake_compute_baseline_by_route(
        series: dict[tuple[str, str, int], dict[str, int]],
    ) -> dict[str, float]:
        route_series_seen.append(series)
        return sentinel_route_rates

    def _fake_to_json(
        baseline: dict[tuple[str, str, int], object],
    ) -> dict[str, Any]:
        baseline_seen.append(baseline)
        return sentinel_json

    sentinel_by_tick: dict[tuple[str, int], dict[str, int]] = {
        ("A", 0): {"advanced_n": 5, "stalled_n": 1}
    }

    def _fake_build_by_tick(
        bodies: list[dict[str, Any]],
        *,
        counts_from_stop: object = None,
    ) -> dict[tuple[str, int], dict[str, int]]:
        return sentinel_by_tick

    monkeypatch.setattr("training.train_em.fetch_vehicle_metrics", _fake_fetch)
    monkeypatch.setattr(
        "training.train_em.build_movement_series_by_direction", _fake_build_series
    )
    monkeypatch.setattr("training.train_em.build_movement_series", _fake_build_by_tick)
    monkeypatch.setattr(
        "training.train_em.compute_advance_baseline", _fake_compute_baseline
    )
    monkeypatch.setattr("training.train_em.advance_baseline_to_json", _fake_to_json)
    monkeypatch.setattr(
        "training.train_em.compute_advance_baseline_by_route",
        _fake_compute_baseline_by_route,
    )

    cfg = _r2_config()
    client = cast("S3Client", _FakeS3())
    start = date(2026, 6, 1)
    end = date(2026, 6, 14)

    result = _movement_baseline(cfg, client, start, end, None)

    assert fetch_calls == [{"start_date": start, "end_date": end, "client": client}]
    assert bodies_seen == [sentinel_bodies]
    assert series_seen == [sentinel_series]
    assert route_series_seen == [sentinel_series]
    assert baseline_seen == [sentinel_baseline]
    assert result.baseline_json == sentinel_json
    assert result.n_cells == 2
    assert result.route_rates == sentinel_route_rates
    # New: the raw per-tick counts and the baseline key set thread through for the
    # HMM movement emission and its has_movement gate.
    assert result.baseline_cells == set(sentinel_baseline.keys())
    assert result.movement_by_tick == sentinel_by_tick
    assert filters_seen == [None]  # no through set -> every stop counted


def test_movement_baseline_counts_only_through_stops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A through-stop set becomes the from_stop filter BOTH the baseline series
    builder and the per-tick counts builder count with, so the baseline, the
    emission's training counts, and the live classifier all score one population."""
    filters_seen: list[Any] = []
    pertick_filters_seen: list[Any] = []

    def _fake_fetch(
        cfg: R2Config,
        *,
        start_date: date,
        end_date: date,
        client: object,
    ) -> list[dict[str, Any]]:
        return []

    def _fake_build_series(
        bodies: list[dict[str, Any]],
        *,
        counts_from_stop: Any = None,
    ) -> dict[tuple[str, str, int], dict[str, int]]:
        filters_seen.append(counts_from_stop)
        return {}

    def _fake_build_by_tick(
        bodies: list[dict[str, Any]],
        *,
        counts_from_stop: Any = None,
    ) -> dict[tuple[str, int], dict[str, int]]:
        pertick_filters_seen.append(counts_from_stop)
        return {}

    monkeypatch.setattr("training.train_em.fetch_vehicle_metrics", _fake_fetch)
    monkeypatch.setattr(
        "training.train_em.build_movement_series_by_direction", _fake_build_series
    )
    monkeypatch.setattr("training.train_em.build_movement_series", _fake_build_by_tick)

    through = frozenset({("A", "north", "A02N")})
    _movement_baseline(
        _r2_config(),
        cast("S3Client", _FakeS3()),
        date(2026, 6, 1),
        date(2026, 6, 14),
        through,
    )

    (filt,) = filters_seen
    assert filt is not None
    assert filt("A", "north", "A02N")
    assert not filt("A", "north", "A01N")  # terminal, absent from the set
    assert not filt("A", "south", "A02N")  # same stop, other direction
    # The per-tick counts the emission trains on must use the SAME filter — else
    # training scores an unfiltered population the live worker never feeds it.
    (pertick_filt,) = pertick_filters_seen
    assert pertick_filt is filt


def test_movement_baseline_fails_soft_on_archive_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Any exception in the vehicle-archive chain must not propagate — the
    movement channel is optional and a hiccup there can't block params publish."""

    def _raise_fetch(
        cfg: R2Config,
        *,
        start_date: date,
        end_date: date,
        client: object,
    ) -> list[dict[str, Any]]:
        raise RuntimeError("vehicle archive unavailable")

    monkeypatch.setattr("training.train_em.fetch_vehicle_metrics", _raise_fetch)

    result = _movement_baseline(
        _r2_config(),
        cast("S3Client", _FakeS3()),
        date(2026, 6, 1),
        date(2026, 6, 14),
        None,
    )

    assert result.baseline_json == {}
    assert result.n_cells == 0
    assert result.route_rates == {}
    assert result.baseline_cells == set()
    assert result.movement_by_tick == {}
    assert "movement baseline skipped" in capsys.readouterr().err


def test_service_baseline_uses_explicit_window_and_threads_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_service_baseline must fetch the *explicit* training window (not
    fetch_trip_update_metrics' yesterday..today default) and thread the
    build/compute/serialize chain's output straight through — including the
    schedule-rate chain and the schedule_bin quantile chain, from that same
    single trip-updates fetch."""
    fetch_calls: list[dict[str, Any]] = []
    bodies_seen: list[list[dict[str, Any]]] = []
    series_seen: list[dict[tuple[str, int], int]] = []
    baseline_seen: list[dict[tuple[str, int], float]] = []
    schedule_bodies_seen: list[list[dict[str, Any]]] = []
    schedule_rate_seen: list[dict[tuple[str, str], float]] = []
    quantile_series_seen: list[dict[tuple[str, int], int]] = []
    quantiles_seen: list[dict[tuple[str, str], Any]] = []
    # min_nights threaded into the published schedule_bin baseline + quantiles.
    night_gate_seen: list[int] = []

    sentinel_bodies: list[dict[str, Any]] = [{"marker": "body"}]
    sentinel_series: dict[tuple[str, int], int] = {("A", 0): 6}
    sentinel_baseline: dict[tuple[str, int], float] = {
        ("A", 0): 6.0,
        ("A", 1): 5.0,
    }
    sentinel_json: dict[str, Any] = {"A": {"0": 6.0, "1": 5.0}}
    sentinel_schedule_rate: dict[tuple[str, str], float] = {("A", "wd06"): 0.5}
    sentinel_schedule_json: dict[str, Any] = {"A": {"wd06": 0.5}}
    sentinel_hourly_baseline: dict[tuple[str, str], float] = {("A", "wd06"): 6.0}
    sentinel_hourly_json: dict[str, Any] = {"A": {"wd06": 6.0}}
    sentinel_hourly_quantiles: dict[tuple[str, str], Any] = {
        ("A", "wd06"): ServiceQuantiles(p10=4.0, p90=8.0)
    }
    sentinel_quantiles_json: dict[str, Any] = {"A": {"wd06": {"p10": 4.0, "p90": 8.0}}}

    def _fake_fetch(
        cfg: R2Config,
        *,
        start_date: date,
        end_date: date,
        client: object,
    ) -> list[dict[str, Any]]:
        fetch_calls.append(
            {"start_date": start_date, "end_date": end_date, "client": client}
        )
        return sentinel_bodies

    def _fake_build_series(
        bodies: list[dict[str, Any]],
    ) -> dict[tuple[str, int], int]:
        bodies_seen.append(bodies)
        return sentinel_series

    def _fake_compute_baseline(
        series: dict[tuple[str, int], int],
        *,
        bin_fn: Any = None,
        min_nights: int = 1,
    ) -> dict[tuple[str, Any], float]:
        series_seen.append(series)
        if bin_fn is not None:
            # The published schedule_bin axis gates on distinct nights; the
            # tod_bin emission denominator keeps the default (no night gate).
            night_gate_seen.append(min_nights)
            return sentinel_hourly_baseline
        assert min_nights == 1
        return sentinel_baseline

    def _fake_to_json(
        baseline: dict[tuple[str, Any], float],
    ) -> dict[str, Any]:
        baseline_seen.append(baseline)
        return (
            sentinel_hourly_json
            if baseline is sentinel_hourly_baseline
            else sentinel_json
        )

    def _fake_compute_schedule_rate(
        bodies: list[dict[str, Any]],
    ) -> dict[tuple[str, str], float]:
        schedule_bodies_seen.append(bodies)
        return sentinel_schedule_rate

    def _fake_schedule_rate_to_json(
        rate: dict[tuple[str, str], float],
    ) -> dict[str, Any]:
        schedule_rate_seen.append(rate)
        return sentinel_schedule_json

    def _fake_compute_service_quantiles(
        series: dict[tuple[str, int], int],
        *,
        bin_fn: Any = None,
        min_nights: int = 1,
    ) -> dict[tuple[str, str], Any]:
        quantile_series_seen.append(series)
        night_gate_seen.append(min_nights)
        return sentinel_hourly_quantiles

    def _fake_quantiles_to_json(
        quantiles: dict[tuple[str, str], Any],
    ) -> dict[str, Any]:
        quantiles_seen.append(quantiles)
        return sentinel_quantiles_json

    monkeypatch.setattr("training.train_em.fetch_trip_update_metrics", _fake_fetch)
    monkeypatch.setattr("training.train_em.build_service_series", _fake_build_series)
    monkeypatch.setattr("training.train_em.compute_baseline", _fake_compute_baseline)
    monkeypatch.setattr("training.train_em.service_baseline_to_json", _fake_to_json)
    monkeypatch.setattr(
        "training.train_em.compute_schedule_rate", _fake_compute_schedule_rate
    )
    monkeypatch.setattr(
        "training.train_em.schedule_rate_to_json", _fake_schedule_rate_to_json
    )
    monkeypatch.setattr(
        "training.train_em.compute_service_quantiles",
        _fake_compute_service_quantiles,
    )
    monkeypatch.setattr(
        "training.train_em.service_quantiles_to_json", _fake_quantiles_to_json
    )

    cfg = _r2_config()
    client = cast("S3Client", _FakeS3())
    start = date(2026, 6, 1)
    end = date(2026, 6, 14)

    svc = _service_baseline(cfg, client, start, end)

    assert fetch_calls == [{"start_date": start, "end_date": end, "client": client}]
    assert bodies_seen == [sentinel_bodies]
    # Both baselines come off the SAME series (one fetch, one build).
    assert series_seen == [sentinel_series, sentinel_series]
    assert baseline_seen == [sentinel_baseline, sentinel_hourly_baseline]
    assert svc.baseline_json == sentinel_json
    assert svc.n_cells == 2
    assert svc.hourly_json == sentinel_hourly_json
    assert svc.n_hourly == 1
    # The raw tod_bin baseline dict and per-tick series ride along untouched, so
    # the service emission is fitted against the exact denominator inference uses.
    assert svc.baseline_by_cell == sentinel_baseline
    assert svc.service_by_tick == sentinel_series
    # Schedule chain reuses the SAME fetch — not a second trip-updates call.
    assert schedule_bodies_seen == [sentinel_bodies]
    assert schedule_rate_seen == [sentinel_schedule_rate]
    assert svc.schedule_json == sentinel_schedule_json
    assert svc.n_schedule == 1
    # Quantile chain reuses the SAME series as the hourly baseline — not a
    # second fetch or a second build_service_series call.
    assert quantile_series_seen == [sentinel_series]
    assert quantiles_seen == [sentinel_hourly_quantiles]
    assert svc.hourly_quantiles_json == sentinel_quantiles_json
    assert svc.n_hourly_quantiles == 1
    # The published schedule_bin baseline AND its quantiles both gate on the same
    # independent-night floor; the tod_bin denominator stays ungated (asserted in
    # the fake). Guards a drift where only one of the two picks up the gate.
    assert night_gate_seen == [SERVICE_MIN_NIGHTS, SERVICE_MIN_NIGHTS]


def test_service_baseline_fails_soft_on_archive_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Any exception in the trip-updates archive chain must not propagate —
    the service channel is optional and a hiccup there can't block params
    publish."""

    def _raise_fetch(
        cfg: R2Config,
        *,
        start_date: date,
        end_date: date,
        client: object,
    ) -> list[dict[str, Any]]:
        raise RuntimeError("trip update archive unavailable")

    monkeypatch.setattr("training.train_em.fetch_trip_update_metrics", _raise_fetch)

    svc = _service_baseline(
        _r2_config(),
        cast("S3Client", _FakeS3()),
        date(2026, 6, 1),
        date(2026, 6, 14),
    )

    assert svc.baseline_json == {}
    assert svc.n_cells == 0
    assert svc.schedule_json == {}
    assert svc.n_schedule == 0
    assert svc.hourly_json == {}
    assert svc.n_hourly == 0
    assert svc.hourly_quantiles_json == {}
    assert svc.n_hourly_quantiles == 0
    assert svc.baseline_by_cell == {}
    assert svc.service_by_tick == {}
    assert "service baseline skipped" in capsys.readouterr().err


def _et_epoch(year: int, month: int, day: int, hour: int) -> int:
    return int(
        datetime(year, month, day, hour, tzinfo=ZoneInfo("America/New_York"))
        .astimezone(UTC)
        .timestamp()
    )


def _weekday_epochs(hour: int, n: int, *, start: date = date(2026, 7, 1)) -> list[int]:
    """n distinct epochs at `hour` ET on n different weekdays (Mon-Fri)."""
    out: list[int] = []
    day = start
    while len(out) < n:
        if day.weekday() < 5:
            out.append(_et_epoch(day.year, day.month, day.day, hour))
        day += timedelta(days=1)
    return out


def test_schedule_bin_weekday_hour() -> None:
    """Weekday ET hour maps to the wd{HH} bin — the brief's worked example."""
    assert schedule_bin(_et_epoch(2026, 7, 15, 6)) == "wd06"  # Wednesday 6am ET


def test_schedule_bin_weekend_hour() -> None:
    """Weekend (Sat/Sun) ET hour maps to the we{HH} bin."""
    assert schedule_bin(_et_epoch(2026, 7, 18, 22)) == "we22"  # Saturday 10pm ET


def test_compute_schedule_rate_is_ran_over_usable_ticks() -> None:
    """A route's in-service rate is exactly ran-ticks / usable-ticks."""
    epochs = _weekday_epochs(6, MIN_SCHEDULE_TICKS)
    bin_key = schedule_bin(epochs[0])
    bodies = [
        {"observed_at": ep, "rows": {"A": {"assigned_n": 1 if i < 15 else 0}}}
        for i, ep in enumerate(epochs)
    ]
    rate = compute_schedule_rate(bodies)
    assert rate[("A", bin_key)] == _approx(15 / MIN_SCHEDULE_TICKS)


def test_compute_schedule_rate_present_but_never_running_is_zero() -> None:
    """A route that's present in the feed all bin but never dispatches a
    train gets an explicit 0.0 rate, not omission — the cell exists because
    the route is scheduled there, it just never actually runs."""
    epochs = _weekday_epochs(7, MIN_SCHEDULE_TICKS)
    bin_key = schedule_bin(epochs[0])
    bodies = [{"observed_at": ep, "rows": {"B": {"assigned_n": 0}}} for ep in epochs]
    rate = compute_schedule_rate(bodies)
    assert rate[("B", bin_key)] == 0.0


def test_compute_schedule_rate_excludes_feed_outage_ticks_from_denominator() -> None:
    """A globally-empty tick (`rows: {}`) is a feed outage, not evidence the
    route wasn't running — it must not inflate the bin's denominator."""
    epochs = _weekday_epochs(8, MIN_SCHEDULE_TICKS + 5)
    bin_key = schedule_bin(epochs[0])
    usable, outage = epochs[:MIN_SCHEDULE_TICKS], epochs[MIN_SCHEDULE_TICKS:]
    bodies = [
        {"observed_at": ep, "rows": {"C": {"assigned_n": 1 if i < 10 else 0}}}
        for i, ep in enumerate(usable)
    ] + [{"observed_at": ep, "rows": {}} for ep in outage]
    rate = compute_schedule_rate(bodies)
    assert rate[("C", bin_key)] == _approx(10 / MIN_SCHEDULE_TICKS)


def test_compute_schedule_rate_omits_bin_below_min_ticks() -> None:
    """A (route, bin) with fewer than MIN_SCHEDULE_TICKS usable ticks is
    omitted entirely — callers must treat a missing rate as unknown, not 0."""
    epochs = _weekday_epochs(9, MIN_SCHEDULE_TICKS - 1)
    bin_key = schedule_bin(epochs[0])
    bodies = [{"observed_at": ep, "rows": {"D": {"assigned_n": 1}}} for ep in epochs]
    rate = compute_schedule_rate(bodies)
    assert ("D", bin_key) not in rate


def test_compute_schedule_rate_output_is_sorted() -> None:
    """Output keys come out `(route, bin)`-sorted regardless of dict/set
    iteration order, so params.json delivery is stable across runs."""
    epochs = _weekday_epochs(10, MIN_SCHEDULE_TICKS)
    bodies = [
        {
            "observed_at": ep,
            "rows": {
                "Z": {"assigned_n": 1},
                "A": {"assigned_n": 1},
                "M": {"assigned_n": 1},
            },
        }
        for ep in epochs
    ]
    rate = compute_schedule_rate(bodies)
    assert {route for route, _ in rate} == {"A", "M", "Z"}
    assert list(rate.keys()) == sorted(rate.keys())


def test_compute_schedule_rate_absent_bin_gets_explicit_zero() -> None:
    """A route that never appears in a bin's rows at all — not just present
    but idle — still gets an explicit rate-0 cell for that bin, not an
    omission. Route X only runs at wd06, route Y only at wd07; each must
    read 0.0 (not missing) at the other's bin, alongside a real 1.0 where it
    actually ran every tick."""
    wd06_epochs = _weekday_epochs(6, MIN_SCHEDULE_TICKS)
    wd07_epochs = _weekday_epochs(7, MIN_SCHEDULE_TICKS)
    bin06 = schedule_bin(wd06_epochs[0])
    bin07 = schedule_bin(wd07_epochs[0])
    bodies = [
        {"observed_at": ep, "rows": {"X": {"assigned_n": 1}}} for ep in wd06_epochs
    ] + [{"observed_at": ep, "rows": {"Y": {"assigned_n": 1}}} for ep in wd07_epochs]
    rate = compute_schedule_rate(bodies)
    assert rate[("X", bin07)] == 0.0
    assert rate[("Y", bin06)] == 0.0
    assert rate[("X", bin06)] == 1.0
    assert rate[("Y", bin07)] == 1.0


def test_schedule_rate_to_json_nests_route_then_bin() -> None:
    rate = {("A", "wd06"): 0.75, ("A", "we22"): 0.2, ("B", "wd06"): 0.1}
    assert schedule_rate_to_json(rate) == {
        "A": {"wd06": 0.75, "we22": 0.2},
        "B": {"wd06": 0.1},
    }


def test_main_passes_movement_baseline_through_to_write_params(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression guard for compute-but-forget-to-pass: main() must thread the
    baseline it computes into the write_params call, not just log it."""
    cfg = _r2_config()
    fake_client = cast("S3Client", _FakeS3())
    series = {"R1": _quiet(10)}
    corpus = CorpusStats(
        start_tick=0,
        end_tick=MIN_DATA_DAYS * 86_400 + 1,
        n_observations=10,
    )
    sentinel_baseline: dict[str, Any] = {
        "SENTINEL_ROUTE": {
            "north": {"0": {"p0": 0.9, "alpha": 1.0, "beta": 1.0, "n": 1}}
        }
    }
    captured_kwargs: dict[str, Any] = {}

    def _fake_load_config() -> R2Config:
        return cfg

    def _fake_make_client(config: R2Config | None = None) -> S3Client:
        return fake_client

    def _fake_load_series_by_route(
        cfg_arg: R2Config, start: date, end: date, **_: object
    ) -> tuple[dict[str, list[Observation]], CorpusStats, dict[str, Any]]:
        return series, corpus, {}

    def _fake_load_transitions(
        client: S3Client, bucket: str, start_date: date, end_date: date
    ) -> list[TransitionRecord]:
        return []

    def _fake_load_predictions(
        client: S3Client, bucket: str, start_date: date, end_date: date
    ) -> list[PredictionRecord]:
        return []

    def _fake_movement_baseline(
        cfg_arg: R2Config,
        client: S3Client,
        start_date: date,
        end_date: date,
        through: frozenset[tuple[str, str, str]] | None,
    ) -> MovementInputs:
        return MovementInputs(sentinel_baseline, 3, {}, set(), {})

    def _fake_write_params(*args: Any, **kwargs: Any) -> str:
        captured_kwargs.update(kwargs)
        return "state/params/v1.json"

    monkeypatch.setattr("training.train_em.load_config", _fake_load_config)
    monkeypatch.setattr(
        "training.train_em.static_topology",
        lambda: (_STATIC_SUCCESSORS, _STATIC_PATTERNS, None, None, "gtfs_static"),
    )
    monkeypatch.setattr("training.train_em.make_client", _fake_make_client)
    monkeypatch.setattr(
        "training.train_em.load_series_by_route", _fake_load_series_by_route
    )
    monkeypatch.setattr("training.eval.load_transitions", _fake_load_transitions)
    monkeypatch.setattr("training.eval.load_predictions", _fake_load_predictions)
    monkeypatch.setattr("training.train_em._movement_baseline", _fake_movement_baseline)
    monkeypatch.setattr("training.train_em.write_params", _fake_write_params)

    exit_code = main(
        ["--start", "2026-06-01", "--end", "2026-06-14", "--skip-plausibility"]
    )

    assert exit_code == 0
    assert captured_kwargs["movement_baseline"] == sentinel_baseline
    # The stop set the baseline was fitted against ships in the same object:
    # only A02N has both a scheduled predecessor and successor in the skeleton.
    assert captured_kwargs["movement_through_stops"] == {"A": {"north": ["A02N"]}}


def test_main_threads_service_baselines_to_their_writers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression guard for compute-but-forget-to-pass: main() must thread the
    service baseline and schedule rate into write_params, and the finer hourly
    baseline AND its quantiles into write_service_baseline (its own decoupled
    sidecar object), not just log them."""
    cfg = _r2_config()
    fake_client = cast("S3Client", _FakeS3())
    series = {"R1": _quiet(10)}
    corpus = CorpusStats(
        start_tick=0,
        end_tick=MIN_DATA_DAYS * 86_400 + 1,
        n_observations=10,
    )
    sentinel_baseline: dict[str, Any] = {"SENTINEL_ROUTE": {"0": 6.0}}
    sentinel_schedule_rate: dict[str, Any] = {"SENTINEL_ROUTE": {"wd06": 0.5}}
    # The tod_bin emission baseline stays on the training window; the published
    # schedule_bin sidecar must come from the DEDICATED wider window, so give the
    # two windows distinct hourly sentinels and assert the sidecar took the wide
    # one.
    sentinel_hourly_training: dict[str, Any] = {"TRAIN_WINDOW": {"wd06": 1.0}}
    sentinel_hourly: dict[str, Any] = {"SENTINEL_ROUTE": {"wd06": 6.0}}
    sentinel_hourly_quantiles: dict[str, Any] = {
        "SENTINEL_ROUTE": {"wd06": {"p10": 4.0, "p90": 8.0}}
    }
    captured_kwargs: dict[str, Any] = {}
    captured_service: dict[str, Any] = {}
    service_windows: list[tuple[date, date]] = []

    def _fake_load_config() -> R2Config:
        return cfg

    def _fake_make_client(config: R2Config | None = None) -> S3Client:
        return fake_client

    def _fake_load_series_by_route(
        cfg_arg: R2Config, start: date, end: date, **_: object
    ) -> tuple[dict[str, list[Observation]], CorpusStats, dict[str, Any]]:
        return series, corpus, {}

    def _fake_load_transitions(
        client: S3Client, bucket: str, start_date: date, end_date: date
    ) -> list[TransitionRecord]:
        return []

    def _fake_load_predictions(
        client: S3Client, bucket: str, start_date: date, end_date: date
    ) -> list[PredictionRecord]:
        return []

    def _fake_service_baseline(
        cfg_arg: R2Config, client: S3Client, start_date: date, end_date: date
    ) -> ServiceInputs:
        service_windows.append((start_date, end_date))
        # A window at least the sidecar width yields the published hourly cells;
        # the narrower training window yields a distinct, throwaway hourly set.
        wide = (end_date - start_date).days + 1 >= SERVICE_SIDECAR_WINDOW_DAYS
        return ServiceInputs(
            baseline_json=sentinel_baseline,
            n_cells=4,
            schedule_json=sentinel_schedule_rate,
            n_schedule=6,
            hourly_json=sentinel_hourly if wide else sentinel_hourly_training,
            n_hourly=3,
            hourly_quantiles_json=sentinel_hourly_quantiles if wide else {},
            n_hourly_quantiles=2 if wide else 0,
            baseline_by_cell={},
            service_by_tick={},
        )

    def _fake_write_params(*args: Any, **kwargs: Any) -> str:
        captured_kwargs.update(kwargs)
        return "state/params/v1.json"

    def _fake_write_service_baseline(
        client: S3Client,
        bucket: str,
        hourly: dict[str, Any],
        generated_at: int,
        params_trained_at: int | None = None,
        quantiles: dict[str, Any] | None = None,
        prov_ref: str | None = None,
        pending: list[Any] | None = None,
    ) -> int:
        captured_service["hourly"] = hourly
        captured_service["quantiles"] = quantiles
        return len(hourly)

    monkeypatch.setattr("training.train_em.load_config", _fake_load_config)
    monkeypatch.setattr(
        "training.train_em.static_topology",
        lambda: (_STATIC_SUCCESSORS, _STATIC_PATTERNS, None, None, "gtfs_static"),
    )
    monkeypatch.setattr("training.train_em.make_client", _fake_make_client)
    monkeypatch.setattr(
        "training.train_em.load_series_by_route", _fake_load_series_by_route
    )
    monkeypatch.setattr("training.eval.load_transitions", _fake_load_transitions)
    monkeypatch.setattr("training.eval.load_predictions", _fake_load_predictions)
    monkeypatch.setattr("training.train_em._service_baseline", _fake_service_baseline)
    monkeypatch.setattr("training.train_em.write_params", _fake_write_params)
    monkeypatch.setattr(
        "training.train_em.write_service_baseline", _fake_write_service_baseline
    )

    exit_code = main(
        [
            "--start",
            "2026-06-01",
            "--end",
            "2026-06-14",
            "--allow-empty-baseline",
            "--skip-plausibility",
        ]
    )

    assert exit_code == 0
    assert captured_kwargs["service_baseline"] == sentinel_baseline
    assert "service_baseline_hourly" not in captured_kwargs
    # The published sidecar is decoupled from the 14-day training window: it comes
    # from the dedicated wider window so thin weekend cells don't abstain and stomp
    # the backfilled baseline.
    assert captured_service["hourly"] == sentinel_hourly
    assert captured_service["quantiles"] == sentinel_hourly_quantiles
    assert captured_kwargs["schedule_rate"] == sentinel_schedule_rate
    # tod_bin emission baseline fetched over the training window; the sidecar over
    # a window at least SERVICE_SIDECAR_WINDOW_DAYS wide and ending the same day.
    training_window = (date(2026, 6, 1), date(2026, 6, 14))
    assert training_window in service_windows
    sidecar_windows = [
        (s, e)
        for (s, e) in service_windows
        if (e - s).days + 1 >= SERVICE_SIDECAR_WINDOW_DAYS
    ]
    assert sidecar_windows, service_windows
    assert all(e == date(2026, 6, 14) for _s, e in sidecar_windows)


def test_main_passes_advance_priors_through_to_train(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression guard for compute-but-forget-to-pass: main() must thread the
    per-route advance rates it measures into train(), not just log them."""
    cfg = _r2_config()
    fake_client = cast("S3Client", _FakeS3())
    series = {"R1": _quiet(10)}
    corpus = CorpusStats(
        start_tick=0,
        end_tick=MIN_DATA_DAYS * 86_400 + 1,
        n_observations=10,
    )
    sentinel_route_rates: dict[str, float] = {"R1": 0.42}
    captured_kwargs: dict[str, Any] = {}

    def _fake_load_config() -> R2Config:
        return cfg

    def _fake_make_client(config: R2Config | None = None) -> S3Client:
        return fake_client

    def _fake_load_series_by_route(
        cfg_arg: R2Config, start: date, end: date, **_: object
    ) -> tuple[dict[str, list[Observation]], CorpusStats, dict[str, Any]]:
        return series, corpus, {}

    def _fake_load_transitions(
        client: S3Client, bucket: str, start_date: date, end_date: date
    ) -> list[TransitionRecord]:
        return []

    def _fake_load_predictions(
        client: S3Client, bucket: str, start_date: date, end_date: date
    ) -> list[PredictionRecord]:
        return []

    def _fake_movement_baseline(
        cfg_arg: R2Config,
        client: S3Client,
        start_date: date,
        end_date: date,
        through: frozenset[tuple[str, str, str]] | None,
    ) -> MovementInputs:
        return MovementInputs({}, 0, sentinel_route_rates, set(), {})

    def _fake_train(
        series_by_route: dict[str, list[Observation]],
        *,
        prior_strength: float = 100.0,
        min_ticks: int = 288,
        advance_priors: dict[str, float] | None = None,
    ) -> tuple[HMMParams, dict[str, HMMParams]]:
        captured_kwargs["advance_priors"] = advance_priors
        global_prior = _params_with_transition(
            ((0.9, 0.08, 0.02), (0.1, 0.85, 0.05), (0.02, 0.13, 0.85))
        )
        return global_prior, dict.fromkeys(series_by_route, global_prior)

    def _fake_write_params(*args: Any, **kwargs: Any) -> str:
        return "state/params/v1.json"

    monkeypatch.setattr("training.train_em.load_config", _fake_load_config)
    monkeypatch.setattr(
        "training.train_em.static_topology",
        lambda: (_STATIC_SUCCESSORS, _STATIC_PATTERNS, None, None, "gtfs_static"),
    )
    monkeypatch.setattr("training.train_em.make_client", _fake_make_client)
    monkeypatch.setattr(
        "training.train_em.load_series_by_route", _fake_load_series_by_route
    )
    monkeypatch.setattr("training.eval.load_transitions", _fake_load_transitions)
    monkeypatch.setattr("training.eval.load_predictions", _fake_load_predictions)
    monkeypatch.setattr("training.train_em._movement_baseline", _fake_movement_baseline)
    monkeypatch.setattr("training.train_em.train", _fake_train)
    monkeypatch.setattr("training.train_em.write_params", _fake_write_params)

    exit_code = main(
        [
            "--start",
            "2026-06-01",
            "--end",
            "2026-06-14",
            "--allow-empty-baseline",
            "--skip-plausibility",
        ]
    )

    assert exit_code == 0
    assert captured_kwargs["advance_priors"] == sentinel_route_rates


def test_main_refuses_empty_movement_baseline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """0 baseline cells silently disables the movement-primary condition, so
    main() refuses to publish unless --allow-empty-baseline is passed."""
    cfg = _r2_config()
    fake_client = cast("S3Client", _FakeS3())
    series = {"R1": _quiet(10)}
    corpus = CorpusStats(
        start_tick=0, end_tick=MIN_DATA_DAYS * 86_400 + 1, n_observations=10
    )
    published: list[str] = []

    def _fake_load_config() -> R2Config:
        return cfg

    def _fake_make_client(config: R2Config | None = None) -> S3Client:
        return fake_client

    def _fake_load_series_by_route(
        cfg_arg: R2Config, start: date, end: date, **_: object
    ) -> tuple[dict[str, list[Observation]], CorpusStats, dict[str, Any]]:
        return series, corpus, {}

    def _fake_load_transitions(
        client: S3Client, bucket: str, start_date: date, end_date: date
    ) -> list[TransitionRecord]:
        return []

    def _fake_load_predictions(
        client: S3Client, bucket: str, start_date: date, end_date: date
    ) -> list[PredictionRecord]:
        return []

    def _fake_movement_baseline(
        cfg_arg: R2Config,
        client: S3Client,
        start_date: date,
        end_date: date,
        through: frozenset[tuple[str, str, str]] | None,
    ) -> MovementInputs:
        return MovementInputs({}, 0, {}, set(), {})

    def _fake_write_params(*args: Any, **kwargs: Any) -> str:
        published.append("wrote")
        return "state/params/v1.json"

    monkeypatch.setattr("training.train_em.load_config", _fake_load_config)
    monkeypatch.setattr(
        "training.train_em.static_topology",
        lambda: (_STATIC_SUCCESSORS, _STATIC_PATTERNS, None, None, "gtfs_static"),
    )
    monkeypatch.setattr("training.train_em.make_client", _fake_make_client)
    monkeypatch.setattr(
        "training.train_em.load_series_by_route", _fake_load_series_by_route
    )
    monkeypatch.setattr("training.eval.load_transitions", _fake_load_transitions)
    monkeypatch.setattr("training.eval.load_predictions", _fake_load_predictions)
    monkeypatch.setattr("training.train_em._movement_baseline", _fake_movement_baseline)
    monkeypatch.setattr("training.train_em.write_params", _fake_write_params)

    assert main(["--start", "2026-06-01", "--end", "2026-06-14"]) == 1
    assert published == []
    assert (
        main(
            [
                "--start",
                "2026-06-01",
                "--end",
                "2026-06-14",
                "--allow-empty-baseline",
                "--skip-plausibility",
            ]
        )
        == 0
    )
    assert published == ["wrote"]


def test_main_passes_dwell_by_cause_through_to_write_params(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """main() threads cause-conditioned dwell quantiles into write_params so the
    episode-recovery grader's dwell_quantiles_by_cause lookup resolves."""
    cfg = _r2_config()
    fake_client = cast("S3Client", _FakeS3())
    series = {"R1": _quiet(10)}
    corpus = CorpusStats(
        start_tick=0, end_tick=MIN_DATA_DAYS * 86_400 + 1, n_observations=10
    )
    transitions = [
        TransitionRecord(
            ts=i * 10_000,
            route="R1",
            prev_state="disrupted",
            new_state="normal",
            regime_entered_at=i * 10_000 - 300 * i,
            exited_at=i * 10_000,
            dwell_sec=300 * i,
            alert_type_at_entry="Delays",
        )
        for i in range(1, 7)
    ]
    captured: dict[str, Any] = {}

    def _fake_load_config() -> R2Config:
        return cfg

    def _fake_make_client(config: R2Config | None = None) -> S3Client:
        return fake_client

    def _fake_load_series_by_route(
        cfg_arg: R2Config, start: date, end: date, **_: object
    ) -> tuple[dict[str, list[Observation]], CorpusStats, dict[str, Any]]:
        return series, corpus, {}

    def _fake_load_transitions(
        client: S3Client, bucket: str, start_date: date, end_date: date
    ) -> list[TransitionRecord]:
        return transitions

    def _fake_load_predictions(
        client: S3Client, bucket: str, start_date: date, end_date: date
    ) -> list[PredictionRecord]:
        return []

    def _fake_movement_baseline(
        cfg_arg: R2Config,
        client: S3Client,
        start_date: date,
        end_date: date,
        through: frozenset[tuple[str, str, str]] | None,
    ) -> MovementInputs:
        return MovementInputs({}, 0, {}, set(), {})

    def _fake_write_params(*args: Any, **kwargs: Any) -> str:
        captured.update(kwargs)
        return "state/params/v1.json"

    monkeypatch.setattr("training.train_em.load_config", _fake_load_config)
    monkeypatch.setattr(
        "training.train_em.static_topology",
        lambda: (_STATIC_SUCCESSORS, _STATIC_PATTERNS, None, None, "gtfs_static"),
    )
    monkeypatch.setattr("training.train_em.make_client", _fake_make_client)
    monkeypatch.setattr(
        "training.train_em.load_series_by_route", _fake_load_series_by_route
    )
    monkeypatch.setattr("training.eval.load_transitions", _fake_load_transitions)
    monkeypatch.setattr("training.eval.load_predictions", _fake_load_predictions)
    monkeypatch.setattr("training.train_em._movement_baseline", _fake_movement_baseline)
    monkeypatch.setattr("training.train_em.write_params", _fake_write_params)

    exit_code = main(
        [
            "--start",
            "2026-06-01",
            "--end",
            "2026-06-14",
            "--allow-empty-baseline",
            "--skip-plausibility",
        ]
    )
    assert exit_code == 0
    by_cause = captured["dwell_quantiles_by_cause"]
    assert "R1" in by_cause
    causes = by_cause["R1"]["disrupted"]
    assert len(causes) == 1
    assert next(iter(causes.values()))["n"] == 6


def _disrupted_tr(
    dwell_sec: int, ts: int, alert_type: str = "Delays"
) -> TransitionRecord:
    return TransitionRecord(
        ts=ts,
        route="R1",
        prev_state="disrupted",
        new_state="normal",
        regime_entered_at=ts - dwell_sec,
        exited_at=ts,
        dwell_sec=dwell_sec,
        alert_type_at_entry=alert_type,
    )


def test_main_fits_dwell_quantiles_and_by_cause_on_the_wider_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """dwell_quantiles and dwell_quantiles_by_cause are fitted over
    DWELL_WINDOW_DAYS of regime_transitions, wider than the 14d
    transition/emission window the alert corpus is loaded over. The wider window
    is what un-pins recover_by_120 on a thin short-tailed cell: it captures a
    long severe incident the 14d window misses. dwell_quantiles_by_alert (the
    Worker's serve-time lookup) and the pooled `normal` cells are NOT part of the
    recover-by grade and stay on the narrow window; the alert corpus
    (input_blake3's manifest) stays narrow too."""
    cfg = _r2_config()
    fake_client = cast("S3Client", _FakeS3())
    series = {"R1": _quiet(10)}
    corpus = CorpusStats(
        start_tick=0, end_tick=MIN_DATA_DAYS * 86_400 + 1, n_observations=10
    )
    # 6 short (5-min) disrupted regimes fall in the 14d window; two 6-hour severe
    # incidents only appear once the window widens to DWELL_WINDOW_DAYS. On the
    # narrow window every dwell is under 120min so recover_by_120 pins at 1.0.
    narrow = [_disrupted_tr(300, ts=1_000_000 + 10_000 * i) for i in range(6)]
    wide = narrow + [_disrupted_tr(21_600, ts=500_000 + 5_000 * i) for i in range(2)]
    dwell_start = date(2026, 6, 14) - timedelta(days=DWELL_WINDOW_DAYS - 1)
    series_windows: list[tuple[date, date]] = []
    transition_windows: list[tuple[date, date]] = []
    prediction_windows: list[tuple[date, date]] = []
    captured: dict[str, Any] = {}

    def _fake_load_config() -> R2Config:
        return cfg

    def _fake_make_client(config: R2Config | None = None) -> S3Client:
        return fake_client

    def _fake_load_series_by_route(
        cfg_arg: R2Config, start: date, end: date, **_: object
    ) -> tuple[dict[str, list[Observation]], CorpusStats, dict[str, Any]]:
        series_windows.append((start, end))
        return series, corpus, {}

    def _fake_load_transitions(
        client: S3Client, bucket: str, start_date: date, end_date: date
    ) -> list[TransitionRecord]:
        transition_windows.append((start_date, end_date))
        # The dwell read reaches back to dwell_start and so sees the long
        # incidents; every other (narrower) read sees only the short regimes.
        return wide if start_date <= dwell_start else narrow

    def _fake_load_predictions(
        client: S3Client, bucket: str, start_date: date, end_date: date
    ) -> list[PredictionRecord]:
        prediction_windows.append((start_date, end_date))
        return []

    def _fake_movement_baseline(
        cfg_arg: R2Config,
        client: S3Client,
        start_date: date,
        end_date: date,
        through: frozenset[tuple[str, str, str]] | None,
    ) -> MovementInputs:
        return MovementInputs({}, 0, {}, set(), {})

    def _fake_write_params(*args: Any, **kwargs: Any) -> str:
        captured.update(kwargs)
        return "state/params/v1.json"

    monkeypatch.setattr("training.train_em.load_config", _fake_load_config)
    monkeypatch.setattr(
        "training.train_em.static_topology",
        lambda: (_STATIC_SUCCESSORS, _STATIC_PATTERNS, None, None, "gtfs_static"),
    )
    monkeypatch.setattr("training.train_em.make_client", _fake_make_client)
    monkeypatch.setattr(
        "training.train_em.load_series_by_route", _fake_load_series_by_route
    )
    monkeypatch.setattr("training.eval.load_transitions", _fake_load_transitions)
    monkeypatch.setattr("training.eval.load_predictions", _fake_load_predictions)
    monkeypatch.setattr("training.train_em._movement_baseline", _fake_movement_baseline)
    monkeypatch.setattr("training.train_em.write_params", _fake_write_params)

    exit_code = main(
        [
            "--days",
            "14",
            "--end",
            "2026-06-14",
            "--allow-empty-baseline",
            "--skip-plausibility",
        ]
    )
    assert exit_code == 0
    # Alert/vehicle corpus (fingerprinted by input_blake3): the 14d window.
    assert series_windows == [(date(2026, 6, 1), date(2026, 6, 14))]
    assert captured["hyperparams"]["window_start"] == "2026-06-01"
    # The dwell read spans at least DWELL_WINDOW_DAYS and ends on --end.
    assert (dwell_start, date(2026, 6, 14)) in transition_windows
    assert (dwell_start, date(2026, 6, 14)) in prediction_windows
    assert (date(2026, 6, 14) - dwell_start).days + 1 >= DWELL_WINDOW_DAYS
    assert captured["hyperparams"]["dwell_window_start"] == dwell_start.isoformat()
    # dwell_quantiles + by_cause saw the long incidents (wide window): the cell
    # reaches past 120min so recover_by_120 comes off 1.0.
    disrupted = captured["dwell_quantiles"]["R1"]["disrupted"]
    assert disrupted["curve_sec"][-1] == 21_600
    assert disrupted["recover_by_120"] < 1.0
    cause_cell = next(
        iter(captured["dwell_quantiles_by_cause"]["R1"]["disrupted"].values())
    )
    assert cause_cell["curve_sec"][-1] == 21_600
    assert cause_cell["recover_by_120"] < 1.0
    # by_alert stayed on the narrow window: only the short regimes, still pinned.
    alert_cell = next(
        iter(captured["dwell_quantiles_by_alert"]["R1"]["disrupted"].values())
    )
    assert alert_cell["curve_sec"][-1] == 300
    assert alert_cell["recover_by_120"] == 1.0


def _movement_tr(
    route: str, prev: str, dwell_sec: int, ts: int, new_state: str = "normal"
) -> MovementTransitionRecord:
    return MovementTransitionRecord(
        ts=ts,
        scope="route",
        key=route,
        route=route,
        prev_state=prev,
        new_state=new_state,
        regime_entered_at=ts - dwell_sec,
        exited_at=ts,
        dwell_sec=dwell_sec,
    )


def _no_open_regimes(*_: Any, **__: Any) -> dict[str, tuple[str, int]]:
    return {}


def test_movement_dwell_ignores_the_committed_stream_and_replays_ticks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The Worker's committed movement_transitions stream begins at the deploy
    that introduced it, so over a training window it holds a fraction of the
    episodes the tick replay reaches. _movement_dwell must fit the replay and
    never let the shorter stream displace it."""
    cfg = _r2_config()
    fake_client = cast("S3Client", _FakeS3())
    replayed = [
        _movement_tr("B", "suspended", 900, ts=1000),
        _movement_tr("B", "suspended", 1000, ts=5000),
    ]

    def _fail_live(*_: Any, **__: Any) -> Any:
        raise AssertionError("the committed stream must not be read")

    def _fake_reconstruct(
        *, client: S3Client, bucket: str, start_date: date, end_date: date, scope: str
    ) -> list[MovementTransitionRecord]:
        assert scope == "route"
        return replayed

    monkeypatch.setattr("training.eval.load_movement_transitions", _fail_live)
    monkeypatch.setattr(
        "training.movement_backfill.reconstruct_movement_transitions", _fake_reconstruct
    )
    monkeypatch.setattr(
        "training.movement_backfill.movement_open_regimes", _no_open_regimes
    )

    dwell_movement, stats = _movement_dwell(
        cfg, fake_client, date(2026, 8, 4), date(2026, 8, 11), window_end=100_000
    )
    assert stats["source"] == "tick_replay"
    assert stats["n_transitions"] == 2
    assert dwell_movement["B"]["suspended"]["n"] == 2


# `through` is the set params.json publishes as movement_through_stops. Every
# fit in the run has to be scoped by it, or the Worker scores live movement
# against a normal that was measured over a different population of stops.
_THROUGH = frozenset({("A", "north", "A02N")})


def test_write_segment_params_fits_the_baseline_on_through_stops_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    def _one_empty_day(*_: Any, **__: Any) -> Iterator[list[dict[str, Any]]]:
        empty: list[dict[str, Any]] = []
        return iter((empty,))

    def _batch(
        _bodies: list[dict[str, Any]], _state: Any, *, tick_seconds: int
    ) -> list[dict[str, Any]]:
        captured["replay_tick_seconds"] = tick_seconds
        return []

    def _fold(_acc: Any, _bodies: list[dict[str, Any]], *, tick_seconds: int) -> None:
        captured["fold_tick_seconds"] = tick_seconds

    def _fake_finalize_segment_baseline(
        leaf_to: Mapping[tuple[str, str, str, str], int],
        *,
        counts_from_stop: Any = None,
    ) -> dict[tuple[str, str, str], Any]:
        captured["filter"] = counts_from_stop
        return {}

    def _no_adjacency(
        _leaf_to: Mapping[tuple[str, str, str, str], int],
    ) -> dict[tuple[str, str, str], Any]:
        return {}

    monkeypatch.setattr(
        "training.publish_params.fetch_trace_bodies_by_day", _one_empty_day
    )
    monkeypatch.setattr(
        "training.publish_params.trace_to_movement_bodies_batch", _batch
    )
    monkeypatch.setattr("training.publish_params.fold_segment_batch", _fold)
    monkeypatch.setattr(
        "training.publish_params.finalize_segment_baseline",
        _fake_finalize_segment_baseline,
    )
    monkeypatch.setattr(
        "training.publish_params.finalize_canonical_adjacency", _no_adjacency
    )

    write_segment_params(
        _r2_config(),
        cast("S3Client", _FakeS3()),
        "test-bucket",
        date(2026, 8, 4),
        date(2026, 8, 11),
        1,
        _STATIC_SUCCESSORS,
        _STATIC_PATTERNS,
        "gtfs_static",
        _THROUGH,
    )
    admits = captured["filter"]
    assert admits is not None
    assert admits("A", "north", "A02N")
    assert not admits("A", "north", "A01N")  # chain start, a layover
    # The whole fit is one cadence: the 1-minute trace clock the Worker judges on.
    assert captured["replay_tick_seconds"] == 60
    assert captured["fold_tick_seconds"] == 60


def test_write_segment_params_stamps_provenance_and_route_stops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    fake = _FakeS3()

    def _no_trace(*_a: Any, **_k: Any) -> Iterator[list[dict[str, Any]]]:
        return iter(())

    def _baseline(
        _leaf_to: Mapping[tuple[str, str, str, str], int],
        *,
        counts_from_stop: Any = None,
    ) -> dict[tuple[str, str, str], Any]:
        return {("A", "north", "A02N"): SimpleNamespace(p0=0.5, n=10)}

    def _no_adjacency(
        _leaf_to: Mapping[tuple[str, str, str, str], int],
    ) -> dict[tuple[str, str, str], Any]:
        return {}

    def _prov() -> dict[str, Any]:
        return {"code_sha": "abc123", "dirty": False, "producer": "test"}

    monkeypatch.setattr("training.publish_params.fetch_trace_bodies_by_day", _no_trace)
    monkeypatch.setattr("training.publish_params.finalize_segment_baseline", _baseline)
    monkeypatch.setattr(
        "training.publish_params.finalize_canonical_adjacency", _no_adjacency
    )
    monkeypatch.setattr("training.publish_params.code_provenance", _prov)

    n = write_segment_params(
        _r2_config(),
        cast("S3Client", fake),
        "test-bucket",
        date(2026, 8, 4),
        date(2026, 8, 11),
        42,
        _STATIC_SUCCESSORS,
        _STATIC_PATTERNS,
        "gtfs_static",
        _THROUGH,
    )

    assert n == 1
    doc = json.loads(fake.objects["state/segment_params.json"])
    assert doc["provenance"] == {
        "code_sha": "abc123",
        "dirty": False,
        "producer": "test",
    }
    assert doc["route_stops"]["A|north"] == [
        {"stops": ["A01N", "A02N", "A03N"], "n_trips": 5}
    ]
    assert doc["cadence_seconds"] == 60  # fitted on the 1-minute trace clock
    assert "route_shapes" not in doc


def test_write_route_shapes_publishes_live_and_versioned_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """write_route_shapes writes v1/route_shapes.json (live) and
    v1/route_shapes/<feed_version>.json (immutable) with the conductor-
    specified cache policy and a schema-valid envelope."""
    from training.publish_params import (
        ROUTE_SHAPES_CACHE,
        ROUTE_SHAPES_KEY,
        ROUTE_SHAPES_PREFIX,
        write_route_shapes,
    )

    monkeypatch.setattr(
        "training.publish_params.code_provenance",
        lambda: {"code_sha": "abc", "dirty": False, "producer": "test"},
    )
    fake = _FakeS3()
    shapes = {("A", "north"): [(40.7, -74.0), (40.73, -73.985)]}
    n, versioned_written = write_route_shapes(
        cast("S3Client", fake),
        "test-bucket",
        shapes,
        tolerance=0.0001,
        feed_version="TEST-20260807",
    )
    assert n == 1
    assert versioned_written is True

    # Both keys written
    assert ROUTE_SHAPES_KEY in fake.objects
    versioned_key = f"{ROUTE_SHAPES_PREFIX}TEST-20260807.json"
    assert versioned_key in fake.objects
    assert fake.objects[ROUTE_SHAPES_KEY] == fake.objects[versioned_key]

    # Cache policy matches conductor spec
    assert fake.cache_control[ROUTE_SHAPES_KEY] == ROUTE_SHAPES_CACHE
    assert fake.cache_control[versioned_key] == ROUTE_SHAPES_CACHE

    # Envelope is schema-valid
    doc = json.loads(fake.objects[ROUTE_SHAPES_KEY])
    assert doc["provenance"]["code_sha"] == "abc"
    assert doc["tolerance_degrees"] == 0.0001
    assert doc["feed_version"] == "TEST-20260807"
    assert doc["shapes"]["A|north"]["coordinates"] == [
        [40.7, -74.0],
        [40.73, -73.985],
    ]
    # Validate against Pydantic contract
    from momentarily.schema import PublishedRouteShapes

    PublishedRouteShapes.model_validate(doc)


def test_write_route_shapes_carries_the_data_notice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The published route shapes carry the MTA-terms data notice, the same
    text every other v1 object carries."""
    from momentarily.schema import DISCLAIMER
    from training.publish_params import ROUTE_SHAPES_KEY, write_route_shapes

    monkeypatch.setattr(
        "training.publish_params.code_provenance",
        lambda: {"code_sha": "abc", "dirty": False, "producer": "test"},
    )
    fake = _FakeS3()
    write_route_shapes(
        cast("S3Client", fake),
        "test-bucket",
        {("A", "north"): [(40.7, -74.0), (40.73, -73.985)]},
        tolerance=0.0001,
        feed_version="TEST-20260807",
    )
    doc = json.loads(fake.objects[ROUTE_SHAPES_KEY])
    assert doc["disclaimer"] == DISCLAIMER


def test_write_route_shapes_immutable_versioned_key_not_overwritten(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The versioned v1/route_shapes/<feed_version>.json is immutable: a
    second write with the same feed_version must not overwrite it (412
    PreconditionFailed from IfNoneMatch='*')."""
    from training.publish_params import (
        ROUTE_SHAPES_PREFIX,
        write_route_shapes,
    )

    monkeypatch.setattr(
        "training.publish_params.code_provenance",
        lambda: {"code_sha": "abc", "dirty": False, "producer": "test"},
    )

    class _ConditionalFakeS3(_FakeS3):
        def put_object(
            self,
            *,
            Bucket: str,
            Key: str,
            Body: bytes,
            CacheControl: str | None = None,
            **kwargs: object,
        ) -> None:
            if kwargs.get("IfNoneMatch") == "*" and Key in self.objects:
                raise ClientError(
                    {"Error": {"Code": "PreconditionFailed"}},
                    "PutObject",
                )
            self.objects[Key] = Body
            self.cache_control[Key] = CacheControl

    fake = _ConditionalFakeS3()
    shapes = {("A", "north"): [(40.7, -74.0), (40.73, -73.985)]}
    # First write succeeds
    _n1, written1 = write_route_shapes(
        cast("S3Client", fake),
        "test-bucket",
        shapes,
        tolerance=0.0001,
        feed_version="V1",
    )
    assert written1 is True
    versioned_key = f"{ROUTE_SHAPES_PREFIX}V1.json"
    first_body = fake.objects[versioned_key]

    # Second write with same feed_version: versioned key untouched, live updated
    shapes2 = {("A", "north"): [(40.71, -74.01), (40.74, -73.99)]}
    _n2, written2 = write_route_shapes(
        cast("S3Client", fake),
        "test-bucket",
        shapes2,
        tolerance=0.0001,
        feed_version="V1",
    )
    assert written2 is False
    # Versioned key was NOT overwritten (immutable)
    assert fake.objects[versioned_key] == first_body
    # Live pointer WAS updated
    live_doc = json.loads(fake.objects["v1/route_shapes.json"])
    assert live_doc["shapes"]["A|north"]["coordinates"][0] == [40.71, -74.01]


def test_write_segment_dwell_reconstructs_from_through_stops_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    def _fake_reconstruct(
        *, counts_from_stop: Any = None, **_: Any
    ) -> list[MovementTransitionRecord]:
        captured["filter"] = counts_from_stop
        return []

    monkeypatch.setattr(
        "training.movement_backfill.reconstruct_movement_transitions", _fake_reconstruct
    )

    write_segment_dwell(
        cast("S3Client", _FakeS3()),
        "test-bucket",
        date(2026, 8, 4),
        date(2026, 8, 11),
        1,
        _THROUGH,
    )
    admits = captured["filter"]
    assert admits is not None
    assert admits("A", "north", "A02N")
    assert not admits("A", "north", "A01N")


def test_segment_writers_pass_no_filter_without_a_static_timetable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed GTFS fetch publishes no movement_through_stops, so nothing may
    be filtered either -- the fit and the published set have to agree on both
    branches."""
    captured: dict[str, Any] = {}

    def _fake_reconstruct(
        *, counts_from_stop: Any = None, **_: Any
    ) -> list[MovementTransitionRecord]:
        captured["filter"] = counts_from_stop
        return []

    monkeypatch.setattr(
        "training.movement_backfill.reconstruct_movement_transitions", _fake_reconstruct
    )

    write_segment_dwell(
        cast("S3Client", _FakeS3()),
        "test-bucket",
        date(2026, 8, 4),
        date(2026, 8, 11),
        1,
        None,
    )
    assert captured["filter"] is None


def test_movement_dwell_censors_open_regime_and_covers_zero_episode_route(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A route with an open (still-running) regime at window_end must
    contribute a right-censored observation instead of vanishing -- even with
    zero completed movement episodes of its own anywhere in the window."""
    cfg = _r2_config()
    fake_client = cast("S3Client", _FakeS3())

    def _fake_load_movement_transitions(
        *_: Any, **__: Any
    ) -> list[MovementTransitionRecord]:
        return []

    def _fake_reconstruct(**_: Any) -> list[MovementTransitionRecord]:
        return [_movement_tr("R1", "normal", 400, ts=500)]

    def _fake_open_regimes(**_: Any) -> dict[str, tuple[str, int]]:
        return {"QUIET": ("normal", 0)}

    monkeypatch.setattr(
        "training.eval.load_movement_transitions", _fake_load_movement_transitions
    )
    monkeypatch.setattr(
        "training.movement_backfill.reconstruct_movement_transitions", _fake_reconstruct
    )
    monkeypatch.setattr(
        "training.movement_backfill.movement_open_regimes", _fake_open_regimes
    )

    dwell_movement, stats = _movement_dwell(
        cfg, fake_client, date(2026, 8, 4), date(2026, 8, 11), window_end=1_000_000
    )
    assert dwell_movement["QUIET"]["normal"]["n"] == 0
    assert dwell_movement["QUIET"]["normal"]["n_censored"] == 1
    assert stats["n_own"] == 0
    assert (
        stats["n_pooled"] == 2
    )  # QUIET (pooled) + R1 (1 event, below MIN_VOTER_EVENTS)


def test_write_params_dwell_movement_is_top_level_not_per_route() -> None:
    """C2: dwell_movement is a top-level params.json key, like movement_baseline
    and service_baseline -- not nested inside routes[route] like
    dwell_quantiles/_by_alert/_by_cause."""
    fake = _FakeS3()
    corpus = CorpusStats(start_tick=100, end_tick=200, n_observations=7)
    cell = DwellQuantiles(
        n=5,
        n_censored=1,
        q25_sec=300,
        median_sec=600,
        q75_sec=900,
        recover_by_30=0.5,
        recover_by_60=0.8,
        recover_by_120=1.0,
        curve_sec=[0, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000],
    )
    dwell_movement = {"1": {"disrupted": cell}}
    write_params(
        cast("S3Client", fake),
        "test-bucket",
        _two_route_params(),
        corpus=corpus,
        n_routes_trained=1,
        dwell_movement=dwell_movement,
        trained_at=42,
    )
    doc = json.loads(fake.objects[PARAMS_KEY])
    assert doc["dwell_movement"] == dwell_movement
    assert "dwell_movement" not in doc["routes"]["1"]
    assert len(doc["dwell_movement"]["1"]["disrupted"]["curve_sec"]) >= 2


def test_main_passes_movement_dwell_through_to_write_params(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """main() must thread the C2 dwell_movement block into write_params -- the
    same compute-but-forget-to-pass regression class as the other dwell arms."""
    cfg = _r2_config()
    fake_client = cast("S3Client", _FakeS3())
    series = {"R1": _quiet(10)}
    corpus = CorpusStats(
        start_tick=0, end_tick=MIN_DATA_DAYS * 86_400 + 1, n_observations=10
    )
    movement_transitions = [
        _movement_tr("R1", "disrupted", 300, ts=1000),
        _movement_tr("R1", "disrupted", 200, ts=2000),
    ]
    captured: dict[str, Any] = {}

    def _fake_load_config() -> R2Config:
        return cfg

    def _fake_make_client(config: R2Config | None = None) -> S3Client:
        return fake_client

    def _fake_load_series_by_route(
        cfg_arg: R2Config, start: date, end: date, **_: object
    ) -> tuple[dict[str, list[Observation]], CorpusStats, dict[str, Any]]:
        return series, corpus, {}

    def _fake_load_transitions(
        client: S3Client, bucket: str, start_date: date, end_date: date
    ) -> list[TransitionRecord]:
        return []

    def _fake_load_predictions(
        client: S3Client, bucket: str, start_date: date, end_date: date
    ) -> list[PredictionRecord]:
        return []

    def _fake_reconstruct_movement_transitions(
        *_: Any, **__: Any
    ) -> list[MovementTransitionRecord]:
        return movement_transitions

    def _fake_movement_baseline(
        cfg_arg: R2Config,
        client: S3Client,
        start_date: date,
        end_date: date,
        through: frozenset[tuple[str, str, str]] | None,
    ) -> MovementInputs:
        return MovementInputs({}, 0, {}, set(), {})

    def _fake_write_params(*args: Any, **kwargs: Any) -> str:
        captured.update(kwargs)
        return "state/params/v1.json"

    monkeypatch.setattr("training.train_em.load_config", _fake_load_config)
    monkeypatch.setattr(
        "training.train_em.static_topology",
        lambda: (_STATIC_SUCCESSORS, _STATIC_PATTERNS, None, None, "gtfs_static"),
    )
    monkeypatch.setattr("training.train_em.make_client", _fake_make_client)
    monkeypatch.setattr(
        "training.train_em.load_series_by_route", _fake_load_series_by_route
    )
    monkeypatch.setattr("training.eval.load_transitions", _fake_load_transitions)
    monkeypatch.setattr("training.eval.load_predictions", _fake_load_predictions)
    monkeypatch.setattr(
        "training.movement_backfill.reconstruct_movement_transitions",
        _fake_reconstruct_movement_transitions,
    )
    monkeypatch.setattr(
        "training.movement_backfill.movement_open_regimes", _no_open_regimes
    )
    monkeypatch.setattr("training.train_em._movement_baseline", _fake_movement_baseline)
    monkeypatch.setattr("training.train_em.write_params", _fake_write_params)

    exit_code = main(
        [
            "--start",
            "2026-06-01",
            "--end",
            "2026-06-14",
            "--allow-empty-baseline",
            "--skip-plausibility",
        ]
    )
    assert exit_code == 0
    dwell_movement = captured["dwell_movement"]
    assert dwell_movement["R1"]["disrupted"]["n"] == 2
    assert len(dwell_movement["R1"]["disrupted"]["curve_sec"]) >= 2


# --- PROV-JSON sidecar (training.prov wiring) ---------------------------------

_FEED_FACTS = FeedFacts(
    version="20260807-H-test",
    sha256="d" * 64,
    start="2026-08-07",
    end="2026-09-04",
)


def test_write_prov_publishes_pointer_and_versioned_snapshot() -> None:
    """write_prov mirrors the other sidecars: a live pointer + an immutable
    versioned snapshot, byte-identical, that parses as PROV-JSON and names every
    published artifact as an entity generated by the run."""
    fake = _FakeS3()
    corpus = CorpusStats(
        start_tick=100,
        end_tick=200,
        n_observations=7,
        n_input_versions=3,
        n_vehicle_keys=5,
        input_blake3="a" * 64,
    )
    artifacts = [
        ArtifactFacts("params", "state/params/v42.json", derived_from_manifest=True),
        ArtifactFacts(
            "scheduled_headway",
            "state/scheduled_headway/v42.json",
            derived_from_feed=True,
        ),
    ]
    versioned = write_prov(
        cast("S3Client", fake),
        "test-bucket",
        trained_at=42,
        started_at=1,
        corpus=corpus,
        artifacts=artifacts,
        feed=_FEED_FACTS,
    )
    assert versioned == f"{VERSIONED_PROV_PREFIX}v42.json"
    assert fake.objects[PROV_KEY] == fake.objects[versioned]

    doc = json.loads(fake.objects[versioned])
    # PROV-JSON shape: keyed maps, prov: prefixed relation records.
    assert set(doc["activity"]) == {"mmly:run/42"}
    generated = {r["prov:entity"] for r in doc["wasGeneratedBy"].values()}
    assert "mmly:state/params/v42.json" in generated
    assert "mmly:state/scheduled_headway/v42.json" in generated
    # The feed entity is used by the run and derives the scheduled-headway artifact.
    feed_ids = [e for e in doc["entity"] if "gtfs/" in e]
    assert feed_ids
    used_entities = {r["prov:entity"] for r in doc["used"].values()}
    assert feed_ids[0] in used_entities
    derived = {r["prov:usedEntity"] for r in doc["wasDerivedFrom"].values()}
    assert feed_ids[0] in derived


def test_write_prov_omits_feed_when_unavailable() -> None:
    """feed=None (fetch failed) => no feed entity and no feed-used edge, the
    grounding rule applied by omission."""
    fake = _FakeS3()
    corpus = CorpusStats(
        start_tick=0, end_tick=1, n_observations=1, input_blake3="b" * 64
    )
    write_prov(
        cast("S3Client", fake),
        "test-bucket",
        trained_at=7,
        started_at=1,
        corpus=corpus,
        artifacts=[ArtifactFacts("params", "state/params/v7.json")],
        feed=None,
    )
    doc = json.loads(fake.objects[f"{VERSIONED_PROV_PREFIX}v7.json"])
    assert not [e for e in doc["entity"] if "gtfs/" in e]


def test_write_prov_publishes_public_mirror_with_cache_headers() -> None:
    """The PROV sidecar is mirrored under the public v1/ prefix alongside the
    private state/ copies, byte-identical. The immutable versioned mirror caches
    for a year; the moving latest.json pointer is no-store."""
    fake = _FakeS3()
    corpus = CorpusStats(
        start_tick=100, end_tick=200, n_observations=8, input_blake3="c" * 64
    )
    write_prov(
        cast("S3Client", fake),
        "test-bucket",
        trained_at=77,
        started_at=100,
        corpus=corpus,
        artifacts=[ArtifactFacts("params", "state/params/v77.json")],
        feed=None,
    )
    public_versioned = f"{PUBLIC_PROV_PREFIX}v77.json"
    # Both public keys are written, byte-identical to the private versioned copy.
    private_versioned = fake.objects[f"{VERSIONED_PROV_PREFIX}v77.json"]
    assert fake.objects[public_versioned] == private_versioned
    assert fake.objects[PUBLIC_PROV_KEY] == private_versioned
    # Cache policy: immutable versioned mirror caches long; latest.json no-store.
    assert fake.cache_control[public_versioned] == "public, max-age=31536000, immutable"
    assert fake.cache_control[PUBLIC_PROV_KEY] == "no-store"
    # Private state/ copies stay no-store (never served publicly).
    assert fake.cache_control[PROV_KEY] == "no-store"
    assert fake.cache_control[f"{VERSIONED_PROV_PREFIX}v77.json"] == "no-store"


def test_write_params_records_gtfs_feed_manifest_version_and_prov_ref() -> None:
    """The params doc gains the GTFS feed identity (version + digest), the
    vehicle-inclusive manifest marker, and a prov_ref — without disturbing the
    existing provenance/training_corpus blocks."""
    fake = _FakeS3()
    corpus = CorpusStats(
        start_tick=100,
        end_tick=200,
        n_observations=7,
        n_input_versions=3,
        n_vehicle_keys=9,
        input_blake3="c" * 64,
    )
    write_params(
        cast("S3Client", fake),
        "test-bucket",
        _two_route_params(),
        corpus=corpus,
        n_routes_trained=2,
        trained_at=99,
        feed=_FEED_FACTS,
        prov_ref="state/prov/v99.json",
    )
    doc = json.loads(fake.objects[PARAMS_KEY])
    assert doc["gtfs_feed"] == {
        "version": _FEED_FACTS.version,
        "sha256": _FEED_FACTS.sha256,
        "start": _FEED_FACTS.start,
        "end": _FEED_FACTS.end,
    }
    assert doc["prov_ref"] == "state/prov/v99.json"
    tc = doc["training_corpus"]
    assert tc["input_manifest_version"] == 2
    assert tc["n_vehicle_keys"] == 9
    assert tc["n_input_versions"] == 3
    assert tc["input_blake3"] == "c" * 64
    # Existing block untouched.
    assert set(doc["provenance"]) == {"code_sha", "dirty", "producer"}


def test_main_publishes_prov_sidecar_and_threads_prov_ref(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fixture path (no live publish): main() fetches the feed once, threads the
    same feed + a prov_ref into the artifact writers, and calls write_prov with
    the run's start time and every published artifact."""
    cfg = _r2_config()
    fake_client = cast("S3Client", _FakeS3())
    series = {"R1": _quiet(10)}
    corpus = CorpusStats(
        start_tick=0,
        end_tick=MIN_DATA_DAYS * 86_400 + 1,
        n_observations=10,
        n_input_versions=2,
        n_vehicle_keys=4,
        input_blake3="e" * 64,
    )
    captured_params: dict[str, Any] = {}
    captured_headway: dict[str, Any] = {}
    captured_prov: dict[str, Any] = {}

    def _fake_load_config() -> R2Config:
        return cfg

    def _fake_make_client(config: R2Config | None = None) -> S3Client:
        return fake_client

    def _fake_load_series_by_route(
        cfg_arg: R2Config, start: date, end: date, **_: object
    ) -> tuple[dict[str, list[Observation]], CorpusStats, dict[str, Any]]:
        return series, corpus, {}

    def _fake_load_transitions(
        client: S3Client, bucket: str, start_date: date, end_date: date
    ) -> list[TransitionRecord]:
        return []

    def _fake_load_predictions(
        client: S3Client, bucket: str, start_date: date, end_date: date
    ) -> list[PredictionRecord]:
        return []

    def _fake_movement_baseline(
        cfg_arg: R2Config,
        client: S3Client,
        start_date: date,
        end_date: date,
        through: frozenset[tuple[str, str, str]] | None,
    ) -> MovementInputs:
        return MovementInputs({}, 0, {}, set(), {})

    def _fake_fetch_gtfs_feed() -> tuple[bytes, FeedFacts]:
        return b"zip-bytes", _FEED_FACTS

    def _fake_write_params(*args: Any, **kwargs: Any) -> str:
        captured_params.update(kwargs)
        return "state/params/v55.json"

    def _fake_write_service_baseline(*args: Any, **kwargs: Any) -> int:
        return 4

    def _fake_write_segment_params(*args: Any, **kwargs: Any) -> int:
        return 3

    def _fake_write_segment_dwell(*args: Any, **kwargs: Any) -> tuple[int, Any]:
        from types import SimpleNamespace

        return 0, SimpleNamespace(n_cells_own=0, n_cells_route=0, n_cells_system=0)

    def _fake_write_scheduled_headway(*args: Any, **kwargs: Any) -> int:
        captured_headway.update(kwargs)
        return 5

    def _fake_write_prov(*args: Any, **kwargs: Any) -> str:
        captured_prov.update(kwargs)
        return "state/prov/v55.json"

    monkeypatch.setattr("training.train_em.load_config", _fake_load_config)
    monkeypatch.setattr(
        "training.train_em.static_topology",
        lambda: (_STATIC_SUCCESSORS, _STATIC_PATTERNS, None, None, "gtfs_static"),
    )
    monkeypatch.setattr("training.train_em.make_client", _fake_make_client)
    monkeypatch.setattr(
        "training.train_em.load_series_by_route", _fake_load_series_by_route
    )
    monkeypatch.setattr("training.eval.load_transitions", _fake_load_transitions)
    monkeypatch.setattr("training.eval.load_predictions", _fake_load_predictions)
    monkeypatch.setattr("training.train_em._movement_baseline", _fake_movement_baseline)
    monkeypatch.setattr("training.train_em.fetch_gtfs_feed", _fake_fetch_gtfs_feed)
    monkeypatch.setattr("training.train_em.write_params", _fake_write_params)
    monkeypatch.setattr(
        "training.train_em.write_service_baseline", _fake_write_service_baseline
    )
    monkeypatch.setattr(
        "training.train_em.write_segment_params", _fake_write_segment_params
    )
    monkeypatch.setattr(
        "training.train_em.write_segment_dwell", _fake_write_segment_dwell
    )
    monkeypatch.setattr(
        "training.train_em.write_scheduled_headway", _fake_write_scheduled_headway
    )
    monkeypatch.setattr("training.train_em.write_prov", _fake_write_prov)

    exit_code = main(
        [
            "--start",
            "2026-06-01",
            "--end",
            "2026-06-14",
            "--allow-empty-baseline",
            "--skip-plausibility",
        ]
    )
    assert exit_code == 0

    # Feed threaded into params provenance and into scheduled_headway (same bytes).
    assert captured_params["feed"] is _FEED_FACTS
    assert captured_headway["feed_zip_bytes"] == b"zip-bytes"
    prov_ref = captured_params["prov_ref"]
    assert prov_ref.startswith(VERSIONED_PROV_PREFIX)
    assert prov_ref.endswith(".json")
    assert captured_headway["prov_ref"] == prov_ref

    # write_prov called with the run start time and the published artifacts.
    assert captured_prov["feed"] is _FEED_FACTS
    assert isinstance(captured_prov["started_at"], int)
    names = {a.name for a in captured_prov["artifacts"]}
    assert names == {
        "params",
        "service_baseline",
        "segment_params",
        "scheduled_headway",
        "recovery_baseline",
    }
    # The prov_ref the artifacts carry names the versioned key write_prov writes.
    assert prov_ref == f"{VERSIONED_PROV_PREFIX}v{captured_prov['trained_at']}.json"
