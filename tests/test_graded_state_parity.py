"""Cross-language contract guard for the severity-graded published condition.

src/momentarily/mapping.py severity_tier and training/recovery_baseline.py
derive_graded_mta_state are the source of truth for the alert-derived
route_status.condition the Worker publishes. worker/src/mapping.ts
(severityTier / deriveGradedMtaState) is a hand-port pinned against the same
fixture; this module guards the Python side so the committed fixture cannot go
stale relative to the definition the review grades against.

worker/test/graded_state_parity.test.ts guards the TS side.
"""

from __future__ import annotations

import json
from typing import Any, cast

import pytest

from momentarily.mapping import (
    DELAY_ALERT_TYPES,
    PUBLISHED_RULE_VERSION,
    severity_tier,
)
from scripts.gen_graded_state_parity_fixture import FIXTURE_PATH
from training.recovery_baseline import derive_graded_mta_state, published_alert_state


def _fixture() -> dict[str, Any]:
    return cast("dict[str, Any]", json.loads(FIXTURE_PATH.read_text()))


def test_graded_state_fixture_reproduces_severity_tier() -> None:
    """The committed fixture must match severity_tier today.
    If this fails, run: uv run python -m scripts.gen_graded_state_parity_fixture"""
    cases = cast("list[dict[str, Any]]", _fixture()["severity"])
    assert cases, "fixture has no severity cases"
    for case in cases:
        assert severity_tier(case["alert_type"]) == case["tier"], case["alert_type"]


def test_graded_state_fixture_reproduces_derive_graded_mta_state() -> None:
    """The committed fixture must match derive_graded_mta_state today.
    If this fails, run: uv run python -m scripts.gen_graded_state_parity_fixture"""
    cases = cast("list[dict[str, Any]]", _fixture()["graded"])
    assert cases, "fixture has no graded cases"
    for case in cases:
        actual = derive_graded_mta_state(
            tuple(case["alert_types"]), floor=case["floor"]
        )
        assert actual == case["expected"], case


def test_canonical_floor_matches_fixture() -> None:
    from momentarily.mapping import CANONICAL_SEVERITY_FLOOR

    assert _fixture()["canonical_floor"] == CANONICAL_SEVERITY_FLOOR


def test_published_rule_fixture_reproduces_published_alert_state() -> None:
    """The committed fixture must match published_alert_state, the delay list and
    the rule version today. The Worker replays the same cases.
    If this fails, run: uv run python -m scripts.gen_graded_state_parity_fixture"""
    fixture = _fixture()
    assert fixture["delay_alert_types"] == sorted(DELAY_ALERT_TYPES)
    assert fixture["published_rule_version"] == PUBLISHED_RULE_VERSION
    cases = cast("list[dict[str, Any]]", fixture["published"])
    assert cases, "fixture has no published cases"
    for case in cases:
        assert published_alert_state(tuple(case["alert_types"])) == case["expected"], (
            case
        )


@pytest.mark.parametrize(
    ("alert_types", "expected"),
    [
        # Plain delay alerts now read as delays (disrupted) on the badge...
        (("Delays",), "disrupted"),
        (("Some Delays",), "disrupted"),
        (("Slow Speeds",), "disrupted"),
        # ...but the advisory-only leaf notice does not.
        (("Expect Delays",), "normal"),
        # Reroutes and other service changes keep reading normal.
        (("Reroute",), "normal"),
        (("Stops Skipped",), "normal"),
        (("Express to Local",), "normal"),
        (("Part Suspended",), "normal"),
        # Severe and suspended are unchanged; a suspension still wins.
        (("Severe Delays",), "disrupted"),
        (("Suspended", "Delays"), "suspended"),
        (("No Uptown Service",), "suspended"),
        ((), "normal"),
    ],
)
def test_published_rule(alert_types: tuple[str, ...], expected: str) -> None:
    assert published_alert_state(alert_types) == expected


def test_model_truth_is_unchanged_by_the_published_rule() -> None:
    """A plain delay lifts the published condition but not the canonical model
    truth the regime confusion and the recovery climatology use."""
    assert published_alert_state(("Delays",)) == "disrupted"
    assert derive_graded_mta_state(("Delays",), floor=2) == "normal"
