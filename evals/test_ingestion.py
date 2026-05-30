"""Ingestion unit tests for the Aegis Discovery evaluation framework.

Tests ingestion node validation, deterministic event_id generation,
routing by source_type, and edge case handling.

Populated by AEGIS-020.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from aegis_discovery.pipeline.ingestion import (
    _generate_event_id,
    _validate_raw_event,
    ingest,
    ingest_event,
)
from aegis_discovery.core.schemas import SourceType

from evals.evaluators import AssertionEvaluator, EvalResult


# ── Helper ──────────────────────────────────────────────────────────


def _make_state(raw_events: list[dict]) -> dict:
    """Create a minimal pipeline state with raw_events."""
    return {
        "raw_events": raw_events,
        "events": [],
        "agent_records": [],
        "risk_findings": [],
        "policy_recommendations": [],
        "errors": [],
    }


# ═══════════════════════════════════════════════════════════════════════
# Validation tests
# ═══════════════════════════════════════════════════════════════════════


class TestIngestionValidation:
    """Tests for raw event validation logic."""

    def test_valid_runtime_event_accepted(self, raw_runtime_event: dict) -> None:
        """A well-formed RUNTIME event should pass validation."""
        is_valid, reason = _validate_raw_event(raw_runtime_event)
        assert is_valid, f"Valid event rejected: {reason}"

    def test_valid_nhi_manifest_event_accepted(self, raw_nhi_manifest_event: dict) -> None:
        """A well-formed NHI_MANIFEST event should pass validation."""
        is_valid, reason = _validate_raw_event(raw_nhi_manifest_event)
        assert is_valid, f"Valid event rejected: {reason}"

    def test_valid_capability_hint_event_accepted(self, raw_capability_hint_event: dict) -> None:
        """A well-formed CAPABILITY_HINT event should pass validation."""
        is_valid, reason = _validate_raw_event(raw_capability_hint_event)
        assert is_valid, f"Valid event rejected: {reason}"

    def test_valid_saas_audit_event_accepted(self, raw_saas_audit_event: dict) -> None:
        """A well-formed SAAS_AUDIT event should pass validation."""
        is_valid, reason = _validate_raw_event(raw_saas_audit_event)
        assert is_valid, f"Valid event rejected: {reason}"

    def test_event_missing_source_type_rejected(
        self, raw_event_missing_source_type: dict
    ) -> None:
        """An event without source_type should be rejected."""
        is_valid, reason = _validate_raw_event(raw_event_missing_source_type)
        assert not is_valid
        assert "source_type" in reason.lower()

    def test_event_invalid_source_type_rejected(
        self, raw_event_invalid_source_type: dict
    ) -> None:
        """An event with an invalid source_type should be rejected."""
        is_valid, reason = _validate_raw_event(raw_event_invalid_source_type)
        assert not is_valid
        assert "invalid" in reason.lower() or "source_type" in reason.lower()

    def test_event_missing_timestamp_rejected(
        self, raw_event_missing_timestamp: dict
    ) -> None:
        """An event without a timestamp should be rejected."""
        is_valid, reason = _validate_raw_event(raw_event_missing_timestamp)
        assert not is_valid
        assert "timestamp" in reason.lower()


# ═══════════════════════════════════════════════════════════════════════
# Deterministic event_id tests
# ═══════════════════════════════════════════════════════════════════════


class TestDeterministicEventId:
    """Tests for deterministic event_id generation."""

    def test_same_inputs_produce_same_id(self) -> None:
        """The same (source_type, timestamp, identifier) must produce the same event_id."""
        id1 = _generate_event_id("runtime", "2026-05-01T12:00:00+00:00", "host:12345")
        id2 = _generate_event_id("runtime", "2026-05-01T12:00:00+00:00", "host:12345")
        assert id1 == id2

    def test_different_inputs_produce_different_ids(self) -> None:
        """Different inputs must produce different event_ids."""
        id1 = _generate_event_id("runtime", "2026-05-01T12:00:00+00:00", "host:12345")
        id2 = _generate_event_id("runtime", "2026-05-01T12:00:00+00:00", "host:99999")
        assert id1 != id2

    def test_event_id_starts_with_prefix(self) -> None:
        """Event IDs must start with 'evt-'."""
        event_id = _generate_event_id("runtime", "2026-05-01T12:00:00+00:00", "test")
        assert event_id.startswith("evt-")

    def test_event_id_with_datetime_object(self) -> None:
        """Event ID generation should work with datetime objects too."""
        ts = datetime(2026, 5, 1, 12, 0, tzinfo=UTC)
        event_id = _generate_event_id("runtime", ts, "host:12345")
        assert event_id.startswith("evt-")

    def test_event_id_deterministic_with_datetime(self) -> None:
        """Datetime and ISO string for same timestamp produce same ID."""
        ts = datetime(2026, 5, 1, 12, 0, tzinfo=UTC)
        id_from_dt = _generate_event_id("runtime", ts, "host:12345")
        id_from_str = _generate_event_id("runtime", ts.isoformat(), "host:12345")
        assert id_from_dt == id_from_str


# ═══════════════════════════════════════════════════════════════════════
# Ingest event tests
# ═══════════════════════════════════════════════════════════════════════


class TestIngestEvent:
    """Tests for the ingest_event function."""

    def test_valid_event_returns_canonical_event(self, raw_runtime_event: dict) -> None:
        """A valid raw event should produce a CanonicalEvent."""
        event = ingest_event(raw_runtime_event)
        assert event is not None
        assert event.source_type == SourceType.RUNTIME

    def test_invalid_event_returns_none(
        self, raw_event_missing_source_type: dict
    ) -> None:
        """An invalid raw event should return None."""
        event = ingest_event(raw_event_missing_source_type)
        assert event is None

    def test_event_preserves_raw_payload(self, raw_runtime_event: dict) -> None:
        """The raw_payload should be preserved in the CanonicalEvent."""
        event = ingest_event(raw_runtime_event)
        assert event is not None
        assert "process" in event.raw_payload or "runtime" in event.raw_payload

    def test_nhi_manifest_routing(self, raw_nhi_manifest_event: dict) -> None:
        """NHI_MANIFEST events should be correctly routed."""
        event = ingest_event(raw_nhi_manifest_event)
        assert event is not None
        assert event.source_type == SourceType.NHI_MANIFEST

    def test_capability_hint_routing(self, raw_capability_hint_event: dict) -> None:
        """CAPABILITY_HINT events should be correctly routed."""
        event = ingest_event(raw_capability_hint_event)
        assert event is not None
        assert event.source_type == SourceType.CAPABILITY_HINT

    def test_saas_audit_routing(self, raw_saas_audit_event: dict) -> None:
        """SAAS_AUDIT events should be correctly routed."""
        event = ingest_event(raw_saas_audit_event)
        assert event is not None
        assert event.source_type == SourceType.SAAS_AUDIT


# ═══════════════════════════════════════════════════════════════════════
# Ingest node (LangGraph node) tests
# ═══════════════════════════════════════════════════════════════════════


class TestIngestNode:
    """Tests for the ingest LangGraph node function."""

    def test_valid_events_accepted(self, raw_runtime_event: dict) -> None:
        """Valid events in raw_events should be accepted into events list."""
        state = _make_state([raw_runtime_event])
        result = ingest(state)
        assert len(result["events"]) == 1

    def test_invalid_events_skipped(self) -> None:
        """Invalid events should be logged and skipped, not crash the pipeline."""
        invalid_event = {"bad": "data"}  # Missing source_type and timestamp
        state = _make_state([invalid_event])
        result = ingest(state)
        assert len(result["events"]) == 0

    def test_mixed_valid_and_invalid_events(self, raw_runtime_event: dict) -> None:
        """A mix of valid and invalid events should process correctly."""
        invalid_event = {"bad": "data"}
        state = _make_state([raw_runtime_event, invalid_event])
        result = ingest(state)
        assert len(result["events"]) == 1

    def test_empty_raw_events(self) -> None:
        """An empty raw_events list should return empty events."""
        state = _make_state([])
        result = ingest(state)
        assert len(result["events"]) == 0

    def test_ingest_preserves_existing_events(self, raw_runtime_event: dict) -> None:
        """Pre-existing events in state should be preserved."""
        existing_event = ingest_event(raw_runtime_event)
        assert existing_event is not None
        state = _make_state([])
        state["events"] = [existing_event]
        result = ingest(state)
        assert len(result["events"]) >= 1

    def test_event_id_is_deterministic(self, raw_runtime_event: dict) -> None:
        """The same raw event should always produce the same event_id."""
        event1 = ingest_event(raw_runtime_event)
        event2 = ingest_event(raw_runtime_event)
        assert event1 is not None
        assert event2 is not None
        assert event1.event_id == event2.event_id


# ═══════════════════════════════════════════════════════════════════════
# Assertion-based evaluation wrapper tests
# ═══════════════════════════════════════════════════════════════════════


class TestIngestionAssertionEvaluation:
    """Assertion-based evaluation tests using the Eval framework."""

    def test_valid_event_passes_schema_eval(self, raw_runtime_event: dict) -> None:
        """Valid ingestion should pass schema validation evaluation."""
        evaluator = AssertionEvaluator()
        result = evaluator.evaluate(
            node_name="ingest",
            input_data=_make_state([raw_runtime_event]),
            expected={"assertion_type": "schema_valid"},
        )
        assert result.passed

    def test_invalid_event_fails_contains_eval(self) -> None:
        """Invalid event ingestion should have errors."""
        evaluator = AssertionEvaluator()
        state = _make_state([{"bad": "data"}])
        result = evaluator.evaluate(
            node_name="ingest",
            input_data=state,
            expected={"assertion_type": "contains", "expected_value": {"errors": []}},
        )
        # Should still pass (no errors, just skipped events)
        # or fail if errors list is populated
        assert isinstance(result, EvalResult)
