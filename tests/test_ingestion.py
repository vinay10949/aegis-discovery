"""Tests for AEGIS-006: Ingestion node.

Validates that:
  - Valid events are accepted and routed
  - Invalid events are logged and skipped
  - event_id is deterministic
  - Conditional routing by source_type works
  - Raw events are converted to CanonicalEvent instances
  - Rich-based logging for ingestion stats
  - Edge cases: empty raw_events, missing fields, invalid source_type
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
from aegis_discovery.core.schemas import CanonicalEvent, SourceType


# ── Validation Tests ──────────────────────────────────────────────────


class TestValidateRawEvent:
    """Tests for _validate_raw_event helper."""

    def test_valid_runtime_event(self) -> None:
        """Valid runtime event passes validation."""
        raw = {
            "source_type": "runtime",
            "timestamp": "2026-05-01T12:00:00+00:00",
        }
        is_valid, reason = _validate_raw_event(raw)
        assert is_valid is True
        assert reason == ""

    def test_missing_source_type(self) -> None:
        """Missing source_type fails validation."""
        raw = {"timestamp": "2026-05-01T12:00:00+00:00"}
        is_valid, reason = _validate_raw_event(raw)
        assert is_valid is False
        assert "source_type" in reason

    def test_invalid_source_type(self) -> None:
        """Invalid source_type fails validation."""
        raw = {
            "source_type": "invalid_type",
            "timestamp": "2026-05-01T12:00:00+00:00",
        }
        is_valid, reason = _validate_raw_event(raw)
        assert is_valid is False
        assert "invalid source_type" in reason

    def test_missing_timestamp(self) -> None:
        """Missing timestamp fails validation."""
        raw = {"source_type": "runtime"}
        is_valid, reason = _validate_raw_event(raw)
        assert is_valid is False
        assert "timestamp" in reason

    def test_invalid_timestamp_format(self) -> None:
        """Invalid timestamp format fails validation."""
        raw = {
            "source_type": "runtime",
            "timestamp": "not-a-date",
        }
        is_valid, reason = _validate_raw_event(raw)
        assert is_valid is False
        assert "timestamp" in reason

    def test_valid_nhi_manifest(self) -> None:
        """Valid NHI_MANIFEST event passes validation."""
        raw = {
            "source_type": "nhi_manifest",
            "timestamp": "2026-05-01T12:00:00+00:00",
        }
        is_valid, reason = _validate_raw_event(raw)
        assert is_valid is True

    def test_valid_capability_hint(self) -> None:
        """Valid CAPABILITY_HINT event passes validation."""
        raw = {
            "source_type": "capability_hint",
            "timestamp": "2026-05-01T12:00:00+00:00",
        }
        is_valid, reason = _validate_raw_event(raw)
        assert is_valid is True

    def test_valid_saas_audit(self) -> None:
        """Valid SAAS_AUDIT event passes validation."""
        raw = {
            "source_type": "saas_audit",
            "timestamp": "2026-05-01T12:00:00+00:00",
        }
        is_valid, reason = _validate_raw_event(raw)
        assert is_valid is True


# ── Event ID Generation Tests ─────────────────────────────────────────


class TestGenerateEventId:
    """Tests for _generate_event_id helper."""

    def test_deterministic(self) -> None:
        """Same inputs produce same event_id."""
        id1 = _generate_event_id("runtime", "2026-05-01T12:00:00+00:00", "host:123")
        id2 = _generate_event_id("runtime", "2026-05-01T12:00:00+00:00", "host:123")
        assert id1 == id2

    def test_different_inputs_different_ids(self) -> None:
        """Different inputs produce different event_ids."""
        id1 = _generate_event_id("runtime", "2026-05-01T12:00:00+00:00", "host:123")
        id2 = _generate_event_id("runtime", "2026-05-01T12:00:00+00:00", "host:456")
        assert id1 != id2

    def test_format_prefix(self) -> None:
        """Event ID starts with 'evt-' prefix."""
        event_id = _generate_event_id("runtime", "2026-05-01T12:00:00+00:00", "id")
        assert event_id.startswith("evt-")

    def test_accepts_datetime_object(self) -> None:
        """datetime objects are accepted for timestamp."""
        ts = datetime(2026, 5, 1, 12, 0, tzinfo=UTC)
        event_id = _generate_event_id("runtime", ts, "id")
        assert event_id.startswith("evt-")


# ── ingest_event Tests ───────────────────────────────────────────────


class TestIngestEvent:
    """Tests for ingest_event function."""

    def test_valid_event_returns_canonical_event(self) -> None:
        """Valid raw event produces a CanonicalEvent."""
        raw = {
            "source_type": "runtime",
            "timestamp": "2026-05-01T12:00:00+00:00",
            "raw_payload": {
                "process": {"args": ["test-agent"]},
            },
        }
        result = ingest_event(raw)
        assert result is not None
        assert isinstance(result, CanonicalEvent)
        assert result.source_type == SourceType.RUNTIME

    def test_invalid_event_returns_none(self) -> None:
        """Invalid raw event returns None."""
        raw = {"source_type": "invalid"}
        result = ingest_event(raw)
        assert result is None

    def test_missing_source_type_returns_none(self) -> None:
        """Missing source_type returns None."""
        raw = {"timestamp": "2026-05-01T12:00:00+00:00"}
        result = ingest_event(raw)
        assert result is None

    def test_provided_event_id_preserved(self) -> None:
        """Explicitly provided event_id is honored."""
        raw = {
            "source_type": "runtime",
            "timestamp": "2026-05-01T12:00:00+00:00",
            "event_id": "evt-custom-001",
        }
        result = ingest_event(raw)
        assert result is not None
        assert result.event_id == "evt-custom-001"

    def test_auto_generated_event_id(self) -> None:
        """Auto-generated event_id when none provided."""
        raw = {
            "source_type": "runtime",
            "timestamp": "2026-05-01T12:00:00+00:00",
            "runtime": {"host_id": "host-1", "pid": 100},
        }
        result = ingest_event(raw)
        assert result is not None
        assert result.event_id.startswith("evt-")

    def test_raw_payload_preserved(self) -> None:
        """raw_payload dict is preserved in the CanonicalEvent."""
        payload = {"process": {"args": ["test"]}, "custom": "data"}
        raw = {
            "source_type": "runtime",
            "timestamp": "2026-05-01T12:00:00+00:00",
            "raw_payload": payload,
        }
        result = ingest_event(raw)
        assert result is not None
        assert result.raw_payload == payload

    def test_flat_payload_without_raw_payload_key(self) -> None:
        """When no raw_payload key, other fields become the payload."""
        raw = {
            "source_type": "runtime",
            "timestamp": "2026-05-01T12:00:00+00:00",
            "process": {"args": ["test"]},
        }
        result = ingest_event(raw)
        assert result is not None
        assert "process" in result.raw_payload

    def test_datetime_timestamp(self) -> None:
        """datetime object as timestamp works."""
        raw = {
            "source_type": "runtime",
            "timestamp": datetime(2026, 5, 1, 12, 0, tzinfo=UTC),
        }
        result = ingest_event(raw)
        assert result is not None
        assert result.timestamp == datetime(2026, 5, 1, 12, 0, tzinfo=UTC)

    def test_iso_string_timestamp(self) -> None:
        """ISO format string as timestamp is parsed."""
        raw = {
            "source_type": "runtime",
            "timestamp": "2026-05-01T12:00:00+00:00",
        }
        result = ingest_event(raw)
        assert result is not None
        assert isinstance(result.timestamp, datetime)


# ── ingest Node Tests ────────────────────────────────────────────────


class TestIngestNode:
    """Tests for the ingest LangGraph node function."""

    def test_empty_raw_events(self) -> None:
        """Empty raw_events list produces empty events."""
        state = {"raw_events": [], "events": [], "errors": []}
        result = ingest(state)
        assert result["events"] == []

    def test_single_valid_event(self) -> None:
        """Single valid raw event is ingested."""
        state = {
            "raw_events": [
                {
                    "source_type": "runtime",
                    "timestamp": "2026-05-01T12:00:00+00:00",
                    "raw_payload": {"process": {"args": ["agent-1"]}},
                }
            ],
            "events": [],
            "errors": [],
        }
        result = ingest(state)
        assert len(result["events"]) == 1
        assert result["events"][0].source_type == SourceType.RUNTIME

    def test_multiple_valid_events(self) -> None:
        """Multiple valid raw events are all ingested."""
        state = {
            "raw_events": [
                {
                    "source_type": "runtime",
                    "timestamp": "2026-05-01T12:00:00+00:00",
                },
                {
                    "source_type": "nhi_manifest",
                    "timestamp": "2026-05-01T13:00:00+00:00",
                },
            ],
            "events": [],
            "errors": [],
        }
        result = ingest(state)
        assert len(result["events"]) == 2

    def test_invalid_events_skipped(self) -> None:
        """Invalid events are skipped, valid ones are ingested."""
        state = {
            "raw_events": [
                {
                    "source_type": "runtime",
                    "timestamp": "2026-05-01T12:00:00+00:00",
                },
                {"source_type": "invalid_type"},  # Invalid
                {
                    "source_type": "nhi_manifest",
                    "timestamp": "2026-05-01T13:00:00+00:00",
                },
            ],
            "events": [],
            "errors": [],
        }
        result = ingest(state)
        assert len(result["events"]) == 2  # Only 2 valid events

    def test_preserves_existing_events(self) -> None:
        """Existing events in state are preserved."""
        existing_event = CanonicalEvent(
            event_id="evt-existing",
            source_type=SourceType.RUNTIME,
            timestamp=datetime(2026, 5, 1, tzinfo=UTC),
        )
        state = {
            "raw_events": [
                {
                    "source_type": "runtime",
                    "timestamp": "2026-05-01T12:00:00+00:00",
                },
            ],
            "events": [existing_event],
            "errors": [],
        }
        result = ingest(state)
        assert len(result["events"]) == 2  # 1 existing + 1 new

    def test_no_raw_events_key(self) -> None:
        """Missing raw_events key produces empty events."""
        state = {"events": [], "errors": []}
        result = ingest(state)
        assert result["events"] == []

    def test_event_id_deterministic(self) -> None:
        """Same raw event always produces the same event_id."""
        raw = {
            "source_type": "runtime",
            "timestamp": "2026-05-01T12:00:00+00:00",
            "runtime": {"host_id": "host-1", "pid": 100},
        }
        state1 = {"raw_events": [raw], "events": [], "errors": []}
        state2 = {"raw_events": [raw], "events": [], "errors": []}

        result1 = ingest(state1)
        result2 = ingest(state2)

        assert result1["events"][0].event_id == result2["events"][0].event_id

    def test_routes_by_source_type(self) -> None:
        """Events are correctly categorized by source_type."""
        state = {
            "raw_events": [
                {"source_type": "runtime", "timestamp": "2026-05-01T12:00:00+00:00"},
                {"source_type": "nhi_manifest", "timestamp": "2026-05-01T12:00:00+00:00"},
                {"source_type": "capability_hint", "timestamp": "2026-05-01T12:00:00+00:00"},
                {"source_type": "saas_audit", "timestamp": "2026-05-01T12:00:00+00:00"},
            ],
            "events": [],
            "errors": [],
        }
        result = ingest(state)

        assert len(result["events"]) == 4
        source_types = {e.source_type for e in result["events"]}
        assert source_types == {
            SourceType.RUNTIME,
            SourceType.NHI_MANIFEST,
            SourceType.CAPABILITY_HINT,
            SourceType.SAAS_AUDIT,
        }
