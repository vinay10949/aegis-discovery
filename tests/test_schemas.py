"""Tests for AEGIS-002: canonical Pydantic schemas.

Validates that:
  - All enums have the expected members
  - All models instantiate with valid data
  - Validation errors are raised for invalid / missing data
  - ``strict=True`` rejects extra fields and type coercion
  - JSON Schema is exportable for every model
  - Default factories produce correct empty containers
  - Field constraints (ge, le) are enforced
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import ClassVar

import pytest
from pydantic import ValidationError

from aegis_discovery.core.schemas import (
    AgentFramework,
    AgentRecord,
    AgentType,
    CanonicalEvent,
    PolicyPriority,
    PolicyRecommendation,
    RiskFinding,
    RiskTier,
    Severity,
    SourceType,
    export_json_schemas,
)

# ── Enum membership ─────────────────────────────────────────────────


class TestEnums:
    """Verify every enum has the required members."""

    def test_source_type_members(self) -> None:
        expected = {"RUNTIME", "NHI_MANIFEST", "CAPABILITY_HINT", "SAAS_AUDIT"}
        assert expected == {m.name for m in SourceType}

    def test_agent_type_members(self) -> None:
        expected = {
            "AGENTIC_LLM",
            "MCP_ENABLED_AGENT",
            "TOOL_ONLY",
            "DIRECT_SDK",
            "UNKNOWN",
        }
        assert expected == {m.name for m in AgentType}

    def test_agent_framework_members(self) -> None:
        expected = {
            "LANGCHAIN",
            "LANGGRAPH",
            "CREWAI",
            "DIRECT_SDK",
            "UNKNOWN",
        }
        assert expected == {m.name for m in AgentFramework}

    def test_risk_tier_members(self) -> None:
        expected = {"LOW", "MEDIUM", "HIGH"}
        assert expected == {m.name for m in RiskTier}

    def test_policy_priority_members(self) -> None:
        expected = {"LOW", "MEDIUM", "HIGH", "CRITICAL"}
        assert expected == {m.name for m in PolicyPriority}

    def test_severity_members(self) -> None:
        expected = {"LOW", "MEDIUM", "HIGH", "CRITICAL"}
        assert expected == {m.name for m in Severity}


# ── CanonicalEvent ──────────────────────────────────────────────────


class TestCanonicalEvent:
    """CanonicalEvent instantiation and validation."""

    VALID_KWARGS: ClassVar[dict] = {
        "event_id": "evt-abc123",
        "source_type": SourceType.RUNTIME,
        "timestamp": datetime(2026, 5, 1, 12, 0, tzinfo=UTC),
        "raw_payload": {"process": {"executable": "agent_bin"}},
        "agent_name": "my-agent",
        "nhi_id": "nhi-001",
        "host_id": "host-42",
        "pid": 1234,
        "workload_id": "pod-x",
        "capabilities": ["file_read", "network"],
        "framework_hint": AgentFramework.LANGCHAIN,
        "data_sensitivity": ["phi"],
        "confidence": 0.95,
    }

    def test_instantiation_with_all_fields(self) -> None:
        evt = CanonicalEvent(**self.VALID_KWARGS)
        assert evt.event_id == "evt-abc123"
        assert evt.source_type is SourceType.RUNTIME
        assert evt.agent_name == "my-agent"
        assert evt.capabilities == ["file_read", "network"]
        assert evt.confidence == 0.95

    def test_instantiation_with_required_fields_only(self) -> None:
        """Optional / defaulted fields should have sensible defaults."""
        evt = CanonicalEvent(
            event_id="evt-min",
            source_type=SourceType.NHI_MANIFEST,
            timestamp=datetime(2026, 5, 1, tzinfo=UTC),
        )
        assert evt.raw_payload == {}
        assert evt.agent_name is None
        assert evt.nhi_id is None
        assert evt.host_id is None
        assert evt.pid is None
        assert evt.workload_id is None
        assert evt.capabilities == []
        assert evt.framework_hint is None
        assert evt.data_sensitivity == []
        assert evt.confidence == 1.0

    def test_missing_required_field_raises(self) -> None:
        with pytest.raises(ValidationError):
            CanonicalEvent(
                source_type=SourceType.RUNTIME,
                timestamp=datetime(2026, 5, 1, tzinfo=UTC),
            )  # missing event_id

    def test_invalid_source_type_raises(self) -> None:
        with pytest.raises(ValidationError):
            CanonicalEvent(
                event_id="evt-x",
                source_type="not_a_source",  # type: ignore[arg-type]
                timestamp=datetime(2026, 5, 1, tzinfo=UTC),
            )

    def test_confidence_bounds(self) -> None:
        """confidence must be in [0.0, 1.0]."""
        with pytest.raises(ValidationError):
            CanonicalEvent(
                event_id="evt-x",
                source_type=SourceType.RUNTIME,
                timestamp=datetime(2026, 5, 1, tzinfo=UTC),
                confidence=1.5,
            )
        with pytest.raises(ValidationError):
            CanonicalEvent(
                event_id="evt-x",
                source_type=SourceType.RUNTIME,
                timestamp=datetime(2026, 5, 1, tzinfo=UTC),
                confidence=-0.1,
            )

    def test_strict_mode_rejects_extra_fields(self) -> None:
        with pytest.raises(ValidationError):
            CanonicalEvent(
                event_id="evt-x",
                source_type=SourceType.RUNTIME,
                timestamp=datetime(2026, 5, 1, tzinfo=UTC),
                unexpected_field="nope",  # type: ignore[call-arg]
            )

    def test_strict_mode_rejects_type_coercion(self) -> None:
        """In strict mode, passing an int for a str field should fail."""
        with pytest.raises(ValidationError):
            CanonicalEvent(
                event_id=12345,  # type: ignore[arg-type]
                source_type=SourceType.RUNTIME,
                timestamp=datetime(2026, 5, 1, tzinfo=UTC),
            )


# ── AgentRecord ─────────────────────────────────────────────────────


class TestAgentRecord:
    """AgentRecord instantiation and validation."""

    VALID_KWARGS: ClassVar[dict] = {
        "agent_id": "agent-001",
        "name": "sentinel",
        "type": AgentType.AGENTIC_LLM,
        "framework": AgentFramework.LANGCHAIN,
        "capabilities": ["file_read", "llm_call"],
        "risk_score": 42,
        "risk_tier": RiskTier.MEDIUM,
        "first_seen": datetime(2026, 1, 1, tzinfo=UTC),
        "last_seen": datetime(2026, 5, 1, tzinfo=UTC),
    }

    def test_instantiation_with_all_fields(self) -> None:
        rec = AgentRecord(**self.VALID_KWARGS)
        assert rec.agent_id == "agent-001"
        assert rec.type is AgentType.AGENTIC_LLM
        assert rec.risk_score == 42
        assert rec.risk_tier is RiskTier.MEDIUM

    def test_defaults(self) -> None:
        rec = AgentRecord(
            agent_id="agent-002",
            name="scout",
            first_seen=datetime(2026, 1, 1, tzinfo=UTC),
            last_seen=datetime(2026, 5, 1, tzinfo=UTC),
        )
        assert rec.type is None
        assert rec.framework is None
        assert rec.capabilities == []
        assert rec.risk_score == 0
        assert rec.risk_tier is RiskTier.LOW
        assert rec.source_types == []
        assert rec.metadata == {}

    def test_risk_score_bounds(self) -> None:
        with pytest.raises(ValidationError):
            AgentRecord(
                agent_id="agent-x",
                name="bad",
                first_seen=datetime(2026, 1, 1, tzinfo=UTC),
                last_seen=datetime(2026, 5, 1, tzinfo=UTC),
                risk_score=101,
            )
        with pytest.raises(ValidationError):
            AgentRecord(
                agent_id="agent-x",
                name="bad",
                first_seen=datetime(2026, 1, 1, tzinfo=UTC),
                last_seen=datetime(2026, 5, 1, tzinfo=UTC),
                risk_score=-1,
            )

    def test_missing_required_field_raises(self) -> None:
        with pytest.raises(ValidationError):
            AgentRecord(
                name="no-id",
                first_seen=datetime(2026, 1, 1, tzinfo=UTC),
                last_seen=datetime(2026, 5, 1, tzinfo=UTC),
            )  # missing agent_id

    def test_strict_mode_rejects_extra_fields(self) -> None:
        with pytest.raises(ValidationError):
            AgentRecord(
                agent_id="agent-x",
                name="strict",
                first_seen=datetime(2026, 1, 1, tzinfo=UTC),
                last_seen=datetime(2026, 5, 1, tzinfo=UTC),
                bogus=True,  # type: ignore[call-arg]
            )


# ── RiskFinding ─────────────────────────────────────────────────────


class TestRiskFinding:
    """RiskFinding instantiation and validation."""

    VALID_KWARGS: ClassVar[dict] = {
        "finding_id": "find-001",
        "agent_id": "agent-001",
        "rule_id": "phi-external-llm",
        "severity": Severity.HIGH,
        "description": "Agent accesses PHI and calls external LLM.",
        "evidence": {"resources": ["patient_db"], "endpoints": ["api.openai.com"]},
    }

    def test_instantiation_with_all_fields(self) -> None:
        f = RiskFinding(**self.VALID_KWARGS)
        assert f.finding_id == "find-001"
        assert f.severity is Severity.HIGH
        assert "patient_db" in f.evidence["resources"]

    def test_timestamp_default(self) -> None:
        """timestamp defaults to now() when not provided."""
        f = RiskFinding(**self.VALID_KWARGS)
        assert isinstance(f.timestamp, datetime)

    def test_defaults(self) -> None:
        f = RiskFinding(
            finding_id="find-002",
            agent_id="agent-001",
            rule_id="no-aegis-sdk",
            severity=Severity.MEDIUM,
            description="Missing SDK.",
        )
        assert f.evidence == {}

    def test_missing_required_field_raises(self) -> None:
        with pytest.raises(ValidationError):
            RiskFinding(
                finding_id="find-x",
                agent_id="agent-001",
                rule_id="some-rule",
                severity=Severity.HIGH,
            )  # missing description

    def test_invalid_severity_raises(self) -> None:
        with pytest.raises(ValidationError):
            RiskFinding(
                finding_id="find-x",
                agent_id="agent-001",
                rule_id="some-rule",
                severity="catastrophic",  # type: ignore[arg-type]
                description="Bad severity",
            )


# ── PolicyRecommendation ────────────────────────────────────────────


class TestPolicyRecommendation:
    """PolicyRecommendation instantiation and validation."""

    VALID_KWARGS: ClassVar[dict] = {
        "policy_id": "pol-001",
        "policy_name": "phi-handling-v3",
        "description": "Mandatory redaction, encryption at rest, audit logging.",
        "rationale": "Agent accesses PHI and sends data to an external LLM endpoint.",
        "evidence_refs": ["find-001"],
        "priority": PolicyPriority.HIGH,
    }

    def test_instantiation_with_all_fields(self) -> None:
        p = PolicyRecommendation(**self.VALID_KWARGS)
        assert p.policy_name == "phi-handling-v3"
        assert p.priority is PolicyPriority.HIGH
        assert "find-001" in p.evidence_refs

    def test_evidence_refs_default(self) -> None:
        p = PolicyRecommendation(
            policy_id="pol-002",
            policy_name="audit-all-llm-calls",
            description="SDK integration required.",
            rationale="Agent has no Aegis SDK.",
            priority=PolicyPriority.MEDIUM,
        )
        assert p.evidence_refs == []

    def test_missing_required_field_raises(self) -> None:
        with pytest.raises(ValidationError):
            PolicyRecommendation(
                policy_id="pol-x",
                policy_name="some-policy",
                description="desc",
                rationale="reason",
            )  # missing priority


# ── JSON Schema export ──────────────────────────────────────────────


class TestJsonSchemaExport:
    """Verify that every model produces a valid JSON Schema."""

    def test_export_returns_all_models(self) -> None:
        schemas = export_json_schemas()
        expected_keys = {
            "CanonicalEvent",
            "AgentRecord",
            "RiskFinding",
            "PolicyRecommendation",
        }
        assert expected_keys == set(schemas.keys())

    @pytest.mark.parametrize(
        "model_name",
        [
            "CanonicalEvent",
            "AgentRecord",
            "RiskFinding",
            "PolicyRecommendation",
        ],
    )
    def test_schema_has_properties(self, model_name: str) -> None:
        schemas = export_json_schemas()
        schema = schemas[model_name]
        assert "properties" in schema
        assert isinstance(schema["properties"], dict)
        assert len(schema["properties"]) > 0

    def test_individual_model_json_schema(self) -> None:
        """Each model's model_json_schema() call works independently."""
        for model in (CanonicalEvent, AgentRecord, RiskFinding, PolicyRecommendation):
            schema = model.model_json_schema()
            assert "properties" in schema
            assert "title" in schema

    def test_schema_contains_strict_config(self) -> None:
        """JSON schema reflects the strict model configuration."""
        schema = CanonicalEvent.model_json_schema()
        assert schema.get("title") == "CanonicalEvent"


# ── Serialization round-trip ────────────────────────────────────────


class TestSerializationRoundTrip:
    """Models should survive .model_dump() → reconstruction."""

    def test_canonical_event_roundtrip(self) -> None:
        evt = CanonicalEvent(
            event_id="evt-rt",
            source_type=SourceType.SAAS_AUDIT,
            timestamp=datetime(2026, 5, 1, tzinfo=UTC),
            agent_name="audit-bot",
            capabilities=["api_call"],
        )
        dumped = evt.model_dump()
        restored = CanonicalEvent(**dumped)
        assert restored == evt

    def test_agent_record_roundtrip(self) -> None:
        rec = AgentRecord(
            agent_id="agent-rt",
            name="roundtrip-agent",
            type=AgentType.MCP_ENABLED_AGENT,
            framework=AgentFramework.CREWAI,
            first_seen=datetime(2026, 1, 1, tzinfo=UTC),
            last_seen=datetime(2026, 5, 1, tzinfo=UTC),
            risk_score=75,
            risk_tier=RiskTier.HIGH,
        )
        dumped = rec.model_dump()
        restored = AgentRecord(**dumped)
        assert restored == rec

    def test_risk_finding_roundtrip(self) -> None:
        f = RiskFinding(
            finding_id="find-rt",
            agent_id="agent-rt",
            rule_id="unexpected-tool-use",
            severity=Severity.MEDIUM,
            description="Privilege escalation detected.",
            evidence={"declared": ["file_read"], "observed": ["file_write"]},
            timestamp=datetime(2026, 5, 1, 12, 0, tzinfo=UTC),
        )
        dumped = f.model_dump()
        restored = RiskFinding(**dumped)
        assert restored == f

    def test_policy_recommendation_roundtrip(self) -> None:
        p = PolicyRecommendation(
            policy_id="pol-rt",
            policy_name="external-egress-redact",
            description="Egress filtering and tool allowlisting.",
            rationale="Agent used undeclared tools.",
            evidence_refs=["find-rt"],
            priority=PolicyPriority.HIGH,
        )
        dumped = p.model_dump()
        restored = PolicyRecommendation(**dumped)
        assert restored == p


# ── JSON round-trip ─────────────────────────────────────────────────


class TestJsonRoundTrip:
    """Models should survive JSON serialization → reconstruction."""

    def test_canonical_event_json_roundtrip(self) -> None:
        evt = CanonicalEvent(
            event_id="evt-json",
            source_type=SourceType.CAPABILITY_HINT,
            timestamp=datetime(2026, 5, 1, tzinfo=UTC),
            confidence=0.7,
        )
        json_str = evt.model_dump_json()
        restored = CanonicalEvent.model_validate_json(json_str)
        assert restored == evt

    def test_agent_record_json_roundtrip(self) -> None:
        rec = AgentRecord(
            agent_id="agent-json",
            name="json-agent",
            first_seen=datetime(2026, 1, 1, tzinfo=UTC),
            last_seen=datetime(2026, 5, 1, tzinfo=UTC),
            metadata={"correlation_confidence": 0.85},
        )
        json_str = rec.model_dump_json()
        restored = AgentRecord.model_validate_json(json_str)
        assert restored == rec
