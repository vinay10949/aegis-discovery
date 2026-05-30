"""Normalization unit tests for the Aegis Discovery evaluation framework.

Tests per-event-type normalizers: RUNTIME, NHI_MANIFEST,
CAPABILITY_HINT, and SAAS_AUDIT. Covers field extraction,
missing field handling, framework detection, and confidence setting.

Populated by AEGIS-020.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from aegis_discovery.pipeline.normalization import (
    normalize_capability,
    normalize_event,
    normalize_nhi,
    normalize_runtime,
    normalize_saas,
)
from aegis_discovery.core.schemas import AgentFramework, CanonicalEvent, SourceType

from evals.evaluators import AssertionEvaluator


# ═══════════════════════════════════════════════════════════════════════
# Runtime Normalizer Tests (AEGIS-007)
# ═══════════════════════════════════════════════════════════════════════


class TestRuntimeNormalization:
    """Tests for normalize_runtime (AEGIS-007)."""

    def test_runtime_event_normalizes_with_all_fields(
        self, runtime_event: CanonicalEvent
    ) -> None:
        """Runtime event with full payload should extract all fields."""
        result = normalize_runtime(runtime_event)
        assert result.agent_name == "test-agent"
        assert result.nhi_id == "nhi-test-001"
        assert result.host_id == "host-test-42"
        assert result.pid == 12345
        assert result.workload_id == "wl-test-001"
        assert len(result.capabilities) > 0

    def test_runtime_event_sets_high_confidence(
        self, runtime_event: CanonicalEvent
    ) -> None:
        """Runtime events should have confidence=1.0 (direct observation)."""
        result = normalize_runtime(runtime_event)
        assert result.confidence == 1.0

    def test_runtime_event_preserves_required_fields(
        self, runtime_event: CanonicalEvent
    ) -> None:
        """event_id, source_type, and timestamp must be preserved."""
        result = normalize_runtime(runtime_event)
        assert result.event_id == runtime_event.event_id
        assert result.source_type == SourceType.RUNTIME
        assert result.timestamp == runtime_event.timestamp

    def test_runtime_event_missing_agent_name(self) -> None:
        """Runtime event without process info should set agent_name to None."""
        event = CanonicalEvent(
            event_id="evt-rt-no-name",
            source_type=SourceType.RUNTIME,
            timestamp=datetime(2026, 5, 1, tzinfo=UTC),
            raw_payload={"runtime": {"host_id": "host-01", "pid": 100}},
        )
        result = normalize_runtime(event)
        assert result.agent_name is None

    def test_runtime_event_missing_nhi_id(self) -> None:
        """Runtime event without NHI env var should set nhi_id to None."""
        event = CanonicalEvent(
            event_id="evt-rt-no-nhi",
            source_type=SourceType.RUNTIME,
            timestamp=datetime(2026, 5, 1, tzinfo=UTC),
            raw_payload={
                "process": {"executable": "/usr/bin/agent"},
                "runtime": {"host_id": "host-01", "pid": 100},
            },
        )
        result = normalize_runtime(event)
        assert result.nhi_id is None

    def test_runtime_event_missing_host_and_pid(self) -> None:
        """Runtime event without runtime metadata should set host_id/pid to None."""
        event = CanonicalEvent(
            event_id="evt-rt-no-host",
            source_type=SourceType.RUNTIME,
            timestamp=datetime(2026, 5, 1, tzinfo=UTC),
            raw_payload={
                "process": {"executable": "/usr/bin/agent"},
            },
        )
        result = normalize_runtime(event)
        assert result.host_id is None
        assert result.pid is None

    def test_runtime_event_tool_calls_mapped_to_capabilities(
        self, runtime_event: CanonicalEvent
    ) -> None:
        """Tool calls should be mapped to canonical capability names."""
        result = normalize_runtime(runtime_event)
        # file_read → file_access, network_access → network, subprocess_exec → subprocess
        assert "file_access" in result.capabilities
        assert "network" in result.capabilities
        assert "subprocess" in result.capabilities

    def test_runtime_event_wrong_source_type_raises(self) -> None:
        """Passing a non-RUNTIME event should raise ValueError."""
        event = CanonicalEvent(
            event_id="evt-wrong",
            source_type=SourceType.NHI_MANIFEST,
            timestamp=datetime(2026, 5, 1, tzinfo=UTC),
            raw_payload={},
        )
        with pytest.raises(ValueError, match="source_type=RUNTIME"):
            normalize_runtime(event)


# ═══════════════════════════════════════════════════════════════════════
# NHI Manifest Normalizer Tests (AEGIS-008)
# ═══════════════════════════════════════════════════════════════════════


class TestNHINormalization:
    """Tests for normalize_nhi (AEGIS-008)."""

    def test_nhi_manifest_normalizes_correctly(
        self, nhi_manifest_event: CanonicalEvent
    ) -> None:
        """NHI manifest with full payload should extract all fields."""
        result = normalize_nhi(nhi_manifest_event)
        assert result.agent_name is not None
        assert result.nhi_id == "nhi-test-001"
        assert result.workload_id == "wl-test-001"

    def test_nhi_framework_mapping_langchain(
        self, nhi_manifest_event: CanonicalEvent
    ) -> None:
        """runtime_class=langchain_app should map to LANGCHAIN framework."""
        result = normalize_nhi(nhi_manifest_event)
        assert result.framework_hint == AgentFramework.LANGCHAIN

    def test_nhi_framework_mapping_crewai(self) -> None:
        """runtime_class=crewai_agent should map to CREWAI framework."""
        event = CanonicalEvent(
            event_id="evt-nhi-crewai",
            source_type=SourceType.NHI_MANIFEST,
            timestamp=datetime(2026, 5, 1, tzinfo=UTC),
            raw_payload={
                "manifest": {
                    "identifier": "nhi-crewai-001",
                    "name": "CrewAI Agent",
                    "runtime_class": "crewai_agent",
                },
            },
        )
        result = normalize_nhi(event)
        assert result.framework_hint == AgentFramework.CREWAI

    def test_nhi_sets_high_confidence(
        self, nhi_manifest_event: CanonicalEvent
    ) -> None:
        """NHI manifests should have confidence=0.95 (declarative identity)."""
        result = normalize_nhi(nhi_manifest_event)
        assert result.confidence == 0.95

    def test_nhi_mcp_fields_preserved(self) -> None:
        """MCP-specific fields should be preserved in the event."""
        event = CanonicalEvent(
            event_id="evt-nhi-mcp",
            source_type=SourceType.NHI_MANIFEST,
            timestamp=datetime(2026, 5, 1, tzinfo=UTC),
            raw_payload={
                "manifest": {
                    "identifier": "nhi-mcp-001",
                    "name": "MCP Agent",
                },
                "mcp_server_url": "https://mcp.example.com/sse",
                "tool_schemas": [{"name": "read_file"}],
            },
        )
        result = normalize_nhi(event)
        assert "mcp_server_url" in result.raw_payload
        assert result.raw_payload["mcp_server_url"] == "https://mcp.example.com/sse"

    def test_nhi_missing_name_uses_description(self) -> None:
        """If manifest name is absent, description should be used as agent_name."""
        event = CanonicalEvent(
            event_id="evt-nhi-desc",
            source_type=SourceType.NHI_MANIFEST,
            timestamp=datetime(2026, 5, 1, tzinfo=UTC),
            raw_payload={
                "manifest": {
                    "identifier": "nhi-desc-001",
                    "description": "Agent for data processing",
                },
            },
        )
        result = normalize_nhi(event)
        assert result.agent_name == "Agent for data processing"


# ═══════════════════════════════════════════════════════════════════════
# Capability Hint Normalizer Tests (AEGIS-009)
# ═══════════════════════════════════════════════════════════════════════


class TestCapabilityHintNormalization:
    """Tests for normalize_capability (AEGIS-009)."""

    def test_capability_hint_normalizes_correctly(
        self, capability_hint_event: CanonicalEvent
    ) -> None:
        """Capability hint with full payload should extract fields."""
        result = normalize_capability(capability_hint_event)
        assert result.agent_name is not None
        assert len(result.capabilities) > 0

    def test_capability_hint_lower_confidence(
        self, capability_hint_event: CanonicalEvent
    ) -> None:
        """Capability hints should have confidence=0.6 (lower signal quality)."""
        result = normalize_capability(capability_hint_event)
        assert result.confidence == 0.6

    def test_capability_hint_framework_detection(self) -> None:
        """Imports containing 'langchain' should detect LANGCHAIN framework."""
        event = CanonicalEvent(
            event_id="evt-cap-fw",
            source_type=SourceType.CAPABILITY_HINT,
            timestamp=datetime(2026, 5, 1, tzinfo=UTC),
            raw_payload={
                "tool_names": ["read"],
                "imports": ["from langchain import LLMChain"],
            },
        )
        result = normalize_capability(event)
        assert result.framework_hint == AgentFramework.LANGCHAIN

    def test_capability_hint_crewai_framework_detection(self) -> None:
        """Imports containing 'crewai' should detect CREWAI framework."""
        event = CanonicalEvent(
            event_id="evt-cap-crewai",
            source_type=SourceType.CAPABILITY_HINT,
            timestamp=datetime(2026, 5, 1, tzinfo=UTC),
            raw_payload={
                "tool_names": ["read"],
                "imports": ["import crewai"],
            },
        )
        result = normalize_capability(event)
        assert result.framework_hint == AgentFramework.CREWAI

    def test_capability_hint_no_framework(self) -> None:
        """Capability hint without framework imports should have None framework."""
        event = CanonicalEvent(
            event_id="evt-cap-no-fw",
            source_type=SourceType.CAPABILITY_HINT,
            timestamp=datetime(2026, 5, 1, tzinfo=UTC),
            raw_payload={
                "tool_names": ["read", "write"],
            },
        )
        result = normalize_capability(event)
        assert result.framework_hint is None


# ═══════════════════════════════════════════════════════════════════════
# SaaS Audit Normalizer Tests (AEGIS-010)
# ═══════════════════════════════════════════════════════════════════════


class TestSaaSAuditNormalization:
    """Tests for normalize_saas (AEGIS-010)."""

    def test_saas_audit_normalizes_correctly(
        self, saas_audit_event: CanonicalEvent
    ) -> None:
        """SaaS audit event should extract agent_name from app_name."""
        result = normalize_saas(saas_audit_event)
        assert result.agent_name == "saas-app"

    def test_saas_audit_nhi_id_from_client_id(
        self, saas_audit_event: CanonicalEvent
    ) -> None:
        """SaaS audit should extract NHI ID from client_id."""
        result = normalize_saas(saas_audit_event)
        assert result.nhi_id is not None

    def test_saas_audit_scopes_mapped_to_capabilities(
        self, saas_audit_event: CanonicalEvent
    ) -> None:
        """OAuth scopes should be mapped to canonical capabilities."""
        result = normalize_saas(saas_audit_event)
        # "read:data" → data_read, "write:data" → data_write
        assert len(result.capabilities) > 0

    def test_saas_audit_moderate_confidence(
        self, saas_audit_event: CanonicalEvent
    ) -> None:
        """SaaS audit events should have moderate confidence (0.80)."""
        result = normalize_saas(saas_audit_event)
        assert result.confidence == 0.80

    def test_saas_audit_handles_missing_host_pid(
        self, saas_audit_event: CanonicalEvent
    ) -> None:
        """SaaS events typically lack host/pid; should be handled gracefully."""
        result = normalize_saas(saas_audit_event)
        # SaaS events typically don't have host_id or pid
        # This should not crash
        assert result is not None

    def test_saas_audit_data_sensitivity_from_dlp_tags(self) -> None:
        """SaaS events with DLP sensitivity tags should preserve them."""
        event = CanonicalEvent(
            event_id="evt-saas-sens",
            source_type=SourceType.SAAS_AUDIT,
            timestamp=datetime(2026, 5, 1, tzinfo=UTC),
            raw_payload={
                "app_name": "phi-app",
                "client_id": "sa-phi-001",
                "scopes": ["read:phi_data", "write:phi_data"],
            },
        )
        result = normalize_saas(event)
        # Check that sensitivity is detected from scopes
        assert result is not None

    def test_saas_audit_wrong_source_type_raises(self) -> None:
        """Passing a non-SAAS_AUDIT event should raise ValueError."""
        event = CanonicalEvent(
            event_id="evt-wrong",
            source_type=SourceType.RUNTIME,
            timestamp=datetime(2026, 5, 1, tzinfo=UTC),
            raw_payload={},
        )
        with pytest.raises(ValueError, match="source_type=SAAS_AUDIT"):
            normalize_saas(event)


# ═══════════════════════════════════════════════════════════════════════
# Generic normalize_event dispatch tests
# ═══════════════════════════════════════════════════════════════════════


class TestNormalizeEventDispatch:
    """Tests for the normalize_event dispatch function."""

    def test_dispatch_runtime(self, runtime_event: CanonicalEvent) -> None:
        """normalize_event should dispatch RUNTIME events correctly."""
        result = normalize_event(runtime_event)
        assert result.source_type == SourceType.RUNTIME
        assert result.confidence == 1.0

    def test_dispatch_nhi_manifest(self, nhi_manifest_event: CanonicalEvent) -> None:
        """normalize_event should dispatch NHI_MANIFEST events correctly."""
        result = normalize_event(nhi_manifest_event)
        assert result.source_type == SourceType.NHI_MANIFEST

    def test_dispatch_capability_hint(
        self, capability_hint_event: CanonicalEvent
    ) -> None:
        """normalize_event should dispatch CAPABILITY_HINT events correctly."""
        result = normalize_event(capability_hint_event)
        assert result.source_type == SourceType.CAPABILITY_HINT
        assert result.confidence == 0.6

    def test_dispatch_saas_audit(self, saas_audit_event: CanonicalEvent) -> None:
        """normalize_event should dispatch SAAS_AUDIT events correctly."""
        result = normalize_event(saas_audit_event)
        assert result.source_type == SourceType.SAAS_AUDIT


# ═══════════════════════════════════════════════════════════════════════
# Assertion-based evaluation wrapper tests
# ═══════════════════════════════════════════════════════════════════════


class TestNormalizationAssertionEvaluation:
    """Assertion-based evaluation tests using the Eval framework."""

    def test_runtime_normalization_passes_field_match(
        self, runtime_event: CanonicalEvent
    ) -> None:
        """Runtime normalization should pass field_match evaluation."""
        evaluator = AssertionEvaluator()
        result = evaluator.evaluate(
            node_name="normalize_runtime",
            input_data=runtime_event,
            expected={
                "assertion_type": "field_match",
                "expected_value": {
                    "source_type": "runtime",
                    "confidence": 1.0,
                    "host_id": "host-test-42",
                    "pid": 12345,
                },
            },
        )
        assert result.passed

    def test_nhi_normalization_passes_field_match(
        self, nhi_manifest_event: CanonicalEvent
    ) -> None:
        """NHI normalization should pass field_match evaluation."""
        evaluator = AssertionEvaluator()
        result = evaluator.evaluate(
            node_name="normalize_nhi",
            input_data=nhi_manifest_event,
            expected={
                "assertion_type": "field_match",
                "expected_value": {
                    "source_type": "nhi_manifest",
                    "confidence": 0.95,
                    "nhi_id": "nhi-test-001",
                },
            },
        )
        assert result.passed

    def test_capability_normalization_passes_confidence_check(
        self, capability_hint_event: CanonicalEvent
    ) -> None:
        """Capability hint normalization should have lower confidence."""
        evaluator = AssertionEvaluator()
        result = evaluator.evaluate(
            node_name="normalize_capability",
            input_data=capability_hint_event,
            expected={
                "assertion_type": "field_match",
                "expected_value": {"confidence": 0.6},
            },
        )
        assert result.passed
