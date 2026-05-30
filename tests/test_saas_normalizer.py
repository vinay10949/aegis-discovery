"""Tests for AEGIS-010: SAAS_AUDIT Normalizer.

AEGIS-010: SAAS_AUDIT normalizer.
  - SaaS audit events normalize correctly with all fields present
  - agent_name from audit_metadata, app_name, or client_name
  - nhi_id from OAuth client_id or service_account_id
  - capabilities from OAuth scopes and permissions
  - Data sensitivity inferred from scope analysis
  - Integration patterns detected (API key, webhooks, token type)
  - Confidence is 0.80 (moderate — audit-based signal)
  - normalize_saas rejects non-SAAS_AUDIT source types
  - normalize_event dispatches SAAS_AUDIT to normalize_saas
  - Missing fields handled gracefully with warnings
  - Edge cases: empty payloads, null fields, invalid structures
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime

import pytest

from aegis_discovery.pipeline.normalization import (
    _detect_saas_integration_patterns,
    _extract_saas_agent_name,
    _extract_saas_capabilities,
    _extract_saas_data_sensitivity,
    _extract_saas_nhi_id,
    normalize_event,
    normalize_saas,
)
from aegis_discovery.core.schemas import (
    AgentFramework,
    CanonicalEvent,
    SourceType,
)


# ── Fixtures & Helpers ────────────────────────────────────────────────


def _make_saas_event(
    event_id: str = "evt-saas-001",
    raw_payload: dict | None = None,
    timestamp: datetime | None = None,
    agent_name: str | None = None,
    nhi_id: str | None = None,
    workload_id: str | None = None,
    capabilities: list[str] | None = None,
    framework_hint: AgentFramework | None = None,
    data_sensitivity: list[str] | None = None,
    confidence: float = 1.0,
) -> CanonicalEvent:
    """Create a CanonicalEvent with source_type=SAAS_AUDIT for testing."""
    return CanonicalEvent(
        event_id=event_id,
        source_type=SourceType.SAAS_AUDIT,
        timestamp=timestamp or datetime(2026, 5, 1, 12, 0, tzinfo=UTC),
        raw_payload=raw_payload or {},
        agent_name=agent_name,
        nhi_id=nhi_id,
        host_id=None,
        pid=None,
        workload_id=workload_id,
        capabilities=capabilities or [],
        framework_hint=framework_hint,
        data_sensitivity=data_sensitivity or [],
        confidence=confidence,
    )


def _full_saas_payload() -> dict:
    """Return a fully-populated SaaS audit raw_payload."""
    return {
        "audit_metadata": {
            "agent_name": "my-saas-agent",
            "service_account_id": "svc-acct-001",
            "scopes": ["read:data", "write:data", "admin:phi_records"],
        },
        "app_name": "saas-integration-app",
        "client_id": "oauth-client-001",
        "scopes": ["read:data", "write:data", "admin:users"],
        "permissions": ["send:notifications"],
        "api_endpoints": ["/api/v1/data", "/api/v1/reports"],
        "token_type": "bearer",
        "integration_type": "oauth2",
        "api_key_id": "ak-12345",
        "webhook_urls": ["https://example.com/webhook"],
        "data_sensitivity": ["phi", "pii"],
    }


# ── Helper Function Unit Tests ────────────────────────────────────────


class TestExtractSaasAgentName:
    """Tests for _extract_saas_agent_name helper."""

    def test_from_audit_metadata_agent_name(self) -> None:
        """agent_name from audit_metadata.agent_name."""
        payload = {"audit_metadata": {"agent_name": "saas-agent"}}
        assert _extract_saas_agent_name(payload) == "saas-agent"

    def test_from_audit_metadata_name(self) -> None:
        """agent_name from audit_metadata.name when agent_name is absent."""
        payload = {"audit_metadata": {"name": "meta-name"}}
        assert _extract_saas_agent_name(payload) == "meta-name"

    def test_from_app_name(self) -> None:
        """agent_name from top-level app_name."""
        payload = {"app_name": "my-app"}
        assert _extract_saas_agent_name(payload) == "my-app"

    def test_from_client_name(self) -> None:
        """agent_name from client_name when no app_name."""
        payload = {"client_name": "client-app"}
        assert _extract_saas_agent_name(payload) == "client-app"

    def test_from_service_name(self) -> None:
        """agent_name from service_name when no app_name or client_name."""
        payload = {"service_name": "svc-agent"}
        assert _extract_saas_agent_name(payload) == "svc-agent"

    def test_from_name_last_resort(self) -> None:
        """agent_name from top-level name as last resort."""
        payload = {"name": "last-resort-name"}
        assert _extract_saas_agent_name(payload) == "last-resort-name"

    def test_audit_metadata_takes_precedence(self) -> None:
        """audit_metadata.agent_name takes precedence over app_name."""
        payload = {
            "audit_metadata": {"agent_name": "priority-name"},
            "app_name": "fallback-app",
        }
        assert _extract_saas_agent_name(payload) == "priority-name"

    def test_app_name_before_client_name(self) -> None:
        """app_name takes precedence over client_name."""
        payload = {"app_name": "app-priority", "client_name": "client-secondary"}
        assert _extract_saas_agent_name(payload) == "app-priority"

    def test_non_dict_audit_metadata(self) -> None:
        """Non-dict audit_metadata falls back to top-level."""
        payload = {"audit_metadata": "bad", "app_name": "fallback"}
        assert _extract_saas_agent_name(payload) == "fallback"

    def test_all_missing_returns_none(self) -> None:
        """No name anywhere returns None."""
        assert _extract_saas_agent_name({}) is None

    def test_blank_values_skipped(self) -> None:
        """Blank values are skipped, falls back."""
        payload = {"app_name": "   ", "client_name": "valid-name"}
        assert _extract_saas_agent_name(payload) == "valid-name"


class TestExtractSaasNhiId:
    """Tests for _extract_saas_nhi_id helper."""

    def test_from_audit_metadata_service_account_id(self) -> None:
        """nhi_id from audit_metadata.service_account_id."""
        payload = {"audit_metadata": {"service_account_id": "svc-001"}}
        assert _extract_saas_nhi_id(payload) == "svc-001"

    def test_from_audit_metadata_client_id(self) -> None:
        """nhi_id from audit_metadata.client_id."""
        payload = {"audit_metadata": {"client_id": "meta-client-001"}}
        assert _extract_saas_nhi_id(payload) == "meta-client-001"

    def test_from_client_id_top_level(self) -> None:
        """nhi_id from top-level client_id."""
        payload = {"client_id": "oauth-client-001"}
        assert _extract_saas_nhi_id(payload) == "oauth-client-001"

    def test_from_service_account_id_top_level(self) -> None:
        """nhi_id from top-level service_account_id."""
        payload = {"service_account_id": "svc-top-001"}
        assert _extract_saas_nhi_id(payload) == "svc-top-001"

    def test_from_app_id(self) -> None:
        """nhi_id from app_id."""
        payload = {"app_id": "app-001"}
        assert _extract_saas_nhi_id(payload) == "app-001"

    def test_from_oauth_client_id(self) -> None:
        """nhi_id from oauth_client_id."""
        payload = {"oauth_client_id": "oauth-001"}
        assert _extract_saas_nhi_id(payload) == "oauth-001"

    def test_audit_metadata_takes_precedence(self) -> None:
        """audit_metadata.service_account_id takes precedence over client_id."""
        payload = {
            "audit_metadata": {"service_account_id": "priority"},
            "client_id": "secondary",
        }
        assert _extract_saas_nhi_id(payload) == "priority"

    def test_all_missing_returns_none(self) -> None:
        """No identifier anywhere returns None."""
        assert _extract_saas_nhi_id({}) is None

    def test_blank_values_skipped(self) -> None:
        """Blank identifier values are skipped."""
        payload = {"client_id": "   ", "app_id": "valid-app"}
        assert _extract_saas_nhi_id(payload) == "valid-app"


class TestExtractSaasCapabilities:
    """Tests for _extract_saas_capabilities helper."""

    def test_from_scopes(self) -> None:
        """Capabilities from OAuth scopes with prefix mapping."""
        payload = {"scopes": ["read:data", "write:data", "admin:users"]}
        caps = _extract_saas_capabilities(payload)
        assert "data_read" in caps
        assert "data_write" in caps
        assert "admin" in caps

    def test_from_permissions(self) -> None:
        """Capabilities from permissions list."""
        payload = {"permissions": ["send:emails"]}
        caps = _extract_saas_capabilities(payload)
        assert "network" in caps  # "send" maps to "network"

    def test_from_direct_capabilities(self) -> None:
        """Direct capabilities list passes through as-is."""
        payload = {"capabilities": ["custom_cap"]}
        caps = _extract_saas_capabilities(payload)
        assert "custom_cap" in caps

    def test_from_api_endpoints(self) -> None:
        """API endpoints are preserved as capabilities."""
        payload = {"api_endpoints": ["/api/v1/data"]}
        caps = _extract_saas_capabilities(payload)
        assert "/api/v1/data" in caps

    def test_from_audit_metadata_scopes(self) -> None:
        """Capabilities from audit_metadata.scopes."""
        payload = {"audit_metadata": {"scopes": ["read:phi_data"]}}
        caps = _extract_saas_capabilities(payload)
        assert "data_read" in caps

    def test_deduplication(self) -> None:
        """Duplicate capabilities across sources are deduplicated."""
        payload = {
            "scopes": ["read:data"],
            "permissions": ["read:data"],
        }
        caps = _extract_saas_capabilities(payload)
        assert caps.count("data_read") == 1

    def test_empty_payload(self) -> None:
        """No scopes or capabilities returns empty list."""
        assert _extract_saas_capabilities({}) == []

    def test_scope_without_colon(self) -> None:
        """Scopes without colon are preserved as-is if not mapped."""
        payload = {"scopes": ["full_access"]}
        caps = _extract_saas_capabilities(payload)
        assert "full_access" in caps

    def test_scope_with_dot_separator(self) -> None:
        """Scopes with dot separator use prefix before dot."""
        payload = {"scopes": ["read.data"]}
        caps = _extract_saas_capabilities(payload)
        assert "data_read" in caps

    def test_non_list_scopes(self) -> None:
        """Non-list scopes is handled gracefully."""
        payload = {"scopes": "not-a-list"}
        assert _extract_saas_capabilities(payload) == []


class TestExtractSaasDataSensitivity:
    """Tests for _extract_saas_data_sensitivity helper."""

    def test_from_direct_sensitivity(self) -> None:
        """Direct data_sensitivity list."""
        payload = {"data_sensitivity": ["phi", "pii"]}
        sensitivity = _extract_saas_data_sensitivity(payload)
        assert "phi" in sensitivity
        assert "pii" in sensitivity

    def test_from_scope_analysis_phi(self) -> None:
        """PHI inferred from scope containing 'phi'."""
        payload = {"scopes": ["read:phi_records"]}
        sensitivity = _extract_saas_data_sensitivity(payload)
        assert "phi" in sensitivity

    def test_from_scope_analysis_pii(self) -> None:
        """PII inferred from scope containing 'email'."""
        payload = {"scopes": ["read:email_addresses"]}
        sensitivity = _extract_saas_data_sensitivity(payload)
        assert "pii" in sensitivity

    def test_from_scope_analysis_hipaa(self) -> None:
        """PHI inferred from scope containing 'hipaa'."""
        payload = {"permissions": ["hipaa:compliant"]}
        sensitivity = _extract_saas_data_sensitivity(payload)
        assert "phi" in sensitivity

    def test_from_scope_analysis_pci(self) -> None:
        """PCI inferred from scope containing 'pci'."""
        payload = {"scopes": ["read:pci_data"]}
        sensitivity = _extract_saas_data_sensitivity(payload)
        assert "pci" in sensitivity

    def test_deduplication(self) -> None:
        """Duplicate sensitivity tags are deduplicated."""
        payload = {"data_sensitivity": ["phi"], "scopes": ["read:phi_data"]}
        sensitivity = _extract_saas_data_sensitivity(payload)
        assert sensitivity.count("phi") == 1

    def test_empty_payload(self) -> None:
        """No sensitivity data returns empty list."""
        assert _extract_saas_data_sensitivity({}) == []

    def test_no_matching_patterns(self) -> None:
        """Scopes without sensitivity patterns return empty list."""
        payload = {"scopes": ["read:public_data"]}
        sensitivity = _extract_saas_data_sensitivity(payload)
        assert sensitivity == []


class TestDetectSaasIntegrationPatterns:
    """Tests for _detect_saas_integration_patterns helper."""

    def test_api_key_detected(self) -> None:
        """API key presence is detected."""
        payload = {"api_key": "sk-xxx"}
        patterns = _detect_saas_integration_patterns(payload)
        assert patterns.get("api_key_present") is True

    def test_api_key_id_detected(self) -> None:
        """API key ID presence is detected."""
        payload = {"api_key_id": "ak-123"}
        patterns = _detect_saas_integration_patterns(payload)
        assert patterns.get("api_key_present") is True

    def test_webhook_urls_detected(self) -> None:
        """Webhook URLs are detected."""
        payload = {"webhook_urls": ["https://example.com/hook"]}
        patterns = _detect_saas_integration_patterns(payload)
        assert patterns.get("webhook_urls") == ["https://example.com/hook"]

    def test_token_type_detected(self) -> None:
        """Token type is detected."""
        payload = {"token_type": "bearer"}
        patterns = _detect_saas_integration_patterns(payload)
        assert patterns.get("token_type") == "bearer"

    def test_integration_type_detected(self) -> None:
        """Integration type is detected."""
        payload = {"integration_type": "oauth2"}
        patterns = _detect_saas_integration_patterns(payload)
        assert patterns.get("integration_type") == "oauth2"

    def test_empty_payload(self) -> None:
        """No patterns detected from empty payload."""
        patterns = _detect_saas_integration_patterns({})
        assert patterns == {}

    def test_audit_metadata_api_key(self) -> None:
        """API key in audit_metadata is detected."""
        payload = {"audit_metadata": {"api_key": "sk-xxx"}}
        patterns = _detect_saas_integration_patterns(payload)
        assert patterns.get("api_key_present") is True

    def test_empty_webhook_list(self) -> None:
        """Empty webhook_urls list is not detected."""
        payload = {"webhook_urls": []}
        patterns = _detect_saas_integration_patterns(payload)
        assert "webhook_urls" not in patterns


# ── normalize_saas Integration Tests ──────────────────────────────────


class TestNormalizeSaasFullPayload:
    """normalize_saas with fully populated payload."""

    def test_all_fields_extracted(self) -> None:
        """All normalized fields are extracted from a full payload."""
        event = _make_saas_event(raw_payload=_full_saas_payload())
        result = normalize_saas(event)

        assert result.agent_name == "my-saas-agent"
        assert result.nhi_id == "svc-acct-001"
        assert "data_read" in result.capabilities
        assert "data_write" in result.capabilities
        assert "admin" in result.capabilities
        assert result.confidence == 0.80

    def test_output_is_valid_canonical_event(self) -> None:
        """Output passes CanonicalEvent validation."""
        event = _make_saas_event(raw_payload=_full_saas_payload())
        result = normalize_saas(event)
        dumped = result.model_dump()
        restored = CanonicalEvent(**dumped)
        assert restored == result

    def test_original_fields_preserved(self) -> None:
        """event_id, source_type, timestamp are preserved from input."""
        ts = datetime(2026, 5, 15, 10, 30, tzinfo=UTC)
        event = _make_saas_event(
            event_id="evt-original",
            timestamp=ts,
            raw_payload=_full_saas_payload(),
        )
        result = normalize_saas(event)

        assert result.event_id == "evt-original"
        assert result.source_type == SourceType.SAAS_AUDIT
        assert result.timestamp == ts

    def test_confidence_is_0_80(self) -> None:
        """SaaS audit events have confidence 0.80 (moderate signal)."""
        event = _make_saas_event(raw_payload=_full_saas_payload())
        result = normalize_saas(event)
        assert result.confidence == 0.80

    def test_data_sensitivity_inferred(self) -> None:
        """Data sensitivity is inferred from scope analysis."""
        event = _make_saas_event(raw_payload=_full_saas_payload())
        result = normalize_saas(event)
        assert "phi" in result.data_sensitivity
        assert "pii" in result.data_sensitivity

    def test_integration_patterns_in_payload(self) -> None:
        """Integration patterns are preserved in enriched raw_payload."""
        event = _make_saas_event(raw_payload=_full_saas_payload())
        result = normalize_saas(event)
        assert result.raw_payload.get("saas_api_key_present") is True
        assert result.raw_payload.get("saas_token_type") == "bearer"
        assert result.raw_payload.get("saas_integration_type") == "oauth2"


class TestNormalizeSaasMissingFields:
    """normalize_saas with partially missing payload fields."""

    def test_missing_agent_name(self) -> None:
        """Missing name fields results in agent_name=None."""
        event = _make_saas_event(
            raw_payload={"client_id": "oauth-001", "scopes": ["read:data"]}
        )
        result = normalize_saas(event)
        assert result.agent_name is None

    def test_missing_nhi_id(self) -> None:
        """Missing identifier fields results in nhi_id=None."""
        event = _make_saas_event(
            raw_payload={"app_name": "my-app", "scopes": ["read:data"]}
        )
        result = normalize_saas(event)
        assert result.nhi_id is None

    def test_missing_capabilities(self) -> None:
        """Missing scopes and permissions results in empty capabilities."""
        event = _make_saas_event(
            raw_payload={"app_name": "my-app", "client_id": "oauth-001"}
        )
        result = normalize_saas(event)
        assert result.capabilities == []

    def test_empty_payload(self) -> None:
        """Completely empty payload — all normalized fields are None/empty."""
        event = _make_saas_event(raw_payload={})
        result = normalize_saas(event)

        assert result.agent_name is None
        assert result.nhi_id is None
        assert result.capabilities == []
        assert result.confidence == 0.80

    def test_output_still_valid_with_missing_fields(self) -> None:
        """Output passes CanonicalEvent validation even with all None fields."""
        event = _make_saas_event(raw_payload={})
        result = normalize_saas(event)
        dumped = result.model_dump()
        restored = CanonicalEvent(**dumped)
        assert restored == result


class TestNormalizeSaasLogging:
    """Verify that warnings are logged for missing fields."""

    def test_warning_for_missing_agent_name(self, caplog: pytest.LogCaptureFixture) -> None:
        """Warning logged when agent_name is missing."""
        event = _make_saas_event(raw_payload={})
        with caplog.at_level(logging.WARNING, logger="aegis_discovery.normalization"):
            normalize_saas(event)
        assert any("missing agent_name" in msg for msg in caplog.messages)

    def test_warning_for_missing_nhi_id(self, caplog: pytest.LogCaptureFixture) -> None:
        """Warning logged when nhi_id is missing."""
        event = _make_saas_event(raw_payload={})
        with caplog.at_level(logging.WARNING, logger="aegis_discovery.normalization"):
            normalize_saas(event)
        assert any("missing nhi_id" in msg for msg in caplog.messages)


class TestNormalizeSaasWrongSourceType:
    """normalize_saas rejects non-SAAS_AUDIT events."""

    @pytest.mark.parametrize(
        "source_type",
        [
            SourceType.RUNTIME,
            SourceType.NHI_MANIFEST,
            SourceType.CAPABILITY_HINT,
        ],
    )
    def test_rejects_non_saas_audit(self, source_type: SourceType) -> None:
        """Raises ValueError for non-SAAS_AUDIT source types."""
        event = CanonicalEvent(
            event_id="evt-wrong",
            source_type=source_type,
            timestamp=datetime(2026, 5, 1, tzinfo=UTC),
            raw_payload={},
        )
        with pytest.raises(ValueError, match="expects source_type=SAAS_AUDIT"):
            normalize_saas(event)


class TestNormalizeEventSaasDispatch:
    """normalize_event dispatches SAAS_AUDIT events correctly."""

    def test_dispatches_saas_audit_to_normalize_saas(self) -> None:
        """SAAS_AUDIT events are processed by normalize_saas (AEGIS-010)."""
        event = CanonicalEvent(
            event_id="evt-saas",
            source_type=SourceType.SAAS_AUDIT,
            timestamp=datetime(2026, 5, 1, tzinfo=UTC),
            raw_payload={"app_name": "audit-app", "client_id": "oauth-001"},
        )
        result = normalize_event(event)
        assert result.agent_name == "audit-app"
        assert result.nhi_id == "oauth-001"
        assert result.confidence == 0.80
        assert result.source_type == SourceType.SAAS_AUDIT


class TestNormalizeSaasEdgeCases:
    """Edge-case tests for AEGIS-010 acceptance criteria."""

    def test_null_fields_in_payload(self) -> None:
        """Null values in payload fields are handled gracefully."""
        payload = {
            "audit_metadata": None,
            "app_name": None,
            "client_id": None,
            "scopes": None,
            "permissions": None,
        }
        event = _make_saas_event(raw_payload=payload)
        result = normalize_saas(event)

        assert result.agent_name is None
        assert result.nhi_id is None
        assert result.capabilities == []

    def test_wrong_type_fields_in_payload(self) -> None:
        """Wrong types are handled gracefully."""
        payload = {
            "audit_metadata": 42,
            "scopes": "not-a-list",
            "permissions": [1, 2, 3],
        }
        event = _make_saas_event(raw_payload=payload)
        result = normalize_saas(event)

        # Should not crash
        assert result.source_type == SourceType.SAAS_AUDIT

    def test_data_sensitivity_merged_with_event_level(self) -> None:
        """Scope-inferred sensitivity is merged with event-level sensitivity."""
        event = _make_saas_event(
            raw_payload={"scopes": ["read:phi_data"]},
            data_sensitivity=["existing_tag"],
        )
        result = normalize_saas(event)
        assert "existing_tag" in result.data_sensitivity
        assert "phi" in result.data_sensitivity

    def test_framework_hint_preserved(self) -> None:
        """Pre-existing framework_hint is preserved."""
        event = _make_saas_event(
            raw_payload=_full_saas_payload(),
            framework_hint=AgentFramework.LANGCHAIN,
        )
        result = normalize_saas(event)
        assert result.framework_hint == AgentFramework.LANGCHAIN

    def test_deterministic_output(self) -> None:
        """Same input always produces the same normalized output."""
        payload = _full_saas_payload()
        event1 = _make_saas_event(event_id="evt-det", raw_payload=payload)
        event2 = _make_saas_event(event_id="evt-det", raw_payload=payload)

        result1 = normalize_saas(event1)
        result2 = normalize_saas(event2)

        assert result1 == result2

    def test_scope_with_multiple_colons(self) -> None:
        """Scopes with multiple colons use first segment as prefix."""
        payload = {"scopes": ["read:data:phi"]}
        event = _make_saas_event(raw_payload=payload)
        result = normalize_saas(event)
        assert "data_read" in result.capabilities

    def test_mixed_scope_and_direct_capabilities(self) -> None:
        """Both scope-mapped and direct capabilities are present."""
        payload = {
            "capabilities": ["custom_capability"],
            "scopes": ["admin:system"],
        }
        event = _make_saas_event(raw_payload=payload)
        result = normalize_saas(event)
        assert "custom_capability" in result.capabilities
        assert "admin" in result.capabilities
