"""Tests for AEGIS-007, AEGIS-008, AEGIS-009: Normalizers.

AEGIS-007: RuntimeEvent normalizer.
  - Runtime events normalize correctly with all fields present
  - Missing optional fields are set to None gracefully
  - Warnings are logged for missing required fields
  - Output passes CanonicalEvent validation
  - agent_name extraction from process.args and process.executable
  - nhi_id extraction from environment variables
  - host_id and pid extraction from runtime metadata
  - workload_id extraction from container/pod labels
  - capabilities extraction from detected tool calls
  - Edge cases: empty payloads, null fields, invalid structures
  - normalize_runtime rejects non-RUNTIME source types
  - normalize_event dispatches correctly based on source_type

AEGIS-008: NHI_MANIFEST normalizer.
  - NHI manifests normalize correctly with all fields present
  - agent_name from manifest.name or manifest.description
  - nhi_id from manifest.identifier or manifest_id
  - capabilities from manifest.capabilities and permissions
  - workload_id from deployment context
  - runtime_class mapped to AgentFramework
  - MCP-specific fields preserved (mcp_server_url, tool_schemas)
  - Confidence is 0.95 (declarative identity)
  - Missing fields handled gracefully with warnings

AEGIS-009: CAPABILITY_HINT normalizer.
  - Capability hints normalize correctly with all fields present
  - agent_name from scan_metadata
  - capabilities from tool_names, permissions, api_endpoints
  - Framework detection from import analysis
  - source_repo extracted from scan context
  - Confidence is 0.6 (lower than other sources)
  - Missing fields handled gracefully with warnings
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import ClassVar

import pytest
from pydantic import ValidationError

from aegis_discovery.pipeline.normalization import (
    _detect_framework_from_imports,
    _extract_agent_name,
    _extract_capabilities,
    _extract_capability_agent_name,
    _extract_hint_capabilities,
    _extract_host_and_pid,
    _extract_mcp_fields,
    _extract_nhi_agent_name,
    _extract_nhi_capabilities,
    _extract_nhi_id_from_manifest,
    _extract_nhi_workload_id,
    _extract_nhi_id,
    _extract_workload_id,
    _map_runtime_class_to_framework,
    normalize_capability,
    normalize_event,
    normalize_nhi,
    normalize_runtime,
)
from aegis_discovery.core.schemas import (
    AgentFramework,
    CanonicalEvent,
    SourceType,
)


# ── Fixtures & Helpers ────────────────────────────────────────────────


def _make_runtime_event(
    event_id: str = "evt-rt-001",
    raw_payload: dict | None = None,
    timestamp: datetime | None = None,
    agent_name: str | None = None,
    nhi_id: str | None = None,
    host_id: str | None = None,
    pid: int | None = None,
    workload_id: str | None = None,
    capabilities: list[str] | None = None,
    data_sensitivity: list[str] | None = None,
    confidence: float = 1.0,
) -> CanonicalEvent:
    """Create a CanonicalEvent with source_type=RUNTIME for testing."""
    return CanonicalEvent(
        event_id=event_id,
        source_type=SourceType.RUNTIME,
        timestamp=timestamp or datetime(2026, 5, 1, 12, 0, tzinfo=UTC),
        raw_payload=raw_payload or {},
        agent_name=agent_name,
        nhi_id=nhi_id,
        host_id=host_id,
        pid=pid,
        workload_id=workload_id,
        capabilities=capabilities or [],
        data_sensitivity=data_sensitivity or [],
        confidence=confidence,
    )


def _full_runtime_payload() -> dict:
    """Return a fully-populated runtime event raw_payload."""
    return {
        "process": {
            "executable": "/usr/bin/agent_bin",
            "args": ["my-agent", "--verbose"],
        },
        "environment": {
            "NHI_ID": "nhi-runtime-001",
            "AEGIS_NHI_ID": "nhi-runtime-001",
            "HOME": "/home/agent",
        },
        "runtime": {
            "host_id": "host-prod-42",
            "pid": 12345,
        },
        "container": {
            "pod_name": "agent-pod-x",
            "labels": {
                "workload_id": "wl-prod-001",
                "app": "aegis-agent",
            },
        },
        "tool_calls": ["file_read", "network_access", "subprocess_exec"],
    }


# ── Helper Function Unit Tests ────────────────────────────────────────


class TestExtractAgentName:
    """Tests for _extract_agent_name helper."""

    def test_from_process_args(self) -> None:
        """agent_name from first element of process.args."""
        payload = {"process": {"args": ["my-agent", "--flag"]}}
        assert _extract_agent_name(payload) == "my-agent"

    def test_from_process_executable(self) -> None:
        """agent_name from process.executable basename when args empty."""
        payload = {"process": {"executable": "/usr/bin/agent_bin", "args": []}}
        assert _extract_agent_name(payload) == "agent_bin"

    def test_from_process_executable_no_args(self) -> None:
        """agent_name from process.executable when args missing."""
        payload = {"process": {"executable": "/opt/agents/scout"}}
        assert _extract_agent_name(payload) == "scout"

    def test_args_takes_precedence_over_executable(self) -> None:
        """process.args[0] is preferred over process.executable."""
        payload = {
            "process": {
                "args": ["priority-name"],
                "executable": "/usr/bin/other-name",
            }
        }
        assert _extract_agent_name(payload) == "priority-name"

    def test_empty_args_falls_back_to_executable(self) -> None:
        """Empty args list falls back to process.executable."""
        payload = {"process": {"args": [], "executable": "/usr/bin/fallback"}}
        assert _extract_agent_name(payload) == "fallback"

    def test_blank_args_falls_back_to_executable(self) -> None:
        """Blank string in args[0] falls back to process.executable."""
        payload = {
            "process": {
                "args": ["  "],
                "executable": "/usr/bin/blank-fallback",
            }
        }
        assert _extract_agent_name(payload) == "blank-fallback"

    def test_missing_process_returns_none(self) -> None:
        """No process key returns None."""
        assert _extract_agent_name({}) is None

    def test_non_dict_process_returns_none(self) -> None:
        """Non-dict process value returns None."""
        assert _extract_agent_name({"process": "not-a-dict"}) is None

    def test_empty_process_returns_none(self) -> None:
        """Empty process dict returns None."""
        assert _extract_agent_name({"process": {}}) is None


class TestExtractNhiId:
    """Tests for _extract_nhi_id helper."""

    def test_nhi_id_variable(self) -> None:
        """NHI_ID environment variable is extracted."""
        payload = {"environment": {"NHI_ID": "nhi-001"}}
        assert _extract_nhi_id(payload) == "nhi-001"

    def test_aegis_nhi_id_variable(self) -> None:
        """AEGIS_NHI_ID environment variable is extracted."""
        payload = {"environment": {"AEGIS_NHI_ID": "nhi-aegis-001"}}
        assert _extract_nhi_id(payload) == "nhi-aegis-001"

    def test_nhi_id_takes_precedence(self) -> None:
        """NHI_ID takes precedence over AEGIS_NHI_ID."""
        payload = {
            "environment": {
                "NHI_ID": "primary",
                "AEGIS_NHI_ID": "secondary",
            }
        }
        assert _extract_nhi_id(payload) == "primary"

    def test_case_insensitive_nhi_key(self) -> None:
        """Any environment key containing 'nhi' is matched (case-insensitive)."""
        payload = {"environment": {"CUSTOM_NHI_IDENTIFIER": "custom-nhi-val"}}
        assert _extract_nhi_id(payload) == "custom-nhi-val"

    def test_missing_environment_returns_none(self) -> None:
        """No environment key returns None."""
        assert _extract_nhi_id({}) is None

    def test_empty_environment_returns_none(self) -> None:
        """Empty environment dict returns None."""
        assert _extract_nhi_id({"environment": {}}) is None

    def test_non_dict_environment_returns_none(self) -> None:
        """Non-dict environment value returns None."""
        assert _extract_nhi_id({"environment": "not-a-dict"}) is None

    def test_empty_nhi_values_skipped(self) -> None:
        """Empty/blank NHI values are skipped."""
        payload = {"environment": {"NHI_ID": "   "}}
        assert _extract_nhi_id(payload) is None


class TestExtractHostAndPid:
    """Tests for _extract_host_and_pid helper."""

    def test_from_runtime_metadata(self) -> None:
        """host_id and pid from runtime metadata."""
        payload = {"runtime": {"host_id": "host-42", "pid": 1234}}
        host_id, pid = _extract_host_and_pid(payload)
        assert host_id == "host-42"
        assert pid == 1234

    def test_from_top_level(self) -> None:
        """host_id and pid from top-level payload."""
        payload = {"host_id": "host-top", "pid": 5678}
        host_id, pid = _extract_host_and_pid(payload)
        assert host_id == "host-top"
        assert pid == 5678

    def test_runtime_takes_precedence(self) -> None:
        """Runtime metadata takes precedence over top-level."""
        payload = {
            "runtime": {"host_id": "rt-host", "pid": 100},
            "host_id": "top-host",
            "pid": 200,
        }
        host_id, pid = _extract_host_and_pid(payload)
        assert host_id == "rt-host"
        assert pid == 100

    def test_pid_as_string(self) -> None:
        """pid as string is converted to int."""
        payload = {"runtime": {"host_id": "host-str", "pid": "9999"}}
        host_id, pid = _extract_host_and_pid(payload)
        assert host_id == "host-str"
        assert pid == 9999

    def test_missing_host_id(self) -> None:
        """Missing host_id returns None for host_id."""
        payload = {"runtime": {"pid": 1234}}
        host_id, pid = _extract_host_and_pid(payload)
        assert host_id is None
        assert pid == 1234

    def test_missing_pid(self) -> None:
        """Missing pid returns None for pid."""
        payload = {"runtime": {"host_id": "host-1"}}
        host_id, pid = _extract_host_and_pid(payload)
        assert host_id == "host-1"
        assert pid is None

    def test_both_missing(self) -> None:
        """Both missing returns (None, None)."""
        host_id, pid = _extract_host_and_pid({})
        assert host_id is None
        assert pid is None

    def test_non_dict_runtime(self) -> None:
        """Non-dict runtime falls back to top-level."""
        payload = {"runtime": "bad", "host_id": "fallback-host", "pid": 80}
        host_id, pid = _extract_host_and_pid(payload)
        assert host_id == "fallback-host"
        assert pid == 80

    def test_invalid_pid_string(self) -> None:
        """Non-numeric pid string returns None."""
        payload = {"runtime": {"host_id": "host-x", "pid": "not-a-number"}}
        host_id, pid = _extract_host_and_pid(payload)
        assert host_id == "host-x"
        assert pid is None

    def test_blank_host_id(self) -> None:
        """Blank host_id string returns None."""
        payload = {"runtime": {"host_id": "  ", "pid": 100}}
        host_id, pid = _extract_host_and_pid(payload)
        assert host_id is None
        assert pid == 100


class TestExtractWorkloadId:
    """Tests for _extract_workload_id helper."""

    def test_from_container_labels(self) -> None:
        """workload_id from container.labels.workload_id."""
        payload = {
            "container": {
                "labels": {"workload_id": "wl-001"},
            }
        }
        assert _extract_workload_id(payload) == "wl-001"

    def test_from_container_workload_id(self) -> None:
        """workload_id from container.workload_id."""
        payload = {"container": {"workload_id": "wl-direct"}}
        assert _extract_workload_id(payload) == "wl-direct"

    def test_from_container_pod_name(self) -> None:
        """pod_name as fallback when no workload_id."""
        payload = {"container": {"pod_name": "my-agent-pod"}}
        assert _extract_workload_id(payload) == "my-agent-pod"

    def test_from_top_level(self) -> None:
        """Top-level workload_id as last resort."""
        payload = {"workload_id": "wl-top"}
        assert _extract_workload_id(payload) == "wl-top"

    def test_labels_take_precedence(self) -> None:
        """Labels workload_id takes precedence over pod_name."""
        payload = {
            "container": {
                "labels": {"workload_id": "wl-labels"},
                "pod_name": "fallback-pod",
            }
        }
        assert _extract_workload_id(payload) == "wl-labels"

    def test_missing_container_returns_none(self) -> None:
        """No container key returns None."""
        assert _extract_workload_id({}) is None

    def test_non_dict_container(self) -> None:
        """Non-dict container returns None."""
        assert _extract_workload_id({"container": "bad"}) is None

    def test_empty_container(self) -> None:
        """Empty container dict returns None."""
        assert _extract_workload_id({"container": {}}) is None


class TestExtractCapabilities:
    """Tests for _extract_capabilities helper."""

    def test_from_tool_calls(self) -> None:
        """Capabilities from tool_calls with canonical mapping."""
        payload = {
            "tool_calls": ["file_read", "network_access", "subprocess_exec"],
        }
        caps = _extract_capabilities(payload)
        assert set(caps) == {"file_access", "network", "subprocess"}

    def test_from_detected_tools(self) -> None:
        """Capabilities from detected_tools (alternative key)."""
        payload = {"detected_tools": ["file_write", "http_request"]}
        caps = _extract_capabilities(payload)
        assert set(caps) == {"file_access", "network"}

    def test_from_direct_capabilities(self) -> None:
        """Direct capabilities list passes through as-is."""
        payload = {"capabilities": ["custom_cap", "another"]}
        caps = _extract_capabilities(payload)
        assert caps == ["custom_cap", "another"]

    def test_unmapped_tool_preserved(self) -> None:
        """Unknown tool call identifiers are preserved as-is."""
        payload = {"tool_calls": ["unknown_tool"]}
        caps = _extract_capabilities(payload)
        assert caps == ["unknown_tool"]

    def test_deduplication_after_mapping(self) -> None:
        """file_read and file_write both map to file_access (deduplicated)."""
        payload = {"tool_calls": ["file_read", "file_write"]}
        caps = _extract_capabilities(payload)
        assert caps == ["file_access"]

    def test_empty_payload(self) -> None:
        """No tool-related keys returns empty list."""
        assert _extract_capabilities({}) == []

    def test_non_list_tool_calls(self) -> None:
        """Non-list tool_calls is handled gracefully."""
        payload = {"tool_calls": "not-a-list"}
        assert _extract_capabilities(payload) == []

    def test_mixed_sources(self) -> None:
        """Capabilities from both direct list and tool calls."""
        payload = {
            "capabilities": ["custom"],
            "tool_calls": ["file_read"],
        }
        caps = _extract_capabilities(payload)
        assert "custom" in caps
        assert "file_access" in caps

    def test_direct_caps_take_precedence(self) -> None:
        """Direct capabilities are added before mapped ones."""
        payload = {
            "capabilities": ["network"],
            "tool_calls": ["file_read"],
        }
        caps = _extract_capabilities(payload)
        assert caps.index("network") < caps.index("file_access")


# ── normalize_runtime Integration Tests ───────────────────────────────


class TestNormalizeRuntimeFullPayload:
    """normalize_runtime with fully populated payload."""

    def test_all_fields_extracted(self) -> None:
        """All normalized fields are extracted from a full payload."""
        event = _make_runtime_event(raw_payload=_full_runtime_payload())
        result = normalize_runtime(event)

        assert result.agent_name == "my-agent"
        assert result.nhi_id == "nhi-runtime-001"
        assert result.host_id == "host-prod-42"
        assert result.pid == 12345
        assert result.workload_id == "wl-prod-001"
        assert set(result.capabilities) == {"file_access", "network", "subprocess"}

    def test_output_is_valid_canonical_event(self) -> None:
        """Output passes CanonicalEvent validation."""
        event = _make_runtime_event(raw_payload=_full_runtime_payload())
        result = normalize_runtime(event)
        # Should not raise — validates the model is well-formed
        dumped = result.model_dump()
        restored = CanonicalEvent(**dumped)
        assert restored == result

    def test_original_fields_preserved(self) -> None:
        """event_id, source_type, timestamp are preserved from input."""
        ts = datetime(2026, 5, 15, 10, 30, tzinfo=UTC)
        event = _make_runtime_event(
            event_id="evt-original",
            timestamp=ts,
            raw_payload=_full_runtime_payload(),
        )
        result = normalize_runtime(event)

        assert result.event_id == "evt-original"
        assert result.source_type == SourceType.RUNTIME
        assert result.timestamp == ts

    def test_raw_payload_preserved(self) -> None:
        """raw_payload is preserved in the output event."""
        payload = _full_runtime_payload()
        event = _make_runtime_event(raw_payload=payload)
        result = normalize_runtime(event)

        assert result.raw_payload == payload

    def test_confidence_is_1(self) -> None:
        """Runtime events have confidence 1.0 (direct observation)."""
        event = _make_runtime_event(raw_payload=_full_runtime_payload())
        result = normalize_runtime(event)
        assert result.confidence == 1.0


class TestNormalizeRuntimeMissingFields:
    """normalize_runtime with partially missing payload fields."""

    def test_missing_agent_name(self) -> None:
        """Missing process data results in agent_name=None."""
        event = _make_runtime_event(
            raw_payload={
                "runtime": {"host_id": "host-1", "pid": 100},
                "environment": {"NHI_ID": "nhi-1"},
            }
        )
        result = normalize_runtime(event)
        assert result.agent_name is None

    def test_missing_nhi_id(self) -> None:
        """Missing environment data results in nhi_id=None."""
        event = _make_runtime_event(
            raw_payload={
                "process": {"args": ["agent-x"]},
                "runtime": {"host_id": "host-1", "pid": 100},
            }
        )
        result = normalize_runtime(event)
        assert result.nhi_id is None

    def test_missing_host_id(self) -> None:
        """Missing runtime metadata results in host_id=None."""
        event = _make_runtime_event(
            raw_payload={
                "process": {"args": ["agent-x"]},
                "environment": {"NHI_ID": "nhi-1"},
            }
        )
        result = normalize_runtime(event)
        assert result.host_id is None

    def test_missing_pid(self) -> None:
        """Missing pid results in pid=None."""
        event = _make_runtime_event(
            raw_payload={
                "process": {"args": ["agent-x"]},
                "environment": {"NHI_ID": "nhi-1"},
                "runtime": {"host_id": "host-1"},
            }
        )
        result = normalize_runtime(event)
        assert result.pid is None

    def test_missing_workload_id(self) -> None:
        """Missing container data results in workload_id=None."""
        event = _make_runtime_event(
            raw_payload={
                "process": {"args": ["agent-x"]},
                "runtime": {"host_id": "host-1", "pid": 100},
            }
        )
        result = normalize_runtime(event)
        assert result.workload_id is None

    def test_empty_payload(self) -> None:
        """Completely empty payload — all normalized fields are None/empty."""
        event = _make_runtime_event(raw_payload={})
        result = normalize_runtime(event)

        assert result.agent_name is None
        assert result.nhi_id is None
        assert result.host_id is None
        assert result.pid is None
        assert result.workload_id is None
        assert result.capabilities == []

    def test_output_still_valid_with_missing_fields(self) -> None:
        """Output passes CanonicalEvent validation even with all None fields."""
        event = _make_runtime_event(raw_payload={})
        result = normalize_runtime(event)
        # Should not raise
        dumped = result.model_dump()
        restored = CanonicalEvent(**dumped)
        assert restored == result


class TestNormalizeRuntimeLogging:
    """Verify that warnings are logged for missing fields."""

    def test_warning_for_missing_agent_name(self, caplog: pytest.LogCaptureFixture) -> None:
        """Warning logged when agent_name is missing."""
        event = _make_runtime_event(raw_payload={})
        with caplog.at_level(logging.WARNING, logger="aegis_discovery.pipeline.normalization"):
            normalize_runtime(event)
        assert any("missing agent_name" in msg for msg in caplog.messages)

    def test_warning_for_missing_host_id(self, caplog: pytest.LogCaptureFixture) -> None:
        """Warning logged when host_id is missing."""
        event = _make_runtime_event(raw_payload={})
        with caplog.at_level(logging.WARNING, logger="aegis_discovery.pipeline.normalization"):
            normalize_runtime(event)
        assert any("missing host_id" in msg for msg in caplog.messages)

    def test_warning_for_missing_pid(self, caplog: pytest.LogCaptureFixture) -> None:
        """Warning logged when pid is missing."""
        event = _make_runtime_event(raw_payload={})
        with caplog.at_level(logging.WARNING, logger="aegis_discovery.pipeline.normalization"):
            normalize_runtime(event)
        assert any("missing pid" in msg for msg in caplog.messages)

    def test_no_warning_when_all_fields_present(self, caplog: pytest.LogCaptureFixture) -> None:
        """No warnings when all fields are present."""
        event = _make_runtime_event(raw_payload=_full_runtime_payload())
        with caplog.at_level(logging.WARNING, logger="aegis_discovery.pipeline.normalization"):
            normalize_runtime(event)
        warning_msgs = [m for m in caplog.messages if "missing" in m.lower()]
        assert len(warning_msgs) == 0


class TestNormalizeRuntimeWrongSourceType:
    """normalize_runtime rejects non-RUNTIME events."""

    @pytest.mark.parametrize(
        "source_type",
        [
            SourceType.NHI_MANIFEST,
            SourceType.CAPABILITY_HINT,
            SourceType.SAAS_AUDIT,
        ],
    )
    def test_rejects_non_runtime(self, source_type: SourceType) -> None:
        """Raises ValueError for non-RUNTIME source types."""
        event = CanonicalEvent(
            event_id="evt-wrong",
            source_type=source_type,
            timestamp=datetime(2026, 5, 1, tzinfo=UTC),
            raw_payload={},
        )
        with pytest.raises(ValueError, match="expects source_type=RUNTIME"):
            normalize_runtime(event)


# ── normalize_event Dispatch Tests ────────────────────────────────────


class TestNormalizeEventDispatch:
    """normalize_event dispatches to the correct normalizer."""

    def test_dispatches_runtime_to_normalize_runtime(self) -> None:
        """RUNTIME events are processed by normalize_runtime."""
        event = _make_runtime_event(
            raw_payload={
                "process": {"args": ["dispatched-agent"]},
                "environment": {"NHI_ID": "nhi-dispatch"},
                "runtime": {"host_id": "host-dispatch", "pid": 999},
            }
        )
        result = normalize_event(event)
        assert result.agent_name == "dispatched-agent"
        assert result.nhi_id == "nhi-dispatch"
        assert result.host_id == "host-dispatch"
        assert result.pid == 999

    def test_dispatches_nhi_manifest_to_normalize_nhi(self) -> None:
        """NHI_MANIFEST events are processed by normalize_nhi (AEGIS-008)."""
        event = CanonicalEvent(
            event_id="evt-nhi",
            source_type=SourceType.NHI_MANIFEST,
            timestamp=datetime(2026, 5, 1, tzinfo=UTC),
            raw_payload={
                "manifest": {
                    "name": "nhi-agent",
                    "identifier": "nhi-001",
                },
            },
        )
        result = normalize_event(event)
        assert result.agent_name == "nhi-agent"
        assert result.nhi_id == "nhi-001"
        assert result.confidence == 0.95

    def test_dispatches_capability_hint_to_normalize_capability(self) -> None:
        """CAPABILITY_HINT events are processed by normalize_capability (AEGIS-009)."""
        event = CanonicalEvent(
            event_id="evt-cap",
            source_type=SourceType.CAPABILITY_HINT,
            timestamp=datetime(2026, 5, 1, tzinfo=UTC),
            raw_payload={
                "scan_metadata": {"agent_name": "scan-agent"},
                "tool_names": ["file_read"],
            },
        )
        result = normalize_event(event)
        assert result.agent_name == "scan-agent"
        assert result.confidence == 0.6

    def test_passes_through_saas_audit(self) -> None:
        """SAAS_AUDIT events pass through unchanged (AEGIS-010 not implemented)."""
        event = CanonicalEvent(
            event_id="evt-saas",
            source_type=SourceType.SAAS_AUDIT,
            timestamp=datetime(2026, 5, 1, tzinfo=UTC),
            raw_payload={"app_name": "audit-app"},
        )
        result = normalize_event(event)
        assert result.source_type == SourceType.SAAS_AUDIT


# ── Edge Cases ────────────────────────────────────────────────────────


class TestNormalizeRuntimeEdgeCases:
    """Edge-case tests for AEGIS-007 acceptance criteria."""

    def test_null_fields_in_payload(self) -> None:
        """Null values in payload fields are handled gracefully."""
        payload = {
            "process": None,
            "environment": None,
            "runtime": None,
            "container": None,
            "tool_calls": None,
        }
        event = _make_runtime_event(raw_payload=payload)
        result = normalize_runtime(event)

        assert result.agent_name is None
        assert result.nhi_id is None
        assert result.host_id is None
        assert result.pid is None
        assert result.workload_id is None
        assert result.capabilities == []

    def test_wrong_type_fields_in_payload(self) -> None:
        """Wrong types (e.g., int instead of dict) are handled."""
        payload = {
            "process": 42,
            "environment": [1, 2, 3],
            "runtime": "bad",
            "container": True,
        }
        event = _make_runtime_event(raw_payload=payload)
        result = normalize_runtime(event)

        # Should not crash; all fields should be None
        assert result.agent_name is None
        assert result.nhi_id is None
        assert result.host_id is None
        assert result.pid is None

    def test_extra_fields_in_payload_ignored(self) -> None:
        """Extra fields in raw_payload are preserved but don't break extraction."""
        payload = {
            "process": {"args": ["extra-agent"]},
            "custom_field": "should-be-preserved",
            "another_field": {"nested": True},
        }
        event = _make_runtime_event(raw_payload=payload)
        result = normalize_runtime(event)

        assert result.agent_name == "extra-agent"
        assert result.raw_payload.get("custom_field") == "should-be-preserved"

    def test_framework_hint_preserved(self) -> None:
        """Pre-existing framework_hint is preserved (not extracted from runtime)."""
        event = _make_runtime_event(
            raw_payload=_full_runtime_payload(),
        )
        # Manually set framework_hint (would normally come from ingestion)
        event_with_hint = CanonicalEvent(
            **{**event.model_dump(), "framework_hint": AgentFramework.LANGCHAIN}
        )
        result = normalize_runtime(event_with_hint)
        assert result.framework_hint == AgentFramework.LANGCHAIN

    def test_data_sensitivity_preserved(self) -> None:
        """Pre-existing data_sensitivity is preserved (not extracted from runtime)."""
        event = _make_runtime_event(
            raw_payload=_full_runtime_payload(),
            data_sensitivity=["phi", "pii"],
        )
        result = normalize_runtime(event)
        assert result.data_sensitivity == ["phi", "pii"]

    def test_deterministic_output(self) -> None:
        """Same input always produces the same normalized output."""
        payload = _full_runtime_payload()
        event1 = _make_runtime_event(event_id="evt-det", raw_payload=payload)
        event2 = _make_runtime_event(event_id="evt-det", raw_payload=payload)

        result1 = normalize_runtime(event1)
        result2 = normalize_runtime(event2)

        assert result1 == result2

    def test_process_executable_with_path(self) -> None:
        """process.executable with full path uses basename only."""
        payload = {"process": {"executable": "/usr/local/bin/my-agent-bin"}}
        event = _make_runtime_event(raw_payload=payload)
        result = normalize_runtime(event)
        assert result.agent_name == "my-agent-bin"

    def test_multiple_nhi_environment_variables(self) -> None:
        """NHI_ID takes precedence over other NHI-containing variables."""
        payload = {
            "environment": {
                "NHI_ID": "primary-nhi",
                "CUSTOM_NHI_VAR": "secondary-nhi",
            }
        }
        event = _make_runtime_event(raw_payload=payload)
        result = normalize_runtime(event)
        assert result.nhi_id == "primary-nhi"

    def test_container_labels_without_workload_id(self) -> None:
        """Container with labels but no workload_id falls back to pod_name."""
        payload = {
            "container": {
                "labels": {"app": "my-app"},
                "pod_name": "fallback-pod",
            }
        }
        event = _make_runtime_event(raw_payload=payload)
        result = normalize_runtime(event)
        assert result.workload_id == "fallback-pod"

    def test_tool_calls_with_mixed_known_unknown(self) -> None:
        """Mix of known and unknown tool calls produces correct capabilities."""
        payload = {
            "tool_calls": ["file_read", "custom_tool", "subprocess_exec"],
        }
        event = _make_runtime_event(raw_payload=payload)
        result = normalize_runtime(event)
        assert set(result.capabilities) == {"file_access", "custom_tool", "subprocess"}


# ═══════════════════════════════════════════════════════════════════════
# AEGIS-008: NHI_MANIFEST Normalizer Tests
# ═══════════════════════════════════════════════════════════════════════


def _make_nhi_event(
    event_id: str = "evt-nhi-001",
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
    """Create a CanonicalEvent with source_type=NHI_MANIFEST for testing."""
    return CanonicalEvent(
        event_id=event_id,
        source_type=SourceType.NHI_MANIFEST,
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


def _full_nhi_payload() -> dict:
    """Return a fully-populated NHI manifest raw_payload."""
    return {
        "manifest": {
            "name": "my-nhi-agent",
            "description": "A production agent for data processing",
            "identifier": "nhi-manifest-001",
            "runtime_class": "langchain_app",
            "capabilities": ["file_access", "network"],
            "permissions": ["read:data", "write:data"],
        },
        "deployment": {
            "workload_id": "wl-deploy-001",
            "name": "prod-deployment",
        },
        "mcp_server_url": "https://mcp.example.com/sse",
        "tool_schemas": [{"name": "read_file", "input": {"path": "string"}}],
    }


# ── NHI Helper Function Unit Tests ─────────────────────────────────────


class TestExtractNhiAgentName:
    """Tests for _extract_nhi_agent_name helper."""

    def test_from_manifest_name(self) -> None:
        """agent_name from manifest.name."""
        payload = {"manifest": {"name": "nhi-agent-name"}}
        assert _extract_nhi_agent_name(payload) == "nhi-agent-name"

    def test_from_manifest_description_fallback(self) -> None:
        """agent_name from manifest.description when name is absent."""
        payload = {"manifest": {"description": "A descriptive name"}}
        assert _extract_nhi_agent_name(payload) == "A descriptive name"

    def test_name_takes_precedence_over_description(self) -> None:
        """manifest.name takes precedence over manifest.description."""
        payload = {
            "manifest": {
                "name": "priority-name",
                "description": "fallback-desc",
            }
        }
        assert _extract_nhi_agent_name(payload) == "priority-name"

    def test_top_level_name_fallback(self) -> None:
        """Top-level name when manifest is absent."""
        payload = {"name": "top-level-agent"}
        assert _extract_nhi_agent_name(payload) == "top-level-agent"

    def test_top_level_description_fallback(self) -> None:
        """Top-level description when name and manifest are absent."""
        payload = {"description": "Last resort name"}
        assert _extract_nhi_agent_name(payload) == "Last resort name"

    def test_manifest_name_takes_precedence_over_top_level(self) -> None:
        """manifest.name takes precedence over top-level name."""
        payload = {
            "manifest": {"name": "manifest-priority"},
            "name": "top-level-secondary",
        }
        assert _extract_nhi_agent_name(payload) == "manifest-priority"

    def test_non_dict_manifest_returns_none(self) -> None:
        """Non-dict manifest value falls back to top-level."""
        payload = {"manifest": "not-a-dict", "name": "fallback"}
        assert _extract_nhi_agent_name(payload) == "fallback"

    def test_empty_manifest_returns_none_then_fallback(self) -> None:
        """Empty manifest dict falls back to top-level."""
        payload = {"manifest": {}, "name": "top-fallback"}
        assert _extract_nhi_agent_name(payload) == "top-fallback"

    def test_all_missing_returns_none(self) -> None:
        """No name or description anywhere returns None."""
        assert _extract_nhi_agent_name({}) is None

    def test_blank_name_skipped(self) -> None:
        """Blank manifest.name is skipped, falls back."""
        payload = {"manifest": {"name": "   "}, "name": "valid-name"}
        assert _extract_nhi_agent_name(payload) == "valid-name"


class TestExtractNhiIdFromManifest:
    """Tests for _extract_nhi_id_from_manifest helper."""

    def test_from_manifest_identifier(self) -> None:
        """nhi_id from manifest.identifier."""
        payload = {"manifest": {"identifier": "nhi-manifest-001"}}
        assert _extract_nhi_id_from_manifest(payload) == "nhi-manifest-001"

    def test_from_manifest_id_top_level(self) -> None:
        """nhi_id from top-level manifest_id."""
        payload = {"manifest_id": "nhi-top-001"}
        assert _extract_nhi_id_from_manifest(payload) == "nhi-top-001"

    def test_from_identifier_top_level(self) -> None:
        """nhi_id from top-level identifier."""
        payload = {"identifier": "nhi-ident-001"}
        assert _extract_nhi_id_from_manifest(payload) == "nhi-ident-001"

    def test_from_nhi_id_top_level(self) -> None:
        """nhi_id from top-level nhi_id."""
        payload = {"nhi_id": "nhi-direct-001"}
        assert _extract_nhi_id_from_manifest(payload) == "nhi-direct-001"

    def test_manifest_identifier_takes_precedence(self) -> None:
        """manifest.identifier takes precedence over top-level."""
        payload = {
            "manifest": {"identifier": "primary"},
            "manifest_id": "secondary",
        }
        assert _extract_nhi_id_from_manifest(payload) == "primary"

    def test_manifest_id_before_identifier(self) -> None:
        """manifest_id takes precedence over top-level identifier."""
        payload = {
            "manifest_id": "primary",
            "identifier": "secondary",
        }
        assert _extract_nhi_id_from_manifest(payload) == "primary"

    def test_non_dict_manifest(self) -> None:
        """Non-dict manifest falls back to top-level."""
        payload = {"manifest": "bad", "nhi_id": "fallback-nhi"}
        assert _extract_nhi_id_from_manifest(payload) == "fallback-nhi"

    def test_all_missing_returns_none(self) -> None:
        """No identifier anywhere returns None."""
        assert _extract_nhi_id_from_manifest({}) is None

    def test_blank_values_skipped(self) -> None:
        """Blank identifier values are skipped."""
        payload = {"manifest": {"identifier": "   "}, "nhi_id": "valid-id"}
        assert _extract_nhi_id_from_manifest(payload) == "valid-id"


class TestExtractNhiCapabilities:
    """Tests for _extract_nhi_capabilities helper."""

    def test_from_manifest_capabilities(self) -> None:
        """Capabilities from manifest.capabilities."""
        payload = {"manifest": {"capabilities": ["file_access", "network"]}}
        assert _extract_nhi_capabilities(payload) == ["file_access", "network"]

    def test_from_manifest_permissions(self) -> None:
        """Capabilities from manifest.permissions."""
        payload = {"manifest": {"permissions": ["read:data", "write:data"]}}
        assert _extract_nhi_capabilities(payload) == ["read:data", "write:data"]

    def test_from_top_level_capabilities(self) -> None:
        """Capabilities from top-level capabilities list."""
        payload = {"capabilities": ["custom_cap"]}
        assert _extract_nhi_capabilities(payload) == ["custom_cap"]

    def test_from_top_level_permissions(self) -> None:
        """Capabilities from top-level permissions list."""
        payload = {"permissions": ["admin:full"]}
        assert _extract_nhi_capabilities(payload) == ["admin:full"]

    def test_deduplication(self) -> None:
        """Duplicate capabilities across sources are deduplicated."""
        payload = {
            "manifest": {"capabilities": ["file_access"]},
            "capabilities": ["file_access", "network"],
        }
        caps = _extract_nhi_capabilities(payload)
        assert caps.count("file_access") == 1
        assert "network" in caps

    def test_mixed_sources(self) -> None:
        """Capabilities from both manifest and top-level."""
        payload = {
            "manifest": {"capabilities": ["file_access"]},
            "permissions": ["read:secrets"],
        }
        caps = _extract_nhi_capabilities(payload)
        assert "file_access" in caps
        assert "read:secrets" in caps

    def test_empty_payload(self) -> None:
        """No capabilities returns empty list."""
        assert _extract_nhi_capabilities({}) == []

    def test_non_list_capabilities_handled(self) -> None:
        """Non-list capabilities value is handled gracefully."""
        payload = {"manifest": {"capabilities": "not-a-list"}}
        assert _extract_nhi_capabilities(payload) == []

    def test_non_dict_manifest(self) -> None:
        """Non-dict manifest falls back to top-level."""
        payload = {"manifest": "bad", "capabilities": ["top-level-cap"]}
        assert _extract_nhi_capabilities(payload) == ["top-level-cap"]


class TestExtractNhiWorkloadId:
    """Tests for _extract_nhi_workload_id helper."""

    def test_from_deployment_workload_id(self) -> None:
        """workload_id from deployment.workload_id."""
        payload = {"deployment": {"workload_id": "wl-deploy-001"}}
        assert _extract_nhi_workload_id(payload) == "wl-deploy-001"

    def test_from_deployment_name_fallback(self) -> None:
        """workload_id from deployment.name when workload_id is absent."""
        payload = {"deployment": {"name": "prod-deployment"}}
        assert _extract_nhi_workload_id(payload) == "prod-deployment"

    def test_workload_id_takes_precedence_over_name(self) -> None:
        """deployment.workload_id takes precedence over deployment.name."""
        payload = {
            "deployment": {
                "workload_id": "wl-primary",
                "name": "deployment-secondary",
            }
        }
        assert _extract_nhi_workload_id(payload) == "wl-primary"

    def test_from_top_level_workload_id(self) -> None:
        """Top-level workload_id as last resort."""
        payload = {"workload_id": "wl-top"}
        assert _extract_nhi_workload_id(payload) == "wl-top"

    def test_deployment_takes_precedence_over_top_level(self) -> None:
        """deployment.workload_id takes precedence over top-level."""
        payload = {
            "deployment": {"workload_id": "wl-deploy"},
            "workload_id": "wl-top",
        }
        assert _extract_nhi_workload_id(payload) == "wl-deploy"

    def test_missing_deployment_returns_top_level(self) -> None:
        """Missing deployment dict falls back to top-level."""
        payload = {"workload_id": "wl-fallback"}
        assert _extract_nhi_workload_id(payload) == "wl-fallback"

    def test_non_dict_deployment(self) -> None:
        """Non-dict deployment falls back to top-level."""
        payload = {"deployment": "bad", "workload_id": "wl-top"}
        assert _extract_nhi_workload_id(payload) == "wl-top"

    def test_all_missing_returns_none(self) -> None:
        """No workload identifier returns None."""
        assert _extract_nhi_workload_id({}) is None


class TestMapRuntimeClassToFramework:
    """Tests for _map_runtime_class_to_framework helper."""

    @pytest.mark.parametrize(
        "runtime_class, expected_framework",
        [
            ("langchain_app", AgentFramework.LANGCHAIN),
            ("langgraph_agent", AgentFramework.LANGGRAPH),
            ("crewai_agent", AgentFramework.CREWAI),
            ("crewai", AgentFramework.CREWAI),
            ("direct_sdk", AgentFramework.DIRECT_SDK),
            ("langchain", AgentFramework.LANGCHAIN),
            ("langgraph", AgentFramework.LANGGRAPH),
        ],
    )
    def test_known_runtime_class_mappings(
        self, runtime_class: str, expected_framework: AgentFramework
    ) -> None:
        """Known runtime_class values map to correct frameworks."""
        payload = {"manifest": {"runtime_class": runtime_class}}
        assert _map_runtime_class_to_framework(payload) == expected_framework

    def test_case_insensitive_mapping(self) -> None:
        """runtime_class mapping is case-insensitive."""
        payload = {"manifest": {"runtime_class": "LangChain_App"}}
        assert _map_runtime_class_to_framework(payload) == AgentFramework.LANGCHAIN

    def test_unknown_runtime_class_returns_none(self) -> None:
        """Unknown runtime_class returns None."""
        payload = {"manifest": {"runtime_class": "unknown_framework"}}
        assert _map_runtime_class_to_framework(payload) is None

    def test_top_level_runtime_class(self) -> None:
        """runtime_class from top-level when manifest is absent."""
        payload = {"runtime_class": "crewai_agent"}
        assert _map_runtime_class_to_framework(payload) == AgentFramework.CREWAI

    def test_manifest_takes_precedence_over_top_level(self) -> None:
        """manifest.runtime_class takes precedence over top-level."""
        payload = {
            "manifest": {"runtime_class": "langchain_app"},
            "runtime_class": "crewai_agent",
        }
        assert _map_runtime_class_to_framework(payload) == AgentFramework.LANGCHAIN

    def test_missing_runtime_class_returns_none(self) -> None:
        """No runtime_class returns None."""
        assert _map_runtime_class_to_framework({}) is None

    def test_blank_runtime_class_returns_none(self) -> None:
        """Blank runtime_class returns None."""
        payload = {"manifest": {"runtime_class": "   "}}
        assert _map_runtime_class_to_framework(payload) is None


class TestExtractMcpFields:
    """Tests for _extract_mcp_fields helper."""

    def test_from_manifest(self) -> None:
        """MCP fields extracted from manifest."""
        payload = {
            "manifest": {
                "mcp_server_url": "https://mcp.example.com/sse",
                "tool_schemas": [{"name": "tool1"}],
            }
        }
        mcp = _extract_mcp_fields(payload)
        assert mcp["mcp_server_url"] == "https://mcp.example.com/sse"
        assert len(mcp["tool_schemas"]) == 1

    def test_from_top_level(self) -> None:
        """MCP fields from top-level when manifest is absent."""
        payload = {
            "mcp_server_url": "https://mcp-top.example.com/sse",
            "tool_schemas": [{"name": "tool2"}],
        }
        mcp = _extract_mcp_fields(payload)
        assert mcp["mcp_server_url"] == "https://mcp-top.example.com/sse"

    def test_manifest_takes_precedence(self) -> None:
        """manifest MCP fields take precedence over top-level."""
        payload = {
            "manifest": {
                "mcp_server_url": "https://mcp-manifest.example.com/sse",
            },
            "mcp_server_url": "https://mcp-top.example.com/sse",
        }
        mcp = _extract_mcp_fields(payload)
        assert mcp["mcp_server_url"] == "https://mcp-manifest.example.com/sse"

    def test_no_mcp_fields(self) -> None:
        """No MCP fields returns empty dict."""
        assert _extract_mcp_fields({}) == {}

    def test_partial_mcp_fields(self) -> None:
        """Only mcp_server_url present, no tool_schemas."""
        payload = {"mcp_server_url": "https://mcp.example.com/sse"}
        mcp = _extract_mcp_fields(payload)
        assert "mcp_server_url" in mcp
        assert "tool_schemas" not in mcp

    def test_non_dict_manifest(self) -> None:
        """Non-dict manifest falls back to top-level."""
        payload = {
            "manifest": "bad",
            "mcp_server_url": "https://mcp-top.example.com/sse",
        }
        mcp = _extract_mcp_fields(payload)
        assert mcp["mcp_server_url"] == "https://mcp-top.example.com/sse"

    def test_blank_url_skipped(self) -> None:
        """Blank mcp_server_url is skipped."""
        payload = {"mcp_server_url": "   "}
        assert _extract_mcp_fields({"mcp_server_url": "   "}) == {}


# ── normalize_nhi Integration Tests ───────────────────────────────────


class TestNormalizeNhiFullPayload:
    """normalize_nhi with fully populated NHI manifest payload."""

    def test_all_fields_extracted(self) -> None:
        """All normalized fields are extracted from a full NHI payload."""
        event = _make_nhi_event(raw_payload=_full_nhi_payload())
        result = normalize_nhi(event)

        assert result.agent_name == "my-nhi-agent"
        assert result.nhi_id == "nhi-manifest-001"
        assert result.workload_id == "wl-deploy-001"
        assert "file_access" in result.capabilities
        assert "network" in result.capabilities
        assert "read:data" in result.capabilities
        assert "write:data" in result.capabilities
        assert result.framework_hint == AgentFramework.LANGCHAIN

    def test_output_is_valid_canonical_event(self) -> None:
        """Output passes CanonicalEvent validation."""
        event = _make_nhi_event(raw_payload=_full_nhi_payload())
        result = normalize_nhi(event)
        dumped = result.model_dump()
        restored = CanonicalEvent(**dumped)
        assert restored == result

    def test_original_fields_preserved(self) -> None:
        """event_id, source_type, timestamp are preserved from input."""
        ts = datetime(2026, 5, 15, 10, 30, tzinfo=UTC)
        event = _make_nhi_event(
            event_id="evt-nhi-original",
            timestamp=ts,
            raw_payload=_full_nhi_payload(),
        )
        result = normalize_nhi(event)

        assert result.event_id == "evt-nhi-original"
        assert result.source_type == SourceType.NHI_MANIFEST
        assert result.timestamp == ts

    def test_confidence_is_095(self) -> None:
        """NHI manifests have confidence 0.95 (declarative identity)."""
        event = _make_nhi_event(raw_payload=_full_nhi_payload())
        result = normalize_nhi(event)
        assert result.confidence == 0.95

    def test_mcp_fields_preserved_in_payload(self) -> None:
        """MCP fields are preserved in raw_payload for classification stage."""
        event = _make_nhi_event(raw_payload=_full_nhi_payload())
        result = normalize_nhi(event)

        assert result.raw_payload.get("mcp_server_url") == "https://mcp.example.com/sse"
        assert "tool_schemas" in result.raw_payload

    def test_runtime_class_mapped_to_framework(self) -> None:
        """runtime_class is mapped to the correct AgentFramework."""
        event = _make_nhi_event(raw_payload=_full_nhi_payload())
        result = normalize_nhi(event)
        assert result.framework_hint == AgentFramework.LANGCHAIN


class TestNormalizeNhiMissingFields:
    """normalize_nhi with partially missing payload fields."""

    def test_missing_agent_name(self) -> None:
        """Missing manifest name/description results in agent_name=None."""
        event = _make_nhi_event(
            raw_payload={
                "manifest": {"identifier": "nhi-1"},
            }
        )
        result = normalize_nhi(event)
        assert result.agent_name is None

    def test_missing_nhi_id(self) -> None:
        """Missing identifier results in nhi_id=None."""
        event = _make_nhi_event(
            raw_payload={
                "manifest": {"name": "agent-x"},
            }
        )
        result = normalize_nhi(event)
        assert result.nhi_id is None

    def test_missing_workload_id(self) -> None:
        """Missing deployment context results in workload_id=None."""
        event = _make_nhi_event(
            raw_payload={
                "manifest": {"name": "agent-x", "identifier": "nhi-1"},
            }
        )
        result = normalize_nhi(event)
        assert result.workload_id is None

    def test_missing_runtime_class(self) -> None:
        """Missing runtime_class results in framework_hint=None."""
        event = _make_nhi_event(
            raw_payload={
                "manifest": {"name": "agent-x", "identifier": "nhi-1"},
            }
        )
        result = normalize_nhi(event)
        assert result.framework_hint is None

    def test_empty_payload(self) -> None:
        """Completely empty payload — all normalized fields are None/empty."""
        event = _make_nhi_event(raw_payload={})
        result = normalize_nhi(event)

        assert result.agent_name is None
        assert result.nhi_id is None
        assert result.workload_id is None
        assert result.capabilities == []
        assert result.framework_hint is None

    def test_output_still_valid_with_missing_fields(self) -> None:
        """Output passes CanonicalEvent validation even with all None fields."""
        event = _make_nhi_event(raw_payload={})
        result = normalize_nhi(event)
        dumped = result.model_dump()
        restored = CanonicalEvent(**dumped)
        assert restored == result


class TestNormalizeNhiWrongSourceType:
    """normalize_nhi rejects non-NHI_MANIFEST events."""

    @pytest.mark.parametrize(
        "source_type",
        [
            SourceType.RUNTIME,
            SourceType.CAPABILITY_HINT,
            SourceType.SAAS_AUDIT,
        ],
    )
    def test_rejects_non_nhi_manifest(self, source_type: SourceType) -> None:
        """Raises ValueError for non-NHI_MANIFEST source types."""
        event = CanonicalEvent(
            event_id="evt-wrong",
            source_type=source_type,
            timestamp=datetime(2026, 5, 1, tzinfo=UTC),
            raw_payload={},
        )
        with pytest.raises(ValueError, match="expects source_type=NHI_MANIFEST"):
            normalize_nhi(event)


class TestNormalizeNhiLogging:
    """Verify that warnings are logged for missing fields in NHI normalizer."""

    def test_warning_for_missing_agent_name(self, caplog: pytest.LogCaptureFixture) -> None:
        """Warning logged when agent_name is missing."""
        event = _make_nhi_event(raw_payload={})
        with caplog.at_level(logging.WARNING, logger="aegis_discovery.pipeline.normalization"):
            normalize_nhi(event)
        assert any("missing agent_name" in msg for msg in caplog.messages)

    def test_warning_for_missing_nhi_id(self, caplog: pytest.LogCaptureFixture) -> None:
        """Warning logged when nhi_id is missing."""
        event = _make_nhi_event(raw_payload={})
        with caplog.at_level(logging.WARNING, logger="aegis_discovery.pipeline.normalization"):
            normalize_nhi(event)
        assert any("missing nhi_id" in msg for msg in caplog.messages)

    def test_no_runtime_warning_when_all_present(self, caplog: pytest.LogCaptureFixture) -> None:
        """No warnings for missing fields when all are present."""
        event = _make_nhi_event(raw_payload=_full_nhi_payload())
        with caplog.at_level(logging.WARNING, logger="aegis_discovery.pipeline.normalization"):
            normalize_nhi(event)
        nhi_warnings = [m for m in caplog.messages if "missing" in m.lower() and "nhi" in m.lower()]
        assert len(nhi_warnings) == 0


class TestNormalizeNhiEdgeCases:
    """Edge-case tests for AEGIS-008 acceptance criteria."""

    def test_null_fields_in_payload(self) -> None:
        """Null values in payload fields are handled gracefully."""
        payload = {
            "manifest": None,
            "deployment": None,
        }
        event = _make_nhi_event(raw_payload=payload)
        result = normalize_nhi(event)

        assert result.agent_name is None
        assert result.nhi_id is None
        assert result.workload_id is None
        assert result.capabilities == []

    def test_wrong_type_fields_in_payload(self) -> None:
        """Wrong types are handled without crashes."""
        payload = {
            "manifest": 42,
            "deployment": "bad",
        }
        event = _make_nhi_event(raw_payload=payload)
        result = normalize_nhi(event)

        assert result.agent_name is None
        assert result.nhi_id is None
        assert result.workload_id is None

    def test_crewai_framework_mapping(self) -> None:
        """crewai_agent runtime_class maps to CREWAI framework."""
        payload = {
            "manifest": {
                "name": "crewai-agent",
                "identifier": "nhi-crewai",
                "runtime_class": "crewai_agent",
            }
        }
        event = _make_nhi_event(raw_payload=payload)
        result = normalize_nhi(event)
        assert result.framework_hint == AgentFramework.CREWAI

    def test_langgraph_framework_mapping(self) -> None:
        """langgraph_agent runtime_class maps to LANGGRAPH framework."""
        payload = {
            "manifest": {
                "name": "langgraph-agent",
                "identifier": "nhi-lg",
                "runtime_class": "langgraph_agent",
            }
        }
        event = _make_nhi_event(raw_payload=payload)
        result = normalize_nhi(event)
        assert result.framework_hint == AgentFramework.LANGGRAPH

    def test_mcp_only_no_runtime_class(self) -> None:
        """MCP fields preserved even without runtime_class."""
        payload = {
            "manifest": {
                "name": "mcp-agent",
                "identifier": "nhi-mcp",
            },
            "mcp_server_url": "https://mcp.example.com/sse",
            "tool_schemas": [{"name": "tool1"}],
        }
        event = _make_nhi_event(raw_payload=payload)
        result = normalize_nhi(event)

        assert result.framework_hint is None
        assert result.raw_payload.get("mcp_server_url") == "https://mcp.example.com/sse"
        assert "tool_schemas" in result.raw_payload

    def test_data_sensitivity_preserved(self) -> None:
        """Pre-existing data_sensitivity is preserved."""
        event = _make_nhi_event(
            raw_payload=_full_nhi_payload(),
            data_sensitivity=["phi", "pii"],
        )
        result = normalize_nhi(event)
        assert result.data_sensitivity == ["phi", "pii"]

    def test_deterministic_output(self) -> None:
        """Same input always produces the same normalized output."""
        payload = _full_nhi_payload()
        event1 = _make_nhi_event(event_id="evt-det", raw_payload=payload)
        event2 = _make_nhi_event(event_id="evt-det", raw_payload=payload)

        result1 = normalize_nhi(event1)
        result2 = normalize_nhi(event2)

        assert result1 == result2


# ═══════════════════════════════════════════════════════════════════════
# AEGIS-009: CAPABILITY_HINT Normalizer Tests
# ═══════════════════════════════════════════════════════════════════════


def _make_capability_event(
    event_id: str = "evt-cap-001",
    raw_payload: dict | None = None,
    timestamp: datetime | None = None,
    agent_name: str | None = None,
    capabilities: list[str] | None = None,
    framework_hint: AgentFramework | None = None,
    data_sensitivity: list[str] | None = None,
    confidence: float = 1.0,
) -> CanonicalEvent:
    """Create a CanonicalEvent with source_type=CAPABILITY_HINT for testing."""
    return CanonicalEvent(
        event_id=event_id,
        source_type=SourceType.CAPABILITY_HINT,
        timestamp=timestamp or datetime(2026, 5, 1, 12, 0, tzinfo=UTC),
        raw_payload=raw_payload or {},
        agent_name=agent_name,
        nhi_id=None,
        host_id=None,
        pid=None,
        workload_id=None,
        capabilities=capabilities or [],
        framework_hint=framework_hint,
        data_sensitivity=data_sensitivity or [],
        confidence=confidence,
    )


def _full_capability_payload() -> dict:
    """Return a fully-populated capability hint raw_payload."""
    return {
        "scan_metadata": {
            "agent_name": "scan-discovered-agent",
            "source_repo": "github.com/org/agent-repo",
        },
        "tool_names": ["file_read", "network_access"],
        "permissions": ["read:data", "write:data"],
        "api_endpoints": ["/api/v1/process", "/api/v1/query"],
        "imports": ["from langchain.agents import AgentExecutor", "from langchain.llms import OpenAI"],
    }


# ── Capability Hint Helper Function Unit Tests ────────────────────────


class TestExtractCapabilityAgentName:
    """Tests for _extract_capability_agent_name helper."""

    def test_from_scan_metadata_agent_name(self) -> None:
        """agent_name from scan_metadata.agent_name."""
        payload = {"scan_metadata": {"agent_name": "scan-agent"}}
        assert _extract_capability_agent_name(payload) == "scan-agent"

    def test_from_scan_metadata_name(self) -> None:
        """agent_name from scan_metadata.name."""
        payload = {"scan_metadata": {"name": "scan-name-agent"}}
        assert _extract_capability_agent_name(payload) == "scan-name-agent"

    def test_agent_name_takes_precedence_over_name(self) -> None:
        """scan_metadata.agent_name takes precedence over scan_metadata.name."""
        payload = {
            "scan_metadata": {
                "agent_name": "priority",
                "name": "secondary",
            }
        }
        assert _extract_capability_agent_name(payload) == "priority"

    def test_top_level_agent_name_fallback(self) -> None:
        """Top-level agent_name when scan_metadata is absent."""
        payload = {"agent_name": "top-agent"}
        assert _extract_capability_agent_name(payload) == "top-agent"

    def test_top_level_name_fallback(self) -> None:
        """Top-level name as last resort."""
        payload = {"name": "top-name"}
        assert _extract_capability_agent_name(payload) == "top-name"

    def test_scan_metadata_takes_precedence(self) -> None:
        """scan_metadata takes precedence over top-level."""
        payload = {
            "scan_metadata": {"agent_name": "scan-priority"},
            "agent_name": "top-secondary",
        }
        assert _extract_capability_agent_name(payload) == "scan-priority"

    def test_non_dict_scan_metadata(self) -> None:
        """Non-dict scan_metadata falls back to top-level."""
        payload = {"scan_metadata": "bad", "name": "fallback"}
        assert _extract_capability_agent_name(payload) == "fallback"

    def test_all_missing_returns_none(self) -> None:
        """No name source returns None."""
        assert _extract_capability_agent_name({}) is None

    def test_blank_values_skipped(self) -> None:
        """Blank agent_name values are skipped."""
        payload = {"scan_metadata": {"agent_name": "   "}, "name": "valid"}
        assert _extract_capability_agent_name(payload) == "valid"


class TestExtractHintCapabilities:
    """Tests for _extract_hint_capabilities helper."""

    def test_from_tool_names(self) -> None:
        """Capabilities from tool_names with canonical mapping."""
        payload = {"tool_names": ["file_read", "network_access"]}
        caps = _extract_hint_capabilities(payload)
        assert "file_access" in caps
        assert "network" in caps

    def test_from_permissions(self) -> None:
        """Capabilities from permissions list."""
        payload = {"permissions": ["read:data", "write:data"]}
        caps = _extract_hint_capabilities(payload)
        assert caps == ["read:data", "write:data"]

    def test_from_api_endpoints(self) -> None:
        """Capabilities from api_endpoints list."""
        payload = {"api_endpoints": ["/api/v1/process"]}
        caps = _extract_hint_capabilities(payload)
        assert caps == ["/api/v1/process"]

    def test_from_direct_capabilities(self) -> None:
        """Direct capabilities list passes through first."""
        payload = {"capabilities": ["custom_cap"]}
        caps = _extract_hint_capabilities(payload)
        assert "custom_cap" in caps

    def test_deduplication_across_sources(self) -> None:
        """Duplicates across sources are removed."""
        payload = {
            "capabilities": ["file_access"],
            "tool_names": ["file_read"],  # maps to file_access
        }
        caps = _extract_hint_capabilities(payload)
        assert caps.count("file_access") == 1

    def test_mixed_sources(self) -> None:
        """Capabilities from all sources combined."""
        payload = _full_capability_payload()
        caps = _extract_hint_capabilities(payload)
        assert "file_access" in caps
        assert "network" in caps
        assert "read:data" in caps
        assert "/api/v1/process" in caps

    def test_empty_payload(self) -> None:
        """No capability sources returns empty list."""
        assert _extract_hint_capabilities({}) == []

    def test_unmapped_tool_name_preserved(self) -> None:
        """Unknown tool_names are preserved as-is."""
        payload = {"tool_names": ["custom_unknown_tool"]}
        caps = _extract_hint_capabilities(payload)
        assert "custom_unknown_tool" in caps

    def test_direct_caps_take_precedence(self) -> None:
        """Direct capabilities are listed before mapped ones."""
        payload = {
            "capabilities": ["network"],
            "tool_names": ["file_read"],
        }
        caps = _extract_hint_capabilities(payload)
        assert caps.index("network") < caps.index("file_access")


class TestDetectFrameworkFromImports:
    """Tests for _detect_framework_from_imports helper."""

    def test_langchain_from_import(self) -> None:
        """Detect LangChain from 'from langchain' import."""
        payload = {"imports": ["from langchain.agents import Agent"]}
        assert _detect_framework_from_imports(payload) == AgentFramework.LANGCHAIN

    def test_langchain_import_statement(self) -> None:
        """Detect LangChain from 'import langchain' statement."""
        payload = {"imports": ["import langchain"]}
        assert _detect_framework_from_imports(payload) == AgentFramework.LANGCHAIN

    def test_crewai_from_import(self) -> None:
        """Detect CrewAI from 'from crewai' import."""
        payload = {"imports": ["from crewai import Agent"]}
        assert _detect_framework_from_imports(payload) == AgentFramework.CREWAI

    def test_langgraph_from_import(self) -> None:
        """Detect LangGraph from 'from langgraph' import."""
        payload = {"imports": ["from langgraph.graph import StateGraph"]}
        assert _detect_framework_from_imports(payload) == AgentFramework.LANGGRAPH

    def test_import_analysis_key(self) -> None:
        """import_analysis key also works as source."""
        payload = {"import_analysis": ["from langchain.chains import LLMChain"]}
        assert _detect_framework_from_imports(payload) == AgentFramework.LANGCHAIN

    def test_first_match_wins(self) -> None:
        """First matching import pattern determines framework."""
        payload = {
            "imports": [
                "from langchain.agents import Agent",
                "from crewai import Agent",
            ]
        }
        result = _detect_framework_from_imports(payload)
        assert result == AgentFramework.LANGCHAIN  # langchain appears first

    def test_no_known_imports_returns_none(self) -> None:
        """Unknown imports return None."""
        payload = {"imports": ["from custom_lib import Agent"]}
        assert _detect_framework_from_imports(payload) is None

    def test_empty_imports_returns_none(self) -> None:
        """Empty imports list returns None."""
        payload = {"imports": []}
        assert _detect_framework_from_imports(payload) is None

    def test_missing_imports_key_returns_none(self) -> None:
        """Missing imports key returns None."""
        assert _detect_framework_from_imports({}) is None

    def test_case_insensitive_detection(self) -> None:
        """Import detection is case-insensitive."""
        payload = {"imports": ["from LangChain.agents import Agent"]}
        assert _detect_framework_from_imports(payload) == AgentFramework.LANGCHAIN

    def test_non_list_imports_handled(self) -> None:
        """Non-list imports value is handled gracefully."""
        payload = {"imports": "not-a-list"}
        assert _detect_framework_from_imports(payload) is None


# ── normalize_capability Integration Tests ─────────────────────────────


class TestNormalizeCapabilityFullPayload:
    """normalize_capability with fully populated capability hint payload."""

    def test_all_fields_extracted(self) -> None:
        """All normalized fields are extracted from a full capability payload."""
        event = _make_capability_event(raw_payload=_full_capability_payload())
        result = normalize_capability(event)

        assert result.agent_name == "scan-discovered-agent"
        assert "file_access" in result.capabilities
        assert "network" in result.capabilities
        assert "read:data" in result.capabilities
        assert "/api/v1/process" in result.capabilities
        assert result.framework_hint == AgentFramework.LANGCHAIN

    def test_output_is_valid_canonical_event(self) -> None:
        """Output passes CanonicalEvent validation."""
        event = _make_capability_event(raw_payload=_full_capability_payload())
        result = normalize_capability(event)
        dumped = result.model_dump()
        restored = CanonicalEvent(**dumped)
        assert restored == result

    def test_original_fields_preserved(self) -> None:
        """event_id, source_type, timestamp are preserved from input."""
        ts = datetime(2026, 5, 15, 10, 30, tzinfo=UTC)
        event = _make_capability_event(
            event_id="evt-cap-original",
            timestamp=ts,
            raw_payload=_full_capability_payload(),
        )
        result = normalize_capability(event)

        assert result.event_id == "evt-cap-original"
        assert result.source_type == SourceType.CAPABILITY_HINT
        assert result.timestamp == ts

    def test_confidence_is_06(self) -> None:
        """Capability hints have confidence 0.6 (lower-confidence signal)."""
        event = _make_capability_event(raw_payload=_full_capability_payload())
        result = normalize_capability(event)
        assert result.confidence == 0.6

    def test_framework_detected_from_imports(self) -> None:
        """Framework is detected from import analysis."""
        event = _make_capability_event(raw_payload=_full_capability_payload())
        result = normalize_capability(event)
        assert result.framework_hint == AgentFramework.LANGCHAIN

    def test_source_repo_preserved_in_payload(self) -> None:
        """source_repo is preserved in raw_payload."""
        event = _make_capability_event(raw_payload=_full_capability_payload())
        result = normalize_capability(event)
        assert result.raw_payload.get("source_repo") == "github.com/org/agent-repo"


class TestNormalizeCapabilityMissingFields:
    """normalize_capability with partially missing payload fields."""

    def test_missing_agent_name(self) -> None:
        """Missing scan_metadata results in agent_name=None."""
        event = _make_capability_event(
            raw_payload={
                "tool_names": ["file_read"],
            }
        )
        result = normalize_capability(event)
        assert result.agent_name is None

    def test_no_capabilities(self) -> None:
        """No capability sources results in empty capabilities list."""
        event = _make_capability_event(
            raw_payload={
                "scan_metadata": {"agent_name": "scan-agent"},
            }
        )
        result = normalize_capability(event)
        assert result.capabilities == []

    def test_no_imports(self) -> None:
        """No import analysis results in framework_hint=None."""
        event = _make_capability_event(
            raw_payload={
                "scan_metadata": {"agent_name": "agent-x"},
                "tool_names": ["file_read"],
            }
        )
        result = normalize_capability(event)
        assert result.framework_hint is None

    def test_no_source_repo(self) -> None:
        """Missing source_repo in scan context."""
        event = _make_capability_event(
            raw_payload={
                "scan_metadata": {"agent_name": "agent-x"},
            }
        )
        result = normalize_capability(event)
        # source_repo not in enriched payload
        assert result.raw_payload.get("source_repo") is None

    def test_empty_payload(self) -> None:
        """Completely empty payload — all normalized fields are None/empty."""
        event = _make_capability_event(raw_payload={})
        result = normalize_capability(event)

        assert result.agent_name is None
        assert result.capabilities == []
        assert result.framework_hint is None

    def test_output_still_valid_with_missing_fields(self) -> None:
        """Output passes CanonicalEvent validation even with all None fields."""
        event = _make_capability_event(raw_payload={})
        result = normalize_capability(event)
        dumped = result.model_dump()
        restored = CanonicalEvent(**dumped)
        assert restored == result


class TestNormalizeCapabilityWrongSourceType:
    """normalize_capability rejects non-CAPABILITY_HINT events."""

    @pytest.mark.parametrize(
        "source_type",
        [
            SourceType.RUNTIME,
            SourceType.NHI_MANIFEST,
            SourceType.SAAS_AUDIT,
        ],
    )
    def test_rejects_non_capability_hint(self, source_type: SourceType) -> None:
        """Raises ValueError for non-CAPABILITY_HINT source types."""
        event = CanonicalEvent(
            event_id="evt-wrong",
            source_type=source_type,
            timestamp=datetime(2026, 5, 1, tzinfo=UTC),
            raw_payload={},
        )
        with pytest.raises(ValueError, match="expects source_type=CAPABILITY_HINT"):
            normalize_capability(event)


class TestNormalizeCapabilityLogging:
    """Verify that warnings are logged for missing fields in capability normalizer."""

    def test_warning_for_missing_agent_name(self, caplog: pytest.LogCaptureFixture) -> None:
        """Warning logged when agent_name is missing."""
        event = _make_capability_event(raw_payload={})
        with caplog.at_level(logging.WARNING, logger="aegis_discovery.pipeline.normalization"):
            normalize_capability(event)
        assert any("missing agent_name" in msg for msg in caplog.messages)

    def test_no_warning_when_all_present(self, caplog: pytest.LogCaptureFixture) -> None:
        """No warnings when all fields are present."""
        event = _make_capability_event(raw_payload=_full_capability_payload())
        with caplog.at_level(logging.WARNING, logger="aegis_discovery.pipeline.normalization"):
            normalize_capability(event)
        cap_warnings = [m for m in caplog.messages if "missing" in m.lower() and "capability" in m.lower()]
        assert len(cap_warnings) == 0


class TestNormalizeCapabilityEdgeCases:
    """Edge-case tests for AEGIS-009 acceptance criteria."""

    def test_null_fields_in_payload(self) -> None:
        """Null values in payload fields are handled gracefully."""
        payload = {
            "scan_metadata": None,
            "tool_names": None,
            "permissions": None,
            "api_endpoints": None,
            "imports": None,
        }
        event = _make_capability_event(raw_payload=payload)
        result = normalize_capability(event)

        assert result.agent_name is None
        assert result.capabilities == []
        assert result.framework_hint is None

    def test_wrong_type_fields_in_payload(self) -> None:
        """Wrong types are handled without crashes."""
        payload = {
            "scan_metadata": 42,
            "tool_names": "not-a-list",
            "imports": [123, 456],  # Non-string imports
        }
        event = _make_capability_event(raw_payload=payload)
        result = normalize_capability(event)

        assert result.agent_name is None
        assert result.capabilities == []
        assert result.framework_hint is None

    def test_crewai_framework_detection(self) -> None:
        """CrewAI framework detected from imports."""
        payload = {
            "scan_metadata": {"agent_name": "crewai-agent"},
            "imports": ["from crewai import Agent"],
        }
        event = _make_capability_event(raw_payload=payload)
        result = normalize_capability(event)
        assert result.framework_hint == AgentFramework.CREWAI

    def test_langgraph_framework_detection(self) -> None:
        """LangGraph framework detected from imports."""
        payload = {
            "scan_metadata": {"agent_name": "langgraph-agent"},
            "imports": ["import langgraph"],
        }
        event = _make_capability_event(raw_payload=payload)
        result = normalize_capability(event)
        assert result.framework_hint == AgentFramework.LANGGRAPH

    def test_data_sensitivity_preserved(self) -> None:
        """Pre-existing data_sensitivity is preserved."""
        event = _make_capability_event(
            raw_payload=_full_capability_payload(),
            data_sensitivity=["phi", "confidential"],
        )
        result = normalize_capability(event)
        assert result.data_sensitivity == ["phi", "confidential"]

    def test_deterministic_output(self) -> None:
        """Same input always produces the same normalized output."""
        payload = _full_capability_payload()
        event1 = _make_capability_event(event_id="evt-det", raw_payload=payload)
        event2 = _make_capability_event(event_id="evt-det", raw_payload=payload)

        result1 = normalize_capability(event1)
        result2 = normalize_capability(event2)

        assert result1 == result2

    def test_confidence_lower_than_runtime(self) -> None:
        """Capability hint confidence (0.6) is lower than runtime (1.0)."""
        cap_event = _make_capability_event(raw_payload=_full_capability_payload())
        rt_event = _make_runtime_event(raw_payload=_full_runtime_payload())

        cap_result = normalize_capability(cap_event)
        rt_result = normalize_runtime(rt_event)

        assert cap_result.confidence < rt_result.confidence

    def test_confidence_lower_than_nhi(self) -> None:
        """Capability hint confidence (0.6) is lower than NHI manifest (0.95)."""
        cap_event = _make_capability_event(raw_payload=_full_capability_payload())
        nhi_event = _make_nhi_event(raw_payload=_full_nhi_payload())

        cap_result = normalize_capability(cap_event)
        nhi_result = normalize_nhi(nhi_event)

        assert cap_result.confidence < nhi_result.confidence

    def test_source_repo_from_top_level(self) -> None:
        """source_repo from top-level when scan_metadata is absent."""
        payload = {
            "source_repo": "github.com/org/top-level-repo",
            "tool_names": ["file_read"],
        }
        event = _make_capability_event(raw_payload=payload)
        result = normalize_capability(event)
        assert result.raw_payload.get("source_repo") == "github.com/org/top-level-repo"

    def test_scan_metadata_source_repo_takes_precedence(self) -> None:
        """scan_metadata.source_repo takes precedence over top-level."""
        payload = {
            "scan_metadata": {
                "source_repo": "github.com/scan/repo",
            },
            "source_repo": "github.com/top/repo",
        }
        event = _make_capability_event(raw_payload=payload)
        result = normalize_capability(event)
        assert result.raw_payload.get("source_repo") == "github.com/scan/repo"
