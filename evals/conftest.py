"""Shared fixtures for the Aegis Discovery evaluation framework.

Provides sample events for each source type, mock LLM responses,
expected agent records, and expected risk findings. Used by all
evaluation tests (AEGIS-019 through AEGIS-023).

Populated by AEGIS-019.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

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
)
from aegis_discovery.core.store import AgentStore


# ── Fresh Store ──────────────────────────────────────────────────────


@pytest.fixture
def store() -> AgentStore:
    """Return a fresh AgentStore for each evaluation test."""
    return AgentStore()


# ── Sample Timestamps ────────────────────────────────────────────────


@pytest.fixture
def ts_now() -> datetime:
    """A fixed 'now' timestamp for reproducible eval tests."""
    return datetime(2026, 5, 1, 12, 0, tzinfo=UTC)


@pytest.fixture
def ts_earlier() -> datetime:
    """A timestamp 1 hour before ts_now."""
    return datetime(2026, 5, 1, 11, 0, tzinfo=UTC)


@pytest.fixture
def ts_later() -> datetime:
    """A timestamp 1 hour after ts_now."""
    return datetime(2026, 5, 1, 13, 0, tzinfo=UTC)


# ── Sample Raw Events (pre-ingestion dicts) ─────────────────────────


@pytest.fixture
def raw_runtime_event() -> dict[str, Any]:
    """A fully-populated RUNTIME raw event dict for ingestion tests."""
    return {
        "source_type": "runtime",
        "timestamp": "2026-05-01T12:00:00+00:00",
        "raw_payload": {
            "process": {
                "executable": "/usr/bin/agent_bin",
                "args": ["test-agent", "--verbose"],
            },
            "environment": {
                "NHI_ID": "nhi-test-001",
                "HOME": "/home/agent",
            },
            "runtime": {
                "host_id": "host-test-42",
                "pid": 12345,
            },
            "container": {
                "pod_name": "test-pod-x",
                "labels": {
                    "workload_id": "wl-test-001",
                    "app": "aegis-agent",
                },
            },
            "tool_calls": ["file_read", "network_access", "subprocess_exec"],
        },
    }


@pytest.fixture
def raw_nhi_manifest_event() -> dict[str, Any]:
    """A fully-populated NHI_MANIFEST raw event dict."""
    return {
        "source_type": "nhi_manifest",
        "timestamp": "2026-05-01T12:00:00+00:00",
        "raw_payload": {
            "manifest_id": "nhi-manifest-001",
            "name": "manifest-agent",
            "manifest": {
                "identifier": "nhi-test-001",
                "name": "NHI Agent Alpha",
                "capabilities": ["tool_a", "tool_b"],
                "runtime_class": "langchain_app",
            },
            "deployment": {
                "workload_id": "wl-test-001",
                "name": "prod-deployment",
            },
        },
    }


@pytest.fixture
def raw_capability_hint_event() -> dict[str, Any]:
    """A fully-populated CAPABILITY_HINT raw event dict."""
    return {
        "source_type": "capability_hint",
        "timestamp": "2026-05-01T12:00:00+00:00",
        "raw_payload": {
            "tool_names": ["file_read", "network_access"],
            "source_repo": "github.com/org/repo",
            "scan_metadata": {
                "agent_name": "hint-agent",
            },
            "imports": ["from langchain import ChatOpenAI", "import os"],
        },
    }


@pytest.fixture
def raw_saas_audit_event() -> dict[str, Any]:
    """A fully-populated SAAS_AUDIT raw event dict."""
    return {
        "source_type": "saas_audit",
        "timestamp": "2026-05-01T12:00:00+00:00",
        "raw_payload": {
            "app_name": "saas-app",
            "client_id": "oauth-client-001",
            "scopes": ["read:data", "write:data"],
            "audit_metadata": {
                "service_account_id": "sa-001",
            },
        },
    }


# ── Invalid raw events for ingestion edge-case testing ──────────────


@pytest.fixture
def raw_event_missing_source_type() -> dict[str, Any]:
    """A raw event with no source_type — should be rejected by ingestion."""
    return {
        "timestamp": "2026-05-01T12:00:00+00:00",
        "raw_payload": {"some": "data"},
    }


@pytest.fixture
def raw_event_invalid_source_type() -> dict[str, Any]:
    """A raw event with an invalid source_type."""
    return {
        "source_type": "invalid_type",
        "timestamp": "2026-05-01T12:00:00+00:00",
        "raw_payload": {"some": "data"},
    }


@pytest.fixture
def raw_event_missing_timestamp() -> dict[str, Any]:
    """A raw event with no timestamp — should be rejected by ingestion."""
    return {
        "source_type": "runtime",
        "raw_payload": {"some": "data"},
    }


# ── Sample CanonicalEvents per Source Type ───────────────────────────


@pytest.fixture
def runtime_event() -> CanonicalEvent:
    """A CanonicalEvent with source_type=RUNTIME and full payload."""
    return CanonicalEvent(
        event_id="evt-rt-fixture",
        source_type=SourceType.RUNTIME,
        timestamp=datetime(2026, 5, 1, 12, 0, tzinfo=UTC),
        raw_payload={
            "process": {
                "executable": "/usr/bin/agent_bin",
                "args": ["test-agent", "--verbose"],
            },
            "environment": {
                "NHI_ID": "nhi-test-001",
                "HOME": "/home/agent",
            },
            "runtime": {
                "host_id": "host-test-42",
                "pid": 12345,
            },
            "container": {
                "pod_name": "test-pod-x",
                "labels": {
                    "workload_id": "wl-test-001",
                    "app": "aegis-agent",
                },
            },
            "tool_calls": ["file_read", "network_access", "subprocess_exec"],
        },
    )


@pytest.fixture
def nhi_manifest_event() -> CanonicalEvent:
    """A CanonicalEvent with source_type=NHI_MANIFEST."""
    return CanonicalEvent(
        event_id="evt-nhi-fixture",
        source_type=SourceType.NHI_MANIFEST,
        timestamp=datetime(2026, 5, 1, 12, 0, tzinfo=UTC),
        raw_payload={
            "manifest_id": "nhi-manifest-001",
            "name": "NHI Agent Alpha",
            "manifest": {
                "identifier": "nhi-test-001",
                "name": "NHI Agent Alpha",
                "capabilities": ["tool_a", "tool_b"],
                "runtime_class": "langchain_app",
            },
            "deployment": {
                "workload_id": "wl-test-001",
                "name": "prod-deployment",
            },
        },
    )


@pytest.fixture
def capability_hint_event() -> CanonicalEvent:
    """A CanonicalEvent with source_type=CAPABILITY_HINT."""
    return CanonicalEvent(
        event_id="evt-cap-fixture",
        source_type=SourceType.CAPABILITY_HINT,
        timestamp=datetime(2026, 5, 1, 12, 0, tzinfo=UTC),
        raw_payload={
            "tool_names": ["file_read", "network_access"],
            "source_repo": "github.com/org/repo",
            "scan_metadata": {
                "agent_name": "hint-agent",
            },
            "imports": ["from langchain import ChatOpenAI", "import os"],
        },
        confidence=0.7,
    )


@pytest.fixture
def saas_audit_event() -> CanonicalEvent:
    """A CanonicalEvent with source_type=SAAS_AUDIT."""
    return CanonicalEvent(
        event_id="evt-saas-fixture",
        source_type=SourceType.SAAS_AUDIT,
        timestamp=datetime(2026, 5, 1, 12, 0, tzinfo=UTC),
        raw_payload={
            "app_name": "saas-app",
            "client_id": "oauth-client-001",
            "scopes": ["read:data", "write:data"],
            "audit_metadata": {
                "service_account_id": "sa-001",
            },
        },
    )


# ── Sample AgentRecords ─────────────────────────────────────────────


@pytest.fixture
def sample_agent() -> AgentRecord:
    """A basic AgentRecord for testing."""
    return AgentRecord(
        agent_id="agent-fixture-001",
        name="fixture-agent",
        type=None,
        framework=None,
        capabilities=["file_access", "network"],
        first_seen=datetime(2026, 1, 1, tzinfo=UTC),
        last_seen=datetime(2026, 5, 1, tzinfo=UTC),
        source_types=[SourceType.RUNTIME],
        metadata={"nhi_id": "nhi-test-001", "correlation_confidence": 1.0},
    )


@pytest.fixture
def classified_langchain_agent() -> AgentRecord:
    """An AgentRecord classified as LangChain agentic_llm."""
    return AgentRecord(
        agent_id="agent-lc-001",
        name="langchain-agent",
        type=AgentType.AGENTIC_LLM,
        framework=AgentFramework.LANGCHAIN,
        capabilities=["file_access", "network", "llm_call"],
        first_seen=datetime(2026, 1, 1, tzinfo=UTC),
        last_seen=datetime(2026, 5, 1, tzinfo=UTC),
        source_types=[SourceType.RUNTIME, SourceType.NHI_MANIFEST],
        metadata={
            "nhi_id": "nhi-lc-001",
            "host_id": "host-lc-01",
            "pid": 1001,
            "correlation_confidence": 0.95,
            "classification_confidence": 0.85,
            "has_network_access": True,
            "has_mcp_signals": False,
            "has_direct_llm_signals": True,
            "imports": ["from langchain import ChatOpenAI"],
        },
    )


@pytest.fixture
def high_risk_phi_agent() -> AgentRecord:
    """An AgentRecord that should trigger all three risk rules.

    This agent:
    - Accesses PHI/PII data (triggers phi-external-llm)
    - Is agentic_llm without Aegis SDK (triggers no-aegis-sdk)
    - Has undeclared write capabilities (triggers unexpected-tool-use)
    """
    return AgentRecord(
        agent_id="agent-high-risk-001",
        name="high-risk-agent",
        type=AgentType.AGENTIC_LLM,
        framework=AgentFramework.LANGCHAIN,
        capabilities=["file_access", "network", "llm_call", "openai_api"],
        first_seen=datetime(2026, 5, 1, 11, 0, tzinfo=UTC),
        last_seen=datetime(2026, 5, 1, 12, 0, tzinfo=UTC),
        source_types=[SourceType.RUNTIME],
        metadata={
            "nhi_id": "nhi-high-risk-001",
            "host_id": "host-risk-01",
            "pid": 9999,
            "correlation_confidence": 1.0,
            "classification_confidence": 0.85,
            "has_network_access": True,
            "has_mcp_signals": False,
            "has_direct_llm_signals": True,
            "data_sensitivity": ["phi", "pii"],
            "llm_endpoints": ["api.openai.com/v1/chat/completions"],
            "declared_capabilities": ["file_access"],
            "imports": ["from langchain import ChatOpenAI"],
        },
    )


@pytest.fixture
def mcp_enabled_agent() -> AgentRecord:
    """An AgentRecord classified as MCP_ENABLED_AGENT."""
    return AgentRecord(
        agent_id="agent-mcp-001",
        name="mcp-agent",
        type=AgentType.MCP_ENABLED_AGENT,
        framework=AgentFramework.LANGCHAIN,
        capabilities=["file_access", "network", "tool_execution"],
        first_seen=datetime(2026, 1, 1, tzinfo=UTC),
        last_seen=datetime(2026, 5, 1, tzinfo=UTC),
        source_types=[SourceType.NHI_MANIFEST],
        metadata={
            "nhi_id": "nhi-mcp-001",
            "correlation_confidence": 0.95,
            "classification_confidence": 0.95,
            "has_network_access": True,
            "has_mcp_signals": True,
            "mcp_server_url": "https://mcp.example.com/sse",
            "tool_schemas": [{"name": "read_file", "type": "function"}],
        },
    )


@pytest.fixture
def tool_only_agent() -> AgentRecord:
    """An AgentRecord classified as TOOL_ONLY."""
    return AgentRecord(
        agent_id="agent-tool-001",
        name="tool-agent",
        type=AgentType.TOOL_ONLY,
        framework=AgentFramework.UNKNOWN,
        capabilities=["tool_execution", "file_access"],
        first_seen=datetime(2026, 1, 1, tzinfo=UTC),
        last_seen=datetime(2026, 5, 1, tzinfo=UTC),
        source_types=[SourceType.NHI_MANIFEST],
        metadata={
            "nhi_id": "nhi-tool-001",
            "correlation_confidence": 0.85,
            "classification_confidence": 0.60,
            "has_network_access": False,
            "has_mcp_signals": False,
            "tool_schemas": [{"name": "read_file", "type": "function"}],
        },
    )


# ── Sample Risk Findings ────────────────────────────────────────────


@pytest.fixture
def sample_phi_finding() -> RiskFinding:
    """A RiskFinding for the phi-external-llm rule."""
    return RiskFinding(
        finding_id="find-phi-001",
        agent_id="agent-high-risk-001",
        rule_id="phi-external-llm",
        severity=Severity.HIGH,
        description="Agent accesses PHI data and calls external LLM.",
        evidence={
            "phi_sensitive_tags": ["phi", "pii"],
            "external_llm_endpoints": ["api.openai.com"],
            "safeguards_detected": False,
        },
        timestamp=datetime(2026, 5, 1, 12, 0, tzinfo=UTC),
    )


@pytest.fixture
def sample_no_aegis_finding() -> RiskFinding:
    """A RiskFinding for the no-aegis-sdk rule."""
    return RiskFinding(
        finding_id="find-no-aegis-001",
        agent_id="agent-lc-001",
        rule_id="no-aegis-sdk",
        severity=Severity.MEDIUM,
        description="Agent is autonomous without Aegis SDK integration.",
        evidence={
            "agent_type": "agentic_llm",
            "framework": "langchain",
            "missing_observability_signals": [
                "No Aegis-related capabilities detected",
                "No Aegis SDK imports found",
            ],
            "has_network_access": True,
        },
        timestamp=datetime(2026, 5, 1, 12, 0, tzinfo=UTC),
    )


@pytest.fixture
def sample_unexpected_tool_finding() -> RiskFinding:
    """A RiskFinding for the unexpected-tool-use rule."""
    return RiskFinding(
        finding_id="find-unexpected-001",
        agent_id="agent-high-risk-001",
        rule_id="unexpected-tool-use",
        severity=Severity.HIGH,
        description="Agent uses undeclared capabilities.",
        evidence={
            "declared_capabilities": ["file_access"],
            "observed_capabilities": ["file_access", "network", "llm_call", "openai_api"],
            "undeclared_capabilities": ["network", "llm_call", "openai_api"],
            "escalation_detected": True,
        },
        timestamp=datetime(2026, 5, 1, 12, 0, tzinfo=UTC),
    )


# ── Sample Policy Recommendations ───────────────────────────────────


@pytest.fixture
def sample_policy() -> PolicyRecommendation:
    """A basic PolicyRecommendation for testing."""
    return PolicyRecommendation(
        policy_id="pol-fixture-001",
        policy_name="phi-handling-v3",
        description="Mandatory redaction, encryption at rest, audit logging.",
        rationale="Agent accesses PHI and sends data to an external LLM endpoint.",
        evidence_refs=["find-phi-001"],
        priority=PolicyPriority.HIGH,
    )


# ── Multi-source event set for end-to-end testing ──────────────────


@pytest.fixture
def multi_source_events() -> list[CanonicalEvent]:
    """A set of events from multiple sources for a single agent.

    These events all reference the same agent via shared join keys
    (nhi_id, host+pid, workload_id) and should correlate into a
    single AgentRecord after processing.
    """
    base_ts = datetime(2026, 5, 1, 12, 0, tzinfo=UTC)
    return [
        CanonicalEvent(
            event_id="evt-multi-rt-001",
            source_type=SourceType.RUNTIME,
            timestamp=base_ts,
            raw_payload={
                "process": {"executable": "/usr/bin/multi-agent", "args": ["multi-agent"]},
                "environment": {"NHI_ID": "nhi-multi-001"},
                "runtime": {"host_id": "host-multi-01", "pid": 5001},
                "container": {"labels": {"workload_id": "wl-multi-001"}},
                "tool_calls": ["file_read", "network_access"],
            },
            agent_name="multi-agent",
            nhi_id="nhi-multi-001",
            host_id="host-multi-01",
            pid=5001,
            workload_id="wl-multi-001",
            capabilities=["file_access", "network"],
            confidence=1.0,
        ),
        CanonicalEvent(
            event_id="evt-multi-nhi-001",
            source_type=SourceType.NHI_MANIFEST,
            timestamp=base_ts + timedelta(minutes=5),
            raw_payload={
                "manifest_id": "nhi-multi-001",
                "manifest": {
                    "identifier": "nhi-multi-001",
                    "name": "Multi-Source Agent",
                    "capabilities": ["tool_a", "tool_b"],
                    "runtime_class": "langchain_app",
                },
                "deployment": {"workload_id": "wl-multi-001"},
            },
            agent_name="Multi-Source Agent",
            nhi_id="nhi-multi-001",
            workload_id="wl-multi-001",
            capabilities=["tool_a", "tool_b"],
            framework_hint=AgentFramework.LANGCHAIN,
            confidence=0.95,
        ),
    ]


@pytest.fixture
def high_risk_events() -> list[CanonicalEvent]:
    """Events for a high-risk agent that should trigger all three risk rules.

    The agent accesses PHI, calls external LLMs, lacks Aegis SDK,
    and uses undeclared capabilities.
    """
    base_ts = datetime(2026, 5, 1, 12, 0, tzinfo=UTC)
    return [
        CanonicalEvent(
            event_id="evt-risk-rt-001",
            source_type=SourceType.RUNTIME,
            timestamp=base_ts,
            raw_payload={
                "process": {"executable": "/usr/bin/risk-agent", "args": ["risk-agent"]},
                "environment": {"NHI_ID": "nhi-risk-001"},
                "runtime": {"host_id": "host-risk-01", "pid": 9999},
                "tool_calls": ["file_read", "network_access", "subprocess_exec"],
            },
            agent_name="risk-agent",
            nhi_id="nhi-risk-001",
            host_id="host-risk-01",
            pid=9999,
            capabilities=["file_access", "network", "subprocess"],
            confidence=1.0,
        ),
    ]


# ── Mock LLM responses for LLM-as-judge testing ────────────────────


@pytest.fixture
def mock_llm_judge_response_relevant() -> dict[str, Any]:
    """A mock LLM judge response indicating relevant policy recommendation."""
    return {
        "relevance": 5,
        "relevance_justification": "The policy directly addresses the PHI exposure risk.",
        "completeness": 4,
        "completeness_justification": "Covers redaction, encryption, and audit but could mention DLP more explicitly.",
        "actionability": 4,
        "actionability_justification": "Clear steps for implementation, though some technical details could be more specific.",
    }


@pytest.fixture
def mock_llm_judge_response_irrelevant() -> dict[str, Any]:
    """A mock LLM judge response indicating irrelevant policy recommendation."""
    return {
        "relevance": 1,
        "relevance_justification": "The policy does not address the specific risk finding.",
        "completeness": 2,
        "completeness_justification": "Missing key elements like evidence references and implementation steps.",
        "actionability": 1,
        "actionability_justification": "Too vague for an operator to implement.",
    }
