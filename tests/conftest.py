"""Shared test fixtures for the Aegis Discovery MVP.

Provides sample events, mock LLM responses, and test client
configuration. Expanded as pipeline components are implemented.
"""

from __future__ import annotations

from datetime import UTC, datetime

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
    """Return a fresh AgentStore for each test."""
    return AgentStore()


# ── Sample Timestamps ────────────────────────────────────────────────


@pytest.fixture
def ts_now() -> datetime:
    """A fixed 'now' timestamp for reproducible tests."""
    return datetime(2026, 5, 1, 12, 0, tzinfo=UTC)


@pytest.fixture
def ts_earlier() -> datetime:
    """A timestamp 1 hour before ts_now."""
    return datetime(2026, 5, 1, 11, 0, tzinfo=UTC)


# ── Sample CanonicalEvents per Source Type ───────────────────────────


@pytest.fixture
def runtime_event_payload() -> dict:
    """A fully-populated RUNTIME event raw_payload."""
    return {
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
    }


@pytest.fixture
def runtime_event(runtime_event_payload: dict) -> CanonicalEvent:
    """A CanonicalEvent with source_type=RUNTIME and full payload."""
    return CanonicalEvent(
        event_id="evt-rt-fixture",
        source_type=SourceType.RUNTIME,
        timestamp=datetime(2026, 5, 1, 12, 0, tzinfo=UTC),
        raw_payload=runtime_event_payload,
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
            "name": "manifest-agent",
            "capabilities": ["tool_a", "tool_b"],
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
            "tool_names": ["read", "write"],
            "source_repo": "github.com/org/repo",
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
        correlation_confidence=1.0,
        first_seen=datetime(2026, 1, 1, tzinfo=UTC),
        last_seen=datetime(2026, 5, 1, tzinfo=UTC),
        source_types=[SourceType.RUNTIME],
        metadata={"nhi_id": "nhi-test-001"},
    )


# ── Sample Risk Findings ────────────────────────────────────────────


@pytest.fixture
def sample_risk_finding() -> RiskFinding:
    """A basic RiskFinding for testing."""
    return RiskFinding(
        finding_id="find-fixture-001",
        agent_id="agent-fixture-001",
        rule_id="phi-external-llm",
        severity=Severity.HIGH,
        description="Agent accesses PHI and calls external LLM.",
        evidence={
            "phi_sensitive_tags": ["phi"],
            "external_llm_endpoints": ["api.openai.com"],
            "safeguards_detected": False,
        },
        evidence_chain=[
            "Agent accesses data tagged as: phi",
            "Agent calls external LLM endpoints: api.openai.com",
            "No redaction or encryption safeguards detected",
        ],
        score_contribution=30,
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
        evidence=[
            "[phi-external-llm] Agent accesses data tagged as: phi",
            "[phi-external-llm] Agent calls external LLM endpoints: api.openai.com",
        ],
        evidence_refs=["find-fixture-001"],
        confidence=0.95,
        priority=PolicyPriority.HIGH,
    )
