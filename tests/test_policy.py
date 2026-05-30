"""Tests for AEGIS-018: Policy Recommendation Engine.

Tests the policy recommendation node that matches risk findings
against a policy template library and generates evidence-backed
policy recommendations.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from aegis_discovery.pipeline.policy import (
    POLICY_TEMPLATES,
    _build_rationale,
    _severity_to_priority,
    recommend,
)
from aegis_discovery.core.schemas import (
    AgentFramework,
    AgentRecord,
    AgentType,
    PolicyPriority,
    PolicyRecommendation,
    RiskFinding,
    RiskTier,
    Severity,
    SourceType,
)
from aegis_discovery.core.store import AgentStore


# ── Fixtures ──────────────────────────────────────────────────────────


@pytest.fixture
def store() -> AgentStore:
    """Return a fresh AgentStore for each test."""
    return AgentStore()


@pytest.fixture
def now() -> datetime:
    """A fixed 'now' timestamp."""
    return datetime(2026, 5, 1, 12, 0, tzinfo=UTC)


def _make_agent(
    agent_id: str = "agent-test-001",
    name: str = "test-agent",
    agent_type: AgentType | None = None,
    framework: AgentFramework | None = None,
    metadata: dict | None = None,
) -> AgentRecord:
    """Helper to create an AgentRecord for testing."""
    return AgentRecord(
        agent_id=agent_id,
        name=name,
        type=agent_type,
        framework=framework,
        capabilities=[],
        risk_score=50,
        risk_tier=RiskTier.MEDIUM,
        first_seen=datetime(2026, 1, 1, tzinfo=UTC),
        last_seen=datetime(2026, 5, 1, 12, 0, tzinfo=UTC),
        source_types=[SourceType.RUNTIME],
        metadata=metadata or {"correlation_confidence": 1.0},
    )


def _make_finding(
    finding_id: str = "find-001",
    agent_id: str = "agent-test-001",
    rule_id: str = "phi-external-llm",
    severity: Severity = Severity.HIGH,
    description: str = "Test finding",
    evidence: dict | None = None,
) -> RiskFinding:
    """Helper to create a RiskFinding for testing."""
    return RiskFinding(
        finding_id=finding_id,
        agent_id=agent_id,
        rule_id=rule_id,
        severity=severity,
        description=description,
        evidence=evidence or {},
    )


# ── Policy Template Library Tests ─────────────────────────────────────


class TestPolicyTemplates:
    """Test the policy template library."""

    def test_phi_external_llm_template_exists(self) -> None:
        """Template for phi-external-llm rule exists."""
        assert "phi-external-llm" in POLICY_TEMPLATES
        assert POLICY_TEMPLATES["phi-external-llm"].policy_name == "phi-handling-v3"

    def test_no_aegis_sdk_template_exists(self) -> None:
        """Template for no-aegis-sdk rule exists."""
        assert "no-aegis-sdk" in POLICY_TEMPLATES
        assert POLICY_TEMPLATES["no-aegis-sdk"].policy_name == "audit-all-llm-calls"

    def test_unexpected_tool_use_template_exists(self) -> None:
        """Template for unexpected-tool-use rule exists."""
        assert "unexpected-tool-use" in POLICY_TEMPLATES
        assert POLICY_TEMPLATES["unexpected-tool-use"].policy_name == "external-egress-redact"


# ── Severity to Priority Mapping Tests ────────────────────────────────


class TestSeverityToPriority:
    """Test severity-to-priority mapping."""

    def test_high_severity_maps_to_high_priority(self) -> None:
        assert _severity_to_priority(Severity.HIGH) == PolicyPriority.HIGH

    def test_medium_severity_maps_to_medium_priority(self) -> None:
        assert _severity_to_priority(Severity.MEDIUM) == PolicyPriority.MEDIUM

    def test_critical_severity_maps_to_critical_priority(self) -> None:
        assert _severity_to_priority(Severity.CRITICAL) == PolicyPriority.CRITICAL

    def test_low_severity_maps_to_low_priority(self) -> None:
        assert _severity_to_priority(Severity.LOW) == PolicyPriority.LOW


# ── Rationale Building Tests ──────────────────────────────────────────


class TestBuildRationale:
    """Test rationale generation from templates."""

    def test_phi_finding_rationale(self) -> None:
        """PHI finding generates specific rationale."""
        template = POLICY_TEMPLATES["phi-external-llm"]
        finding = _make_finding(
            rule_id="phi-external-llm",
            evidence={
                "phi_sensitive_tags": ["phi", "pii"],
                "external_llm_endpoints": ["api.openai.com"],
            },
        )
        rationale = _build_rationale(template, finding, "test-agent")
        assert "test-agent" in rationale
        assert "phi" in rationale.lower() or "pii" in rationale.lower()

    def test_no_sdk_finding_rationale(self) -> None:
        """No-SDK finding generates specific rationale."""
        template = POLICY_TEMPLATES["no-aegis-sdk"]
        finding = _make_finding(
            rule_id="no-aegis-sdk",
            evidence={"agent_type": "agentic_llm"},
        )
        rationale = _build_rationale(template, finding, "test-agent")
        assert "test-agent" in rationale
        assert "agentic_llm" in rationale

    def test_unexpected_tool_finding_rationale(self) -> None:
        """Unexpected tool finding generates specific rationale."""
        template = POLICY_TEMPLATES["unexpected-tool-use"]
        finding = _make_finding(
            rule_id="unexpected-tool-use",
            evidence={
                "undeclared_capabilities": ["file_write"],
                "escalation_detected": True,
            },
        )
        rationale = _build_rationale(template, finding, "test-agent")
        assert "test-agent" in rationale
        assert "file_write" in rationale


# ── Full Recommendation Integration Tests ─────────────────────────────


class TestRecommend:
    """Test the full recommend function (AEGIS-018)."""

    @pytest.mark.asyncio
    async def test_phi_finding_generates_phi_handling_policy(self, store: AgentStore) -> None:
        """PHI finding generates phi-handling-v3 policy recommendation."""
        agent = _make_agent(agent_id="agent-phi-pol-001")
        finding = _make_finding(
            finding_id="find-phi-001",
            agent_id="agent-phi-pol-001",
            rule_id="phi-external-llm",
            severity=Severity.HIGH,
            evidence={
                "phi_sensitive_tags": ["phi"],
                "external_llm_endpoints": ["api.openai.com"],
            },
        )
        await store.upsert_agent(agent)
        state = {
            "agent_records": [agent],
            "risk_findings": [finding],
            "policy_recommendations": [],
            "errors": [],
        }
        result = await recommend(state, store)
        recs = result["policy_recommendations"]
        assert len(recs) == 1
        assert recs[0].policy_name == "phi-handling-v3"
        assert recs[0].priority in (PolicyPriority.HIGH, PolicyPriority.CRITICAL)

    @pytest.mark.asyncio
    async def test_no_sdk_finding_generates_audit_policy(self, store: AgentStore) -> None:
        """No-SDK finding generates audit-all-llm-calls policy."""
        agent = _make_agent(agent_id="agent-sdk-pol-001")
        finding = _make_finding(
            finding_id="find-sdk-001",
            agent_id="agent-sdk-pol-001",
            rule_id="no-aegis-sdk",
            severity=Severity.MEDIUM,
            evidence={"agent_type": "agentic_llm"},
        )
        await store.upsert_agent(agent)
        state = {
            "agent_records": [agent],
            "risk_findings": [finding],
            "policy_recommendations": [],
            "errors": [],
        }
        result = await recommend(state, store)
        recs = result["policy_recommendations"]
        assert len(recs) == 1
        assert recs[0].policy_name == "audit-all-llm-calls"

    @pytest.mark.asyncio
    async def test_unexpected_tool_finding_generates_egress_policy(self, store: AgentStore) -> None:
        """Unexpected-tool-use finding generates external-egress-redact policy."""
        agent = _make_agent(agent_id="agent-tool-pol-001")
        finding = _make_finding(
            finding_id="find-tool-001",
            agent_id="agent-tool-pol-001",
            rule_id="unexpected-tool-use",
            severity=Severity.HIGH,
            evidence={
                "undeclared_capabilities": ["file_write"],
                "escalation_detected": True,
            },
        )
        await store.upsert_agent(agent)
        state = {
            "agent_records": [agent],
            "risk_findings": [finding],
            "policy_recommendations": [],
            "errors": [],
        }
        result = await recommend(state, store)
        recs = result["policy_recommendations"]
        assert len(recs) == 1
        assert recs[0].policy_name == "external-egress-redact"

    @pytest.mark.asyncio
    async def test_unknown_rule_generates_generic_policy(self, store: AgentStore) -> None:
        """Unknown rule_id generates a generic review policy."""
        agent = _make_agent(agent_id="agent-unknown-pol-001")
        finding = _make_finding(
            finding_id="find-unknown-001",
            agent_id="agent-unknown-pol-001",
            rule_id="custom-rule-xyz",
            severity=Severity.MEDIUM,
        )
        await store.upsert_agent(agent)
        state = {
            "agent_records": [agent],
            "risk_findings": [finding],
            "policy_recommendations": [],
            "errors": [],
        }
        result = await recommend(state, store)
        recs = result["policy_recommendations"]
        assert len(recs) == 1
        assert recs[0].policy_name.startswith("review-")

    @pytest.mark.asyncio
    async def test_multiple_findings_generate_multiple_policies(self, store: AgentStore) -> None:
        """Multiple risk findings produce multiple policy recommendations."""
        agent = _make_agent(agent_id="agent-multi-pol-001")
        findings = [
            _make_finding(
                finding_id="find-multi-001",
                agent_id="agent-multi-pol-001",
                rule_id="phi-external-llm",
                severity=Severity.HIGH,
                evidence={"phi_sensitive_tags": ["phi"], "external_llm_endpoints": ["api.openai.com"]},
            ),
            _make_finding(
                finding_id="find-multi-002",
                agent_id="agent-multi-pol-001",
                rule_id="no-aegis-sdk",
                severity=Severity.MEDIUM,
                evidence={"agent_type": "agentic_llm"},
            ),
        ]
        await store.upsert_agent(agent)
        state = {
            "agent_records": [agent],
            "risk_findings": findings,
            "policy_recommendations": [],
            "errors": [],
        }
        result = await recommend(state, store)
        recs = result["policy_recommendations"]
        assert len(recs) == 2
        policy_names = {r.policy_name for r in recs}
        assert "phi-handling-v3" in policy_names
        assert "audit-all-llm-calls" in policy_names

    @pytest.mark.asyncio
    async def test_evidence_refs_link_to_findings(self, store: AgentStore) -> None:
        """Policy recommendations reference the triggering finding IDs."""
        agent = _make_agent(agent_id="agent-evref-001")
        finding = _make_finding(
            finding_id="find-evref-001",
            agent_id="agent-evref-001",
            rule_id="phi-external-llm",
            severity=Severity.HIGH,
            evidence={"phi_sensitive_tags": ["phi"], "external_llm_endpoints": ["api.openai.com"]},
        )
        await store.upsert_agent(agent)
        state = {
            "agent_records": [agent],
            "risk_findings": [finding],
            "policy_recommendations": [],
            "errors": [],
        }
        result = await recommend(state, store)
        rec = result["policy_recommendations"][0]
        assert "find-evref-001" in rec.evidence_refs

    @pytest.mark.asyncio
    async def test_priority_matches_severity(self, store: AgentStore) -> None:
        """Policy priority mirrors the risk severity."""
        agent = _make_agent(agent_id="agent-pri-001")

        # HIGH severity finding
        high_finding = _make_finding(
            finding_id="find-pri-high-001",
            agent_id="agent-pri-001",
            rule_id="phi-external-llm",
            severity=Severity.HIGH,
            evidence={"phi_sensitive_tags": ["phi"], "external_llm_endpoints": ["api.openai.com"]},
        )
        state = {
            "agent_records": [agent],
            "risk_findings": [high_finding],
            "policy_recommendations": [],
            "errors": [],
        }
        result = await recommend(state, store)
        assert result["policy_recommendations"][0].priority in (
            PolicyPriority.HIGH, PolicyPriority.CRITICAL
        )

    @pytest.mark.asyncio
    async def test_no_findings_produces_no_recommendations(self, store: AgentStore) -> None:
        """No risk findings produce no policy recommendations."""
        agent = _make_agent(agent_id="agent-nofind-001")
        await store.upsert_agent(agent)
        state = {
            "agent_records": [agent],
            "risk_findings": [],
            "policy_recommendations": [],
            "errors": [],
        }
        result = await recommend(state, store)
        assert len(result["policy_recommendations"]) == 0

    @pytest.mark.asyncio
    async def test_recommendations_stored_in_store(self, store: AgentStore) -> None:
        """Policy recommendations are persisted in the AgentStore."""
        agent = _make_agent(agent_id="agent-store-pol-001")
        finding = _make_finding(
            finding_id="find-store-001",
            agent_id="agent-store-pol-001",
            rule_id="phi-external-llm",
            severity=Severity.HIGH,
            evidence={"phi_sensitive_tags": ["phi"], "external_llm_endpoints": ["api.openai.com"]},
        )
        await store.upsert_agent(agent)
        state = {
            "agent_records": [agent],
            "risk_findings": [finding],
            "policy_recommendations": [],
            "errors": [],
        }
        await recommend(state, store)
        stored_recs = await store.get_policy_recommendations("agent-store-pol-001")
        assert len(stored_recs) > 0

    @pytest.mark.asyncio
    async def test_rationale_is_human_readable(self, store: AgentStore) -> None:
        """Rationale is a clear, actionable explanation."""
        agent = _make_agent(agent_id="agent-rat-001", name="data-processor")
        finding = _make_finding(
            finding_id="find-rat-001",
            agent_id="agent-rat-001",
            rule_id="phi-external-llm",
            severity=Severity.HIGH,
            evidence={"phi_sensitive_tags": ["phi"], "external_llm_endpoints": ["api.openai.com"]},
        )
        await store.upsert_agent(agent)
        state = {
            "agent_records": [agent],
            "risk_findings": [finding],
            "policy_recommendations": [],
            "errors": [],
        }
        result = await recommend(state, store)
        rec = result["policy_recommendations"][0]
        assert len(rec.rationale) > 50  # Not trivially short
        assert "data-processor" in rec.rationale
