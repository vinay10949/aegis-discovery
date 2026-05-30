"""Risk detection unit tests for the Aegis Discovery evaluation framework.

Tests the three mandatory risk rules (PHI-to-External-LLM,
Agent-Without-Aegis-SDK, Unexpected-Tool-Permission-Use) and
composite risk scoring with boundary value testing.

Populated by AEGIS-021.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from aegis_discovery.pipeline.risk import (
    _check_no_aegis_sdk,
    _check_phi_external_llm,
    _check_unexpected_tool_use,
    _score_autonomy,
    _score_drift,
    _score_scope,
    _score_sensitivity,
    _score_to_tier,
    compute_composite_score,
    detect_risk,
)
from aegis_discovery.core.schemas import (
    AgentFramework,
    AgentRecord,
    AgentType,
    RiskFinding,
    RiskTier,
    Severity,
    SourceType,
)
from aegis_discovery.core.store import AgentStore

from evals.evaluators import AssertionEvaluator


# ── Helpers ─────────────────────────────────────────────────────────


def _make_agent(
    agent_id: str = "agent-risk-test",
    name: str = "risk-test-agent",
    type: AgentType | None = None,
    framework: AgentFramework | None = None,
    capabilities: list[str] | None = None,
    metadata: dict | None = None,
    last_seen: datetime | None = None,
) -> AgentRecord:
    """Create an AgentRecord for risk testing with sensible defaults."""
    return AgentRecord(
        agent_id=agent_id,
        name=name,
        type=type,
        framework=framework,
        capabilities=capabilities or [],
        first_seen=datetime(2026, 1, 1, tzinfo=UTC),
        last_seen=last_seen or datetime(2026, 5, 1, tzinfo=UTC),
        source_types=[SourceType.RUNTIME],
        metadata=metadata or {},
    )


def _make_state(agent_records: list[AgentRecord]) -> dict:
    """Create a minimal pipeline state for risk testing."""
    return {
        "events": [],
        "agent_records": agent_records,
        "risk_findings": [],
        "policy_recommendations": [],
        "errors": [],
    }


# ═══════════════════════════════════════════════════════════════════════
# AEGIS-014: PHI-to-External-LLM Risk Rule
# ═══════════════════════════════════════════════════════════════════════


class TestPHIExternalLLMRule:
    """Tests for the PHI-to-External-LLM risk rule (AEGIS-014)."""

    def test_rule_triggers_when_all_conditions_met(self) -> None:
        """Rule should trigger when agent has PHI access + external LLM + no safeguards."""
        agent = _make_agent(
            capabilities=["file_access", "network", "openai_api"],
            metadata={
                "data_sensitivity": ["phi", "pii"],
                "llm_endpoints": ["api.openai.com"],
                "has_network_access": True,
            },
        )
        now = datetime.now(UTC)
        finding = _check_phi_external_llm(agent, now)
        assert finding is not None
        assert finding.rule_id == "phi-external-llm"
        assert finding.severity == Severity.HIGH

    def test_rule_does_not_trigger_without_phi(self) -> None:
        """Rule should NOT trigger if agent doesn't access PHI/PII."""
        agent = _make_agent(
            capabilities=["network", "openai_api"],
            metadata={
                "llm_endpoints": ["api.openai.com"],
                "has_network_access": True,
            },
        )
        now = datetime.now(UTC)
        finding = _check_phi_external_llm(agent, now)
        assert finding is None

    def test_rule_does_not_trigger_without_external_llm(self) -> None:
        """Rule should NOT trigger if agent doesn't call external LLMs."""
        agent = _make_agent(
            capabilities=["file_access"],
            metadata={"data_sensitivity": ["phi"]},
        )
        now = datetime.now(UTC)
        finding = _check_phi_external_llm(agent, now)
        assert finding is None

    def test_rule_does_not_trigger_with_safeguards(self) -> None:
        """Rule should NOT trigger if redaction/encryption is in place."""
        agent = _make_agent(
            capabilities=["file_access", "network", "openai_api", "encryption"],
            metadata={
                "data_sensitivity": ["phi"],
                "llm_endpoints": ["api.openai.com"],
                "encryption_enabled": True,
            },
        )
        now = datetime.now(UTC)
        finding = _check_phi_external_llm(agent, now)
        assert finding is None

    def test_evidence_includes_specific_resources(self) -> None:
        """Finding evidence should list specific PHI resources and LLM endpoints."""
        agent = _make_agent(
            capabilities=["openai_api"],
            metadata={
                "data_sensitivity": ["phi", "pii"],
                "llm_endpoints": ["api.openai.com", "api.anthropic.com"],
                "has_network_access": True,
            },
        )
        now = datetime.now(UTC)
        finding = _check_phi_external_llm(agent, now)
        assert finding is not None
        assert "phi_sensitive_tags" in finding.evidence
        assert "external_llm_endpoints" in finding.evidence


# ═══════════════════════════════════════════════════════════════════════
# AEGIS-015: Agent-Without-Aegis-SDK Risk Rule
# ═══════════════════════════════════════════════════════════════════════


class TestNoAegisSDKRule:
    """Tests for the Agent-Without-Aegis-SDK risk rule (AEGIS-015)."""

    def test_rule_triggers_for_autonomous_agent_without_sdk(self) -> None:
        """Rule should trigger for agentic_llm without Aegis SDK and with network."""
        agent = _make_agent(
            type=AgentType.AGENTIC_LLM,
            framework=AgentFramework.LANGCHAIN,
            capabilities=["network", "llm_call"],
            metadata={"has_network_access": True},
        )
        now = datetime.now(UTC)
        finding = _check_no_aegis_sdk(agent, now)
        assert finding is not None
        assert finding.rule_id == "no-aegis-sdk"
        assert finding.severity == Severity.MEDIUM

    def test_rule_does_not_trigger_for_tool_only(self) -> None:
        """Rule should NOT trigger for tool-only agents."""
        agent = _make_agent(
            type=AgentType.TOOL_ONLY,
            capabilities=["file_access"],
            metadata={"has_network_access": False},
        )
        now = datetime.now(UTC)
        finding = _check_no_aegis_sdk(agent, now)
        assert finding is None

    def test_rule_does_not_trigger_with_aegis_sdk(self) -> None:
        """Rule should NOT trigger if Aegis SDK integration is detected."""
        agent = _make_agent(
            type=AgentType.AGENTIC_LLM,
            capabilities=["network", "aegis_monitoring"],
            metadata={
                "has_network_access": True,
                "imports": ["from aegis import AgentMonitor"],
            },
        )
        now = datetime.now(UTC)
        finding = _check_no_aegis_sdk(agent, now)
        assert finding is None

    def test_rule_does_not_trigger_without_network(self) -> None:
        """Rule should NOT trigger for agents without network access."""
        agent = _make_agent(
            type=AgentType.AGENTIC_LLM,
            capabilities=[],
            metadata={"has_network_access": False},
        )
        now = datetime.now(UTC)
        finding = _check_no_aegis_sdk(agent, now)
        assert finding is None

    def test_evidence_lists_missing_signals(self) -> None:
        """Finding evidence should list specific missing Aegis signals."""
        agent = _make_agent(
            type=AgentType.AGENTIC_LLM,
            capabilities=["network"],
            metadata={"has_network_access": True},
        )
        now = datetime.now(UTC)
        finding = _check_no_aegis_sdk(agent, now)
        assert finding is not None
        assert "missing_observability_signals" in finding.evidence


# ═══════════════════════════════════════════════════════════════════════
# AEGIS-016: Unexpected-Tool-Permission-Use Risk Rule
# ═══════════════════════════════════════════════════════════════════════


class TestUnexpectedToolUseRule:
    """Tests for the Unexpected-Tool-Permission-Use risk rule (AEGIS-016)."""

    def test_rule_triggers_for_privilege_escalation(self) -> None:
        """Rule should trigger when agent uses undeclared write capabilities."""
        agent = _make_agent(
            capabilities=["file_access", "network", "file_write"],
            metadata={
                "declared_capabilities": ["file_access"],
            },
            last_seen=datetime.now(UTC),
        )
        now = datetime.now(UTC)
        finding = _check_unexpected_tool_use(agent, now)
        assert finding is not None
        assert finding.rule_id == "unexpected-tool-use"

    def test_rule_does_not_trigger_for_declared_capabilities(self) -> None:
        """Rule should NOT trigger when all capabilities are declared."""
        agent = _make_agent(
            capabilities=["file_access", "network"],
            metadata={
                "declared_capabilities": ["file_access", "network"],
            },
            last_seen=datetime.now(UTC),
        )
        now = datetime.now(UTC)
        finding = _check_unexpected_tool_use(agent, now)
        assert finding is None

    def test_rule_does_not_trigger_for_old_activity(self) -> None:
        """Rule should NOT trigger if last activity is older than 24 hours."""
        old_time = datetime.now(UTC) - timedelta(hours=48)
        agent = _make_agent(
            capabilities=["file_access", "network", "file_write"],
            metadata={"declared_capabilities": ["file_access"]},
            last_seen=old_time,
        )
        now = datetime.now(UTC)
        finding = _check_unexpected_tool_use(agent, now)
        assert finding is None

    def test_severity_scales_with_escalation(self) -> None:
        """Severity should be higher for read→write escalation than for minor use."""
        # Major escalation (read → write)
        major_agent = _make_agent(
            capabilities=["file_access", "file_write"],
            metadata={"declared_capabilities": ["file_access"]},
            last_seen=datetime.now(UTC),
        )
        now = datetime.now(UTC)
        major_finding = _check_unexpected_tool_use(major_agent, now)
        assert major_finding is not None
        assert major_finding.severity in (Severity.HIGH, Severity.CRITICAL)

    def test_evidence_compares_declared_vs_observed(self) -> None:
        """Evidence should contain both declared and observed capabilities."""
        agent = _make_agent(
            capabilities=["file_access", "network", "admin"],
            metadata={"declared_capabilities": ["file_access"]},
            last_seen=datetime.now(UTC),
        )
        now = datetime.now(UTC)
        finding = _check_unexpected_tool_use(agent, now)
        assert finding is not None
        assert "declared_capabilities" in finding.evidence
        assert "observed_capabilities" in finding.evidence
        assert "undeclared_capabilities" in finding.evidence


# ═══════════════════════════════════════════════════════════════════════
# AEGIS-017: Composite Risk Scoring
# ═══════════════════════════════════════════════════════════════════════


class TestCompositeRiskScoring:
    """Tests for composite risk scoring (AEGIS-017)."""

    def test_low_risk_agent_scores_low(self) -> None:
        """Internal-only agent with no findings should score LOW."""
        agent = _make_agent(
            type=AgentType.TOOL_ONLY,
            capabilities=["file_access"],
            metadata={"has_network_access": False},
        )
        score = compute_composite_score(agent, [])
        assert score <= 33
        assert _score_to_tier(score) == RiskTier.LOW

    def test_high_risk_agent_scores_high(self) -> None:
        """PHI-accessing autonomous agent with drift should score HIGH."""
        findings = [
            RiskFinding(
                finding_id="find-test-001",
                agent_id="agent-risk-test",
                rule_id="phi-external-llm",
                severity=Severity.HIGH,
                description="test",
                evidence={},
                timestamp=datetime.now(UTC),
            )
        ]
        agent = _make_agent(
            type=AgentType.AGENTIC_LLM,
            capabilities=["network", "openai_api"],
            metadata={
                "has_network_access": True,
                "data_sensitivity": ["phi"],
            },
        )
        score = compute_composite_score(agent, findings)
        assert score >= 67
        assert _score_to_tier(score) == RiskTier.HIGH

    def test_score_boundary_low_medium(self) -> None:
        """Score of 39 should be LOW, score of 40 should be MEDIUM."""
        assert _score_to_tier(39) == RiskTier.LOW
        assert _score_to_tier(40) == RiskTier.MEDIUM

    def test_score_boundary_medium_high(self) -> None:
        """Score of 69 should be MEDIUM, score of 70 should be HIGH."""
        assert _score_to_tier(69) == RiskTier.MEDIUM
        assert _score_to_tier(70) == RiskTier.HIGH

    def test_score_is_deterministic(self) -> None:
        """Same inputs should always produce the same score."""
        agent = _make_agent(
            type=AgentType.AGENTIC_LLM,
            capabilities=["network"],
            metadata={"has_network_access": True},
        )
        findings: list[RiskFinding] = []
        score1 = compute_composite_score(agent, findings)
        score2 = compute_composite_score(agent, findings)
        assert score1 == score2


class TestScoreFactors:
    """Tests for individual score factor functions."""

    def test_scope_internal_only(self) -> None:
        """Internal-only agent should have scope=5."""
        agent = _make_agent(capabilities=["file_access"], metadata={})
        assert _score_scope(agent) == 5

    def test_scope_external_api(self) -> None:
        """Agent with network access should have scope=15."""
        agent = _make_agent(
            capabilities=["network"],
            metadata={"has_network_access": True},
        )
        assert _score_scope(agent) == 15

    def test_scope_internet(self) -> None:
        """Agent with internet access should have scope=25."""
        agent = _make_agent(
            capabilities=["internet"],
            metadata={"internet_access": True},
        )
        assert _score_scope(agent) == 25

    def test_sensitivity_public(self) -> None:
        """Public data should score 5."""
        agent = _make_agent(metadata={"data_sensitivity": ["public"]})
        assert _score_sensitivity(agent) == 5

    def test_sensitivity_phi(self) -> None:
        """PHI data should score 25."""
        agent = _make_agent(metadata={"data_sensitivity": ["phi"]})
        assert _score_sensitivity(agent) == 25

    def test_autonomy_tool_only(self) -> None:
        """Tool-only agents should have autonomy=5."""
        agent = _make_agent(type=AgentType.TOOL_ONLY)
        assert _score_autonomy(agent) == 5

    def test_autonomy_agentic_llm(self) -> None:
        """Agentic LLMs should have autonomy=25."""
        agent = _make_agent(type=AgentType.AGENTIC_LLM)
        assert _score_autonomy(agent) == 25

    def test_drift_no_findings(self) -> None:
        """No findings should mean drift=0."""
        agent = _make_agent()
        assert _score_drift(agent, []) == 0

    def test_drift_high_severity_finding(self) -> None:
        """HIGH severity finding should produce significant drift."""
        findings = [
            RiskFinding(
                finding_id="find-drift-001",
                agent_id="agent-risk-test",
                rule_id="phi-external-llm",
                severity=Severity.HIGH,
                description="test",
                evidence={},
                timestamp=datetime.now(UTC),
            )
        ]
        agent = _make_agent()
        drift = _score_drift(agent, findings)
        assert drift >= 20


# ═══════════════════════════════════════════════════════════════════════
# Full risk detection node tests
# ═══════════════════════════════════════════════════════════════════════


class TestDetectRiskNode:
    """Tests for the detect_risk LangGraph node."""

    @pytest.mark.asyncio
    async def test_high_risk_agent_triggers_all_rules(self) -> None:
        """Agent with PHI + no Aegis SDK + undeclared caps should trigger all 3 rules."""
        store = AgentStore()
        agent = _make_agent(
            agent_id="agent-all-risks",
            type=AgentType.AGENTIC_LLM,
            framework=AgentFramework.LANGCHAIN,
            capabilities=["file_access", "network", "openai_api"],
            metadata={
                "has_network_access": True,
                "has_direct_llm_signals": True,
                "data_sensitivity": ["phi"],
                "llm_endpoints": ["api.openai.com"],
                "declared_capabilities": ["file_access"],
            },
            last_seen=datetime.now(UTC),
        )
        state = _make_state([agent])
        result = await detect_risk(state, store)
        agent_findings = [f for f in result["risk_findings"] if f.agent_id == "agent-all-risks"]
        rule_ids = {f.rule_id for f in agent_findings}
        assert "phi-external-llm" in rule_ids
        assert "no-aegis-sdk" in rule_ids
        assert "unexpected-tool-use" in rule_ids

    @pytest.mark.asyncio
    async def test_low_risk_agent_no_findings(self) -> None:
        """Low-risk tool-only agent should have no risk findings."""
        store = AgentStore()
        agent = _make_agent(
            agent_id="agent-low-risk",
            type=AgentType.TOOL_ONLY,
            capabilities=["file_access"],
            metadata={"has_network_access": False},
        )
        state = _make_state([agent])
        result = await detect_risk(state, store)
        agent_findings = [f for f in result["risk_findings"] if f.agent_id == "agent-low-risk"]
        assert len(agent_findings) == 0

    @pytest.mark.asyncio
    async def test_risk_score_updates_agent_record(self) -> None:
        """Risk detection should update the agent record with a score and tier."""
        store = AgentStore()
        agent = _make_agent(
            agent_id="agent-score-test",
            type=AgentType.AGENTIC_LLM,
            capabilities=["network"],
            metadata={"has_network_access": True},
        )
        state = _make_state([agent])
        result = await detect_risk(state, store)
        updated = result["agent_records"][0]
        assert isinstance(updated.risk_score, int)
        assert 0 <= updated.risk_score <= 100
        assert isinstance(updated.risk_tier, RiskTier)


# ═══════════════════════════════════════════════════════════════════════
# Regression tests
# ═══════════════════════════════════════════════════════════════════════


class TestRiskRegressions:
    """Regression tests for known risk detection bugs."""

    def test_phi_rule_with_pii_tag(self) -> None:
        """PII tag should also trigger PHI rule (regression: only phi was checked)."""
        agent = _make_agent(
            capabilities=["openai_api"],
            metadata={
                "data_sensitivity": ["pii"],
                "llm_endpoints": ["api.openai.com"],
                "has_network_access": True,
            },
        )
        now = datetime.now(UTC)
        finding = _check_phi_external_llm(agent, now)
        assert finding is not None

    def test_no_aegis_sdk_for_mcp_agent(self) -> None:
        """MCP-enabled agents without SDK should also trigger the rule."""
        agent = _make_agent(
            type=AgentType.MCP_ENABLED_AGENT,
            capabilities=["network"],
            metadata={"has_network_access": True},
        )
        now = datetime.now(UTC)
        finding = _check_no_aegis_sdk(agent, now)
        assert finding is not None
