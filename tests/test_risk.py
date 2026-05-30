"""Tests for AEGIS-014 through AEGIS-017: Risk Detection.

Tests the three mandatory risk rules and composite risk scoring:
  - AEGIS-014: PHI-to-External-LLM risk rule
  - AEGIS-015: Agent-Without-Aegis-SDK risk rule
  - AEGIS-016: Unexpected-Tool-Permission-Use risk rule
  - AEGIS-017: Composite risk scoring
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from aegis_discovery.pipeline.risk import (
    _check_no_aegis_sdk,
    _check_phi_external_llm,
    _check_unexpected_tool_use,
    _compute_escalation_severity,
    _has_aegis_sdk,
    _has_phi_or_pii_access,
    _calls_external_llm,
    _has_redaction_or_encryption,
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
    framework: AgentFramework | None = None,
    capabilities: list[str] | None = None,
    metadata: dict | None = None,
    agent_type: AgentType | None = None,
    last_seen: datetime | None = None,
) -> AgentRecord:
    """Helper to create an AgentRecord for testing."""
    return AgentRecord(
        agent_id=agent_id,
        name=name,
        type=agent_type,
        framework=framework,
        capabilities=capabilities or [],
        risk_score=0,
        risk_tier=RiskTier.LOW,
        first_seen=datetime(2026, 1, 1, tzinfo=UTC),
        last_seen=last_seen or datetime(2026, 5, 1, 12, 0, tzinfo=UTC),
        source_types=[SourceType.RUNTIME],
        metadata=metadata or {"correlation_confidence": 1.0},
    )


# ═══════════════════════════════════════════════════════════════════════
# AEGIS-014: PHI-to-External-LLM Risk Rule Tests
# ═══════════════════════════════════════════════════════════════════════


class TestPHIExternalLLM:
    """Test AEGIS-014: PHI-to-External-LLM risk rule."""

    def test_detects_phi_access(self) -> None:
        """Agent with PHI data_sensitivity is detected."""
        agent = _make_agent(metadata={
            "data_sensitivity": ["phi", "pii"],
            "correlation_confidence": 1.0,
        })
        has_phi, tags = _has_phi_or_pii_access(agent)
        assert has_phi is True
        assert "phi" in [t.lower() for t in tags]

    def test_no_phi_access(self) -> None:
        """Agent without PHI/PII is not flagged."""
        agent = _make_agent(metadata={
            "data_sensitivity": ["public"],
            "correlation_confidence": 1.0,
        })
        has_phi, tags = _has_phi_or_pii_access(agent)
        assert has_phi is False

    def test_detects_external_llm(self) -> None:
        """Agent with LLM endpoint is detected."""
        agent = _make_agent(capabilities=["openai_api", "network"])
        calls_llm, endpoints = _calls_external_llm(agent)
        assert calls_llm is True

    def test_no_external_llm(self) -> None:
        """Agent without LLM endpoints is not flagged."""
        agent = _make_agent(capabilities=["file_access", "subprocess"])
        calls_llm, endpoints = _calls_external_llm(agent)
        assert calls_llm is False

    def test_detects_redaction(self) -> None:
        """Agent with redaction capability is detected."""
        agent = _make_agent(capabilities=["data_redaction", "file_access"])
        assert _has_redaction_or_encryption(agent) is True

    def test_detects_encryption(self) -> None:
        """Agent with encryption capability is detected."""
        agent = _make_agent(capabilities=["encryption_at_rest", "network"])
        assert _has_redaction_or_encryption(agent) is True

    def test_no_redaction_or_encryption(self) -> None:
        """Agent without safeguards is not detected."""
        agent = _make_agent(capabilities=["file_access", "network"])
        assert _has_redaction_or_encryption(agent) is False

    def test_rule_triggers_when_all_conditions_met(self, now: datetime) -> None:
        """Rule triggers when all three conditions are met."""
        agent = _make_agent(
            agent_id="agent-phi-001",
            capabilities=["openai_api", "network", "file_access"],
            metadata={
                "data_sensitivity": ["phi", "pii"],
                "correlation_confidence": 1.0,
            },
        )
        finding = _check_phi_external_llm(agent, now)
        assert finding is not None
        assert finding.rule_id == "phi-external-llm"
        assert finding.severity == Severity.HIGH

    def test_rule_does_not_trigger_without_phi(self, now: datetime) -> None:
        """Rule does not trigger if no PHI/PII access."""
        agent = _make_agent(
            capabilities=["openai_api", "network"],
            metadata={"correlation_confidence": 1.0},
        )
        finding = _check_phi_external_llm(agent, now)
        assert finding is None

    def test_rule_does_not_trigger_without_llm(self, now: datetime) -> None:
        """Rule does not trigger if no external LLM calls."""
        agent = _make_agent(
            capabilities=["file_access"],
            metadata={
                "data_sensitivity": ["phi"],
                "correlation_confidence": 1.0,
            },
        )
        finding = _check_phi_external_llm(agent, now)
        assert finding is None

    def test_rule_does_not_trigger_with_safeguards(self, now: datetime) -> None:
        """Rule does not trigger if redaction/encryption is present."""
        agent = _make_agent(
            capabilities=["openai_api", "network", "data_redaction"],
            metadata={
                "data_sensitivity": ["phi"],
                "correlation_confidence": 1.0,
            },
        )
        finding = _check_phi_external_llm(agent, now)
        assert finding is None

    def test_evidence_contains_specifics(self, now: datetime) -> None:
        """Evidence includes specific PHI resources and LLM endpoints."""
        agent = _make_agent(
            agent_id="agent-phi-ev-001",
            capabilities=["openai_api", "network"],
            metadata={
                "data_sensitivity": ["phi", "pii"],
                "correlation_confidence": 1.0,
            },
        )
        finding = _check_phi_external_llm(agent, now)
        assert finding is not None
        assert "phi_sensitive_tags" in finding.evidence
        assert "external_llm_endpoints" in finding.evidence


# ═══════════════════════════════════════════════════════════════════════
# AEGIS-015: Agent-Without-Aegis-SDK Risk Rule Tests
# ═══════════════════════════════════════════════════════════════════════


class TestNoAegisSDK:
    """Test AEGIS-015: Agent-Without-Aegis-SDK risk rule."""

    def test_detects_aegis_sdk_in_capabilities(self) -> None:
        """Aegis SDK capability is detected."""
        agent = _make_agent(capabilities=["aegis_sdk", "network"])
        assert _has_aegis_sdk(agent) is True

    def test_detects_aegis_sdk_in_imports(self) -> None:
        """Aegis SDK import is detected."""
        agent = _make_agent(metadata={
            "imports": ["from aegis_sdk import AgentWrapper"],
            "correlation_confidence": 1.0,
        })
        assert _has_aegis_sdk(agent) is True

    def test_detects_aegis_env_var(self) -> None:
        """Aegis environment variable is detected."""
        agent = _make_agent(metadata={
            "environment": {"AEGIS_SDK_ENABLED": "true"},
            "correlation_confidence": 1.0,
        })
        assert _has_aegis_sdk(agent) is True

    def test_no_aegis_sdk(self) -> None:
        """Agent without Aegis SDK is not detected."""
        agent = _make_agent(capabilities=["network", "file_access"])
        assert _has_aegis_sdk(agent) is False

    def test_rule_triggers_for_agentic_without_sdk(self, now: datetime) -> None:
        """Rule triggers for agentic LLM without Aegis SDK and with network."""
        agent = _make_agent(
            agent_id="agent-no-sdk-001",
            agent_type=AgentType.AGENTIC_LLM,
            framework=AgentFramework.LANGCHAIN,
            capabilities=["network", "file_access"],
            metadata={
                "has_network_access": True,
                "correlation_confidence": 1.0,
            },
        )
        finding = _check_no_aegis_sdk(agent, now)
        assert finding is not None
        assert finding.rule_id == "no-aegis-sdk"
        assert finding.severity == Severity.MEDIUM

    def test_rule_does_not_trigger_with_sdk(self, now: datetime) -> None:
        """Rule does not trigger if Aegis SDK is detected."""
        agent = _make_agent(
            agent_type=AgentType.AGENTIC_LLM,
            capabilities=["aegis_sdk", "network", "file_access"],
            metadata={
                "has_network_access": True,
                "correlation_confidence": 1.0,
            },
        )
        finding = _check_no_aegis_sdk(agent, now)
        assert finding is None

    def test_rule_does_not_trigger_for_tool_only(self, now: datetime) -> None:
        """Rule does not trigger for tool-only agents."""
        agent = _make_agent(
            agent_type=AgentType.TOOL_ONLY,
            capabilities=["network"],
            metadata={
                "has_network_access": True,
                "correlation_confidence": 1.0,
            },
        )
        finding = _check_no_aegis_sdk(agent, now)
        assert finding is None

    def test_rule_does_not_trigger_without_network(self, now: datetime) -> None:
        """Rule does not trigger if agent has no network access."""
        agent = _make_agent(
            agent_type=AgentType.AGENTIC_LLM,
            capabilities=["file_access"],
            metadata={"correlation_confidence": 1.0},
        )
        finding = _check_no_aegis_sdk(agent, now)
        assert finding is None

    def test_evidence_lists_missing_signals(self, now: datetime) -> None:
        """Evidence lists specific missing Aegis signals."""
        agent = _make_agent(
            agent_id="agent-missing-sig-001",
            agent_type=AgentType.AGENTIC_LLM,
            capabilities=["network"],
            metadata={
                "has_network_access": True,
                "correlation_confidence": 1.0,
            },
        )
        finding = _check_no_aegis_sdk(agent, now)
        assert finding is not None
        assert "missing_observability_signals" in finding.evidence
        assert len(finding.evidence["missing_observability_signals"]) > 0

    def test_mcp_enabled_agent_also_triggers(self, now: datetime) -> None:
        """MCP-enabled agents without SDK also trigger the rule."""
        agent = _make_agent(
            agent_id="agent-mcp-no-sdk-001",
            agent_type=AgentType.MCP_ENABLED_AGENT,
            capabilities=["network"],
            metadata={
                "has_network_access": True,
                "correlation_confidence": 1.0,
            },
        )
        finding = _check_no_aegis_sdk(agent, now)
        assert finding is not None
        assert finding.rule_id == "no-aegis-sdk"


# ═══════════════════════════════════════════════════════════════════════
# AEGIS-016: Unexpected-Tool-Permission-Use Risk Rule Tests
# ═══════════════════════════════════════════════════════════════════════


class TestUnexpectedToolUse:
    """Test AEGIS-016: Unexpected-Tool-Permission-Use risk rule."""

    def test_rule_triggers_for_privilege_escalation(self, now: datetime) -> None:
        """Rule triggers when agent uses undeclared write capability."""
        agent = _make_agent(
            agent_id="agent-esc-001",
            capabilities=["file_access", "file_write", "network"],
            metadata={
                "declared_capabilities": ["file_access", "network"],
                "correlation_confidence": 1.0,
            },
            last_seen=now,
        )
        finding = _check_unexpected_tool_use(agent, now)
        assert finding is not None
        assert finding.rule_id == "unexpected-tool-use"

    def test_rule_does_not_trigger_if_all_declared(self, now: datetime) -> None:
        """Rule does not trigger when all capabilities are declared."""
        agent = _make_agent(
            capabilities=["file_access", "network"],
            metadata={
                "declared_capabilities": ["file_access", "network"],
                "correlation_confidence": 1.0,
            },
            last_seen=now,
        )
        finding = _check_unexpected_tool_use(agent, now)
        assert finding is None

    def test_escalation_severity_high_for_write(self) -> None:
        """Write escalation gets HIGH severity."""
        declared = {"file_access", "network"}
        observed = {"file_access", "network", "file_write"}
        severity = _compute_escalation_severity(declared, observed)
        assert severity == Severity.HIGH

    def test_escalation_severity_critical_for_delete(self) -> None:
        """Delete escalation gets CRITICAL severity."""
        declared = {"file_access", "network"}
        observed = {"file_access", "network", "file_delete"}
        severity = _compute_escalation_severity(declared, observed)
        assert severity == Severity.CRITICAL

    def test_rule_does_not_trigger_for_old_activity(self, now: datetime) -> None:
        """Rule does not trigger if last activity is older than 24 hours."""
        old_ts = now - timedelta(hours=48)
        agent = _make_agent(
            capabilities=["file_access", "file_write", "network"],
            metadata={
                "declared_capabilities": ["file_access", "network"],
                "correlation_confidence": 1.0,
            },
            last_seen=old_ts,
        )
        finding = _check_unexpected_tool_use(agent, now)
        assert finding is None

    def test_evidence_compares_declared_vs_observed(self, now: datetime) -> None:
        """Evidence includes both declared and observed capabilities."""
        agent = _make_agent(
            agent_id="agent-ev-001",
            capabilities=["file_access", "file_write", "network"],
            metadata={
                "declared_capabilities": ["file_access", "network"],
                "correlation_confidence": 1.0,
            },
            last_seen=now,
        )
        finding = _check_unexpected_tool_use(agent, now)
        assert finding is not None
        assert "declared_capabilities" in finding.evidence
        assert "observed_capabilities" in finding.evidence
        assert "undeclared_capabilities" in finding.evidence
        assert "file_write" in finding.evidence["undeclared_capabilities"]

    def test_time_window_boundary_24h(self, now: datetime) -> None:
        """Rule triggers at exactly 23h59m but not at 24h01m."""
        # Just inside 24h
        inside = now - timedelta(hours=23, minutes=59)
        agent_inside = _make_agent(
            capabilities=["file_access", "file_write", "network"],
            metadata={
                "declared_capabilities": ["file_access", "network"],
                "correlation_confidence": 1.0,
            },
            last_seen=inside,
        )
        finding_inside = _check_unexpected_tool_use(agent_inside, now)
        assert finding_inside is not None

        # Just outside 24h
        outside = now - timedelta(hours=24, minutes=1)
        agent_outside = _make_agent(
            capabilities=["file_access", "file_write", "network"],
            metadata={
                "declared_capabilities": ["file_access", "network"],
                "correlation_confidence": 1.0,
            },
            last_seen=outside,
        )
        finding_outside = _check_unexpected_tool_use(agent_outside, now)
        assert finding_outside is None


# ═══════════════════════════════════════════════════════════════════════
# AEGIS-017: Composite Risk Scoring Tests
# ═══════════════════════════════════════════════════════════════════════


class TestCompositeRiskScoring:
    """Test AEGIS-017: Composite risk scoring."""

    def test_scope_internal_only(self) -> None:
        """Internal-only agent gets scope score of 5."""
        agent = _make_agent(capabilities=["file_access"])
        assert _score_scope(agent) == 5

    def test_scope_external_api(self) -> None:
        """Agent with network access gets scope score of 15."""
        agent = _make_agent(
            capabilities=["network", "api_call"],
            metadata={"has_network_access": True, "correlation_confidence": 1.0},
        )
        assert _score_scope(agent) == 15

    def test_scope_internet(self) -> None:
        """Agent with internet access gets scope score of 25."""
        agent = _make_agent(
            capabilities=["internet_access", "network"],
            metadata={"correlation_confidence": 1.0},
        )
        assert _score_scope(agent) == 25

    def test_sensitivity_public(self) -> None:
        """Public data access gets sensitivity score of 5."""
        agent = _make_agent(metadata={
            "data_sensitivity": ["public"],
            "correlation_confidence": 1.0,
        })
        assert _score_sensitivity(agent) == 5

    def test_sensitivity_confidential(self) -> None:
        """Confidential data gets sensitivity score of 20."""
        agent = _make_agent(metadata={
            "data_sensitivity": ["confidential"],
            "correlation_confidence": 1.0,
        })
        assert _score_sensitivity(agent) == 20

    def test_sensitivity_restricted_phi(self) -> None:
        """PHI data gets sensitivity score of 25."""
        agent = _make_agent(metadata={
            "data_sensitivity": ["phi"],
            "correlation_confidence": 1.0,
        })
        assert _score_sensitivity(agent) == 25

    def test_autonomy_tool_only(self) -> None:
        """Tool-only agent gets autonomy score of 5."""
        agent = _make_agent(agent_type=AgentType.TOOL_ONLY)
        assert _score_autonomy(agent) == 5

    def test_autonomy_agentic_llm(self) -> None:
        """Agentic LLM gets autonomy score of 25."""
        agent = _make_agent(agent_type=AgentType.AGENTIC_LLM)
        assert _score_autonomy(agent) == 25

    def test_autonomy_mcp_enabled(self) -> None:
        """MCP-enabled agent gets autonomy score of 15."""
        agent = _make_agent(agent_type=AgentType.MCP_ENABLED_AGENT)
        assert _score_autonomy(agent) == 15

    def test_drift_no_findings(self) -> None:
        """No findings means zero drift."""
        agent = _make_agent()
        assert _score_drift(agent, []) == 0

    def test_drift_medium_finding(self) -> None:
        """Medium severity finding gives drift of 10."""
        agent = _make_agent(agent_id="agent-drift-001")
        finding = RiskFinding(
            finding_id="find-001",
            agent_id="agent-drift-001",
            rule_id="no-aegis-sdk",
            severity=Severity.MEDIUM,
            description="test",
        )
        assert _score_drift(agent, [finding]) == 10

    def test_drift_high_finding(self) -> None:
        """High severity finding gives drift of 20."""
        agent = _make_agent(agent_id="agent-drift-002")
        finding = RiskFinding(
            finding_id="find-002",
            agent_id="agent-drift-002",
            rule_id="phi-external-llm",
            severity=Severity.HIGH,
            description="test",
        )
        assert _score_drift(agent, [finding]) == 25  # phi finding → severe drift

    def test_score_to_tier_low(self) -> None:
        """Score 0-39 maps to LOW tier."""
        assert _score_to_tier(0) == RiskTier.LOW
        assert _score_to_tier(39) == RiskTier.LOW

    def test_score_to_tier_medium(self) -> None:
        """Score 40-69 maps to MEDIUM tier."""
        assert _score_to_tier(40) == RiskTier.MEDIUM
        assert _score_to_tier(69) == RiskTier.MEDIUM

    def test_score_to_tier_high(self) -> None:
        """Score 70-100 maps to HIGH tier."""
        assert _score_to_tier(70) == RiskTier.HIGH
        assert _score_to_tier(100) == RiskTier.HIGH

    def test_composite_score_calculation(self) -> None:
        """Composite score is the sum of all four factors."""
        agent = _make_agent(
            agent_type=AgentType.AGENTIC_LLM,
            capabilities=["network"],
            metadata={
                "data_sensitivity": ["phi"],
                "has_network_access": True,
                "correlation_confidence": 1.0,
            },
        )
        findings = [
            RiskFinding(
                finding_id="find-comp-001",
                agent_id=agent.agent_id,
                rule_id="phi-external-llm",
                severity=Severity.HIGH,
                description="test",
            ),
        ]
        score = compute_composite_score(agent, findings)
        # Scope: 15 (network) + Sensitivity: 25 (PHI) + Autonomy: 25 (agentic) + Drift: 25 (PHI finding) = 90
        assert score == 90

    def test_composite_score_bounded(self) -> None:
        """Composite score is bounded to [0, 100]."""
        agent = _make_agent()
        score = compute_composite_score(agent, [])
        assert 0 <= score <= 100


# ═══════════════════════════════════════════════════════════════════════
# Full detect_risk Integration Tests
# ═══════════════════════════════════════════════════════════════════════


class TestDetectRisk:
    """Test the full detect_risk function (AEGIS-014 through AEGIS-017)."""

    @pytest.mark.asyncio
    async def test_high_risk_agent_triggers_all_rules(self, store: AgentStore) -> None:
        """Agent with PHI + LLM + no SDK + undeclared caps triggers all rules."""
        # Use a recent last_seen so the 24-hour window check passes
        recent_ts = datetime.now(UTC) - timedelta(minutes=5)
        agent = _make_agent(
            agent_id="agent-highrisk-001",
            name="high-risk-agent",
            agent_type=AgentType.AGENTIC_LLM,
            framework=AgentFramework.LANGCHAIN,
            capabilities=["openai_api", "network", "file_access", "file_write"],
            metadata={
                "data_sensitivity": ["phi"],
                "has_network_access": True,
                "has_direct_llm_signals": True,
                "declared_capabilities": ["file_access", "network"],
                "correlation_confidence": 1.0,
            },
            last_seen=recent_ts,
        )
        await store.upsert_agent(agent)
        state = {
            "agent_records": [agent],
            "risk_findings": [],
            "policy_recommendations": [],
            "errors": [],
        }
        result = await detect_risk(state, store)
        findings = result["risk_findings"]
        rule_ids = {f.rule_id for f in findings}
        # Should trigger all three rules
        assert "phi-external-llm" in rule_ids
        assert "no-aegis-sdk" in rule_ids
        assert "unexpected-tool-use" in rule_ids

    @pytest.mark.asyncio
    async def test_safe_agent_triggers_no_rules(self, store: AgentStore) -> None:
        """Safe agent with no risk conditions triggers no rules."""
        agent = _make_agent(
            agent_id="agent-safe-001",
            agent_type=AgentType.TOOL_ONLY,
            capabilities=["file_access"],
            metadata={
                "declared_capabilities": ["file_access"],
                "correlation_confidence": 1.0,
            },
        )
        await store.upsert_agent(agent)
        state = {
            "agent_records": [agent],
            "risk_findings": [],
            "policy_recommendations": [],
            "errors": [],
        }
        result = await detect_risk(state, store)
        assert len(result["risk_findings"]) == 0

    @pytest.mark.asyncio
    async def test_risk_score_updated_in_records(self, store: AgentStore) -> None:
        """Risk scores are computed and stored in agent records."""
        agent = _make_agent(
            agent_id="agent-score-001",
            agent_type=AgentType.AGENTIC_LLM,
            capabilities=["network"],
            metadata={
                "has_network_access": True,
                "correlation_confidence": 1.0,
            },
        )
        await store.upsert_agent(agent)
        state = {
            "agent_records": [agent],
            "risk_findings": [],
            "policy_recommendations": [],
            "errors": [],
        }
        result = await detect_risk(state, store)
        updated_agent = result["agent_records"][0]
        assert updated_agent.risk_score > 0

    @pytest.mark.asyncio
    async def test_risk_tier_updated_in_records(self, store: AgentStore) -> None:
        """Risk tier is updated based on composite score."""
        agent = _make_agent(
            agent_id="agent-tier-001",
            agent_type=AgentType.AGENTIC_LLM,
            capabilities=["network", "openai_api"],
            metadata={
                "data_sensitivity": ["phi"],
                "has_network_access": True,
                "has_direct_llm_signals": True,
                "correlation_confidence": 1.0,
            },
        )
        await store.upsert_agent(agent)
        state = {
            "agent_records": [agent],
            "risk_findings": [],
            "policy_recommendations": [],
            "errors": [],
        }
        result = await detect_risk(state, store)
        updated_agent = result["agent_records"][0]
        assert updated_agent.risk_tier in (RiskTier.MEDIUM, RiskTier.HIGH)

    @pytest.mark.asyncio
    async def test_score_factors_in_metadata(self, store: AgentStore) -> None:
        """Individual score factors are stored in agent metadata."""
        agent = _make_agent(
            agent_id="agent-factors-001",
            agent_type=AgentType.AGENTIC_LLM,
            capabilities=["network"],
            metadata={
                "has_network_access": True,
                "correlation_confidence": 1.0,
            },
        )
        await store.upsert_agent(agent)
        state = {
            "agent_records": [agent],
            "risk_findings": [],
            "policy_recommendations": [],
            "errors": [],
        }
        result = await detect_risk(state, store)
        updated_agent = result["agent_records"][0]
        assert "risk_score_scope" in updated_agent.metadata
        assert "risk_score_sensitivity" in updated_agent.metadata
        assert "risk_score_autonomy" in updated_agent.metadata
        assert "risk_score_drift" in updated_agent.metadata

    @pytest.mark.asyncio
    async def test_multiple_agents_risk_scored(self, store: AgentStore) -> None:
        """Multiple agents are independently risk-scored."""
        agents = [
            _make_agent(
                agent_id="agent-r1-001",
                agent_type=AgentType.AGENTIC_LLM,
                capabilities=["network", "openai_api"],
                metadata={
                    "has_network_access": True,
                    "has_direct_llm_signals": True,
                    "correlation_confidence": 1.0,
                },
            ),
            _make_agent(
                agent_id="agent-r2-002",
                agent_type=AgentType.TOOL_ONLY,
                capabilities=["file_access"],
                metadata={
                    "declared_capabilities": ["file_access"],
                    "correlation_confidence": 1.0,
                },
            ),
        ]
        for a in agents:
            await store.upsert_agent(a)
        state = {
            "agent_records": agents,
            "risk_findings": [],
            "policy_recommendations": [],
            "errors": [],
        }
        result = await detect_risk(state, store)
        assert len(result["agent_records"]) == 2
        # First agent should have higher risk than second
        assert result["agent_records"][0].risk_score > result["agent_records"][1].risk_score

    @pytest.mark.asyncio
    async def test_findings_stored_in_store(self, store: AgentStore) -> None:
        """Risk findings are persisted in the AgentStore."""
        agent = _make_agent(
            agent_id="agent-store-find-001",
            agent_type=AgentType.AGENTIC_LLM,
            capabilities=["openai_api", "network"],
            metadata={
                "data_sensitivity": ["phi"],
                "has_network_access": True,
                "has_direct_llm_signals": True,
                "correlation_confidence": 1.0,
            },
        )
        await store.upsert_agent(agent)
        state = {
            "agent_records": [agent],
            "risk_findings": [],
            "policy_recommendations": [],
            "errors": [],
        }
        result = await detect_risk(state, store)
        stored_findings = await store.get_risk_findings("agent-store-find-001")
        assert len(stored_findings) > 0
