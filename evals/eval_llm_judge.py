"""LLM-as-judge evaluators for the Aegis Discovery evaluation framework.

Uses an LLM to score policy recommendation quality across three
dimensions: relevance, completeness, and actionability. Each dimension
is scored on a 1-5 scale with justification.

Populated by AEGIS-022.
"""

from __future__ import annotations

import statistics
from datetime import UTC, datetime
from typing import Any

import pytest

from aegis_discovery.core.schemas import (
    PolicyPriority,
    PolicyRecommendation,
    RiskFinding,
    Severity,
)

from evals.conftest import (
    sample_phi_finding,
    sample_no_aegis_finding,
    sample_unexpected_tool_finding,
    sample_policy,
)
from evals.evaluators import EvalResult, EvalSuiteResult, LLMJudgeEvaluator


# ═══════════════════════════════════════════════════════════════════════
# Unit tests for LLMJudgeEvaluator
# ═══════════════════════════════════════════════════════════════════════


@pytest.mark.llm_judge
class TestLLMJudgeEvaluatorUnit:
    """Unit tests for the LLMJudgeEvaluator class."""

    def test_heuristic_scoring_relevant_policy(self) -> None:
        """Heuristic should score a relevant policy highly on relevance."""
        evaluator = LLMJudgeEvaluator(llm=None)
        finding = RiskFinding(
            finding_id="find-test-001",
            agent_id="agent-test",
            rule_id="phi-external-llm",
            severity=Severity.HIGH,
            description="Agent accesses PHI and calls external LLM.",
            evidence={
                "phi_sensitive_tags": ["phi", "pii"],
                "external_llm_endpoints": ["api.openai.com"],
            },
            timestamp=datetime(2026, 5, 1, tzinfo=UTC),
        )
        policy = PolicyRecommendation(
            policy_id="pol-test-001",
            policy_name="phi-handling-v3",
            description=(
                "Mandatory PHI handling policy requiring data redaction, "
                "encryption at rest, audit logging, and DLP scanning."
            ),
            rationale=(
                "Agent accesses PHI data and transmits it to external LLM "
                "endpoints without redaction. This policy mandates safeguards."
            ),
            evidence_refs=["find-test-001"],
            priority=PolicyPriority.HIGH,
        )
        scores = evaluator._score_heuristic(finding, policy)
        assert scores["relevance"] >= 4
        assert scores["completeness"] >= 3
        assert scores["actionability"] >= 3

    def test_heuristic_scoring_irrelevant_policy(self) -> None:
        """Heuristic should score an irrelevant policy low on relevance."""
        evaluator = LLMJudgeEvaluator(llm=None)
        finding = RiskFinding(
            finding_id="find-test-002",
            agent_id="agent-test",
            rule_id="phi-external-llm",
            severity=Severity.HIGH,
            description="Agent accesses PHI and calls external LLM.",
            evidence={"phi_sensitive_tags": ["phi"]},
            timestamp=datetime(2026, 5, 1, tzinfo=UTC),
        )
        policy = PolicyRecommendation(
            policy_id="pol-test-002",
            policy_name="unrelated-policy",
            description="A generic policy with no specific actions.",
            rationale="Some rationale.",
            evidence_refs=[],
            priority=PolicyPriority.LOW,
        )
        scores = evaluator._score_heuristic(finding, policy)
        assert scores["relevance"] <= 3

    def test_evaluate_returns_eval_result(self) -> None:
        """evaluate() should return an EvalResult object."""
        evaluator = LLMJudgeEvaluator(llm=None)
        finding = RiskFinding(
            finding_id="find-eval-001",
            agent_id="agent-eval",
            rule_id="no-aegis-sdk",
            severity=Severity.MEDIUM,
            description="No Aegis SDK.",
            evidence={"agent_type": "agentic_llm"},
            timestamp=datetime(2026, 5, 1, tzinfo=UTC),
        )
        policy = PolicyRecommendation(
            policy_id="pol-eval-001",
            policy_name="audit-all-llm-calls",
            description="SDK integration required with call logging.",
            rationale="Agent is autonomous without observability.",
            evidence_refs=["find-eval-001"],
            priority=PolicyPriority.MEDIUM,
        )
        result = evaluator.evaluate(
            node_name="recommend_policy",
            input_data=(finding, policy),
            expected={"relevance": 3, "completeness": 3, "actionability": 3},
        )
        assert isinstance(result, EvalResult)
        assert result.node == "recommend_policy"

    def test_evaluate_rejects_bad_input_format(self) -> None:
        """evaluate() should fail gracefully with incorrect input format."""
        evaluator = LLMJudgeEvaluator(llm=None)
        result = evaluator.evaluate(
            node_name="recommend_policy",
            input_data="not a tuple",
            expected={},
        )
        assert isinstance(result, EvalResult)
        assert not result.passed


# ═══════════════════════════════════════════════════════════════════════
# Integration tests with actual policy templates
# ═══════════════════════════════════════════════════════════════════════


@pytest.mark.llm_judge
class TestLLMJudgePolicyTemplates:
    """Test LLM judge scoring against the actual policy template library."""

    def test_phi_handling_v3_relevance(self) -> None:
        """phi-handling-v3 policy should score high on relevance for phi-external-llm."""
        evaluator = LLMJudgeEvaluator(llm=None)
        finding = RiskFinding(
            finding_id="find-phi-judge",
            agent_id="agent-phi",
            rule_id="phi-external-llm",
            severity=Severity.HIGH,
            description="Agent sends PHI to external LLM.",
            evidence={
                "phi_sensitive_tags": ["phi"],
                "external_llm_endpoints": ["api.openai.com"],
            },
            timestamp=datetime(2026, 5, 1, tzinfo=UTC),
        )
        policy = PolicyRecommendation(
            policy_id="pol-phi-judge",
            policy_name="phi-handling-v3",
            description=(
                "Mandatory PHI handling policy requiring: (1) data redaction "
                "of all PHI/PII fields before transmission; (2) encryption at rest; "
                "(3) audit logging; (4) DLP scanning; (5) human review."
            ),
            rationale=(
                "Agent accesses PHI data and transmits it to external LLM "
                "endpoints without redaction or encryption. The phi-handling-v3 "
                "policy mandates controls to prevent unauthorized disclosure."
            ),
            evidence_refs=["find-phi-judge"],
            priority=PolicyPriority.HIGH,
        )
        result = evaluator.evaluate(
            node_name="recommend_policy",
            input_data=(finding, policy),
            expected={"relevance": 4, "completeness": 3, "actionability": 3},
        )
        assert result.passed, f"Failed: {result.details}"

    def test_audit_all_llm_calls_relevance(self) -> None:
        """audit-all-llm-calls policy should score high for no-aegis-sdk."""
        evaluator = LLMJudgeEvaluator(llm=None)
        finding = RiskFinding(
            finding_id="find-no-aegis-judge",
            agent_id="agent-no-aegis",
            rule_id="no-aegis-sdk",
            severity=Severity.MEDIUM,
            description="Autonomous agent without Aegis SDK.",
            evidence={
                "agent_type": "agentic_llm",
                "missing_observability_signals": [
                    "No Aegis SDK imports found",
                ],
            },
            timestamp=datetime(2026, 5, 1, tzinfo=UTC),
        )
        policy = PolicyRecommendation(
            policy_id="pol-no-aegis-judge",
            policy_name="audit-all-llm-calls",
            description=(
                "Observability policy requiring: (1) Aegis SDK integration; "
                "(2) call logging; (3) anomaly detection; (4) alerting."
            ),
            rationale=(
                "Agent is agentic_llm with network access but operates "
                "without Aegis SDK, making actions unobservable."
            ),
            evidence_refs=["find-no-aegis-judge"],
            priority=PolicyPriority.MEDIUM,
        )
        result = evaluator.evaluate(
            node_name="recommend_policy",
            input_data=(finding, policy),
            expected={"relevance": 4, "completeness": 3, "actionability": 3},
        )
        assert result.passed, f"Failed: {result.details}"

    def test_external_egress_redact_relevance(self) -> None:
        """external-egress-redact policy should score high for unexpected-tool-use."""
        evaluator = LLMJudgeEvaluator(llm=None)
        finding = RiskFinding(
            finding_id="find-tool-judge",
            agent_id="agent-tool",
            rule_id="unexpected-tool-use",
            severity=Severity.HIGH,
            description="Agent uses undeclared write capability.",
            evidence={
                "declared_capabilities": ["file_access"],
                "observed_capabilities": ["file_access", "file_write"],
                "undeclared_capabilities": ["file_write"],
                "escalation_detected": True,
            },
            timestamp=datetime(2026, 5, 1, tzinfo=UTC),
        )
        policy = PolicyRecommendation(
            policy_id="pol-tool-judge",
            policy_name="external-egress-redact",
            description=(
                "Egress control policy requiring: (1) egress filtering; "
                "(2) tool allowlisting; (3) permission boundary enforcement."
            ),
            rationale=(
                "Agent uses capabilities not declared in manifest, representing "
                "a privilege escalation. The policy enforces capability boundaries."
            ),
            evidence_refs=["find-tool-judge"],
            priority=PolicyPriority.HIGH,
        )
        result = evaluator.evaluate(
            node_name="recommend_policy",
            input_data=(finding, policy),
            expected={"relevance": 4, "completeness": 3, "actionability": 3},
        )
        assert result.passed, f"Failed: {result.details}"


# ═══════════════════════════════════════════════════════════════════════
# Aggregate statistics
# ═══════════════════════════════════════════════════════════════════════


@pytest.mark.llm_judge
class TestLLMJudgeAggregateStats:
    """Tests for aggregate statistics computation across test sets."""

    def test_mean_and_std_dev_computed(self) -> None:
        """Mean and standard deviation should be computed across a test set."""
        evaluator = LLMJudgeEvaluator(llm=None)
        scores_data = []

        test_set = [
            ("phi-external-llm", "phi-handling-v3"),
            ("no-aegis-sdk", "audit-all-llm-calls"),
            ("unexpected-tool-use", "external-egress-redact"),
        ]

        for rule_id, policy_name in test_set:
            finding = RiskFinding(
                finding_id=f"find-agg-{rule_id}",
                agent_id="agent-agg",
                rule_id=rule_id,
                severity=Severity.HIGH if rule_id != "no-aegis-sdk" else Severity.MEDIUM,
                description=f"Test finding for {rule_id}",
                evidence={},
                timestamp=datetime(2026, 5, 1, tzinfo=UTC),
            )
            policy = PolicyRecommendation(
                policy_id=f"pol-agg-{rule_id}",
                policy_name=policy_name,
                description="Test policy with required controls and enforcement.",
                rationale=f"Agent triggered {rule_id}, requiring {policy_name}.",
                evidence_refs=[f"find-agg-{rule_id}"],
                priority=PolicyPriority.HIGH,
            )
            scores = evaluator._score_heuristic(finding, policy)
            scores_data.append(scores)

        # Compute mean and std for each dimension
        for dim in ("relevance", "completeness", "actionability"):
            values = [s[dim] for s in scores_data]
            mean = statistics.mean(values)
            stdev = statistics.stdev(values) if len(values) > 1 else 0.0
            assert 1.0 <= mean <= 5.0, f"{dim} mean out of range: {mean}"
            assert stdev >= 0.0, f"{dim} stdev negative: {stdev}"
