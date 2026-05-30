"""Policy Recommendation node: evidence-matched policy generation with confidence.

Generates policy recommendations with traceable evidence chains based
on risk findings.  Matches against a policy template library and
produces rationale for each recommendation.

Policy template library (maps risk rule_id to policy templates):
  - phi-external-llm → "phi-handling-v3"
      Mandatory redaction, encryption at rest, audit logging.
  - no-aegis-sdk → "audit-all-llm-calls"
      SDK integration required, call logging, anomaly detection.
  - unexpected-tool-use → "external-egress-redact"
      Egress filtering, tool allowlisting, permission boundary enforcement.

Each PolicyRecommendation includes:
  - confidence (0.0-1.0): how strongly the evidence supports this policy,
    computed as weighted average of matched rule confidences
  - evidence (list[str]): human-readable evidence chain merged from
    triggering risk findings
  - evidence_refs: finding IDs that triggered this recommendation
  - A human-readable rationale explaining the recommendation
  - Priority matching the risk severity
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from typing import Any

from rich.logging import RichHandler

from aegis_discovery.core.schemas import (
    PolicyPriority,
    PolicyRecommendation,
    RiskFinding,
    Severity,
)

# ── Logging ───────────────────────────────────────────────────────────

logger = logging.getLogger("aegis_discovery.pipeline.policy")
logger.addHandler(RichHandler(rich_tracebacks=True, markup=True))
logger.setLevel(logging.INFO)


# ═══════════════════════════════════════════════════════════════════════
# Policy Template Library
# ═══════════════════════════════════════════════════════════════════════


@dataclass(frozen=True, slots=True)
class PolicyTemplate:
    """A policy template that maps to a specific risk rule.

    Attributes:
        policy_name: Short identifier for the policy.
        description: What the policy requires.
        rationale_template: Format string for building the rationale.
        priority: Default priority level for this policy.
        base_confidence: Confidence when a single rule matches perfectly.
    """

    policy_name: str
    description: str
    rationale_template: str
    priority: PolicyPriority
    base_confidence: float = 0.90


# Maps risk rule_id to the corresponding policy template.
POLICY_TEMPLATES: dict[str, PolicyTemplate] = {
    "phi-external-llm": PolicyTemplate(
        policy_name="phi-handling-v3",
        description=(
            "Mandatory PHI handling policy requiring: (1) data redaction "
            "of all PHI/PII fields before transmission to any external "
            "service; (2) encryption at rest for all stored agent data "
            "that may contain PHI; (3) comprehensive audit logging of "
            "all data access and transmission events; (4) DLP scanning "
            "on egress traffic; (5) mandatory human review of any agent "
            "output that accesses PHI-tagged resources."
        ),
        rationale_template=(
            "Agent '{agent_name}' has been detected accessing "
            "{sensitive_tags} data and transmitting it to external LLM "
            "endpoints ({endpoints}) without evidence of redaction or "
            "encryption. This represents a direct PHI exposure risk. "
            "The phi-handling-v3 policy mandates data redaction, "
            "encryption, and audit controls to prevent unauthorized "
            "disclosure of sensitive health and personal information."
        ),
        priority=PolicyPriority.HIGH,
        base_confidence=0.95,
    ),
    "no-aegis-sdk": PolicyTemplate(
        policy_name="audit-all-llm-calls",
        description=(
            "Observability policy requiring: (1) Aegis SDK integration "
            "for all autonomous LLM agents; (2) comprehensive call "
            "logging of every LLM invocation including prompts, "
            "responses, and token usage; (3) anomaly detection for "
            "unusual agent behavior patterns; (4) real-time alerting "
            "when agents exceed their declared capability boundaries; "
            "(5) periodic audit review of agent activity logs."
        ),
        rationale_template=(
            "Agent '{agent_name}' is classified as {agent_type} with "
            "network access but operates without Aegis SDK integration, "
            "making its actions unobservable. Without the SDK, there is "
            "no way to audit LLM calls, detect prompt injection, or "
            "monitor for capability drift. The audit-all-llm-calls "
            "policy ensures all autonomous agents are brought under "
            "observability coverage."
        ),
        priority=PolicyPriority.MEDIUM,
        base_confidence=0.85,
    ),
    "unexpected-tool-use": PolicyTemplate(
        policy_name="external-egress-redact",
        description=(
            "Egress control policy requiring: (1) egress filtering to "
            "validate all outbound data against declared capabilities; "
            "(2) tool allowlisting to restrict agents to only their "
            "declared tool set; (3) permission boundary enforcement "
            "that blocks any capability not explicitly declared in the "
            "agent manifest; (4) real-time alerts when undeclared "
            "capabilities are attempted; (5) automatic revocation of "
            "undeclared capabilities pending operator review."
        ),
        rationale_template=(
            "Agent '{agent_name}' has been observed using capabilities "
            "not declared in its manifest ({undeclared_caps}). "
            "This {escalation_type} represents a potential privilege "
            "escalation or configuration drift. The "
            "external-egress-redact policy enforces capability "
            "boundaries and prevents agents from exceeding their "
            "authorized permissions."
        ),
        priority=PolicyPriority.HIGH,
        base_confidence=0.90,
    ),
}


def _severity_to_priority(severity: Severity) -> PolicyPriority:
    """Map a RiskFinding severity to a PolicyPriority."""
    mapping: dict[Severity, PolicyPriority] = {
        Severity.LOW: PolicyPriority.LOW,
        Severity.MEDIUM: PolicyPriority.MEDIUM,
        Severity.HIGH: PolicyPriority.HIGH,
        Severity.CRITICAL: PolicyPriority.CRITICAL,
    }
    return mapping.get(severity, PolicyPriority.MEDIUM)


def _build_rationale(
    template: PolicyTemplate,
    finding: RiskFinding,
    agent_name: str,
) -> str:
    """Build a specific rationale from the template and finding evidence.

    Substitutes template placeholders with evidence from the finding.
    """
    evidence_detail = finding.evidence or {}

    try:
        if finding.rule_id == "phi-external-llm":
            sensitive_tags = evidence_detail.get("phi_sensitive_tags", ["unknown"])
            endpoints = evidence_detail.get("external_llm_endpoints", ["unknown"])
            return template.rationale_template.format(
                agent_name=agent_name,
                sensitive_tags=", ".join(str(t) for t in sensitive_tags),
                endpoints=", ".join(str(e) for e in endpoints),
            )
        elif finding.rule_id == "no-aegis-sdk":
            agent_type = evidence_detail.get("agent_type", "unknown")
            return template.rationale_template.format(
                agent_name=agent_name,
                agent_type=agent_type,
            )
        elif finding.rule_id == "unexpected-tool-use":
            undeclared = evidence_detail.get("undeclared_capabilities", ["unknown"])
            is_escalation = evidence_detail.get("escalation_detected", False)
            escalation_type = (
                "privilege escalation" if is_escalation
                else "unexpected capability use"
            )
            return template.rationale_template.format(
                agent_name=agent_name,
                undeclared_caps=", ".join(str(c) for c in undeclared),
                escalation_type=escalation_type,
            )
        else:
            return template.rationale_template.format(
                agent_name=agent_name,
            )
    except (KeyError, IndexError):
        return template.rationale_template


def _compute_policy_confidence(
    template: PolicyTemplate,
    finding: RiskFinding,
) -> float:
    """Compute confidence for a policy recommendation.

    Confidence reflects how strongly the evidence supports this policy:
      - Base confidence from the template (how well the rule maps)
      - Boosted when the finding has a long evidence chain (more corroboration)
      - Reduced when the finding severity is LOW (weak signal)

    Formula:
      confidence = base_confidence
        + min(0.05, len(evidence) * 0.01)  # evidence corroboration boost
        - (0.1 if severity == LOW else 0.0)  # weak signal penalty
      Clamped to [0.0, 1.0]
    """
    confidence = template.base_confidence

    # Evidence corroboration boost: each evidence key adds 0.01, max +0.05
    evidence_count = len(finding.evidence) if isinstance(finding.evidence, dict) else len(finding.evidence)
    evidence_count += len(finding.evidence_chain) if hasattr(finding, 'evidence_chain') else 0
    confidence += min(0.05, evidence_count * 0.01)

    # Weak signal penalty
    if finding.severity == Severity.LOW:
        confidence -= 0.1

    return max(0.0, min(1.0, confidence))


def _merge_evidence_from_findings(findings: list[RiskFinding]) -> list[str]:
    """Merge evidence chains from multiple risk findings.

    De-duplicates while preserving order, and prefixes each
    evidence line with the rule_id for traceability.
    """
    merged: list[str] = []
    seen: set[str] = set()

    for finding in findings:
        # Use evidence_chain if available, otherwise format evidence dict
        lines: list[str] = []
        if hasattr(finding, 'evidence_chain') and finding.evidence_chain:
            lines = list(finding.evidence_chain)
        elif isinstance(finding.evidence, dict):
            lines = ["%s: %s" % (k, v) for k, v in finding.evidence.items()]
        elif isinstance(finding.evidence, list):
            lines = list(finding.evidence)

        for line in lines:
            prefixed = "[%s] %s" % (finding.rule_id, line)
            if prefixed not in seen:
                merged.append(prefixed)
                seen.add(prefixed)

    return merged


# ═══════════════════════════════════════════════════════════════════════
# Template application helper
# ═══════════════════════════════════════════════════════════════════════


def _apply_template(
    finding: RiskFinding,
    template: PolicyTemplate,
    agent_name: str,
    findings: list[RiskFinding],
) -> PolicyRecommendation:
    """Apply a policy template to produce a concrete recommendation.

    Encapsulates rationale building, confidence computation, priority
    resolution, evidence merging, policy-id generation, and
    construction of the final :class:`PolicyRecommendation`.
    """
    # Build the human-readable rationale
    rationale = _build_rationale(template, finding, agent_name)

    # Compute evidence-backed confidence
    confidence = _compute_policy_confidence(template, finding)

    # Resolve priority: use severity-derived priority only if it exceeds
    # the template's default priority.
    severity_priority = _severity_to_priority(finding.severity)
    _priority_order: dict[PolicyPriority, int] = {
        PolicyPriority.LOW: 0,
        PolicyPriority.MEDIUM: 1,
        PolicyPriority.HIGH: 2,
        PolicyPriority.CRITICAL: 3,
    }
    final_priority = (
        severity_priority
        if _priority_order.get(severity_priority, 0) > _priority_order.get(template.priority, 0)
        else template.priority
    )

    # Merge evidence chains from all findings for this policy
    evidence = _merge_evidence_from_findings(findings)

    # Deterministic policy ID derived from agent + rule
    policy_id = (
        "pol-%s" % hashlib.sha256(
            ("%s:%s" % (finding.agent_id, finding.rule_id)).encode()
        ).hexdigest()[:12]
    )

    return PolicyRecommendation(
        policy_id=policy_id,
        policy_name=template.policy_name,
        description=template.description,
        rationale=rationale,
        evidence=evidence,
        evidence_refs=[f.finding_id for f in findings],
        confidence=confidence,
        priority=final_priority,
    )


# ═══════════════════════════════════════════════════════════════════════
# Main recommend function (LangGraph node)
# ═══════════════════════════════════════════════════════════════════════


async def recommend(
    state: dict[str, Any],
    store: Any,
) -> dict[str, Any]:
    """LangGraph policy recommendation node.

    For each RiskFinding in the pipeline state, matches against the
    policy template library and generates a PolicyRecommendation with
    traceable evidence links and confidence scoring.

    Policy template matching:
      - "phi-external-llm" → phi-handling-v3 policy (confidence ~0.95)
      - "no-aegis-sdk" → audit-all-llm-calls policy (confidence ~0.85)
      - "unexpected-tool-use" → external-egress-redact policy (confidence ~0.90)

    If a finding's rule_id does not match any template, a generic
    policy recommendation is generated with lower confidence.

    Multiple findings for the same agent that map to the same policy
    are merged: their evidence chains are combined, and confidence
    is computed as a weighted average.

    Args:
        state: LangGraph pipeline state containing ``risk_findings``.
        store: The AgentStore to update with policy recommendations.

    Returns:
        Updated pipeline state with ``policy_recommendations`` populated.
    """
    risk_findings: list[RiskFinding] = state.get("risk_findings", [])
    policy_recommendations: list[PolicyRecommendation] = list(
        state.get("policy_recommendations", [])
    )
    agent_records: list[Any] = state.get("agent_records", [])
    errors: list[str] = state.get("errors", [])

    # Build agent name lookup for rationale generation
    agent_names: dict[str, str] = {}
    for record in agent_records:
        agent_names[record.agent_id] = record.name

    # Group findings by (agent_id, rule_id) to merge duplicate policies
    findings_by_policy: dict[tuple[str, str], list[RiskFinding]] = {}
    for finding in risk_findings:
        key = (finding.agent_id, finding.rule_id)
        if key not in findings_by_policy:
            findings_by_policy[key] = []
        findings_by_policy[key].append(finding)

    recommendation_count = 0

    for (agent_id, rule_id), findings in findings_by_policy.items():
        try:
            template = POLICY_TEMPLATES.get(rule_id)
            agent_name = agent_names.get(agent_id, agent_id)
            primary_finding = max(
                findings,
                key=lambda f: {
                    Severity.CRITICAL: 3,
                    Severity.HIGH: 2,
                    Severity.MEDIUM: 1,
                    Severity.LOW: 0,
                }.get(f.severity, 0),
            )

            if template is not None:
                recommendation = _apply_template(primary_finding, template, agent_name, findings)
            else:
                # Unknown rule_id — generate a generic recommendation
                priority = _severity_to_priority(primary_finding.severity)
                evidence = _merge_evidence_from_findings(findings)
                policy_id = (
                    "pol-%s" % hashlib.sha256(
                        ("%s:%s" % (agent_id, rule_id)).encode()
                    ).hexdigest()[:12]
                )
                recommendation = PolicyRecommendation(
                    policy_id=policy_id,
                    policy_name="review-%s" % rule_id,
                    description=(
                        "A risk finding has been generated for rule "
                        "'%s' but no specific policy "
                        "template is defined. Manual review and policy "
                        "creation is recommended." % rule_id
                    ),
                    rationale=(
                        "Agent '%s' triggered risk rule "
                        "'%s' with severity "
                        "%s. "
                        "%s No automated policy "
                        "template exists for this rule; operator review "
                        "is required to determine appropriate controls." % (
                            agent_name,
                            rule_id,
                            primary_finding.severity.value,
                            primary_finding.description,
                        )
                    ),
                    evidence=evidence,
                    evidence_refs=[f.finding_id for f in findings],
                    confidence=0.50,
                    priority=priority,
                )

            # Store the recommendation
            await store.add_policy_for_agent(agent_id, recommendation)
            policy_recommendations.append(recommendation)
            recommendation_count += 1

            logger.info(
                "Generated policy recommendation [cyan]%s[/] "
                "([green]%s[/], priority=%s, confidence=%.2f) for agent [green]%s[/]",
                recommendation.policy_id,
                recommendation.policy_name,
                recommendation.priority.value,
                recommendation.confidence,
                agent_id,
            )

        except Exception as exc:
            error_msg = (
                "Error generating policy recommendation for finding "
                "%s: %s" % (primary_finding.finding_id if findings else "unknown", exc)
            )
            errors.append(error_msg)
            logger.error(error_msg)

    logger.info(
        "Policy recommendation complete: [green]%d recommendations[/] "
        "generated for %d risk findings",
        recommendation_count,
        len(risk_findings),
    )

    return {
        **state,
        "agent_records": agent_records,
        "risk_findings": risk_findings,
        "policy_recommendations": policy_recommendations,
        "errors": errors,
    }
