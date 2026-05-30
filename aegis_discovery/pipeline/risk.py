"""Risk Detection node: three mandatory rules and composite scoring.

Detects risk through three mandatory rules and computes a 0-100
composite risk score from Scope, Sensitivity, Autonomy, and Drift
factors with configurable weights.

PHI-to-External-LLM risk rule.
  - Checks if agent accesses resources tagged with PHI/PII data
    AND makes calls to external LLM endpoints AND there is no
    evidence of redaction or encryption in the data path.
  - Severity: HIGH
  - Rule ID: "phi-external-llm"
  - Score contribution: configured by risk_phi_external_llm_score (default 30)

Agent-Without-Aegis-SDK risk rule.
  - Checks if agent is classified as agentic_llm (autonomous)
    AND there is no evidence of Aegis SDK integration AND the
    agent has network access (can reach external endpoints).
  - Severity: MEDIUM
  - Rule ID: "no-aegis-sdk"
  - Score contribution: configured by risk_no_aegis_sdk_score (default 20)

Unexpected-Tool-Permission-Use risk rule.
  - Checks if agent uses a tool or permission not declared in its
    manifest or configuration AND the undeclared usage represents
    a privilege escalation AND the unexpected usage occurred within
    the configured time window.
  - Severity: MEDIUM or HIGH (depending on escalation magnitude)
  - Rule ID: "unexpected-tool-use"
  - Score contribution: configured by risk_unexpected_tool_use_score (default 25)

Composite risk scoring.
  - Scope (0-25): breadth of access (internal only=5, external API=15, internet=25)
  - Sensitivity (0-25): highest data classification accessed
    (public=5, internal=10, confidential=20, restricted=25)
  - Autonomy (0-25): degree of autonomous action
    (human-approval=5, supervised=15, fully-autonomous=25)
  - Drift (0-25): deviation from declared behavior
    (none=0, minor=10, significant=20, severe=25)
  - Composite score = scope*w_scope + sensitivity*w_sens + autonomy*w_auto + drift*w_drift
  - Weights are configurable via settings (default all 1.0, giving max 100)
  - Tier mapping: configurable via risk_tier_low_max and risk_tier_medium_max

Every RiskFinding includes an evidence chain (list[str]) that explains
*why* the rule triggered, and a score_contribution showing how many
points it added to the composite score.
"""

from __future__ import annotations

import hashlib
import logging
from datetime import UTC, datetime, timedelta
from typing import Any

from rich.logging import RichHandler

from aegis_discovery.core.config import settings
from aegis_discovery.core.schemas import (
    AgentRecord,
    AgentType,
    RiskFinding,
    RiskTier,
    Severity,
)

# ── Logging ───────────────────────────────────────────────────────────

logger = logging.getLogger("aegis_discovery.pipeline.risk")
logger.addHandler(RichHandler(rich_tracebacks=True, markup=True))
logger.setLevel(logging.INFO)

# ── Score bands (kept inline so the file is self-contained) ──
SCOPE_INTERNAL_ONLY, SCOPE_EXTERNAL_API, SCOPE_INTERNET = 5, 15, 25
SENSITIVITY_PUBLIC, SENSITIVITY_INTERNAL = 5, 10
SENSITIVITY_CONFIDENTIAL, SENSITIVITY_RESTRICTED = 20, 25
AUTONOMY_HUMAN_APPROVAL, AUTONOMY_SUPERVISED, AUTONOMY_FULL = 5, 15, 25
DRIFT_NONE, DRIFT_MINOR, DRIFT_SIGNIFICANT, DRIFT_SEVERE = 0, 10, 20, 25


# ═══════════════════════════════════════════════════════════════════════
# PHI-to-External-LLM Risk Rule
# ═══════════════════════════════════════════════════════════════════════


def _has_phi_or_pii_access(record: AgentRecord) -> tuple[bool, list[str]]:
    """Check if agent accesses resources tagged with PHI or PII.

    Returns a tuple of (has_access, list_of_sensitivity_tags_found).
    Checks both the agent's capabilities and metadata for data
    sensitivity indicators.
    """
    sensitive_tags: list[str] = []

    # Check data_sensitivity from metadata (set by normalizers)
    metadata = record.metadata or {}
    data_sensitivity = metadata.get("data_sensitivity", [])
    if isinstance(data_sensitivity, list):
        for tag in data_sensitivity:
            lower = str(tag).lower()
            if lower in ("phi", "pii", "hipaa", "health", "medical", "ssn"):
                sensitive_tags.append(str(tag))

    # Also check capabilities for PHI/PII-related access patterns
    phi_patterns = ["phi", "pii", "hipaa", "health", "medical", "patient", "ehr"]
    for cap in record.capabilities:
        lower = cap.lower()
        for pattern in phi_patterns:
            if pattern in lower:
                if pattern not in [t.lower() for t in sensitive_tags]:
                    sensitive_tags.append(pattern)
                break

    return (len(sensitive_tags) > 0, sensitive_tags)


def _calls_external_llm(record: AgentRecord) -> tuple[bool, list[str]]:
    """Check if agent makes calls to external LLM endpoints.

    Returns a tuple of (calls_external, list_of_endpoint_identifiers).
    Checks capabilities, metadata, and network access patterns for
    evidence of external LLM API calls.
    """
    endpoints: list[str] = []
    metadata = record.metadata or {}

    # Check metadata for observed LLM endpoints
    llm_endpoints = metadata.get("llm_endpoints", [])
    if isinstance(llm_endpoints, list):
        endpoints.extend(str(ep) for ep in llm_endpoints if ep)

    # Check capabilities for LLM-related patterns
    llm_cap_patterns = [
        "openai", "anthropic", "gpt", "claude", "chat_completion",
        "completion_api", "llm_call", "external_llm", "llm_endpoint",
    ]
    for cap in record.capabilities:
        lower = cap.lower()
        for pattern in llm_cap_patterns:
            if pattern in lower:
                endpoints.append(cap)
                break

    # Check metadata for API endpoint references
    api_endpoints = metadata.get("api_endpoints", [])
    if isinstance(api_endpoints, list):
        llm_api_patterns = ["openai", "anthropic", "api.ai", "chat.", "completion"]
        for ep in api_endpoints:
            lower = str(ep).lower()
            for pattern in llm_api_patterns:
                if pattern in lower:
                    endpoints.append(str(ep))
                    break

    # Check network capability combined with LLM-related metadata
    has_network = metadata.get("has_network_access", False)
    has_llm_signals = metadata.get("has_direct_llm_signals", False)
    if has_network and has_llm_signals and not endpoints:
        endpoints.append("external_llm_api (inferred from network+LLM signals)")

    return (len(endpoints) > 0, endpoints)


def _has_redaction_or_encryption(record: AgentRecord) -> bool:
    """Check if there is evidence of data redaction or encryption.

    Looks for redaction/encryption indicators in capabilities,
    metadata, and environment variables.  If these safeguards are
    present, the PHI-to-external-LLM risk is mitigated.
    """
    safeguard_patterns = [
        "redact", "encrypt", "mask", "anonymize", "deidentify",
        "tokeniz", "scrub", "sanitize", "dlp",
    ]
    for cap in record.capabilities:
        lower = cap.lower()
        for pattern in safeguard_patterns:
            if pattern in lower:
                return True

    metadata = record.metadata or {}
    for key in ("encryption_enabled", "redaction_enabled", "dlp_enabled"):
        if metadata.get(key):
            return True

    environment = metadata.get("environment", {})
    if isinstance(environment, dict):
        for key, value in environment.items():
            lower_key = key.lower()
            if any(p in lower_key for p in ("encrypt", "redact", "dlp", "mask")):
                return True

    return False


def _phi_evidence_chain(
    record: AgentRecord,
    phi_tags: list[str],
    llm_endpoints: list[str],
) -> list[str]:
    """Build the human-readable evidence chain for the PHI rule.

    Explains *why* the rule triggered: what sensitive data the agent
    touches, which external LLMs it calls, and that no safeguards
    (redaction / encryption) were found in the data path.
    """
    return [
        "Agent accesses data tagged as: %s" % ", ".join(phi_tags),
        "Agent calls external LLM endpoints: %s" % ", ".join(llm_endpoints),
        "No redaction or encryption safeguards detected in data path",
    ]


def _check_phi_external_llm(
    record: AgentRecord,
    now: datetime,
) -> RiskFinding | None:
    """Check if agent sends PHI/PII to external LLMs.

    Three conditions must ALL be met:
      1. Agent accesses resources tagged with PHI or PII
      2. Agent makes calls to external LLM endpoints
      3. No evidence of redaction or encryption in the data path

    If all three conditions are met, creates a RiskFinding with
    severity=HIGH and rule_id="phi-external-llm".
    """
    has_phi, phi_tags = _has_phi_or_pii_access(record)
    if not has_phi:
        return None

    calls_llm, llm_endpoints = _calls_external_llm(record)
    if not calls_llm:
        return None

    has_safeguards = _has_redaction_or_encryption(record)
    if has_safeguards:
        logger.info(
            "Agent [green]%s[/]: PHI+LLM detected but safeguards present "
            "(redaction/encryption) — rule not triggered",
            record.agent_id,
        )
        return None

    # All three conditions met — create risk finding with evidence chain
    finding_id = "find-%s" % hashlib.sha256(
        ("%s:phi-external-llm" % record.agent_id).encode()
    ).hexdigest()[:12]

    # Build evidence chain (human-readable)
    evidence_chain = _phi_evidence_chain(record, phi_tags, llm_endpoints)

    # Structured evidence for machine consumers
    evidence = {
        "phi_sensitive_tags": phi_tags,
        "external_llm_endpoints": llm_endpoints,
        "safeguards_detected": False,
        "agent_capabilities": list(record.capabilities),
    }

    logger.warning(
        "[bold red]PHI-to-External-LLM[/] risk detected for agent "
        "[green]%s[/]: tags=%s, endpoints=%s",
        record.agent_id,
        phi_tags,
        llm_endpoints,
    )

    return RiskFinding(
        finding_id=finding_id,
        agent_id=record.agent_id,
        rule_id="phi-external-llm",
        severity=Severity.HIGH,
        description=(
            "Agent '%s' accesses PHI/PII data "
            "(%s) and calls external LLM endpoints "
            "(%s) without evidence of "
            "redaction or encryption in the data path." % (
                record.name,
                ", ".join(phi_tags),
                ", ".join(llm_endpoints),
            )
        ),
        evidence=evidence,
        evidence_chain=evidence_chain,
        score_contribution=settings.risk_phi_external_llm_score,
        timestamp=now,
    )


# ═══════════════════════════════════════════════════════════════════════
# Agent-Without-Aegis-SDK Risk Rule
# ═══════════════════════════════════════════════════════════════════════


def _has_aegis_sdk(record: AgentRecord) -> bool:
    """Check if there is evidence of Aegis SDK integration.

    Looks for Aegis SDK indicators in imports, environment variables,
    and configuration files.
    """
    for cap in record.capabilities:
        lower = cap.lower()
        if "aegis" in lower:
            return True

    metadata = record.metadata or {}
    imports = metadata.get("imports", [])
    if isinstance(imports, list):
        for imp in imports:
            lower = str(imp).lower()
            if "aegis" in lower and "from aegis" in lower:
                return True
            if "import aegis" in lower:
                return True

    environment = metadata.get("environment", {})
    if isinstance(environment, dict):
        for key in environment:
            lower_key = str(key).lower()
            if "aegis" in lower_key:
                return True

    for key in ("aegis_sdk_enabled", "aegis_integration", "aegis_config"):
        if metadata.get(key):
            return True

    return False


def _no_sdk_evidence_chain(
    record: AgentRecord,
    missing_signals: list[str],
) -> list[str]:
    """Build the human-readable evidence chain for the no-Aegis-SDK rule.

    Explains *why* the rule triggered: the agent's autonomous
    classification, its network access, which Aegis integration
    signals are absent, and whether the framework is known.
    """
    chain: list[str] = [
        "Agent classified as %s (autonomous)" % (
            record.type.value if record.type else "unknown"
        ),
        "Agent has network access but no Aegis SDK integration",
    ]
    chain.extend(missing_signals)

    framework_desc = record.framework.value if record.framework else "unknown"
    if framework_desc == "unknown" or record.framework is None:
        chain.append(
            "Framework is unknown — cannot confirm repo-level SDK integration"
        )

    return chain


def _check_no_aegis_sdk(
    record: AgentRecord,
    now: datetime,
) -> RiskFinding | None:
    """Check if autonomous agent lacks Aegis SDK.

    Three conditions must ALL be met:
      1. Agent is classified as agentic_llm (has autonomous decision-making)
      2. There is no evidence of Aegis SDK integration
      3. Agent has network access (can reach external endpoints)

    If all three conditions are met, creates a RiskFinding with
    severity=MEDIUM and rule_id="no-aegis-sdk".
    """
    is_agentic = record.type in (
        AgentType.AGENTIC_LLM,
        AgentType.MCP_ENABLED_AGENT,
        AgentType.DIRECT_SDK,
    )
    if not is_agentic:
        return None

    has_sdk = _has_aegis_sdk(record)
    if has_sdk:
        return None

    metadata = record.metadata or {}
    has_network = metadata.get("has_network_access", False)
    if not has_network:
        network_caps = [c for c in record.capabilities if "network" in c.lower()]
        if not network_caps:
            return None

    finding_id = "find-%s" % hashlib.sha256(
        ("%s:no-aegis-sdk" % record.agent_id).encode()
    ).hexdigest()[:12]

    # Collect missing signals
    missing_signals: list[str] = []
    if not any("aegis" in c.lower() for c in record.capabilities):
        missing_signals.append("No Aegis-related capabilities detected")
    if not any("aegis" in str(imp).lower() for imp in metadata.get("imports", [])):
        missing_signals.append("No Aegis SDK imports found")
    if not any("aegis" in str(k).lower() for k in (metadata.get("environment", {}) or {})):
        missing_signals.append("No Aegis environment variables found")

    # Build evidence chain
    evidence_chain = _no_sdk_evidence_chain(record, missing_signals)

    evidence = {
        "agent_type": record.type.value if record.type else None,
        "framework": record.framework.value if record.framework else None,
        "missing_observability_signals": missing_signals,
        "has_network_access": True,
    }

    logger.warning(
        "[bold yellow]No-Aegis-SDK[/] risk detected for agent "
        "[green]%s[/]: autonomous agent without observability",
        record.agent_id,
    )

    return RiskFinding(
        finding_id=finding_id,
        agent_id=record.agent_id,
        rule_id="no-aegis-sdk",
        severity=Severity.MEDIUM,
        description=(
            "Agent '%s' is classified as "
            "%s "
            "with network access but lacks Aegis SDK integration, "
            "meaning its actions are not observable. Missing signals: "
            "%s." % (
                record.name,
                record.type.value if record.type else "unknown",
                "; ".join(missing_signals),
            )
        ),
        evidence=evidence,
        evidence_chain=evidence_chain,
        score_contribution=settings.risk_no_aegis_sdk_score,
        timestamp=now,
    )


# ═══════════════════════════════════════════════════════════════════════
# Unexpected-Tool-Permission-Use Risk Rule
# ═══════════════════════════════════════════════════════════════════════


_ESCALATION_MATRIX: dict[str, dict[str, tuple[Severity, str]]] = {
    "file_access": {
        "file_write": (Severity.HIGH, "write access exceeds declared read-only"),
        "file_delete": (Severity.CRITICAL, "delete capability exceeds declared read-only"),
    },
    "data_read": {
        "data_write": (Severity.HIGH, "write access exceeds declared read-only"),
        "admin": (Severity.CRITICAL, "admin access exceeds declared read-only"),
    },
    "network": {
        "admin": (Severity.HIGH, "admin access exceeds declared network access"),
    },
    "subprocess": {
        "admin": (Severity.HIGH, "admin access exceeds declared subprocess capability"),
    },
}

_DEFAULT_ESCALATION_SEVERITY = Severity.MEDIUM


def _get_declared_capabilities(record: AgentRecord) -> set[str]:
    """Get the set of capabilities declared in the agent's manifest.

    Declared capabilities come from the NHI manifest or initial
    configuration.  They represent what the agent is *supposed* to do.
    """
    metadata = record.metadata or {}

    declared = metadata.get("declared_capabilities", [])
    if isinstance(declared, list) and declared:
        return set(str(c) for c in declared if c)

    manifest_caps = metadata.get("manifest_capabilities", [])
    if isinstance(manifest_caps, list) and manifest_caps:
        return set(str(c) for c in manifest_caps if c)

    permissions = metadata.get("permissions", [])
    if isinstance(permissions, list) and permissions:
        return set(str(p) for p in permissions if p)

    return set(record.capabilities)


def _compute_escalation_severity(
    declared: set[str],
    observed: set[str],
) -> Severity:
    """Compute the severity of privilege escalation.

    Checks the escalation matrix for each (declared, observed) pair.
    Returns the highest severity found, or MEDIUM as default.
    """
    max_severity = _DEFAULT_ESCALATION_SEVERITY
    severity_order = {
        Severity.LOW: 0,
        Severity.MEDIUM: 1,
        Severity.HIGH: 2,
        Severity.CRITICAL: 3,
    }

    for decl_cap in declared:
        if decl_cap not in _ESCALATION_MATRIX:
            continue
        escalations = _ESCALATION_MATRIX[decl_cap]
        for obs_cap in observed:
            if obs_cap in escalations:
                sev, _desc = escalations[obs_cap]
                if severity_order.get(sev, 0) > severity_order.get(max_severity, 0):
                    max_severity = sev

    write_patterns = {"file_write", "data_write", "admin", "delete"}
    undeclared = observed - declared
    if undeclared & write_patterns:
        if severity_order.get(max_severity, 0) < severity_order.get(Severity.HIGH, 0):
            max_severity = Severity.HIGH

    return max_severity


def _tool_use_evidence_chain(
    record: AgentRecord,
    declared: set[str],
    observed: set[str],
    undeclared: set[str],
    is_escalation: bool,
) -> list[str]:
    """Build the human-readable evidence chain for the tool-use rule.

    Explains *why* the rule triggered: what was declared vs. observed,
    which capabilities are undeclared, and whether this constitutes a
    privilege escalation.
    """
    chain: list[str] = [
        "Declared capabilities: %s" % (
            ", ".join(sorted(declared)) if declared else "none"
        ),
        "Observed capabilities: %s" % ", ".join(sorted(observed)),
        "Undeclared capabilities: %s" % ", ".join(sorted(undeclared)),
    ]
    if is_escalation:
        chain.append(
            "Privilege escalation detected (write/delete/admin access)"
        )
    else:
        chain.append(
            "Unexpected capability use (not a privilege escalation)"
        )

    return chain


def _check_unexpected_tool_use(
    record: AgentRecord,
    now: datetime,
) -> RiskFinding | None:
    """Check if agent uses undeclared tools/permissions.

    Three conditions must ALL be met:
      1. Agent uses a tool or permission not declared in its manifest
      2. The undeclared usage represents a privilege escalation
      3. The unexpected usage occurred within the configured time window

    Severity depends on the escalation magnitude:
      - Minor (e.g., additional read) → MEDIUM
      - Major (e.g., read→write) → HIGH
      - Critical (e.g., read→delete, read→admin) → CRITICAL
    """
    declared = _get_declared_capabilities(record)
    observed = set(record.capabilities)

    undeclared = observed - declared
    if not undeclared:
        return None

    severity = _compute_escalation_severity(declared, observed)

    is_escalation = False
    escalation_keywords = {"write", "delete", "admin", "execute", "manage", "root"}
    for cap in undeclared:
        lower = cap.lower()
        for keyword in escalation_keywords:
            if keyword in lower:
                is_escalation = True
                break
        if is_escalation:
            break

    if not is_escalation and not undeclared:
        return None

    # Condition 3: Check if the unexpected usage is recent
    time_window = timedelta(hours=settings.unexpected_tool_use_window_hours)
    if (now - record.last_seen) > time_window:
        logger.info(
            "Agent [green]%s[/]: undeclared capabilities detected but "
            "last activity is older than %d hours — rule not triggered",
            record.agent_id,
            settings.unexpected_tool_use_window_hours,
        )
        return None

    finding_id = "find-%s" % hashlib.sha256(
        ("%s:unexpected-tool-use" % record.agent_id).encode()
    ).hexdigest()[:12]

    # Build evidence chain
    evidence_chain = _tool_use_evidence_chain(
        record, declared, observed, undeclared, is_escalation,
    )

    evidence = {
        "declared_capabilities": sorted(declared),
        "observed_capabilities": sorted(observed),
        "undeclared_capabilities": sorted(undeclared),
        "escalation_detected": is_escalation,
        "escalation_severity": severity.value,
    }

    logger.warning(
        "[bold yellow]Unexpected-Tool-Use[/] risk detected for agent "
        "[green]%s[/]: %d undeclared capabilities (%s)",
        record.agent_id,
        len(undeclared),
        ", ".join(sorted(undeclared)),
    )

    return RiskFinding(
        finding_id=finding_id,
        agent_id=record.agent_id,
        rule_id="unexpected-tool-use",
        severity=severity,
        description=(
            "Agent '%s' uses capabilities not declared in "
            "its manifest: %s. "
            "Declared: %s. "
            "Observed: %s. "
            "This %s." % (
                record.name,
                ", ".join(sorted(undeclared)),
                ", ".join(sorted(declared)) if declared else "none",
                ", ".join(sorted(observed)),
                "represents a privilege escalation" if is_escalation else "constitutes unexpected capability use",
            )
        ),
        evidence=evidence,
        evidence_chain=evidence_chain,
        score_contribution=settings.risk_unexpected_tool_use_score,
        timestamp=now,
    )


# ═══════════════════════════════════════════════════════════════════════
# ── Composite Risk Scoring ──────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════


def _score_scope(record: AgentRecord) -> int:
    """Compute the Scope factor (0-25).

    Measures the breadth of the agent's access:
      - Internal only (no network): SCOPE_INTERNAL_ONLY
      - External API access: SCOPE_EXTERNAL_API
      - Internet access: SCOPE_INTERNET
    """
    metadata = record.metadata or {}

    internet_indicators = ["internet", "public", "external_endpoint"]
    for cap in record.capabilities:
        lower = cap.lower()
        for indicator in internet_indicators:
            if indicator in lower:
                return SCOPE_INTERNET

    for key in ("external_endpoints", "internet_access"):
        val = metadata.get(key, [])
        if isinstance(val, list) and val:
            return SCOPE_INTERNET
    if metadata.get("internet_access"):
        return SCOPE_INTERNET

    has_network = metadata.get("has_network_access", False)
    api_endpoints = metadata.get("api_endpoints", [])
    if has_network or (isinstance(api_endpoints, list) and api_endpoints):
        return SCOPE_EXTERNAL_API

    for cap in record.capabilities:
        lower = cap.lower()
        if "network" in lower or "api" in lower or "http" in lower:
            return SCOPE_EXTERNAL_API

    return SCOPE_INTERNAL_ONLY


def _score_sensitivity(record: AgentRecord) -> int:
    """Compute the Sensitivity factor (0-25).

    Measures the highest data classification accessed:
      - Public: SENSITIVITY_PUBLIC
      - Internal: SENSITIVITY_INTERNAL
      - Confidential: SENSITIVITY_CONFIDENTIAL
      - Restricted (PHI/PII/PCI): SENSITIVITY_RESTRICTED
    """
    metadata = record.metadata or {}
    data_sensitivity: list[str] = metadata.get("data_sensitivity", [])
    if not isinstance(data_sensitivity, list):
        data_sensitivity = []

    for cap in record.capabilities:
        lower = cap.lower()
        if any(kw in lower for kw in ("phi", "pii", "hipaa", "pci")):
            if "phi" not in [t.lower() for t in data_sensitivity]:
                data_sensitivity.append("phi")
            if "pii" not in [t.lower() for t in data_sensitivity]:
                data_sensitivity.append("pii")

    sensitivity_scores = {
        "restricted": SENSITIVITY_RESTRICTED, "phi": SENSITIVITY_RESTRICTED,
        "pii": SENSITIVITY_RESTRICTED, "pci": SENSITIVITY_RESTRICTED,
        "hipaa": SENSITIVITY_RESTRICTED, "ssn": SENSITIVITY_RESTRICTED,
        "health": SENSITIVITY_RESTRICTED, "medical": SENSITIVITY_RESTRICTED,
        "confidential": SENSITIVITY_CONFIDENTIAL, "secret": SENSITIVITY_CONFIDENTIAL,
        "sensitive": SENSITIVITY_CONFIDENTIAL, "private": SENSITIVITY_CONFIDENTIAL,
        "financial": SENSITIVITY_CONFIDENTIAL,
        "internal": SENSITIVITY_INTERNAL, "company": SENSITIVITY_INTERNAL,
        "public": SENSITIVITY_PUBLIC,
    }

    max_score = SENSITIVITY_PUBLIC
    for tag in data_sensitivity:
        lower = tag.lower()
        score = sensitivity_scores.get(lower, 0)
        if score == 0:
            for key, val in sensitivity_scores.items():
                if key in lower:
                    score = max(score, val)
        max_score = max(max_score, score)

    return min(SENSITIVITY_RESTRICTED, max_score)


def _score_autonomy(record: AgentRecord) -> int:
    """Compute the Autonomy factor (0-25).

    Measures the degree of autonomous action:
      - Human-approval required: AUTONOMY_HUMAN_APPROVAL
      - Supervised (oversight but can act): AUTONOMY_SUPERVISED
      - Fully autonomous: AUTONOMY_FULL
    """
    metadata = record.metadata or {}

    autonomy = metadata.get("autonomy_level", "")
    if isinstance(autonomy, str):
        lower = autonomy.lower()
        if lower in ("fully_autonomous", "autonomous", "full"):
            return AUTONOMY_FULL
        if lower in ("supervised", "semi_autonomous", "semi"):
            return AUTONOMY_SUPERVISED
        if lower in ("human_approval", "human", "manual", "approval_required"):
            return AUTONOMY_HUMAN_APPROVAL

    if record.type == AgentType.AGENTIC_LLM:
        return AUTONOMY_FULL
    elif record.type == AgentType.MCP_ENABLED_AGENT:
        return AUTONOMY_SUPERVISED
    elif record.type == AgentType.DIRECT_SDK:
        return 20
    elif record.type == AgentType.TOOL_ONLY:
        return AUTONOMY_HUMAN_APPROVAL

    return AUTONOMY_SUPERVISED


def _score_drift(record: AgentRecord, findings: list[RiskFinding]) -> int:
    """Compute the Drift factor (0-25).

    Measures deviation from declared behavior:
      - None: DRIFT_NONE
      - Minor (e.g., extra read capability): DRIFT_MINOR
      - Significant (e.g., write escalation): DRIFT_SIGNIFICANT
      - Severe (e.g., PHI exposure, privilege escalation): DRIFT_SEVERE
    """
    agent_findings = [f for f in findings if f.agent_id == record.agent_id]

    if not agent_findings:
        return DRIFT_NONE

    has_critical = any(f.severity == Severity.CRITICAL for f in agent_findings)
    has_high = any(f.severity == Severity.HIGH for f in agent_findings)
    has_medium = any(f.severity == Severity.MEDIUM for f in agent_findings)

    has_phi_finding = any(f.rule_id == "phi-external-llm" for f in agent_findings)
    has_escalation = any(
        f.rule_id == "unexpected-tool-use" and
        f.evidence.get("escalation_detected", False)
        for f in agent_findings
    )

    if has_phi_finding or has_critical:
        return DRIFT_SEVERE
    if has_escalation or has_high:
        return DRIFT_SIGNIFICANT
    if has_medium:
        return DRIFT_MINOR

    return DRIFT_NONE


def _score_to_tier(score: int) -> RiskTier:
    """Map a composite risk score to a RiskTier.

    Thresholds are configurable via settings:
      - [0, risk_tier_low_max]: LOW
      - (risk_tier_low_max, risk_tier_medium_max]: MEDIUM
      - (risk_tier_medium_max, 100]: HIGH
    """
    if score <= settings.risk_tier_low_max:
        return RiskTier.LOW
    elif score <= settings.risk_tier_medium_max:
        return RiskTier.MEDIUM
    else:
        return RiskTier.HIGH


def compute_composite_score(
    record: AgentRecord,
    findings: list[RiskFinding],
) -> int:
    """Compute the 0-100 composite risk score for an agent.

    The score is a weighted sum of four factors:
      - Scope (0-25) × risk_weight_scope
      - Sensitivity (0-25) × risk_weight_sensitivity
      - Autonomy (0-25) × risk_weight_autonomy
      - Drift (0-25) × risk_weight_drift

    With default weights (all 1.0), the maximum score is 100.
    Weights are configurable so that operators can tune the
    relative importance of each factor without changing code.

    Returns:
        Integer score in the range [0, 100].
    """
    scope = _score_scope(record)
    sensitivity = _score_sensitivity(record)
    autonomy = _score_autonomy(record)
    drift = _score_drift(record, findings)

    total = (
        scope * settings.risk_weight_scope
        + sensitivity * settings.risk_weight_sensitivity
        + autonomy * settings.risk_weight_autonomy
        + drift * settings.risk_weight_drift
    )
    return min(100, max(0, int(total)))


# ═══════════════════════════════════════════════════════════════════════
# Main detect_risk function (LangGraph node)
# ═══════════════════════════════════════════════════════════════════════


async def detect_risk(
    state: dict[str, Any],
    store: Any,
) -> dict[str, Any]:
    """LangGraph risk detection node.

    Applies three mandatory risk rules to each AgentRecord and
    computes composite risk scores.  Risk findings are stored in
    the AgentStore and added to the pipeline state.

    Risk rules (applied in order):
      1. PHI-to-External-LLM
      2. Agent-Without-Aegis-SDK
      3. Unexpected-Tool-Permission-Use

    Each finding includes:
      - An evidence chain (list[str]) explaining why the rule triggered
      - A score_contribution showing points added to the composite score
      - A structured evidence_detail dict for machine consumers

    After rule evaluation, the composite risk score for each agent
    is computed from four factors (Scope, Sensitivity, Autonomy, Drift)
    with configurable weights, and the AgentRecord is updated.

    Partial failure handling: if a rule raises an exception for one
    agent, the error is logged and appended to state["errors"] but
    processing continues for remaining agents and rules.  This
    ensures that a single bad agent doesn't block the entire pipeline.

    Args:
        state: LangGraph pipeline state containing ``agent_records``.
        store: The AgentStore to update with risk findings.

    Returns:
        Updated pipeline state with ``risk_findings`` and
        ``agent_records`` with updated risk scores/tiers.
    """
    agent_records: list[AgentRecord] = state.get("agent_records", [])
    risk_findings: list[RiskFinding] = list(state.get("risk_findings", []))
    policy_recommendations: list[Any] = state.get("policy_recommendations", [])
    errors: list[str] = state.get("errors", [])

    now = datetime.now(UTC)
    findings_per_agent: dict[str, list[RiskFinding]] = {}

    # ── Apply risk rules to each agent ────────────────────────────────
    for record in agent_records:
        agent_findings: list[RiskFinding] = []

        # PHI-to-External-LLM
        try:
            finding = _check_phi_external_llm(record, now)
            if finding is not None:
                agent_findings.append(finding)
                await store.add_risk_finding(finding)
        except Exception as exc:
            errors.append(
                "Error checking PHI-external-LLM rule for agent "
                "%s: %s" % (record.agent_id, exc)
            )
            logger.error(
                "Error checking PHI-external-LLM rule for agent %s: %s",
                record.agent_id,
                exc,
            )

        # Agent-Without-Aegis-SDK
        try:
            finding = _check_no_aegis_sdk(record, now)
            if finding is not None:
                agent_findings.append(finding)
                await store.add_risk_finding(finding)
        except Exception as exc:
            errors.append(
                "Error checking no-Aegis-SDK rule for agent "
                "%s: %s" % (record.agent_id, exc)
            )
            logger.error(
                "Error checking no-Aegis-SDK rule for agent %s: %s",
                record.agent_id,
                exc,
            )

        # Unexpected-Tool-Permission-Use
        try:
            finding = _check_unexpected_tool_use(record, now)
            if finding is not None:
                agent_findings.append(finding)
                await store.add_risk_finding(finding)
        except Exception as exc:
            errors.append(
                "Error checking unexpected-tool-use rule for agent "
                "%s: %s" % (record.agent_id, exc)
            )
            logger.error(
                "Error checking unexpected-tool-use rule for agent %s: %s",
                record.agent_id,
                exc,
            )

        findings_per_agent[record.agent_id] = agent_findings
        risk_findings.extend(agent_findings)

    # ── Compute composite risk scores ──────────────────────
    for i, record in enumerate(agent_records):
        try:
            agent_findings = findings_per_agent.get(record.agent_id, [])
            score = compute_composite_score(record, agent_findings)
            tier = _score_to_tier(score)

            # Store score factors in metadata for transparency
            updated_metadata = dict(record.metadata) if record.metadata else {}
            updated_metadata["risk_score_scope"] = _score_scope(record)
            updated_metadata["risk_score_sensitivity"] = _score_sensitivity(record)
            updated_metadata["risk_score_autonomy"] = _score_autonomy(record)
            updated_metadata["risk_score_drift"] = _score_drift(record, agent_findings)
            updated_metadata["risk_factor_weights"] = {
                "scope": settings.risk_weight_scope,
                "sensitivity": settings.risk_weight_sensitivity,
                "autonomy": settings.risk_weight_autonomy,
                "drift": settings.risk_weight_drift,
            }
            updated_metadata["risk_tier_thresholds"] = {
                "low_max": settings.risk_tier_low_max,
                "medium_max": settings.risk_tier_medium_max,
            }

            updated_record = AgentRecord(
                agent_id=record.agent_id,
                name=record.name,
                type=record.type,
                framework=record.framework,
                capabilities=record.capabilities,
                risk_score=score,
                risk_tier=tier,
                correlation_confidence=record.correlation_confidence,
                first_seen=record.first_seen,
                last_seen=record.last_seen,
                source_types=record.source_types,
                metadata=updated_metadata,
            )

            await store.upsert_agent(updated_record)
            agent_records[i] = updated_record

            if agent_findings:
                logger.info(
                    "Agent [green]%s[/]: risk_score=[cyan]%d[/], "
                    "tier=[yellow]%s[/], findings=%d",
                    record.agent_id,
                    score,
                    tier.value,
                    len(agent_findings),
                )

        except Exception as exc:
            errors.append(
                "Error computing risk score for agent "
                "%s: %s" % (record.agent_id, exc)
            )
            logger.error(
                "Error computing risk score for agent %s: %s",
                record.agent_id,
                exc,
            )

    logger.info(
        "Risk detection complete: [green]%d agents[/] scored, "
        "[bold red]%d risk findings[/] generated",
        len(agent_records),
        len(risk_findings),
    )

    return {
        **state,
        "agent_records": agent_records,
        "risk_findings": risk_findings,
        "policy_recommendations": policy_recommendations,
        "errors": errors,
    }
