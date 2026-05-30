"""Canonical Pydantic schemas, type aliases, and NewTypes for the Aegis Discovery pipeline.

This module defines all data models used across the pipeline:
CanonicalEvent, AgentRecord, RiskFinding, PolicyRecommendation,
and associated enums.

Every model uses ``model_config = ConfigDict(strict=True, extra="forbid")``
so that only explicitly declared fields are accepted and type coercion
is disabled — invalid data raises ``ValidationError`` rather than being
silently coerced or ignored.

Schema versioning: every model includes a ``schema_version`` field so
that consumers can detect and handle breaking schema changes.  Bump
the version when a field is removed, renamed, or changes type.

JSON Schema is exportable via ``<Model>.model_json_schema()`` for
OpenAPI / API documentation generation.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any, NewType, TypeAlias

from pydantic import BaseModel, ConfigDict, Field


# ── NewTypes for Domain IDs ──────────────────────────────────────────
# These prevent accidental confusion between different string IDs.
# AgentId, HostId, NhiId, WorkloadId, EventId, FindingId, PolicyId
# are all strings semantically, but mixing them up is a common bug.

AgentId = NewType("AgentId", str)
"""Unique identifier for a correlated AI agent."""

HostId = NewType("HostId", str)
"""Host / node identifier for runtime events."""

NhiId = NewType("NhiId", str)
"""Non-Human Identity identifier."""

WorkloadId = NewType("WorkloadId", str)
"""Container / pod / deployment identifier."""

EventId = NewType("EventId", str)
"""Deterministic identifier for a discovery event."""

FindingId = NewType("FindingId", str)
"""Unique identifier for a risk finding."""

PolicyId = NewType("PolicyId", str)
"""Unique identifier for a policy recommendation."""


# ── Type Aliases ──────────────────────────────────────────────────────

RawEvent: TypeAlias = dict[str, Any]
"""A raw, unprocessed event dict from an external source."""

PipelineState: TypeAlias = dict[str, Any]
"""LangGraph pipeline state dict flowing between nodes."""


# ── Schema Version ────────────────────────────────────────────────────

SCHEMA_VERSION: str = "1.1"
"""Current schema version — bump when breaking changes are made."""


# ── Enumerations ────────────────────────────────────────────────────


class SourceType(StrEnum):
    """Origin of a discovery signal / raw event."""

    RUNTIME = "runtime"
    NHI_MANIFEST = "nhi_manifest"
    CAPABILITY_HINT = "capability_hint"
    SAAS_AUDIT = "saas_audit"


class AgentType(StrEnum):
    """Classification of the AI agent's operational archetype."""

    AGENTIC_LLM = "agentic_llm"
    MCP_ENABLED_AGENT = "mcp_enabled_agent"
    TOOL_ONLY = "tool_only"
    DIRECT_SDK = "direct_sdk"
    UNKNOWN = "unknown"


class AgentFramework(StrEnum):
    """Detected framework or SDK used to build the agent."""

    LANGCHAIN = "langchain"
    LANGGRAPH = "langgraph"
    CREWAI = "crewai"
    DIRECT_SDK = "direct_sdk"
    UNKNOWN = "unknown"


class RiskTier(StrEnum):
    """Risk tier derived from the composite risk score.

    Default mapping (configurable via settings):
      0–39 = LOW, 40–69 = MEDIUM, 70–100 = HIGH
    """

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class PolicyPriority(StrEnum):
    """Priority level for a policy recommendation.

    Intended to mirror the severity of the triggering risk finding.
    """

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class Severity(StrEnum):
    """Severity level for risk findings."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


# ── Canonical Event ─────────────────────────────────────────────────


class CanonicalEvent(BaseModel):
    """A validated, schema-conformant discovery event.

    This is the universal intermediate representation that all raw
    source events are normalised into before entering correlation.

    Field optionality matrix by source type:

    ====================  ==========  ============  =======  ===========
    Field                 RUNTIME     NHI_MANIFEST  CAP_HNT  SAAS_AUDIT
    ====================  ==========  ============  =======  ===========
    event_id              required    required      required required
    source_type           required    required      required required
    timestamp             required    required      required required
    agent_name            optional    optional      optional optional
    nhi_id                optional    required*     optional optional
    host_id               required    optional      optional optional
    pid                   required    optional      optional optional
    workload_id           optional    optional      optional optional
    capabilities          optional    optional      optional optional
    framework_hint        optional    optional      optional optional
    data_sensitivity      optional    optional      optional optional
    confidence            default=1.0 default=0.95  dflt=0.6 default=0.8
    ====================  ==========  ============  =======  ===========

    * nhi_id is strongly recommended for NHI_MANIFEST but may be absent
      in malformed manifests — the normalizer logs a warning.
    """

    model_config = ConfigDict(strict=True, extra="forbid")

    schema_version: str = Field(
        default=SCHEMA_VERSION,
        description="Schema version for forward compatibility.",
    )
    event_id: str = Field(
        ...,
        description=(
            "Deterministic hash of (source_type, timestamp, "
            "source-specific identifier). Acts as idempotency key."
        ),
    )
    source_type: SourceType = Field(
        ...,
        description="Origin of the discovery signal.",
    )
    timestamp: datetime = Field(
        ...,
        description="UTC time when the event was observed.",
    )
    raw_payload: dict[str, Any] = Field(
        default_factory=dict,
        description="Original payload preserved for auditability.",
    )

    # ── Normalised fields (populated by the Normalization node) ──────
    agent_name: str | None = Field(
        default=None,
        description="Extracted agent name / identifier.",
    )
    nhi_id: str | None = Field(
        default=None,
        description="Non-Human Identity identifier.",
    )
    host_id: str | None = Field(
        default=None,
        description="Host / node identifier for runtime events.",
    )
    pid: int | None = Field(
        default=None,
        description="Process ID on the host.",
    )
    workload_id: str | None = Field(
        default=None,
        description="Container / pod / deployment identifier.",
    )
    capabilities: list[str] = Field(
        default_factory=list,
        description="Detected capabilities (tool calls, permissions, etc.).",
    )
    framework_hint: AgentFramework | None = Field(
        default=None,
        description="Framework detected during normalisation.",
    )
    data_sensitivity: list[str] = Field(
        default_factory=list,
        description="Data-sensitivity tags (e.g. phi, pii, confidential).",
    )
    confidence: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Signal confidence from the normalisation step.",
    )


# ── Agent Record ────────────────────────────────────────────────────


class AgentRecord(BaseModel):
    """A unified, correlated AI-Agent identity.

    Produced by the Correlation node after merging events from
    multiple sources.  Updated in-place by Classification and
    Risk-Detection nodes.
    """

    model_config = ConfigDict(strict=True, extra="forbid")

    schema_version: str = Field(
        default=SCHEMA_VERSION,
        description="Schema version for forward compatibility.",
    )
    agent_id: str = Field(
        ...,
        description="Unique agent identifier (primary key in the store).",
    )
    name: str = Field(
        ...,
        description="Agent display name.",
    )
    type: AgentType | None = Field(
        default=None,
        description="Agent archetype (set by Classification node).",
    )
    framework: AgentFramework | None = Field(
        default=None,
        description="Detected framework (set by Classification node).",
    )
    capabilities: list[str] = Field(
        default_factory=list,
        description="Union of all detected capabilities across events.",
    )
    risk_score: int = Field(
        default=0,
        ge=0,
        le=100,
        description="Composite risk score (0-100).",
    )
    risk_tier: RiskTier = Field(
        default=RiskTier.LOW,
        description="Risk tier derived from risk_score.",
    )
    correlation_confidence: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Confidence that events were correctly correlated into this agent.",
    )
    first_seen: datetime = Field(
        ...,
        description="Earliest event timestamp for this agent.",
    )
    last_seen: datetime = Field(
        ...,
        description="Most recent event timestamp for this agent.",
    )
    source_types: list[SourceType] = Field(
        default_factory=list,
        description="Source types that contributed events for this agent.",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Extensible metadata (correlation evidence, extras).",
    )


# ── Risk Finding ────────────────────────────────────────────────────


class RiskFinding(BaseModel):
    """A structured risk observation produced by the Risk-Detection node.

    Each finding references a single agent and a deterministic rule ID
    so that it can be traced back to the triggering logic.

    The ``evidence`` field is a human-readable chain of observations
    that explain *why* the rule triggered.  Every rule MUST populate
    this field so that risk findings are self-explanatory and
    auditable without consulting source code.

    The ``score_contribution`` field shows how many points this
    finding added to the agent's composite risk score, enabling
    drill-down from score → finding → evidence.
    """

    model_config = ConfigDict(strict=True, extra="forbid")

    schema_version: str = Field(
        default=SCHEMA_VERSION,
        description="Schema version for forward compatibility.",
    )
    finding_id: str = Field(
        ...,
        description="Unique finding identifier.",
    )
    agent_id: str = Field(
        ...,
        description="Agent that triggered the finding.",
    )
    rule_id: str = Field(
        ...,
        description="Deterministic rule identifier (e.g. 'phi-external-llm').",
    )
    severity: Severity = Field(
        ...,
        description="Severity of the finding.",
    )
    description: str = Field(
        ...,
        description="Human-readable summary of the risk.",
    )
    evidence: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Structured evidence explaining why this rule triggered. "
            "Keys are evidence categories (e.g. 'phi_sensitive_tags', 'external_llm_endpoints') "
            "and values are the specific observations."
        ),
    )
    evidence_chain: list[str] = Field(
        default_factory=list,
        description=(
            "Ordered human-readable evidence chain. "
            "Each entry is a human-readable observation, e.g. "
            "'data_classes contains PHI', 'destination is api.anthropic.com'."
        ),
    )
    score_contribution: int = Field(
        default=0,
        ge=0,
        le=100,
        description="Points this finding contributed to the agent's composite risk score.",
    )
    timestamp: datetime = Field(
        default_factory=datetime.now,
        description="When the finding was generated.",
    )


# ── Policy Recommendation ───────────────────────────────────────────


class PolicyRecommendation(BaseModel):
    """An evidence-backed policy suggestion for a risk finding.

    Generated by the Policy-Recommendation node by matching risk
    findings against a policy template library.

    Includes a ``confidence`` score (0.0–1.0) indicating how strongly
    the evidence supports this particular policy, and an ``evidence``
    chain merged from the triggering risk findings.
    """

    model_config = ConfigDict(strict=True, extra="forbid")

    schema_version: str = Field(
        default=SCHEMA_VERSION,
        description="Schema version for forward compatibility.",
    )
    policy_id: str = Field(
        ...,
        description="Unique policy recommendation identifier.",
    )
    policy_name: str = Field(
        ...,
        description="Short, human-readable policy name.",
    )
    description: str = Field(
        ...,
        description="Detailed policy description and requirements.",
    )
    rationale: str = Field(
        ...,
        description="Why this policy is recommended for the given finding.",
    )
    evidence: list[str] = Field(
        default_factory=list,
        description=(
            "Evidence chain merged from triggering risk findings. "
            "Each entry is a human-readable observation supporting this policy."
        ),
    )
    evidence_refs: list[str] = Field(
        default_factory=list,
        description="Finding IDs that triggered this recommendation.",
    )
    confidence: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description=(
            "How strongly the evidence supports this policy. "
            "Computed as a weighted average of matched rule confidences."
        ),
    )
    priority: PolicyPriority = Field(
        ...,
        description="Priority level, mirroring the risk severity.",
    )


# ── JSON Schema export helper ───────────────────────────────────────

_SCHEMA_MODELS: list[type[BaseModel]] = [
    CanonicalEvent,
    AgentRecord,
    RiskFinding,
    PolicyRecommendation,
]


def export_json_schemas() -> dict[str, dict[str, Any]]:
    """Return a mapping of model name to its JSON Schema.

    Useful for embedding in OpenAPI documentation or for client-side
    validation.
    """
    return {model.__name__: model.model_json_schema() for model in _SCHEMA_MODELS}
