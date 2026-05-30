"""SQLAlchemy ORM models for the Aegis Discovery database.

Defines the schema for three core tables:
  - agents: Canonical AI agent records with correlation metadata
  - risk_findings: Risk observations linked to agents
  - policy_recommendations: Evidence-backed policy suggestions

All JSON-like fields (capabilities, source_types, metadata, evidence,
evidence_refs) are stored as PostgreSQL JSONB for efficient querying.
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import DateTime, Index, Integer, String, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


# ── Base ────────────────────────────────────────────────────────────────


class Base(DeclarativeBase):
    """Declarative base for all Aegis Discovery ORM models."""

    type_annotation_map = {
        dict[str, object]: JSONB,
    }


# ── Agent Record ────────────────────────────────────────────────────────


class AgentModel(Base):
    """Persisted representation of a correlated AI agent identity.

    Maps to the ``agents`` table.  The ``metadata_`` column stores
    flexible key-value data including correlation confidence, NHI ID,
    host_id, pid, and workload_id — all the index fields used by the
    correlation engine.
    """

    __tablename__ = "agents"

    agent_id: Mapped[str] = mapped_column(
        String(64), primary_key=True, comment="Unique agent identifier",
    )
    name: Mapped[str] = mapped_column(
        String(256), nullable=False, comment="Agent display name",
    )
    type: Mapped[str | None] = mapped_column(
        String(64), nullable=True, comment="Agent archetype enum value",
    )
    framework: Mapped[str | None] = mapped_column(
        String(64), nullable=True, comment="Detected framework enum value",
    )
    capabilities: Mapped[dict] = mapped_column(
        JSONB, nullable=False, default=list,
        comment="Union of detected capabilities",
    )
    risk_score: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0,
        comment="Composite risk score (0-100)",
    )
    risk_tier: Mapped[str] = mapped_column(
        String(16), nullable=False, default="low",
        comment="Risk tier: low, medium, or high",
    )
    first_seen: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False,
        comment="Earliest event timestamp",
    )
    last_seen: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False,
        comment="Most recent event timestamp",
    )
    source_types: Mapped[dict] = mapped_column(
        JSONB, nullable=False, default=list,
        comment="Source types contributing events",
    )
    metadata_: Mapped[dict] = mapped_column(
        "metadata", JSONB, nullable=False, default=dict,
        comment="Extensible metadata (correlation confidence, NHI ID, etc.)",
    )

    __table_args__ = (
        Index("ix_agents_metadata_gin", "metadata", postgresql_using="gin"),
        Index("ix_agents_risk_tier", "risk_tier"),
        Index("ix_agents_last_seen", "last_seen"),
    )

    def __repr__(self) -> str:
        return f"<AgentModel(agent_id={self.agent_id!r}, name={self.name!r})>"


# ── Risk Finding ────────────────────────────────────────────────────────


class RiskFindingModel(Base):
    """Persisted representation of a risk observation.

    Maps to the ``risk_findings`` table.  Each finding references
    a single agent and a deterministic rule ID for traceability.
    """

    __tablename__ = "risk_findings"

    finding_id: Mapped[str] = mapped_column(
        String(64), primary_key=True, comment="Unique finding identifier",
    )
    agent_id: Mapped[str] = mapped_column(
        String(64), nullable=False, index=True,
        comment="Agent that triggered the finding",
    )
    rule_id: Mapped[str] = mapped_column(
        String(64), nullable=False, comment="Deterministic rule identifier",
    )
    severity: Mapped[str] = mapped_column(
        String(16), nullable=False, comment="Severity level",
    )
    description: Mapped[str] = mapped_column(
        Text, nullable=False, comment="Human-readable risk summary",
    )
    evidence: Mapped[dict] = mapped_column(
        JSONB, nullable=False, default=dict,
        comment="Structured evidence (resources, endpoints, etc.)",
    )
    timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False,
        comment="When the finding was generated",
    )

    __table_args__ = (
        Index("ix_risk_findings_agent_rule", "agent_id", "rule_id"),
    )

    def __repr__(self) -> str:
        return f"<RiskFindingModel(finding_id={self.finding_id!r}, agent_id={self.agent_id!r})>"


# ── Policy Recommendation ───────────────────────────────────────────────


class PolicyRecommendationModel(Base):
    """Persisted representation of a policy suggestion.

    Maps to the ``policy_recommendations`` table.  Each recommendation
    is linked to an agent and references the risk findings that
    triggered it.
    """

    __tablename__ = "policy_recommendations"

    policy_id: Mapped[str] = mapped_column(
        String(64), primary_key=True, comment="Unique policy identifier",
    )
    agent_id: Mapped[str] = mapped_column(
        String(64), nullable=False, index=True,
        comment="Agent this policy applies to",
    )
    policy_name: Mapped[str] = mapped_column(
        String(256), nullable=False, comment="Short policy name",
    )
    description: Mapped[str] = mapped_column(
        Text, nullable=False, comment="Detailed policy description",
    )
    rationale: Mapped[str] = mapped_column(
        Text, nullable=False, comment="Why this policy is recommended",
    )
    evidence_refs: Mapped[dict] = mapped_column(
        JSONB, nullable=False, default=list,
        comment="Finding IDs that triggered this recommendation",
    )
    priority: Mapped[str] = mapped_column(
        String(16), nullable=False, comment="Priority level",
    )

    def __repr__(self) -> str:
        return f"<PolicyRecommendationModel(policy_id={self.policy_id!r}, name={self.policy_name!r})>"


# ── Pipeline Run (Observability) ───────────────────────────────────────


class PipelineRunModel(Base):
    """Persisted record of a pipeline invocation.

    Maps to the ``pipeline_runs`` table.  Each record tracks a single
    pipeline invocation for audit and status tracking.
    """

    __tablename__ = "pipeline_runs"

    run_id: Mapped[str] = mapped_column(
        String(64), primary_key=True, comment="Unique pipeline run identifier",
    )
    status: Mapped[str] = mapped_column(
        String(16), nullable=False, default="running",
        comment="Run status: running, completed, failed",
    )
    thread_id: Mapped[str | None] = mapped_column(
        String(128), nullable=True, comment="LangGraph thread ID",
    )

    events_accepted: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0,
        comment="Number of events accepted during ingestion",
    )
    events_skipped: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0,
        comment="Number of events skipped during ingestion",
    )
    agents_created: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0,
        comment="Number of agents created/merged",
    )
    risk_findings: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0,
        comment="Number of risk findings generated",
    )
    policies_generated: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0,
        comment="Number of policy recommendations generated",
    )
    errors_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0,
        comment="Number of errors encountered",
    )
    metadata_: Mapped[dict] = mapped_column(
        "metadata", JSONB, nullable=False, default=dict,
        comment="Extensible run metadata",
    )
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False,
        comment="When the pipeline run started",
    )
    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True,
        comment="When the pipeline run completed",
    )

    __table_args__ = (
        Index("ix_pipeline_runs_status", "status"),
        Index("ix_pipeline_runs_started_at", "started_at"),
    )

    def __repr__(self) -> str:
        return f"<PipelineRunModel(run_id={self.run_id!r}, status={self.status!r})>"
