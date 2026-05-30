"""PostgreSQL-backed AgentStore using SQLAlchemy async engine.

Implements the same interface as the in-memory AgentStore but persists
all data to PostgreSQL.  Uses JSONB columns for flexible metadata
storage and GIN indexes for efficient NHI ID lookups.

The store automatically converts between Pydantic schema objects
(AgentRecord, RiskFinding, PolicyRecommendation) and SQLAlchemy ORM
models (AgentModel, RiskFindingModel, PolicyRecommendationModel).
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta
from typing import Any

from sqlalchemy import delete, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from aegis_discovery.core.config import settings
from aegis_discovery.db.models import (
    AgentModel,
    Base,
    PolicyRecommendationModel,
    RiskFindingModel,
)
from aegis_discovery.core.schemas import (
    AgentFramework,
    AgentRecord,
    AgentType,
    PolicyRecommendation,
    RiskFinding,
    RiskTier,
    SourceType,
)

# ── Logging ───────────────────────────────────────────────────────────

logger = logging.getLogger("aegis_discovery.db.pg_store")
logger.setLevel(logging.INFO)


# ── Schema ↔ Model Conversion Helpers ──────────────────────────────────


def _agent_to_model(record: AgentRecord) -> dict[str, Any]:
    """Convert an AgentRecord Pydantic model to a dict suitable for ORM insert."""
    return {
        "agent_id": record.agent_id,
        "name": record.name,
        "type": record.type.value if record.type else None,
        "framework": record.framework.value if record.framework else None,
        "capabilities": list(record.capabilities),
        "risk_score": record.risk_score,
        "risk_tier": record.risk_tier.value,
        "first_seen": record.first_seen,
        "last_seen": record.last_seen,
        "source_types": [st.value for st in record.source_types],
        "metadata_": dict(record.metadata) if record.metadata else {},
    }


def _model_to_agent(model: AgentModel) -> AgentRecord:
    """Convert an AgentModel ORM object to an AgentRecord Pydantic model."""
    source_types = []
    for st in (model.source_types or []):
        try:
            source_types.append(SourceType(st))
        except ValueError:
            pass

    metadata = dict(model.metadata_) if model.metadata_ else {}

    return AgentRecord(
        agent_id=model.agent_id,
        name=model.name,
        type=AgentType(model.type) if model.type else None,
        framework=AgentFramework(model.framework) if model.framework else None,
        capabilities=list(model.capabilities or []),
        risk_score=model.risk_score,
        risk_tier=RiskTier(model.risk_tier),
        first_seen=model.first_seen,
        last_seen=model.last_seen,
        source_types=source_types,
        metadata=metadata,
    )


def _finding_to_model(finding: RiskFinding) -> dict[str, Any]:
    """Convert a RiskFinding Pydantic model to a dict for ORM insert."""
    return {
        "finding_id": finding.finding_id,
        "agent_id": finding.agent_id,
        "rule_id": finding.rule_id,
        "severity": finding.severity.value,
        "description": finding.description,
        "evidence": dict(finding.evidence) if finding.evidence else {},
        "timestamp": finding.timestamp,
    }


def _model_to_finding(model: RiskFindingModel) -> RiskFinding:
    """Convert a RiskFindingModel ORM object to a RiskFinding Pydantic model."""
    from aegis_discovery.core.schemas import Severity

    return RiskFinding(
        finding_id=model.finding_id,
        agent_id=model.agent_id,
        rule_id=model.rule_id,
        severity=Severity(model.severity),
        description=model.description,
        evidence=dict(model.evidence) if model.evidence else {},
        timestamp=model.timestamp,
    )


def _policy_to_model(agent_id: str, rec: PolicyRecommendation) -> dict[str, Any]:
    """Convert a PolicyRecommendation Pydantic model to a dict for ORM insert."""
    return {
        "policy_id": rec.policy_id,
        "agent_id": agent_id,
        "policy_name": rec.policy_name,
        "description": rec.description,
        "rationale": rec.rationale,
        "evidence_refs": list(rec.evidence_refs),
        "priority": rec.priority.value,
    }


def _model_to_policy(model: PolicyRecommendationModel) -> PolicyRecommendation:
    """Convert a PolicyRecommendationModel ORM object to a PolicyRecommendation."""
    from aegis_discovery.core.schemas import PolicyPriority

    return PolicyRecommendation(
        policy_id=model.policy_id,
        policy_name=model.policy_name,
        description=model.description,
        rationale=model.rationale,
        evidence_refs=list(model.evidence_refs or []),
        priority=PolicyPriority(model.priority),
    )


# ── PostgresStore ──────────────────────────────────────────────────────


class PostgresStore:
    """PostgreSQL-backed store implementing the same interface as AgentStore.

    Uses SQLAlchemy async engine + sessions for non-blocking database
    access.  JSONB columns with GIN indexes enable efficient lookups
    on nested metadata fields (nhi_id, host_id, pid, workload_id).

    Usage::

        store = await PostgresStore.create()
        await store.upsert_agent(agent_record)
        agents = await store.find_by_nhi_id("nhi-001")
    """

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    @classmethod
    async def create(
        cls,
        database_url: str | None = None,
        pool_size: int | None = None,
        max_overflow: int | None = None,
        echo: bool | None = None,
    ) -> PostgresStore:
        """Factory method: create engine, run migrations, return store.

        This is the preferred way to construct a PostgresStore because
        it handles the async engine creation and table creation in one
        step.
        """
        url = database_url or settings.database_url
        pool = pool_size or settings.database_pool_size
        overflow = max_overflow or settings.database_max_overflow
        echo_db = echo if echo is not None else settings.database_echo

        engine = create_async_engine(
            url,
            pool_size=pool,
            max_overflow=overflow,
            echo=echo_db,
        )

        # Create tables if they don't exist (Alembic handles migrations
        # in production, but this ensures dev/Docker first-run works)
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

        session_factory = async_sessionmaker(engine, expire_on_commit=False)
        logger.info("PostgresStore created with database_url=%s", url.split("@")[-1] if "@" in url else url)
        return cls(session_factory)

    # ── Agent CRUD ────────────────────────────────────────────────────

    async def upsert_agent(self, record: AgentRecord) -> AgentRecord:
        """Add or update an AgentRecord.

        Uses PostgreSQL ``INSERT ... ON CONFLICT DO UPDATE`` (upsert)
        so that existing records are atomically replaced.
        """
        data = _agent_to_model(record)
        async with self._session_factory() as session:
            stmt = pg_insert(AgentModel).values(**data)
            stmt = stmt.on_conflict_do_update(
                index_elements=["agent_id"],
                set_={
                    "name": stmt.excluded.name,
                    "type": stmt.excluded.type,
                    "framework": stmt.excluded.framework,
                    "capabilities": stmt.excluded.capabilities,
                    "risk_score": stmt.excluded.risk_score,
                    "risk_tier": stmt.excluded.risk_tier,
                    "first_seen": stmt.excluded.first_seen,
                    "last_seen": stmt.excluded.last_seen,
                    "source_types": stmt.excluded.source_types,
                    "metadata_": stmt.excluded.metadata_,
                },
            )
            await session.execute(stmt)
            await session.commit()
        return record

    async def get_agent(self, agent_id: str) -> AgentRecord | None:
        """Look up an agent by primary key.

        Returns ``None`` if no agent with the given ID exists.
        """
        async with self._session_factory() as session:
            result = await session.execute(
                select(AgentModel).where(AgentModel.agent_id == agent_id)
            )
            model = result.scalar_one_or_none()
            if model is None:
                return None
            return _model_to_agent(model)

    async def find_by_nhi_id(self, nhi_id: str) -> list[AgentRecord]:
        """Return all agents matching the given NHI ID.

        Queries the JSONB ``metadata_`` column using the ``@>`` operator
        with a GIN index for efficient lookups.
        """
        async with self._session_factory() as session:
            # Use JSONB containment operator with GIN index
            result = await session.execute(
                select(AgentModel).where(
                    AgentModel.metadata_["nhi_id"].as_string() == nhi_id
                )
            )
            models = result.scalars().all()
            return [_model_to_agent(m) for m in models]

    async def find_by_host_pid(self, host_id: str, pid: int) -> list[AgentRecord]:
        """Return all agents matching the given (host_id, pid) pair.

        Queries the JSONB ``metadata_`` column for both host_id and pid.
        """
        async with self._session_factory() as session:
            result = await session.execute(
                select(AgentModel).where(
                    AgentModel.metadata_["host_id"].as_string() == host_id,
                    AgentModel.metadata_["pid"].as_integer() == pid,
                )
            )
            models = result.scalars().all()
            return [_model_to_agent(m) for m in models]

    async def find_by_workload_id(self, workload_id: str) -> list[AgentRecord]:
        """Return all agents matching the given workload ID.

        Queries the JSONB ``metadata_`` column for workload_id.
        """
        async with self._session_factory() as session:
            result = await session.execute(
                select(AgentModel).where(
                    AgentModel.metadata_["workload_id"].as_string() == workload_id
                )
            )
            models = result.scalars().all()
            return [_model_to_agent(m) for m in models]

    async def find_in_time_window(
        self,
        timestamp: datetime,
        delta_seconds: int,
    ) -> list[AgentRecord]:
        """Return agents whose ``last_seen`` falls within the time window.

        Uses a range query on the indexed ``last_seen`` column, which
        is far more efficient than the in-memory linear scan.
        """
        lower = timestamp - timedelta(seconds=delta_seconds)
        upper = timestamp + timedelta(seconds=delta_seconds)

        async with self._session_factory() as session:
            result = await session.execute(
                select(AgentModel).where(
                    AgentModel.last_seen >= lower,
                    AgentModel.last_seen <= upper,
                )
            )
            models = result.scalars().all()
            return [_model_to_agent(m) for m in models]

    async def list_agents(
        self,
        risk_tier: RiskTier | None = None,
    ) -> list[AgentRecord]:
        """Return all agents, optionally filtered by risk tier.

        Uses the ``ix_agents_risk_tier`` index when filtering.
        """
        async with self._session_factory() as session:
            stmt = select(AgentModel)
            if risk_tier is not None:
                stmt = stmt.where(AgentModel.risk_tier == risk_tier.value)
            stmt = stmt.order_by(AgentModel.last_seen.desc())
            result = await session.execute(stmt)
            models = result.scalars().all()
            return [_model_to_agent(m) for m in models]

    # ── Risk Findings ─────────────────────────────────────────────────

    async def add_risk_finding(self, finding: RiskFinding) -> None:
        """Store a RiskFinding, indexed by the associated agent_id."""
        data = _finding_to_model(finding)
        async with self._session_factory() as session:
            stmt = pg_insert(RiskFindingModel).values(**data)
            stmt = stmt.on_conflict_do_update(
                index_elements=["finding_id"],
                set_={
                    "severity": stmt.excluded.severity,
                    "description": stmt.excluded.description,
                    "evidence": stmt.excluded.evidence,
                    "timestamp": stmt.excluded.timestamp,
                },
            )
            await session.execute(stmt)
            await session.commit()

    async def get_risk_findings(self, agent_id: str) -> list[RiskFinding]:
        """Return all risk findings for the given agent."""
        async with self._session_factory() as session:
            result = await session.execute(
                select(RiskFindingModel)
                .where(RiskFindingModel.agent_id == agent_id)
                .order_by(RiskFindingModel.timestamp.desc())
            )
            models = result.scalars().all()
            return [_model_to_finding(m) for m in models]

    # ── Policy Recommendations ────────────────────────────────────────

    async def add_policy_recommendation(self, rec: PolicyRecommendation) -> None:
        """Store a PolicyRecommendation, inferring agent_id from evidence_refs."""
        agent_id = self._infer_agent_id_from_evidence(rec.evidence_refs)
        await self.add_policy_for_agent(agent_id, rec)

    async def add_policy_for_agent(
        self, agent_id: str, rec: PolicyRecommendation
    ) -> None:
        """Store a PolicyRecommendation explicitly associated with an agent."""
        data = _policy_to_model(agent_id, rec)
        async with self._session_factory() as session:
            stmt = pg_insert(PolicyRecommendationModel).values(**data)
            stmt = stmt.on_conflict_do_update(
                index_elements=["policy_id"],
                set_={
                    "policy_name": stmt.excluded.policy_name,
                    "description": stmt.excluded.description,
                    "rationale": stmt.excluded.rationale,
                    "evidence_refs": stmt.excluded.evidence_refs,
                    "priority": stmt.excluded.priority,
                    "agent_id": stmt.excluded.agent_id,
                },
            )
            await session.execute(stmt)
            await session.commit()

    async def get_policy_recommendations(
        self, agent_id: str
    ) -> list[PolicyRecommendation]:
        """Return all policy recommendations for the given agent."""
        async with self._session_factory() as session:
            result = await session.execute(
                select(PolicyRecommendationModel)
                .where(PolicyRecommendationModel.agent_id == agent_id)
                .order_by(PolicyRecommendationModel.policy_name)
            )
            models = result.scalars().all()
            return [_model_to_policy(m) for m in models]

    # ── Internal helpers ──────────────────────────────────────────────

    @staticmethod
    def _infer_agent_id_from_evidence(evidence_refs: list[str]) -> str:
        """Best-effort inference of agent_id from evidence_refs.

        Mirrors the in-memory store logic for compatibility.
        """
        if evidence_refs:
            return evidence_refs[0]
        return "__unassociated__"

    # ── Health check ──────────────────────────────────────────────────

    async def health_check(self) -> dict[str, Any]:
        """Return database health information.

        Executes a simple query to verify connectivity and returns
        table row counts.
        """
        from sqlalchemy import func, text

        async with self._session_factory() as session:
            try:
                # Test connectivity
                await session.execute(text("SELECT 1"))

                # Get row counts
                agent_count = await session.execute(
                    select(func.count()).select_from(AgentModel)
                )
                finding_count = await session.execute(
                    select(func.count()).select_from(RiskFindingModel)
                )
                policy_count = await session.execute(
                    select(func.count()).select_from(PolicyRecommendationModel)
                )

                return {
                    "status": "ok",
                    "backend": "postgres",
                    "agents": agent_count.scalar() or 0,
                    "risk_findings": finding_count.scalar() or 0,
                    "policy_recommendations": policy_count.scalar() or 0,
                }
            except Exception as exc:
                return {
                    "status": "error",
                    "backend": "postgres",
                    "error": str(exc),
                }
