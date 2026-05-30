"""In-memory AgentStore with dict-based indexes.

# Traceability: AEGIS-003

Repository pattern implementation for storing and querying AgentRecords,
RiskFindings, and PolicyRecommendations. Designed for swap-ready
interface to future database backends.

All lookups use Python dicts with multiple indexes for O(1) access.
Thread-safe with asyncio.Lock for concurrent access.

Use ``create_store()`` to obtain the appropriate store backend
(in-memory or PostgreSQL) based on configuration.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta
from typing import Any, Union

from aegis_discovery.core.schemas import (
    AgentRecord,
    PolicyRecommendation,
    RiskFinding,
    RiskTier,
)

logger = logging.getLogger("aegis_discovery.core.store")


# ── Store type alias ────────────────────────────────────────────────────
# Both AgentStore and PostgresStore implement the same async interface.
StoreBackend = Union["AgentStore", "PostgresStore"]


async def create_store() -> StoreBackend:
    """Factory: create the configured store backend.

    Reads ``settings.store_backend`` to decide:
      - "memory" → in-memory AgentStore (for testing / local dev)
      - "postgres" → PostgresStore (for production / Docker)

    Returns:
        An initialized store instance ready for use.
    """
    from aegis_discovery.core.config import settings

    backend = settings.store_backend.lower().strip()

    if backend == "postgres":
        from aegis_discovery.db.pg_store import PostgresStore

        logger.info("Creating PostgreSQL store backend")
        store = await PostgresStore.create()
        return store
    elif backend == "memory":
        logger.info("Creating in-memory store backend")
        return AgentStore()
    else:
        logger.warning(
            "Unknown store_backend '%s', defaulting to 'memory'",
            backend,
        )
        return AgentStore()


class TimeWindowIndex:
    """Sorted time-series index for O(log n) time-window lookups.

    Maintains a sorted list of (timestamp, agent_id) tuples and
    uses bisect for efficient range queries.  This replaces the
    O(n) linear scan in ``find_in_time_window`` with O(log n)
    binary search plus O(k) iteration over matching agents.
    """

    def __init__(self) -> None:
        self._index: list[tuple[datetime, str]] = []

    def add(self, timestamp: datetime, agent_id: str) -> None:
        """Insert a (timestamp, agent_id) entry, maintaining sort order.

        Uses bisect_left to find the insertion point in O(log n).
        """
        from bisect import bisect_left

        entry = (timestamp, agent_id)
        pos = bisect_left(self._index, entry)
        self._index.insert(pos, entry)

    def remove(self, agent_id: str) -> None:
        """Remove all entries for the given agent_id.

        This is O(n) but called infrequently (only on upsert
        when an existing agent is updated).  The dominant
        path (lookup) remains O(log n).
        """
        self._index = [(ts, aid) for ts, aid in self._index if aid != agent_id]

    def find_in_window(
        self,
        timestamp: datetime,
        delta_seconds: int,
    ) -> list[str]:
        """Return agent_ids whose timestamps fall within [timestamp - delta, timestamp + delta].

        Uses bisect to find the start and end positions in O(log n),
        then iterates over the matching range in O(k) where k is the
        number of matching agents.
        """
        from bisect import bisect_left, bisect_right
        from datetime import timedelta

        lower = timestamp - timedelta(seconds=delta_seconds)
        upper = timestamp + timedelta(seconds=delta_seconds)

        # Find the range of entries within [lower, upper]
        start = bisect_left(self._index, (lower, ""))
        end = bisect_right(self._index, (upper, "\xff\xff\xff\xff"))

        return [agent_id for _, agent_id in self._index[start:end]]


class AgentStore:
    """In-memory store for AgentRecords, RiskFindings, and PolicyRecommendations.

    Uses multiple dict-based indexes to support O(1) lookups on all
    join key types used by the correlation engine:

    - Primary key: ``agent_id``
    - NHI ID index: ``nhi_id`` → list of ``agent_id``
    - Host+PID index: ``(host_id, pid)`` → list of ``agent_id``
    - Workload ID index: ``workload_id`` → list of ``agent_id``

    Temporal queries (``find_in_time_window``) use a TimeWindowIndex
    with bisect for O(log n) lookups instead of linear scan.

    All mutating operations are guarded by an ``asyncio.Lock`` so that
    concurrent FastAPI requests do not corrupt internal state.
    """

    def __init__(self) -> None:
        # ── Primary storage ──────────────────────────────────────────
        self._agents: dict[str, AgentRecord] = {}

        # ── Secondary indexes (maps key → set of agent_ids) ──────────
        self._nhi_index: dict[str, set[str]] = {}
        self._host_pid_index: dict[tuple[str, int], set[str]] = {}
        self._workload_index: dict[str, set[str]] = {}

        # ── Risk findings keyed by agent_id ──────────────────────────
        self._risk_findings: dict[str, list[RiskFinding]] = {}

        # ── Policy recommendations keyed by agent_id ─────────────────
        self._policy_recommendations: dict[str, list[PolicyRecommendation]] = {}

        # ── Concurrency guard ────────────────────────────────────────
        self._lock = asyncio.Lock()

        # ── Time-window index for O(log n) temporal queries ──────────
        self._time_index = TimeWindowIndex()

    # ── Agent CRUD ────────────────────────────────────────────────────

    async def upsert_agent(self, record: AgentRecord) -> AgentRecord:
        """Add or update an AgentRecord.

        If an agent with the same ``agent_id`` already exists, the
        record is replaced and all secondary indexes are rebuilt for
        that agent.  Returns the stored record.
        """
        async with self._lock:
            # If the agent already exists, remove old index entries first
            if record.agent_id in self._agents:
                self._remove_indexes(self._agents[record.agent_id])

            # Store the record
            self._agents[record.agent_id] = record

            # Rebuild indexes for the new/updated record
            self._add_indexes(record)

            return record

    async def get_agent(self, agent_id: str) -> AgentRecord | None:
        """Look up an agent by primary key.

        Returns ``None`` if no agent with the given ID exists.
        """
        # Read-only: no lock needed for dict lookup (GIL-safe for CPython)
        return self._agents.get(agent_id)

    async def find_by_nhi_id(self, nhi_id: str) -> list[AgentRecord]:
        """Return all agents matching the given NHI ID.

        Uses the NHI ID secondary index for O(1) lookup.
        """
        agent_ids = self._nhi_index.get(nhi_id, set())
        return [self._agents[aid] for aid in agent_ids if aid in self._agents]

    async def find_by_host_pid(self, host_id: str, pid: int) -> list[AgentRecord]:
        """Return all agents matching the given (host_id, pid) pair.

        Uses the host+PID secondary index for O(1) lookup.
        """
        agent_ids = self._host_pid_index.get((host_id, pid), set())
        return [self._agents[aid] for aid in agent_ids if aid in self._agents]

    async def find_by_workload_id(self, workload_id: str) -> list[AgentRecord]:
        """Return all agents matching the given workload ID.

        Uses the workload ID secondary index for O(1) lookup.
        """
        agent_ids = self._workload_index.get(workload_id, set())
        return [self._agents[aid] for aid in agent_ids if aid in self._agents]

    async def find_in_time_window(
        self,
        timestamp: datetime,
        delta_seconds: int,
    ) -> list[AgentRecord]:
        """Return agents whose ``last_seen`` falls within ``[timestamp - delta, timestamp + delta]``.

        Uses the TimeWindowIndex for O(log n) binary search instead
        of O(n) linear scan.  Falls back to linear scan if the time
        index returns no results (defensive).
        """
        agent_ids = self._time_index.find_in_window(timestamp, delta_seconds)
        results = [self._agents[aid] for aid in agent_ids if aid in self._agents]
        if not results:
            # Fallback: linear scan for safety
            lower = timestamp - timedelta(seconds=delta_seconds)
            upper = timestamp + timedelta(seconds=delta_seconds)
            results = [
                rec
                for rec in self._agents.values()
                if lower <= rec.last_seen <= upper
            ]
        return results

    async def list_agents(
        self,
        risk_tier: RiskTier | None = None,
    ) -> list[AgentRecord]:
        """Return all agents, optionally filtered by risk tier.

        Args:
            risk_tier: If provided, only agents with this tier are
                returned.

        Returns:
            List of matching AgentRecord instances.
        """
        agents = list(self._agents.values())
        if risk_tier is not None:
            agents = [a for a in agents if a.risk_tier is risk_tier]
        return agents

    # ── Risk Findings ─────────────────────────────────────────────────

    async def add_risk_finding(self, finding: RiskFinding) -> None:
        """Store a RiskFinding, indexed by the associated agent_id."""
        async with self._lock:
            if finding.agent_id not in self._risk_findings:
                self._risk_findings[finding.agent_id] = []
            self._risk_findings[finding.agent_id].append(finding)

    async def get_risk_findings(self, agent_id: str) -> list[RiskFinding]:
        """Return all risk findings for the given agent."""
        return list(self._risk_findings.get(agent_id, []))

    # ── Policy Recommendations ────────────────────────────────────────

    async def add_policy_recommendation(self, rec: PolicyRecommendation) -> None:
        """Store a PolicyRecommendation.

        Indexes by the agent_id referenced in the first evidence_ref,
        or by the first evidence ref's prefix if it follows the
        convention ``find-<agent-suffix>``.  Falls back to a generic
        key if no evidence_refs are present.

        Since PolicyRecommendation does not carry an ``agent_id``
        field directly, callers should provide the agent association
        explicitly.  For the MVP, we store recommendations indexed
        by the agent_id extracted from the evidence_refs pattern or
        via a separate method.
        """
        async with self._lock:
            # Try to infer agent_id from evidence_refs
            agent_id = self._infer_agent_id_from_evidence(rec.evidence_refs)
            if agent_id not in self._policy_recommendations:
                self._policy_recommendations[agent_id] = []
            self._policy_recommendations[agent_id].append(rec)

    async def add_policy_for_agent(
        self, agent_id: str, rec: PolicyRecommendation
    ) -> None:
        """Store a PolicyRecommendation explicitly associated with an agent.

        This is the preferred method when the agent_id is known at
        call time (e.g., during the policy recommendation pipeline
        stage).
        """
        async with self._lock:
            if agent_id not in self._policy_recommendations:
                self._policy_recommendations[agent_id] = []
            self._policy_recommendations[agent_id].append(rec)

    async def get_policy_recommendations(
        self, agent_id: str
    ) -> list[PolicyRecommendation]:
        """Return all policy recommendations for the given agent."""
        return list(self._policy_recommendations.get(agent_id, []))

    # ── Internal helpers ──────────────────────────────────────────────

    def _add_indexes(self, record: AgentRecord) -> None:
        """Populate secondary indexes for the given record."""
        # NHI ID index — derived from metadata if present
        nhi_id: str | None = record.metadata.get("nhi_id")
        if nhi_id is not None:
            if nhi_id not in self._nhi_index:
                self._nhi_index[nhi_id] = set()
            self._nhi_index[nhi_id].add(record.agent_id)

        # Host + PID index — derived from metadata if present
        host_id: str | None = record.metadata.get("host_id")
        pid_val: Any = record.metadata.get("pid")
        if host_id is not None and pid_val is not None:
            key = (host_id, int(pid_val))
            if key not in self._host_pid_index:
                self._host_pid_index[key] = set()
            self._host_pid_index[key].add(record.agent_id)

        # Workload ID index — derived from metadata if present
        workload_id: str | None = record.metadata.get("workload_id")
        if workload_id is not None:
            if workload_id not in self._workload_index:
                self._workload_index[workload_id] = set()
            self._workload_index[workload_id].add(record.agent_id)

        # Time-window index — always populated for every record
        self._time_index.add(record.last_seen, record.agent_id)

    def _remove_indexes(self, record: AgentRecord) -> None:
        """Remove secondary index entries for the given record."""
        # Remove from time-window index first
        self._time_index.remove(record.agent_id)

        nhi_id: str | None = record.metadata.get("nhi_id")
        if nhi_id is not None and nhi_id in self._nhi_index:
            self._nhi_index[nhi_id].discard(record.agent_id)
            if not self._nhi_index[nhi_id]:
                del self._nhi_index[nhi_id]

        host_id: str | None = record.metadata.get("host_id")
        pid_val: Any = record.metadata.get("pid")
        if host_id is not None and pid_val is not None:
            key = (host_id, int(pid_val))
            if key in self._host_pid_index:
                self._host_pid_index[key].discard(record.agent_id)
                if not self._host_pid_index[key]:
                    del self._host_pid_index[key]

        workload_id: str | None = record.metadata.get("workload_id")
        if workload_id is not None and workload_id in self._workload_index:
            self._workload_index[workload_id].discard(record.agent_id)
            if not self._workload_index[workload_id]:
                del self._workload_index[workload_id]

    @staticmethod
    def _infer_agent_id_from_evidence(evidence_refs: list[str]) -> str:
        """Best-effort inference of agent_id from evidence_refs.

        If evidence_refs contain finding IDs like ``find-001``, we
        return the first ref as a key.  If empty, returns a default
        ``__unassociated__`` key.  In production, this would be
        replaced by a proper foreign key relationship.
        """
        if evidence_refs:
            return evidence_refs[0]
        return "__unassociated__"
