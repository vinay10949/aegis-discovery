"""Tests for AEGIS-003: In-memory AgentStore.

Validates that:
  - All CRUD operations work correctly
  - Concurrent access does not corrupt data
  - Secondary indexes return correct results for all join key types
  - Risk findings and policy recommendations can be stored and retrieved
  - Time-window queries return correct results
  - Upsert correctly updates indexes when an agent changes
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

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


def _make_agent(
    agent_id: str = "agent-001",
    name: str = "test-agent",
    *,
    nhi_id: str | None = None,
    host_id: str | None = None,
    pid: int | None = None,
    workload_id: str | None = None,
    risk_score: int = 0,
    risk_tier: RiskTier = RiskTier.LOW,
    first_seen: datetime | None = None,
    last_seen: datetime | None = None,
) -> AgentRecord:
    """Helper to create an AgentRecord with optional index fields in metadata."""
    metadata: dict = {}
    if nhi_id is not None:
        metadata["nhi_id"] = nhi_id
    if host_id is not None:
        metadata["host_id"] = host_id
    if pid is not None:
        metadata["pid"] = pid
    if workload_id is not None:
        metadata["workload_id"] = workload_id
    return AgentRecord(
        agent_id=agent_id,
        name=name,
        risk_score=risk_score,
        risk_tier=risk_tier,
        first_seen=first_seen or datetime(2026, 1, 1, tzinfo=UTC),
        last_seen=last_seen or datetime(2026, 5, 1, tzinfo=UTC),
        metadata=metadata,
    )


def _make_finding(
    finding_id: str = "find-001",
    agent_id: str = "agent-001",
    rule_id: str = "phi-external-llm",
    severity: Severity = Severity.HIGH,
) -> RiskFinding:
    """Helper to create a RiskFinding."""
    return RiskFinding(
        finding_id=finding_id,
        agent_id=agent_id,
        rule_id=rule_id,
        severity=severity,
        description="Test finding",
        evidence={"test": True},
    )


def _make_policy(
    policy_id: str = "pol-001",
    policy_name: str = "phi-handling-v3",
    priority: PolicyPriority = PolicyPriority.HIGH,
    evidence_refs: list[str] | None = None,
) -> PolicyRecommendation:
    """Helper to create a PolicyRecommendation."""
    return PolicyRecommendation(
        policy_id=policy_id,
        policy_name=policy_name,
        description="Test policy",
        rationale="Test rationale",
        evidence_refs=evidence_refs or ["find-001"],
        priority=priority,
    )


# ── Agent CRUD ────────────────────────────────────────────────────────


class TestAgentCRUD:
    """Basic create, read, update, and delete operations."""

    @pytest.mark.asyncio
    async def test_upsert_and_get(self, store: AgentStore) -> None:
        """Insert an agent and retrieve it by ID."""
        agent = _make_agent()
        await store.upsert_agent(agent)
        result = await store.get_agent(agent.agent_id)
        assert result is not None
        assert result.agent_id == "agent-001"
        assert result.name == "test-agent"

    @pytest.mark.asyncio
    async def test_get_nonexistent_returns_none(self, store: AgentStore) -> None:
        """Looking up a missing agent returns None."""
        result = await store.get_agent("does-not-exist")
        assert result is None

    @pytest.mark.asyncio
    async def test_upsert_updates_existing(self, store: AgentStore) -> None:
        """Upserting with the same agent_id replaces the record."""
        agent = _make_agent(risk_score=10)
        await store.upsert_agent(agent)

        updated = _make_agent(risk_score=75, risk_tier=RiskTier.HIGH)
        await store.upsert_agent(updated)

        result = await store.get_agent("agent-001")
        assert result is not None
        assert result.risk_score == 75
        assert result.risk_tier is RiskTier.HIGH

    @pytest.mark.asyncio
    async def test_list_agents_empty(self, store: AgentStore) -> None:
        """List on an empty store returns an empty list."""
        agents = await store.list_agents()
        assert agents == []

    @pytest.mark.asyncio
    async def test_list_agents_all(self, store: AgentStore) -> None:
        """List returns all inserted agents."""
        await store.upsert_agent(_make_agent("a1", "agent-1"))
        await store.upsert_agent(_make_agent("a2", "agent-2"))
        agents = await store.list_agents()
        assert len(agents) == 2
        assert {a.agent_id for a in agents} == {"a1", "a2"}

    @pytest.mark.asyncio
    async def test_list_agents_filtered_by_risk_tier(self, store: AgentStore) -> None:
        """Filtering by risk_tier returns only matching agents."""
        await store.upsert_agent(_make_agent("a1", "low-agent", risk_tier=RiskTier.LOW))
        await store.upsert_agent(
            _make_agent("a2", "high-agent", risk_score=80, risk_tier=RiskTier.HIGH)
        )
        high_agents = await store.list_agents(risk_tier=RiskTier.HIGH)
        assert len(high_agents) == 1
        assert high_agents[0].agent_id == "a2"

    @pytest.mark.asyncio
    async def test_list_agents_filter_no_match(self, store: AgentStore) -> None:
        """Filtering for a tier with no agents returns an empty list."""
        await store.upsert_agent(_make_agent(risk_tier=RiskTier.LOW))
        result = await store.list_agents(risk_tier=RiskTier.HIGH)
        assert result == []


# ── NHI ID Index ─────────────────────────────────────────────────────


class TestNhiIdIndex:
    """Lookups by NHI ID."""

    @pytest.mark.asyncio
    async def test_find_by_nhi_id(self, store: AgentStore) -> None:
        """Agents can be found by their NHI ID."""
        agent = _make_agent(nhi_id="nhi-001")
        await store.upsert_agent(agent)
        results = await store.find_by_nhi_id("nhi-001")
        assert len(results) == 1
        assert results[0].agent_id == "agent-001"

    @pytest.mark.asyncio
    async def test_find_by_nhi_id_no_match(self, store: AgentStore) -> None:
        """Searching for a nonexistent NHI ID returns empty list."""
        results = await store.find_by_nhi_id("nhi-999")
        assert results == []

    @pytest.mark.asyncio
    async def test_multiple_agents_same_nhi_id(self, store: AgentStore) -> None:
        """Multiple agents can share the same NHI ID."""
        await store.upsert_agent(_make_agent("a1", "agent-1", nhi_id="nhi-shared"))
        await store.upsert_agent(_make_agent("a2", "agent-2", nhi_id="nhi-shared"))
        results = await store.find_by_nhi_id("nhi-shared")
        assert len(results) == 2
        assert {a.agent_id for a in results} == {"a1", "a2"}


# ── Host + PID Index ─────────────────────────────────────────────────


class TestHostPidIndex:
    """Lookups by (host_id, pid) pair."""

    @pytest.mark.asyncio
    async def test_find_by_host_pid(self, store: AgentStore) -> None:
        """Agents can be found by host_id + pid."""
        agent = _make_agent(host_id="host-42", pid=1234)
        await store.upsert_agent(agent)
        results = await store.find_by_host_pid("host-42", 1234)
        assert len(results) == 1
        assert results[0].agent_id == "agent-001"

    @pytest.mark.asyncio
    async def test_find_by_host_pid_no_match(self, store: AgentStore) -> None:
        """Searching with a non-matching pair returns empty list."""
        results = await store.find_by_host_pid("host-99", 9999)
        assert results == []

    @pytest.mark.asyncio
    async def test_different_pid_same_host(self, store: AgentStore) -> None:
        """Different PIDs on the same host produce separate index entries."""
        await store.upsert_agent(
            _make_agent("a1", "agent-1", host_id="host-1", pid=100)
        )
        await store.upsert_agent(
            _make_agent("a2", "agent-2", host_id="host-1", pid=200)
        )
        r1 = await store.find_by_host_pid("host-1", 100)
        r2 = await store.find_by_host_pid("host-1", 200)
        assert len(r1) == 1
        assert len(r2) == 1
        assert r1[0].agent_id == "a1"
        assert r2[0].agent_id == "a2"


# ── Workload ID Index ────────────────────────────────────────────────


class TestWorkloadIdIndex:
    """Lookups by workload ID."""

    @pytest.mark.asyncio
    async def test_find_by_workload_id(self, store: AgentStore) -> None:
        """Agents can be found by workload ID."""
        agent = _make_agent(workload_id="pod-x")
        await store.upsert_agent(agent)
        results = await store.find_by_workload_id("pod-x")
        assert len(results) == 1
        assert results[0].agent_id == "agent-001"

    @pytest.mark.asyncio
    async def test_find_by_workload_id_no_match(self, store: AgentStore) -> None:
        """Searching for a nonexistent workload ID returns empty list."""
        results = await store.find_by_workload_id("pod-ghost")
        assert results == []


# ── Time Window Query ────────────────────────────────────────────────


class TestTimeWindow:
    """Temporal queries based on last_seen timestamps."""

    @pytest.mark.asyncio
    async def test_find_in_time_window(self, store: AgentStore) -> None:
        """Agents with last_seen within the window are returned."""
        ts = datetime(2026, 5, 1, 12, 0, tzinfo=UTC)
        await store.upsert_agent(
            _make_agent("a1", "in-window", last_seen=ts)
        )
        await store.upsert_agent(
            _make_agent(
                "a2",
                "out-window",
                last_seen=datetime(2026, 1, 1, tzinfo=UTC),
            )
        )
        results = await store.find_in_time_window(ts, delta_seconds=300)
        assert len(results) == 1
        assert results[0].agent_id == "a1"

    @pytest.mark.asyncio
    async def test_find_in_time_window_boundary(self, store: AgentStore) -> None:
        """Agent exactly at the boundary (delta seconds away) is included."""
        ts = datetime(2026, 5, 1, 12, 0, tzinfo=UTC)
        boundary = ts + timedelta(seconds=300)
        await store.upsert_agent(
            _make_agent("a-boundary", "boundary-agent", last_seen=boundary)
        )
        results = await store.find_in_time_window(ts, delta_seconds=300)
        assert any(a.agent_id == "a-boundary" for a in results)

    @pytest.mark.asyncio
    async def test_find_in_time_window_empty(self, store: AgentStore) -> None:
        """Empty store returns empty list for time window queries."""
        ts = datetime(2026, 5, 1, 12, 0, tzinfo=UTC)
        results = await store.find_in_time_window(ts, delta_seconds=300)
        assert results == []


# ── Risk Findings ────────────────────────────────────────────────────


class TestRiskFindings:
    """Storage and retrieval of risk findings."""

    @pytest.mark.asyncio
    async def test_add_and_get_risk_finding(self, store: AgentStore) -> None:
        """Risk findings can be stored and retrieved by agent_id."""
        finding = _make_finding()
        await store.add_risk_finding(finding)
        results = await store.get_risk_findings("agent-001")
        assert len(results) == 1
        assert results[0].finding_id == "find-001"
        assert results[0].rule_id == "phi-external-llm"

    @pytest.mark.asyncio
    async def test_get_risk_findings_empty(self, store: AgentStore) -> None:
        """Agent with no findings returns empty list."""
        results = await store.get_risk_findings("no-such-agent")
        assert results == []

    @pytest.mark.asyncio
    async def test_multiple_findings_same_agent(self, store: AgentStore) -> None:
        """Multiple risk findings for the same agent are all retrievable."""
        f1 = _make_finding("find-001", "agent-1", "phi-external-llm", Severity.HIGH)
        f2 = _make_finding("find-002", "agent-1", "no-aegis-sdk", Severity.MEDIUM)
        await store.add_risk_finding(f1)
        await store.add_risk_finding(f2)
        results = await store.get_risk_findings("agent-1")
        assert len(results) == 2
        assert {r.rule_id for r in results} == {"phi-external-llm", "no-aegis-sdk"}


# ── Policy Recommendations ───────────────────────────────────────────


class TestPolicyRecommendations:
    """Storage and retrieval of policy recommendations."""

    @pytest.mark.asyncio
    async def test_add_and_get_policy(self, store: AgentStore) -> None:
        """Policy recommendations can be stored and retrieved by agent_id."""
        policy = _make_policy()
        await store.add_policy_for_agent("agent-001", policy)
        results = await store.get_policy_recommendations("agent-001")
        assert len(results) == 1
        assert results[0].policy_name == "phi-handling-v3"

    @pytest.mark.asyncio
    async def test_get_policies_empty(self, store: AgentStore) -> None:
        """Agent with no policies returns empty list."""
        results = await store.get_policy_recommendations("no-such-agent")
        assert results == []

    @pytest.mark.asyncio
    async def test_add_policy_with_evidence_refs(self, store: AgentStore) -> None:
        """Policy with evidence_refs is stored using the add method."""
        policy = _make_policy(evidence_refs=["find-001", "find-002"])
        await store.add_policy_for_agent("agent-1", policy)
        results = await store.get_policy_recommendations("agent-1")
        assert len(results) == 1
        assert results[0].evidence_refs == ["find-001", "find-002"]


# ── Index Updates on Upsert ──────────────────────────────────────────


class TestIndexUpdates:
    """Verify that indexes are correctly updated when agents are upserted."""

    @pytest.mark.asyncio
    async def test_upsert_updates_nhi_index(self, store: AgentStore) -> None:
        """Changing NHI ID on upsert removes old index and creates new one."""
        agent = _make_agent(nhi_id="nhi-old")
        await store.upsert_agent(agent)

        # Should find under old NHI ID
        results = await store.find_by_nhi_id("nhi-old")
        assert len(results) == 1

        # Update with new NHI ID
        updated = _make_agent(nhi_id="nhi-new")
        await store.upsert_agent(updated)

        # Old NHI ID should return empty
        old_results = await store.find_by_nhi_id("nhi-old")
        assert old_results == []

        # New NHI ID should find the agent
        new_results = await store.find_by_nhi_id("nhi-new")
        assert len(new_results) == 1

    @pytest.mark.asyncio
    async def test_upsert_updates_host_pid_index(self, store: AgentStore) -> None:
        """Changing host+pid on upsert updates the host_pid index."""
        agent = _make_agent(host_id="host-old", pid=100)
        await store.upsert_agent(agent)

        updated = _make_agent(host_id="host-new", pid=200)
        await store.upsert_agent(updated)

        old_results = await store.find_by_host_pid("host-old", 100)
        assert old_results == []

        new_results = await store.find_by_host_pid("host-new", 200)
        assert len(new_results) == 1


# ── Concurrent Access ────────────────────────────────────────────────


class TestConcurrentAccess:
    """Verify asyncio.Lock prevents data corruption under concurrent writes."""

    @pytest.mark.asyncio
    async def test_concurrent_upserts(self, store: AgentStore) -> None:
        """Multiple concurrent upserts do not corrupt the store."""
        import asyncio

        agents = [_make_agent(f"a-{i}", f"agent-{i}", nhi_id=f"nhi-{i}") for i in range(20)]
        await asyncio.gather(*(store.upsert_agent(a) for a in agents))

        all_agents = await store.list_agents()
        assert len(all_agents) == 20

    @pytest.mark.asyncio
    async def test_concurrent_reads_during_write(self, store: AgentStore) -> None:
        """Reads during a write return consistent data."""
        import asyncio

        await store.upsert_agent(_make_agent("a1", "agent-1"))

        async def writer() -> None:
            for i in range(10):
                await store.upsert_agent(
                    _make_agent(f"a-w-{i}", f"writer-{i}")
                )

        async def reader() -> list[AgentRecord]:
            return await store.list_agents()

        write_task = asyncio.create_task(writer())
        read_task = asyncio.create_task(reader())

        await asyncio.gather(write_task, read_task)
        agents = await store.list_agents()
        # At least the initial agent + 10 writer agents
        assert len(agents) >= 11
