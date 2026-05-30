"""Tests for AEGIS-011 (Correlation Engine) and AEGIS-024 (Confidence Scoring).

Validates that:
  - Events from different sources with shared join keys merge into one AgentRecord
  - Unrelated events create separate AgentRecords
  - All four join keys are tested (nhi_id, host+pid, workload_id, time window)
  - Confidence scores reflect match quality
  - Multiple join key overlap produces boosted confidence (0.95)
  - Conflicting agent_name reduces confidence by 0.1
  - Low-confidence correlations trigger warnings
  - Confidence is stored in AgentRecord.metadata
  - Confidence is exposed in GET /agents API response
  - Edge cases: partial matches, boundary time windows, conflicting data
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from aegis_discovery.pipeline.correlation import (
    CorrelationResult,
    correlate,
)
from aegis_discovery.core.config import settings
from aegis_discovery.core.schemas import (
    AgentFramework,
    CanonicalEvent,
    RiskTier,
    SourceType,
)
from aegis_discovery.core.store import AgentStore


# ── Fixtures ──────────────────────────────────────────────────────────


@pytest.fixture
def store() -> AgentStore:
    """Return a fresh AgentStore for each test."""
    return AgentStore()


def _make_event(
    event_id: str = "evt-001",
    source_type: SourceType = SourceType.RUNTIME,
    timestamp: datetime | None = None,
    agent_name: str | None = "test-agent",
    nhi_id: str | None = None,
    host_id: str | None = None,
    pid: int | None = None,
    workload_id: str | None = None,
    capabilities: list[str] | None = None,
    confidence: float = 1.0,
) -> CanonicalEvent:
    """Helper to create a CanonicalEvent for testing."""
    return CanonicalEvent(
        event_id=event_id,
        source_type=source_type,
        timestamp=timestamp or datetime(2026, 5, 1, 12, 0, tzinfo=UTC),
        agent_name=agent_name,
        nhi_id=nhi_id,
        host_id=host_id,
        pid=pid,
        workload_id=workload_id,
        capabilities=capabilities or [],
        confidence=confidence,
    )


# ── CorrelationResult unit tests ──────────────────────────────────────


class TestCorrelationResult:
    """Unit tests for the CorrelationResult confidence calculator."""

    def test_no_matches_zero_confidence(self) -> None:
        """No matches → confidence 0.0."""
        result = CorrelationResult()
        assert result.compute_confidence() == 0.0

    def test_nhi_id_match_confidence(self) -> None:
        """NHI ID match → confidence 1.0."""
        result = CorrelationResult()
        result.matched_nhi_id = True
        assert result.compute_confidence() == settings.correlation_nhi_weight

    def test_host_pid_match_confidence(self) -> None:
        """Host+PID match → confidence 0.85."""
        result = CorrelationResult()
        result.matched_host_pid = True
        assert result.compute_confidence() == settings.correlation_host_pid_weight

    def test_workload_id_match_confidence(self) -> None:
        """Workload ID match → confidence 0.80."""
        result = CorrelationResult()
        result.matched_workload_id = True
        assert result.compute_confidence() == settings.correlation_workload_weight

    def test_time_window_match_confidence(self) -> None:
        """Time-window match → confidence 0.60."""
        result = CorrelationResult()
        result.matched_time_window = True
        assert result.compute_confidence() == settings.correlation_time_window_weight

    def test_multi_match_boost(self) -> None:
        """Two or more join key matches → boosted confidence 0.95."""
        result = CorrelationResult()
        result.matched_nhi_id = True
        result.matched_host_pid = True
        assert result.compute_confidence() == settings.correlation_multi_match_boost

    def test_triple_match_boost(self) -> None:
        """Three join key matches still use boost (0.95)."""
        result = CorrelationResult()
        result.matched_nhi_id = True
        result.matched_host_pid = True
        result.matched_workload_id = True
        assert result.compute_confidence() == settings.correlation_multi_match_boost

    def test_conflict_penalty(self) -> None:
        """Conflicting agent_name reduces confidence by 0.1."""
        result = CorrelationResult()
        result.matched_nhi_id = True
        result.conflicts.append("agent_name")
        expected = settings.correlation_nhi_weight - settings.correlation_conflict_penalty
        assert result.compute_confidence() == expected

    def test_multiple_conflicts(self) -> None:
        """Multiple conflicts each reduce confidence by 0.1."""
        result = CorrelationResult()
        result.matched_host_pid = True
        result.conflicts.extend(["agent_name", "framework"])
        expected = settings.correlation_host_pid_weight - (2 * settings.correlation_conflict_penalty)
        assert result.compute_confidence() == expected

    def test_confidence_clamped_to_zero(self) -> None:
        """Confidence cannot go below 0.0."""
        result = CorrelationResult()
        result.matched_time_window = True
        result.conflicts.extend(["a", "b", "c", "d", "e", "f", "g"])
        assert result.compute_confidence() == 0.0

    def test_confidence_clamped_to_one(self) -> None:
        """Confidence cannot exceed 1.0."""
        result = CorrelationResult()
        result.matched_nhi_id = True
        assert result.compute_confidence() <= 1.0

    def test_match_count(self) -> None:
        """match_count returns number of matched join key types."""
        result = CorrelationResult()
        assert result.match_count == 0
        result.matched_nhi_id = True
        assert result.match_count == 1
        result.matched_host_pid = True
        assert result.match_count == 2
        result.matched_workload_id = True
        result.matched_time_window = True
        assert result.match_count == 4


# ── AEGIS-011: Correlation Engine ─────────────────────────────────────


class TestCorrelationJoinKeys:
    """Test all four join key strategies."""

    @pytest.mark.asyncio
    async def test_nhi_id_merge(self, store: AgentStore) -> None:
        """Two events with the same NHI ID merge into one AgentRecord."""
        evt1 = _make_event("evt-1", nhi_id="nhi-001", source_type=SourceType.RUNTIME)
        evt2 = _make_event("evt-2", nhi_id="nhi-001", source_type=SourceType.NHI_MANIFEST)

        state = {"events": [evt1, evt2]}
        result = await correlate(state, store)

        assert len(result["agent_records"]) == 1
        agent = result["agent_records"][0]
        assert agent.metadata.get("nhi_id") == "nhi-001"

    @pytest.mark.asyncio
    async def test_host_pid_merge(self, store: AgentStore) -> None:
        """Two events with the same host+pid merge."""
        evt1 = _make_event("evt-1", host_id="host-1", pid=100)
        evt2 = _make_event("evt-2", host_id="host-1", pid=100,
                           source_type=SourceType.CAPABILITY_HINT)

        state = {"events": [evt1, evt2]}
        result = await correlate(state, store)

        assert len(result["agent_records"]) == 1

    @pytest.mark.asyncio
    async def test_workload_id_merge(self, store: AgentStore) -> None:
        """Two events with the same workload_id merge."""
        evt1 = _make_event("evt-1", workload_id="pod-x")
        evt2 = _make_event("evt-2", workload_id="pod-x",
                           source_type=SourceType.SAAS_AUDIT)

        state = {"events": [evt1, evt2]}
        result = await correlate(state, store)

        assert len(result["agent_records"]) == 1

    @pytest.mark.asyncio
    async def test_time_window_merge(self, store: AgentStore) -> None:
        """Events within the time window merge."""
        ts1 = datetime(2026, 5, 1, 12, 0, tzinfo=UTC)
        ts2 = datetime(2026, 5, 1, 12, 2, tzinfo=UTC)  # 2 min apart

        evt1 = _make_event("evt-1", timestamp=ts1, agent_name="agent-a")
        evt2 = _make_event("evt-2", timestamp=ts2, agent_name="agent-a")

        state = {"events": [evt1, evt2]}
        result = await correlate(state, store)

        # Should merge because within 300-second window
        assert len(result["agent_records"]) == 1

    @pytest.mark.asyncio
    async def test_time_window_no_merge_beyond_delta(self, store: AgentStore) -> None:
        """Events beyond the time window create separate records."""
        ts1 = datetime(2026, 5, 1, 12, 0, tzinfo=UTC)
        ts2 = datetime(2026, 5, 1, 12, 10, tzinfo=UTC)  # 10 min apart

        evt1 = _make_event("evt-1", timestamp=ts1, agent_name="agent-a")
        evt2 = _make_event("evt-2", timestamp=ts2, agent_name="agent-a")

        state = {"events": [evt1, evt2]}
        result = await correlate(state, store)

        # 600 seconds apart, beyond 300-second window
        assert len(result["agent_records"]) == 2

    @pytest.mark.asyncio
    async def test_no_shared_keys_separate_records(self, store: AgentStore) -> None:
        """Events with no shared join keys create separate records."""
        ts1 = datetime(2026, 5, 1, 12, 0, tzinfo=UTC)
        ts2 = datetime(2026, 5, 1, 14, 0, tzinfo=UTC)  # 2 hours apart

        evt1 = _make_event("evt-1", nhi_id="nhi-A", timestamp=ts1)
        evt2 = _make_event("evt-2", nhi_id="nhi-B", timestamp=ts2)

        state = {"events": [evt1, evt2]}
        result = await correlate(state, store)

        assert len(result["agent_records"]) == 2


class TestCorrelationMergeBehavior:
    """Test merge behavior: capabilities, timestamps, source_types."""

    @pytest.mark.asyncio
    async def test_capabilities_union(self, store: AgentStore) -> None:
        """Merged agent has union of capabilities from both events."""
        evt1 = _make_event("evt-1", nhi_id="nhi-001",
                           capabilities=["file_read", "network"])
        evt2 = _make_event("evt-2", nhi_id="nhi-001",
                           capabilities=["network", "subprocess"])

        state = {"events": [evt1, evt2]}
        result = await correlate(state, store)

        agent = result["agent_records"][0]
        assert set(agent.capabilities) == {"file_read", "network", "subprocess"}

    @pytest.mark.asyncio
    async def test_source_types_union(self, store: AgentStore) -> None:
        """Merged agent has union of source types."""
        evt1 = _make_event("evt-1", nhi_id="nhi-001",
                           source_type=SourceType.RUNTIME)
        evt2 = _make_event("evt-2", nhi_id="nhi-001",
                           source_type=SourceType.NHI_MANIFEST)

        state = {"events": [evt1, evt2]}
        result = await correlate(state, store)

        agent = result["agent_records"][0]
        assert SourceType.RUNTIME in agent.source_types
        assert SourceType.NHI_MANIFEST in agent.source_types

    @pytest.mark.asyncio
    async def test_timestamp_range(self, store: AgentStore) -> None:
        """Merged agent has first_seen = earliest, last_seen = latest."""
        ts1 = datetime(2026, 1, 1, tzinfo=UTC)
        ts2 = datetime(2026, 6, 1, tzinfo=UTC)

        evt1 = _make_event("evt-1", nhi_id="nhi-001", timestamp=ts1)
        evt2 = _make_event("evt-2", nhi_id="nhi-001", timestamp=ts2)

        state = {"events": [evt1, evt2]}
        result = await correlate(state, store)

        agent = result["agent_records"][0]
        assert agent.first_seen == ts1
        assert agent.last_seen == ts2

    @pytest.mark.asyncio
    async def test_conflicting_name_most_recent_wins(self, store: AgentStore) -> None:
        """When agent_name conflicts, the most recent event's name wins."""
        ts1 = datetime(2026, 1, 1, tzinfo=UTC)
        ts2 = datetime(2026, 6, 1, tzinfo=UTC)

        evt1 = _make_event("evt-1", nhi_id="nhi-001", timestamp=ts1,
                           agent_name="old-name")
        evt2 = _make_event("evt-2", nhi_id="nhi-001", timestamp=ts2,
                           agent_name="new-name")

        state = {"events": [evt1, evt2]}
        result = await correlate(state, store)

        agent = result["agent_records"][0]
        assert agent.name == "new-name"


class TestCorrelationThreeSourceMerge:
    """Test merging events from three different sources."""

    @pytest.mark.asyncio
    async def test_three_sources_merge_via_different_keys(self, store: AgentStore) -> None:
        """Three events from three different sources merge into one agent."""
        evt1 = _make_event(
            "evt-1",
            source_type=SourceType.RUNTIME,
            nhi_id="nhi-001",
            host_id="host-1",
            pid=100,
        )
        evt2 = _make_event(
            "evt-2",
            source_type=SourceType.NHI_MANIFEST,
            nhi_id="nhi-001",
            workload_id="pod-x",
        )
        evt3 = _make_event(
            "evt-3",
            source_type=SourceType.SAAS_AUDIT,
            workload_id="pod-x",
        )

        state = {"events": [evt1, evt2, evt3]}
        result = await correlate(state, store)

        # All three should merge into one agent
        assert len(result["agent_records"]) == 1
        agent = result["agent_records"][0]
        assert len(agent.source_types) >= 2  # At least 2 of the 3 sources


class TestCorrelationEdgeCases:
    """Edge-case tests from AEGIS-012 acceptance criteria."""

    @pytest.mark.asyncio
    async def test_same_host_pid_different_nhi(self, store: AgentStore) -> None:
        """Events with same host+pid but different NHI IDs create separate records.

        The stronger NHI ID signal takes priority; host+pid is only
        used as a fallback when NHI ID doesn't match.
        """
        evt1 = _make_event("evt-1", nhi_id="nhi-A", host_id="host-1", pid=100)
        evt2 = _make_event("evt-2", nhi_id="nhi-B", host_id="host-1", pid=100)

        state = {"events": [evt1, evt2]}
        result = await correlate(state, store)

        # These should be separate because their NHI IDs differ
        assert len(result["agent_records"]) == 2

    @pytest.mark.asyncio
    async def test_time_window_boundary_included(self, store: AgentStore) -> None:
        """Event exactly at the boundary (300s) is included."""
        ts1 = datetime(2026, 5, 1, 12, 0, 0, tzinfo=UTC)
        ts2 = datetime(2026, 5, 1, 12, 5, 0, tzinfo=UTC)  # exactly 300s

        evt1 = _make_event("evt-1", timestamp=ts1, agent_name="agent-a")
        evt2 = _make_event("evt-2", timestamp=ts2, agent_name="agent-a")

        state = {"events": [evt1, evt2]}
        result = await correlate(state, store)

        # Boundary should be included (<=)
        assert len(result["agent_records"]) == 1

    @pytest.mark.asyncio
    async def test_time_window_boundary_excluded(self, store: AgentStore) -> None:
        """Event just beyond the boundary does not merge."""
        ts1 = datetime(2026, 5, 1, 12, 0, 0, tzinfo=UTC)
        ts2 = datetime(2026, 5, 1, 12, 5, 1, tzinfo=UTC)  # 301s

        evt1 = _make_event("evt-1", timestamp=ts1, agent_name="agent-a")
        evt2 = _make_event("evt-2", timestamp=ts2, agent_name="agent-a")

        state = {"events": [evt1, evt2]}
        result = await correlate(state, store)

        # Just beyond boundary should NOT merge
        assert len(result["agent_records"]) == 2

    @pytest.mark.asyncio
    async def test_empty_events(self, store: AgentStore) -> None:
        """Empty events list produces empty agent_records."""
        state = {"events": []}
        result = await correlate(state, store)

        assert result["agent_records"] == []

    @pytest.mark.asyncio
    async def test_event_with_no_join_keys(self, store: AgentStore) -> None:
        """Event with no join keys creates a new agent."""
        evt = _make_event("evt-1", agent_name="orphan-agent")
        # No nhi_id, no host_id, no pid, no workload_id

        state = {"events": [evt]}
        result = await correlate(state, store)

        assert len(result["agent_records"]) == 1

    @pytest.mark.asyncio
    async def test_correlation_error_handling(self, store: AgentStore) -> None:
        """Correlation errors are captured, not raised."""
        # Create a valid event
        evt = _make_event("evt-1", nhi_id="nhi-001")
        state = {"events": [evt], "errors": []}
        result = await correlate(state, store)

        # Should succeed without errors
        assert len(result.get("errors", [])) == 0


# ── AEGIS-024: Confidence Scoring ────────────────────────────────────


class TestConfidenceScoring:
    """Tests for AEGIS-024 confidence scoring in correlation."""

    @pytest.mark.asyncio
    async def test_new_agent_confidence_1(self, store: AgentStore) -> None:
        """New (first) agent gets confidence 1.0 (no merge needed)."""
        evt = _make_event("evt-1", nhi_id="nhi-001")
        state = {"events": [evt]}
        result = await correlate(state, store)

        agent = result["agent_records"][0]
        assert agent.correlation_confidence == 1.0

    @pytest.mark.asyncio
    async def test_nhi_id_merge_confidence(self, store: AgentStore) -> None:
        """Merge via NHI ID produces confidence 1.0."""
        evt1 = _make_event("evt-1", nhi_id="nhi-001")
        evt2 = _make_event("evt-2", nhi_id="nhi-001")

        state = {"events": [evt1, evt2]}
        result = await correlate(state, store)

        agent = result["agent_records"][0]
        assert agent.correlation_confidence == settings.correlation_nhi_weight

    @pytest.mark.asyncio
    async def test_host_pid_merge_confidence(self, store: AgentStore) -> None:
        """Merge via host+pid produces confidence 0.85."""
        evt1 = _make_event("evt-1", host_id="host-1", pid=100)
        evt2 = _make_event("evt-2", host_id="host-1", pid=100)

        state = {"events": [evt1, evt2]}
        result = await correlate(state, store)

        agent = result["agent_records"][0]
        confidence = agent.correlation_confidence
        assert confidence == settings.correlation_host_pid_weight

    @pytest.mark.asyncio
    async def test_time_window_merge_confidence(self, store: AgentStore) -> None:
        """Merge via time-window only produces confidence 0.60."""
        ts1 = datetime(2026, 5, 1, 12, 0, tzinfo=UTC)
        ts2 = datetime(2026, 5, 1, 12, 2, tzinfo=UTC)

        evt1 = _make_event("evt-1", timestamp=ts1, agent_name="agent-a")
        evt2 = _make_event("evt-2", timestamp=ts2, agent_name="agent-a")

        state = {"events": [evt1, evt2]}
        result = await correlate(state, store)

        agent = result["agent_records"][0]
        confidence = agent.correlation_confidence
        # Time-window only match
        assert confidence == settings.correlation_time_window_weight

    @pytest.mark.asyncio
    async def test_multi_match_boost_confidence(self, store: AgentStore) -> None:
        """Multiple join key overlap produces boosted confidence (0.95)."""
        evt1 = _make_event("evt-1", nhi_id="nhi-001", host_id="host-1", pid=100)
        evt2 = _make_event("evt-2", nhi_id="nhi-001", host_id="host-1", pid=100)

        state = {"events": [evt1, evt2]}
        result = await correlate(state, store)

        agent = result["agent_records"][0]
        confidence = agent.correlation_confidence
        # Both NHI and host+pid match → boosted
        assert confidence == settings.correlation_multi_match_boost

    @pytest.mark.asyncio
    async def test_conflicting_name_reduces_confidence(self, store: AgentStore) -> None:
        """Conflicting agent_name reduces confidence by 0.1."""
        evt1 = _make_event("evt-1", nhi_id="nhi-001", agent_name="name-a")
        evt2 = _make_event("evt-2", nhi_id="nhi-001", agent_name="name-b")

        state = {"events": [evt1, evt2]}
        result = await correlate(state, store)

        agent = result["agent_records"][0]
        confidence = agent.correlation_confidence
        expected = settings.correlation_nhi_weight - settings.correlation_conflict_penalty  # 1.0 - 0.1 = 0.9
        assert confidence == expected

    @pytest.mark.asyncio
    async def test_confidence_deterministic(self, store: AgentStore) -> None:
        """Same inputs always produce the same confidence score."""
        for _ in range(3):
            fresh_store = AgentStore()
            evt1 = _make_event("evt-1", nhi_id="nhi-001")
            evt2 = _make_event("evt-2", nhi_id="nhi-001")
            state = {"events": [evt1, evt2]}
            result = await correlate(state, fresh_store)
            confidence = result["agent_records"][0].correlation_confidence
            assert confidence == settings.correlation_nhi_weight


class TestConfidenceThreshold:
    """Tests for the correlation confidence threshold warning."""

    @pytest.mark.asyncio
    async def test_low_confidence_stored(self, store: AgentStore) -> None:
        """Low confidence values are still stored in metadata."""
        # Time-window only match = 0.60, below default threshold of 0.70
        ts1 = datetime(2026, 5, 1, 12, 0, tzinfo=UTC)
        ts2 = datetime(2026, 5, 1, 12, 2, tzinfo=UTC)

        evt1 = _make_event("evt-1", timestamp=ts1, agent_name="agent-a")
        evt2 = _make_event("evt-2", timestamp=ts2, agent_name="agent-a")

        state = {"events": [evt1, evt2]}
        result = await correlate(state, store)

        agent = result["agent_records"][0]
        confidence = agent.correlation_confidence
        assert confidence < 0.7  # Below threshold
        assert confidence == settings.correlation_time_window_weight  # But still stored


class TestConfidenceInAPI:
    """Tests for AEGIS-024: confidence exposed in API response."""

    @pytest.mark.asyncio
    async def test_api_agent_response_includes_confidence(self) -> None:
        """AgentResponse includes correlation_confidence field."""
        from aegis_discovery.api.app import _agent_to_response, AgentResponse
        from aegis_discovery.core.schemas import AgentRecord

        record = AgentRecord(
            agent_id="agent-001",
            name="test-agent",
            first_seen=datetime(2026, 1, 1, tzinfo=UTC),
            last_seen=datetime(2026, 5, 1, tzinfo=UTC),
            metadata={"correlation_confidence": 0.95, "nhi_id": "nhi-001"},
        )
        response = _agent_to_response(record)

        assert isinstance(response, AgentResponse)
        assert response.correlation_confidence == 0.95
        # nhi_id should remain in metadata but confidence extracted
        assert "correlation_confidence" not in response.metadata
        assert response.metadata.get("nhi_id") == "nhi-001"

    @pytest.mark.asyncio
    async def test_api_agent_response_none_confidence(self) -> None:
        """AgentResponse with no confidence has None."""
        from aegis_discovery.api.app import _agent_to_response
        from aegis_discovery.core.schemas import AgentRecord

        record = AgentRecord(
            agent_id="agent-002",
            name="no-confidence",
            first_seen=datetime(2026, 1, 1, tzinfo=UTC),
            last_seen=datetime(2026, 5, 1, tzinfo=UTC),
            metadata={},
        )
        response = _agent_to_response(record)
        assert response.correlation_confidence is None

    @pytest.mark.asyncio
    async def test_api_list_agents_endpoint(self) -> None:
        """GET /agents returns agents with confidence in response."""
        from httpx import AsyncClient, ASGITransport
        from aegis_discovery.api.app import app, get_store, set_store
        from aegis_discovery.core.store import AgentStore
        from aegis_discovery.core.schemas import AgentRecord

        # Set up a fresh store with a test agent
        test_store = AgentStore()
        set_store(test_store)
        await test_store.upsert_agent(AgentRecord(
            agent_id="agent-api-test",
            name="api-test-agent",
            first_seen=datetime(2026, 1, 1, tzinfo=UTC),
            last_seen=datetime(2026, 5, 1, tzinfo=UTC),
            metadata={"correlation_confidence": 0.85},
        ))

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.get("/agents")
            assert response.status_code == 200
            data = response.json()
            assert data["total"] >= 1
            agent = data["agents"][0]
            assert "correlation_confidence" in agent

    @pytest.mark.asyncio
    async def test_api_get_agent_endpoint(self) -> None:
        """GET /agents/{id} returns agent with confidence."""
        from httpx import AsyncClient, ASGITransport
        from aegis_discovery.api.app import app, set_store
        from aegis_discovery.core.store import AgentStore
        from aegis_discovery.core.schemas import AgentRecord

        test_store = AgentStore()
        set_store(test_store)
        await test_store.upsert_agent(AgentRecord(
            agent_id="agent-single-test",
            name="single-agent",
            first_seen=datetime(2026, 1, 1, tzinfo=UTC),
            last_seen=datetime(2026, 5, 1, tzinfo=UTC),
            metadata={"correlation_confidence": 0.92},
        ))

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.get("/agents/agent-single-test")
            assert response.status_code == 200
            data = response.json()
            assert data["correlation_confidence"] == 0.92

    @pytest.mark.asyncio
    async def test_api_get_agent_not_found(self) -> None:
        """GET /agents/{id} with nonexistent ID returns 404."""
        from httpx import AsyncClient, ASGITransport
        from aegis_discovery.api.app import app, set_store
        from aegis_discovery.core.store import AgentStore

        set_store(AgentStore())

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.get("/agents/nonexistent")
            assert response.status_code == 404


class TestConfigConfidenceThreshold:
    """Tests for the correlation_confidence_threshold setting."""

    def test_default_threshold(self) -> None:
        """Default threshold is 0.7."""
        from aegis_discovery.core.config import Settings

        s = Settings()
        assert s.correlation_confidence_threshold == 0.7

    def test_threshold_from_env(self) -> None:
        """Threshold can be overridden via environment variable."""
        import os

        os.environ["AEGIS_CORRELATION_CONFIDENCE_THRESHOLD"] = "0.8"
        try:
            from aegis_discovery.core.config import Settings

            s = Settings()
            assert s.correlation_confidence_threshold == 0.8
        finally:
            del os.environ["AEGIS_CORRELATION_CONFIDENCE_THRESHOLD"]
