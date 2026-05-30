"""Tests for AEGIS-013: Fingerprint Classifier.

Tests the deterministic classification rules that identify agent
frameworks (LangChain, CrewAI, MCP-enabled, direct SDK/agentic LLM)
from correlated agent records.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime

import pytest

from aegis_discovery.pipeline.classification import (
    _detect_crewai_signals,
    _detect_direct_llm_signals,
    _detect_langchain_signals,
    _detect_tool_only_signals,
    _has_mcp_signals,
    _has_network_access,
    classify,
)
from aegis_discovery.core.schemas import (
    AgentFramework,
    AgentRecord,
    AgentType,
    RiskTier,
    SourceType,
)
from aegis_discovery.core.store import AgentStore


# ── Fixtures ──────────────────────────────────────────────────────────


@pytest.fixture
def store() -> AgentStore:
    """Return a fresh AgentStore for each test."""
    return AgentStore()


@pytest.fixture
def ts_now() -> datetime:
    """A fixed 'now' timestamp."""
    return datetime(2026, 5, 1, 12, 0, tzinfo=UTC)


def _make_agent(
    agent_id: str = "agent-test-001",
    name: str = "test-agent",
    framework: AgentFramework | None = None,
    capabilities: list[str] | None = None,
    metadata: dict | None = None,
    agent_type: AgentType | None = None,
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
        last_seen=datetime(2026, 5, 1, 12, 0, tzinfo=UTC),
        source_types=[SourceType.RUNTIME],
        metadata=metadata or {"correlation_confidence": 1.0},
    )


# ── MCP Signal Detection Tests ────────────────────────────────────────


class TestMCPSignalDetection:
    """Test _has_mcp_signals helper."""

    def test_mcp_server_url_in_metadata(self) -> None:
        agent = _make_agent(metadata={
            "mcp_server_url": "https://mcp.example.com",
            "correlation_confidence": 1.0,
        })
        assert _has_mcp_signals(agent) is True

    def test_tool_schemas_in_metadata(self) -> None:
        agent = _make_agent(metadata={
            "tool_schemas": [{"name": "tool1"}],
            "correlation_confidence": 1.0,
        })
        assert _has_mcp_signals(agent) is True

    def test_mcp_capability(self) -> None:
        agent = _make_agent(capabilities=["mcp_server", "network"])
        assert _has_mcp_signals(agent) is True

    def test_no_mcp_signals(self) -> None:
        agent = _make_agent(capabilities=["file_access", "network"])
        assert _has_mcp_signals(agent) is False


# ── LangChain Signal Detection Tests ──────────────────────────────────


class TestLangChainSignalDetection:
    """Test _detect_langchain_signals helper."""

    def test_framework_hint_langchain(self) -> None:
        agent = _make_agent(framework=AgentFramework.LANGCHAIN)
        assert _detect_langchain_signals(agent) is True

    def test_framework_hint_langgraph(self) -> None:
        agent = _make_agent(framework=AgentFramework.LANGGRAPH)
        assert _detect_langchain_signals(agent) is True

    def test_import_langchain(self) -> None:
        agent = _make_agent(metadata={
            "imports": ["from langchain.chat_models import ChatOpenAI"],
            "correlation_confidence": 1.0,
        })
        assert _detect_langchain_signals(agent) is True

    def test_import_langgraph(self) -> None:
        agent = _make_agent(metadata={
            "imports": ["import langgraph"],
            "correlation_confidence": 1.0,
        })
        assert _detect_langchain_signals(agent) is True

    def test_capability_langchain(self) -> None:
        agent = _make_agent(capabilities=["langchain_agent", "network"])
        assert _detect_langchain_signals(agent) is True

    def test_no_langchain_signals(self) -> None:
        agent = _make_agent(capabilities=["file_access"])
        assert _detect_langchain_signals(agent) is False


# ── CrewAI Signal Detection Tests ─────────────────────────────────────


class TestCrewAISignalDetection:
    """Test _detect_crewai_signals helper."""

    def test_framework_crewai(self) -> None:
        agent = _make_agent(framework=AgentFramework.CREWAI)
        assert _detect_crewai_signals(agent) is True

    def test_import_crewai(self) -> None:
        agent = _make_agent(metadata={
            "imports": ["from crewai import Agent"],
            "correlation_confidence": 1.0,
        })
        assert _detect_crewai_signals(agent) is True

    def test_capability_crewai(self) -> None:
        agent = _make_agent(capabilities=["crewai_agent"])
        assert _detect_crewai_signals(agent) is True

    def test_no_crewai_signals(self) -> None:
        agent = _make_agent(capabilities=["file_access"])
        assert _detect_crewai_signals(agent) is False


# ── Direct LLM Signal Detection Tests ─────────────────────────────────


class TestDirectLLMSignalDetection:
    """Test _detect_direct_llm_signals helper."""

    def test_openai_capability(self) -> None:
        agent = _make_agent(capabilities=["openai_api", "network"])
        assert _detect_direct_llm_signals(agent) is True

    def test_llm_call_capability(self) -> None:
        agent = _make_agent(capabilities=["llm_call"])
        assert _detect_direct_llm_signals(agent) is True

    def test_llm_endpoints_metadata(self) -> None:
        agent = _make_agent(metadata={
            "llm_endpoints": ["api.openai.com"],
            "correlation_confidence": 1.0,
        })
        assert _detect_direct_llm_signals(agent) is True

    def test_no_llm_signals(self) -> None:
        agent = _make_agent(capabilities=["file_access", "subprocess"])
        assert _detect_direct_llm_signals(agent) is False


# ── Tool-Only Signal Detection Tests ──────────────────────────────────


class TestToolOnlySignalDetection:
    """Test _detect_tool_only_signals helper."""

    def test_tool_only_agent(self) -> None:
        agent = _make_agent(capabilities=["tool_read", "tool_search"])
        assert _detect_tool_only_signals(agent) is True

    def test_not_tool_only_if_llm(self) -> None:
        agent = _make_agent(capabilities=["tool_read", "openai_api"])
        # If LLM signals are present, it's not tool-only
        assert _detect_tool_only_signals(agent) is False


# ── Full Classification Integration Tests ─────────────────────────────


class TestClassify:
    """Test the full classify function (AEGIS-013)."""

    @pytest.mark.asyncio
    async def test_mcp_enabled_classification(self, store: AgentStore) -> None:
        """MCP-enabled agent is classified correctly."""
        agent = _make_agent(
            agent_id="agent-mcp-001",
            metadata={
                "mcp_server_url": "https://mcp.example.com",
                "tool_schemas": [{"name": "tool1"}],
                "correlation_confidence": 1.0,
            },
        )
        state = {
            "agent_records": [agent],
            "risk_findings": [],
            "policy_recommendations": [],
            "errors": [],
        }
        result = await classify(state, store)
        classified = result["agent_records"][0]
        assert classified.type == AgentType.MCP_ENABLED_AGENT

    @pytest.mark.asyncio
    async def test_langchain_classification(self, store: AgentStore) -> None:
        """LangChain agent is classified as AGENTIC_LLM with LANGCHAIN framework."""
        agent = _make_agent(
            agent_id="agent-lc-001",
            framework=AgentFramework.LANGCHAIN,
            metadata={
                "imports": ["from langchain.chat_models import ChatOpenAI"],
                "correlation_confidence": 1.0,
            },
        )
        state = {
            "agent_records": [agent],
            "risk_findings": [],
            "policy_recommendations": [],
            "errors": [],
        }
        result = await classify(state, store)
        classified = result["agent_records"][0]
        assert classified.type == AgentType.AGENTIC_LLM
        assert classified.framework == AgentFramework.LANGCHAIN

    @pytest.mark.asyncio
    async def test_langgraph_classification(self, store: AgentStore) -> None:
        """LangGraph agent is classified as AGENTIC_LLM with LANGGRAPH framework."""
        agent = _make_agent(
            agent_id="agent-lg-001",
            framework=AgentFramework.LANGGRAPH,
            metadata={
                "imports": ["from langgraph.graph import StateGraph"],
                "correlation_confidence": 1.0,
            },
        )
        state = {
            "agent_records": [agent],
            "risk_findings": [],
            "policy_recommendations": [],
            "errors": [],
        }
        result = await classify(state, store)
        classified = result["agent_records"][0]
        assert classified.type == AgentType.AGENTIC_LLM
        assert classified.framework == AgentFramework.LANGGRAPH

    @pytest.mark.asyncio
    async def test_crewai_classification(self, store: AgentStore) -> None:
        """CrewAI agent is classified as AGENTIC_LLM with CREWAI framework."""
        agent = _make_agent(
            agent_id="agent-ca-001",
            framework=AgentFramework.CREWAI,
            metadata={
                "imports": ["from crewai import Agent"],
                "correlation_confidence": 1.0,
            },
        )
        state = {
            "agent_records": [agent],
            "risk_findings": [],
            "policy_recommendations": [],
            "errors": [],
        }
        result = await classify(state, store)
        classified = result["agent_records"][0]
        assert classified.type == AgentType.AGENTIC_LLM
        assert classified.framework == AgentFramework.CREWAI

    @pytest.mark.asyncio
    async def test_direct_sdk_classification(self, store: AgentStore) -> None:
        """Direct SDK agent is classified as DIRECT_SDK."""
        agent = _make_agent(
            agent_id="agent-ds-001",
            capabilities=["openai_api", "network"],
            metadata={"correlation_confidence": 1.0},
        )
        state = {
            "agent_records": [agent],
            "risk_findings": [],
            "policy_recommendations": [],
            "errors": [],
        }
        result = await classify(state, store)
        classified = result["agent_records"][0]
        assert classified.type == AgentType.DIRECT_SDK

    @pytest.mark.asyncio
    async def test_tool_only_classification(self, store: AgentStore) -> None:
        """Tool-only agent is classified as TOOL_ONLY."""
        agent = _make_agent(
            agent_id="agent-to-001",
            capabilities=["tool_read", "tool_search"],
            metadata={"correlation_confidence": 1.0},
        )
        state = {
            "agent_records": [agent],
            "risk_findings": [],
            "policy_recommendations": [],
            "errors": [],
        }
        result = await classify(state, store)
        classified = result["agent_records"][0]
        assert classified.type == AgentType.TOOL_ONLY

    @pytest.mark.asyncio
    async def test_ambiguous_defaults_to_direct_sdk(self, store: AgentStore) -> None:
        """Ambiguous agent with no clear signals defaults to DIRECT_SDK."""
        agent = _make_agent(
            agent_id="agent-amb-001",
            capabilities=["file_access"],
            metadata={"correlation_confidence": 1.0},
        )
        state = {
            "agent_records": [agent],
            "risk_findings": [],
            "policy_recommendations": [],
            "errors": [],
        }
        result = await classify(state, store)
        classified = result["agent_records"][0]
        assert classified.type == AgentType.DIRECT_SDK

    @pytest.mark.asyncio
    async def test_classification_confidence_stored(self, store: AgentStore) -> None:
        """Classification confidence is stored in metadata."""
        agent = _make_agent(
            agent_id="agent-conf-001",
            framework=AgentFramework.LANGCHAIN,
            metadata={
                "imports": ["from langchain.chat_models import ChatOpenAI"],
                "correlation_confidence": 1.0,
            },
        )
        state = {
            "agent_records": [agent],
            "risk_findings": [],
            "policy_recommendations": [],
            "errors": [],
        }
        result = await classify(state, store)
        classified = result["agent_records"][0]
        assert "classification_confidence" in classified.metadata
        assert 0.0 <= classified.metadata["classification_confidence"] <= 1.0

    @pytest.mark.asyncio
    async def test_network_access_stored_in_metadata(self, store: AgentStore) -> None:
        """Network access detection is stored in metadata for risk rules."""
        agent = _make_agent(
            agent_id="agent-net-001",
            capabilities=["network", "openai_api"],
            metadata={"correlation_confidence": 1.0},
        )
        state = {
            "agent_records": [agent],
            "risk_findings": [],
            "policy_recommendations": [],
            "errors": [],
        }
        result = await classify(state, store)
        classified = result["agent_records"][0]
        assert classified.metadata.get("has_network_access") is True

    @pytest.mark.asyncio
    async def test_multiple_agents_classified(self, store: AgentStore) -> None:
        """Multiple agents are classified independently."""
        agents = [
            _make_agent(
                agent_id="agent-lc-001",
                framework=AgentFramework.LANGCHAIN,
                metadata={"correlation_confidence": 1.0},
            ),
            _make_agent(
                agent_id="agent-ca-001",
                framework=AgentFramework.CREWAI,
                metadata={"correlation_confidence": 1.0},
            ),
        ]
        state = {
            "agent_records": agents,
            "risk_findings": [],
            "policy_recommendations": [],
            "errors": [],
        }
        result = await classify(state, store)
        assert len(result["agent_records"]) == 2
        assert result["agent_records"][0].type == AgentType.AGENTIC_LLM
        assert result["agent_records"][1].type == AgentType.AGENTIC_LLM
        assert result["agent_records"][0].framework == AgentFramework.LANGCHAIN
        assert result["agent_records"][1].framework == AgentFramework.CREWAI

    @pytest.mark.asyncio
    async def test_store_updated_with_classified_record(self, store: AgentStore) -> None:
        """The AgentStore is updated with classified records."""
        agent = _make_agent(
            agent_id="agent-store-001",
            framework=AgentFramework.LANGCHAIN,
            metadata={"correlation_confidence": 1.0},
        )
        await store.upsert_agent(agent)
        state = {
            "agent_records": [agent],
            "risk_findings": [],
            "policy_recommendations": [],
            "errors": [],
        }
        await classify(state, store)
        stored = await store.get_agent("agent-store-001")
        assert stored is not None
        assert stored.type == AgentType.AGENTIC_LLM
