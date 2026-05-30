"""Classification unit tests for the Aegis Discovery evaluation framework.

Tests the fingerprint classifier rules for each agent framework type,
MCP-enabled detection, ambiguous case handling, and classification
confidence.

Populated by AEGIS-021.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from aegis_discovery.pipeline.classification import (
    _compute_classification_confidence,
    _detect_crewai_signals,
    _detect_direct_llm_signals,
    _detect_langchain_signals,
    _detect_tool_only_signals,
    _has_mcp_signals,
    classify,
)
from aegis_discovery.core.schemas import (
    AgentFramework,
    AgentRecord,
    AgentType,
    SourceType,
)
from aegis_discovery.core.store import AgentStore

from evals.evaluators import AssertionEvaluator


# ── Helpers ─────────────────────────────────────────────────────────


def _make_agent(
    agent_id: str = "agent-test-001",
    name: str = "test-agent",
    type: AgentType | None = None,
    framework: AgentFramework | None = None,
    capabilities: list[str] | None = None,
    metadata: dict | None = None,
) -> AgentRecord:
    """Create an AgentRecord for testing with sensible defaults."""
    return AgentRecord(
        agent_id=agent_id,
        name=name,
        type=type,
        framework=framework,
        capabilities=capabilities or [],
        first_seen=datetime(2026, 1, 1, tzinfo=UTC),
        last_seen=datetime(2026, 5, 1, tzinfo=UTC),
        source_types=[SourceType.RUNTIME],
        metadata=metadata or {},
    )


def _make_state(agent_records: list[AgentRecord]) -> dict:
    """Create a minimal pipeline state for classification testing."""
    return {
        "events": [],
        "agent_records": agent_records,
        "risk_findings": [],
        "policy_recommendations": [],
        "errors": [],
    }


# ═══════════════════════════════════════════════════════════════════════
# Signal detection tests
# ═══════════════════════════════════════════════════════════════════════


class TestMCPSignalDetection:
    """Tests for _has_mcp_signals helper."""

    def test_mcp_server_url_detected(self) -> None:
        """Agent with mcp_server_url in metadata should be detected."""
        agent = _make_agent(metadata={"mcp_server_url": "https://mcp.example.com"})
        assert _has_mcp_signals(agent) is True

    def test_tool_schemas_detected(self) -> None:
        """Agent with tool_schemas in metadata should be detected."""
        agent = _make_agent(metadata={"tool_schemas": [{"name": "tool1"}]})
        assert _has_mcp_signals(agent) is True

    def test_mcp_capability_detected(self) -> None:
        """Agent with MCP in capabilities should be detected."""
        agent = _make_agent(capabilities=["mcp_server", "file_access"])
        assert _has_mcp_signals(agent) is True

    def test_no_mcp_signals(self) -> None:
        """Agent without MCP signals should return False."""
        agent = _make_agent(capabilities=["file_access", "network"])
        assert _has_mcp_signals(agent) is False


class TestLangChainSignalDetection:
    """Tests for _detect_langchain_signals helper."""

    def test_framework_hint_langchain(self) -> None:
        """Agent with LANGCHAIN framework should be detected."""
        agent = _make_agent(framework=AgentFramework.LANGCHAIN)
        assert _detect_langchain_signals(agent) is True

    def test_framework_hint_langgraph(self) -> None:
        """Agent with LANGGRAPH framework should be detected."""
        agent = _make_agent(framework=AgentFramework.LANGGRAPH)
        assert _detect_langchain_signals(agent) is True

    def test_import_langchain(self) -> None:
        """Agent with langchain imports should be detected."""
        agent = _make_agent(metadata={"imports": ["from langchain import LLMChain"]})
        assert _detect_langchain_signals(agent) is True

    def test_import_langgraph(self) -> None:
        """Agent with langgraph imports should be detected."""
        agent = _make_agent(metadata={"imports": ["import langgraph"]})
        assert _detect_langchain_signals(agent) is True

    def test_capability_langchain(self) -> None:
        """Agent with langchain in capabilities should be detected."""
        agent = _make_agent(capabilities=["langchain_chat"])
        assert _detect_langchain_signals(agent) is True

    def test_no_langchain_signals(self) -> None:
        """Agent without LangChain signals should return False."""
        agent = _make_agent(capabilities=["file_access"], metadata={})
        assert _detect_langchain_signals(agent) is False


class TestCrewAISignalDetection:
    """Tests for _detect_crewai_signals helper."""

    def test_framework_hint_crewai(self) -> None:
        """Agent with CREWAI framework should be detected."""
        agent = _make_agent(framework=AgentFramework.CREWAI)
        assert _detect_crewai_signals(agent) is True

    def test_import_crewai(self) -> None:
        """Agent with crewai imports should be detected."""
        agent = _make_agent(metadata={"imports": ["from crewai import Agent"]})
        assert _detect_crewai_signals(agent) is True

    def test_no_crewai_signals(self) -> None:
        """Agent without CrewAI signals should return False."""
        agent = _make_agent(capabilities=["file_access"])
        assert _detect_crewai_signals(agent) is False


class TestDirectLLMSignalDetection:
    """Tests for _detect_direct_llm_signals helper."""

    def test_openai_capability(self) -> None:
        """Agent with openai capability should be detected."""
        agent = _make_agent(capabilities=["openai_api"])
        assert _detect_direct_llm_signals(agent) is True

    def test_llm_call_capability(self) -> None:
        """Agent with llm_call capability should be detected."""
        agent = _make_agent(capabilities=["llm_call"])
        assert _detect_direct_llm_signals(agent) is True

    def test_no_llm_signals(self) -> None:
        """Agent without LLM signals should return False."""
        agent = _make_agent(capabilities=["file_access", "tool_execution"])
        assert _detect_direct_llm_signals(agent) is False


class TestToolOnlyDetection:
    """Tests for _detect_tool_only_signals helper."""

    def test_tool_capability_without_llm(self) -> None:
        """Agent with tool capabilities but no LLM should be detected."""
        agent = _make_agent(capabilities=["tool_execution", "file_access"])
        assert _detect_tool_only_signals(agent) is True

    def test_tool_with_llm_not_tool_only(self) -> None:
        """Agent with both tools and LLM should NOT be detected as tool-only."""
        agent = _make_agent(capabilities=["tool_execution", "openai_api"])
        assert _detect_tool_only_signals(agent) is False


# ═══════════════════════════════════════════════════════════════════════
# Classification confidence tests
# ═══════════════════════════════════════════════════════════════════════


class TestClassificationConfidence:
    """Tests for _compute_classification_confidence."""

    def test_high_confidence_with_multiple_signals(self) -> None:
        """Multiple corroborating signals should produce high confidence."""
        agent = _make_agent(
            framework=AgentFramework.LANGCHAIN,
            capabilities=["langchain_chat", "network"],
            metadata={"imports": ["from langchain import ChatOpenAI"]},
        )
        confidence = _compute_classification_confidence(
            agent, AgentType.AGENTIC_LLM, AgentFramework.LANGCHAIN
        )
        assert confidence >= 0.85

    def test_low_confidence_with_no_signals(self) -> None:
        """No clear signals should produce low confidence."""
        agent = _make_agent(capabilities=[], metadata={})
        confidence = _compute_classification_confidence(
            agent, AgentType.DIRECT_SDK, AgentFramework.DIRECT_SDK
        )
        assert confidence <= 0.50

    def test_mcp_signals_boost_confidence(self) -> None:
        """MCP metadata should significantly boost confidence."""
        agent = _make_agent(
            metadata={
                "mcp_server_url": "https://mcp.example.com",
                "tool_schemas": [{"name": "tool1"}],
            }
        )
        confidence = _compute_classification_confidence(
            agent, AgentType.MCP_ENABLED_AGENT, AgentFramework.UNKNOWN
        )
        assert confidence >= 0.85


# ═══════════════════════════════════════════════════════════════════════
# Full classification node tests
# ═══════════════════════════════════════════════════════════════════════


class TestClassifyNode:
    """Tests for the classify LangGraph node."""

    @pytest.mark.asyncio
    async def test_langchain_agent_classified_correctly(self) -> None:
        """LangChain agent should be classified as AGENTIC_LLM/LANGCHAIN."""
        store = AgentStore()
        agent = _make_agent(
            agent_id="agent-lc-test",
            capabilities=["langchain_chat", "network"],
            metadata={"imports": ["from langchain import ChatOpenAI"]},
        )
        state = _make_state([agent])
        result = await classify(state, store)
        classified = result["agent_records"][0]
        assert classified.type == AgentType.AGENTIC_LLM
        assert classified.framework in (AgentFramework.LANGCHAIN, AgentFramework.LANGGRAPH)

    @pytest.mark.asyncio
    async def test_crewai_agent_classified_correctly(self) -> None:
        """CrewAI agent should be classified as AGENTIC_LLM/CREWAI."""
        store = AgentStore()
        agent = _make_agent(
            agent_id="agent-crewai-test",
            capabilities=["crewai_task"],
            metadata={"imports": ["from crewai import Agent"]},
        )
        state = _make_state([agent])
        result = await classify(state, store)
        classified = result["agent_records"][0]
        assert classified.type == AgentType.AGENTIC_LLM
        assert classified.framework == AgentFramework.CREWAI

    @pytest.mark.asyncio
    async def test_mcp_agent_classified_correctly(self) -> None:
        """MCP-enabled agent should be classified as MCP_ENABLED_AGENT."""
        store = AgentStore()
        agent = _make_agent(
            agent_id="agent-mcp-test",
            metadata={
                "mcp_server_url": "https://mcp.example.com",
                "tool_schemas": [{"name": "tool1"}],
            },
        )
        state = _make_state([agent])
        result = await classify(state, store)
        classified = result["agent_records"][0]
        assert classified.type == AgentType.MCP_ENABLED_AGENT

    @pytest.mark.asyncio
    async def test_tool_only_agent_classified_correctly(self) -> None:
        """Tool-only agent should be classified as TOOL_ONLY."""
        store = AgentStore()
        agent = _make_agent(
            agent_id="agent-tool-test",
            capabilities=["tool_execution"],
        )
        state = _make_state([agent])
        result = await classify(state, store)
        classified = result["agent_records"][0]
        assert classified.type == AgentType.TOOL_ONLY

    @pytest.mark.asyncio
    async def test_ambiguous_defaults_to_direct_sdk(self) -> None:
        """Ambiguous agents without clear signals should default to DIRECT_SDK."""
        store = AgentStore()
        agent = _make_agent(
            agent_id="agent-ambiguous-test",
            capabilities=[],
            metadata={},
        )
        state = _make_state([agent])
        result = await classify(state, store)
        classified = result["agent_records"][0]
        assert classified.type == AgentType.DIRECT_SDK

    @pytest.mark.asyncio
    async def test_classification_stores_confidence(self) -> None:
        """Classification should store confidence in metadata."""
        store = AgentStore()
        agent = _make_agent(
            agent_id="agent-conf-test",
            capabilities=["langchain_chat"],
            metadata={"imports": ["from langchain import ChatOpenAI"]},
        )
        state = _make_state([agent])
        result = await classify(state, store)
        classified = result["agent_records"][0]
        assert "classification_confidence" in classified.metadata


# ═══════════════════════════════════════════════════════════════════════
# Assertion-based evaluation wrapper tests
# ═══════════════════════════════════════════════════════════════════════


class TestClassificationAssertionEvaluation:
    """Assertion-based evaluation tests using the Eval framework."""

    @pytest.mark.asyncio
    async def test_langchain_classification_field_match(self) -> None:
        """LangChain classification should pass field_match evaluation."""
        store = AgentStore()
        agent = _make_agent(
            agent_id="agent-eval-lc",
            capabilities=["langchain_chat"],
            metadata={"imports": ["from langchain import ChatOpenAI"]},
        )
        state = _make_state([agent])
        result_state = await classify(state, store)
        evaluator = AssertionEvaluator()
        classified = result_state["agent_records"][0]
        # Pass the already-classified AgentRecord as a dict directly
        # to the field_match assertion (skip _run_node by using
        # the already-produced result)
        result = evaluator._assert_field_match(
            "classify",
            classified.model_dump(),
            {"type": "agentic_llm"},
        )
        assert result.passed
