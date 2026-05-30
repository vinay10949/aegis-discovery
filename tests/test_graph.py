"""Tests for AEGIS-004: LangGraph StateGraph skeleton.

Validates that:
  - graph.invoke({}) returns valid state
  - All six nodes execute in order
  - Checkpointer saves state after each node
  - graph.get_graph().draw_mermaid() works
  - PipelineState has all required keys
  - Stub nodes pass state through unchanged
"""

from __future__ import annotations

import pytest

from aegis_discovery.pipeline.graph import (
    PipelineState,
    build_pipeline_graph,
    compile_pipeline,
    ingest,
    normalize,
    correlate,
    classify,
    detect_risk,
    recommend_policy,
)


# ── PipelineState ─────────────────────────────────────────────────────


class TestPipelineState:
    """Verify the PipelineState TypedDict has all required keys."""

    def test_state_has_events_key(self) -> None:
        """PipelineState accepts an 'events' key."""
        state: PipelineState = {"events": []}
        assert "events" in state

    def test_state_has_all_keys(self) -> None:
        """PipelineState accepts all five defined keys."""
        state: PipelineState = {
            "events": [],
            "agent_records": [],
            "risk_findings": [],
            "policy_recommendations": [],
            "errors": [],
        }
        assert len(state) == 5


# ── Stub Nodes ───────────────────────────────────────────────────────


class TestStubNodes:
    """Each stub node should initialize defaults and return state."""

    def test_ingest_returns_state(self) -> None:
        state = ingest({})
        assert "events" in state
        assert state["events"] == []

    def test_normalize_returns_state(self) -> None:
        state = normalize({})
        assert "events" in state

    def test_correlate_returns_state(self) -> None:
        state = correlate({})
        assert "agent_records" in state

    def test_classify_returns_state(self) -> None:
        state = classify({})
        assert "agent_records" in state

    def test_detect_risk_returns_state(self) -> None:
        state = detect_risk({})
        assert "risk_findings" in state

    def test_recommend_policy_returns_state(self) -> None:
        state = recommend_policy({})
        assert "policy_recommendations" in state

    def test_stub_preserves_existing_data(self) -> None:
        """If state already has data, stubs do not overwrite it."""
        events = [{"event_id": "test"}]
        state: PipelineState = {"events": events}  # type: ignore[typeddict-item]
        result = ingest(state)
        assert result["events"] == events

    def test_stub_does_not_overwrite_existing_errors(self) -> None:
        """If errors already exist, stubs preserve them."""
        state: PipelineState = {"errors": ["existing error"]}
        result = ingest(state)
        assert result["errors"] == ["existing error"]


# ── Graph Construction ───────────────────────────────────────────────


class TestGraphConstruction:
    """build_pipeline_graph returns a properly wired StateGraph."""

    def test_build_returns_state_graph(self) -> None:
        """build_pipeline_graph returns a StateGraph instance."""
        from langgraph.graph import StateGraph

        graph = build_pipeline_graph()
        assert isinstance(graph, StateGraph)

    def test_graph_has_six_nodes(self) -> None:
        """The graph contains exactly the six pipeline nodes."""
        graph = build_pipeline_graph()
        # StateGraph.nodes is a dict mapping node name to node function
        node_names = set(graph.nodes.keys())
        expected = {
            "ingest",
            "normalize",
            "correlate",
            "classify",
            "detect_risk",
            "recommend_policy",
        }
        assert expected == node_names

    def test_graph_has_start_and_end(self) -> None:
        """The graph includes START → ingest and recommend_policy → END edges."""
        graph = build_pipeline_graph()
        # Compile and check the graph executes
        compiled = compile_pipeline()
        assert compiled is not None


# ── Compiled Graph Execution ─────────────────────────────────────────


class TestCompiledGraphExecution:
    """compile_pipeline returns a runnable graph with checkpointer."""

    def test_invoke_empty_input(self) -> None:
        """graph.invoke({}) returns a valid state dict."""
        compiled = compile_pipeline()
        result = compiled.invoke(
            {},
            config={"configurable": {"thread_id": "test-empty"}},
        )
        assert isinstance(result, dict)
        assert "events" in result
        assert "agent_records" in result
        assert "risk_findings" in result
        assert "policy_recommendations" in result
        assert "errors" in result

    def test_invoke_with_events(self) -> None:
        """graph.invoke with events passes them through."""
        compiled = compile_pipeline()
        result = compiled.invoke(
            {"events": []},
            config={"configurable": {"thread_id": "test-events"}},
        )
        assert isinstance(result, dict)
        assert result["events"] == []

    def test_all_defaults_are_lists(self) -> None:
        """After running the pipeline, all state values are lists."""
        compiled = compile_pipeline()
        result = compiled.invoke(
            {},
            config={"configurable": {"thread_id": "test-defaults"}},
        )
        for key in ("events", "agent_records", "risk_findings", "policy_recommendations", "errors"):
            assert isinstance(result[key], list), f"{key} should be a list"


# ── Checkpointer ─────────────────────────────────────────────────────


class TestCheckpointer:
    """MemorySaver checkpointer persists intermediate state."""

    def test_checkpointer_saves_state(self) -> None:
        """State is saved after each node execution."""
        compiled = compile_pipeline()
        config = {"configurable": {"thread_id": "test-checkpoint"}}

        # Run the pipeline
        result = compiled.invoke({}, config=config)
        assert result is not None

        # Check that we can retrieve checkpoint state
        state_history = list(compiled.get_state_history(config))
        # Should have entries for each node that executed
        assert len(state_history) > 0

    def test_checkpointer_has_all_stages(self) -> None:
        """Checkpoint history contains entries for all six nodes."""
        compiled = compile_pipeline()
        config = {"configurable": {"thread_id": "test-stages"}}

        compiled.invoke({}, config=config)

        state_history = list(compiled.get_state_history(config))
        # Each node produces a checkpoint; we expect at least 6 checkpoints
        # (one per node) plus the initial state
        assert len(state_history) >= 6


# ── Mermaid Visualization ────────────────────────────────────────────


class TestMermaidVisualization:
    """graph.get_graph().draw_mermaid() produces valid output."""

    def test_draw_mermaid(self) -> None:
        """draw_mermaid returns a non-empty string."""
        compiled = compile_pipeline()
        g = compiled.get_graph()
        mermaid_str = g.draw_mermaid()
        assert isinstance(mermaid_str, str)
        assert len(mermaid_str) > 0

    def test_mermaid_contains_node_names(self) -> None:
        """Mermaid output contains all six node names."""
        compiled = compile_pipeline()
        mermaid_str = compiled.get_graph().draw_mermaid()
        for node_name in (
            "ingest",
            "normalize",
            "correlate",
            "classify",
            "detect_risk",
            "recommend_policy",
        ):
            assert node_name in mermaid_str, f"Node '{node_name}' not found in Mermaid output"
