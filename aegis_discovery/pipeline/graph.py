"""LangGraph StateGraph — the architecture map of the Aegis Discovery pipeline.

# Traceability: AEGIS-004, AEGIS-006, AEGIS-007, AEGIS-008, AEGIS-009,
#              AEGIS-010, AEGIS-011, AEGIS-012, AEGIS-013, AEGIS-014,
#              AEGIS-015, AEGIS-016, AEGIS-017, AEGIS-018, AEGIS-024

This is the README of the system.  The data flow is:

    START → ingest → normalize → correlate → classify →
    detect_risk → recommend_policy → END

Each node delegates to its implementation in the pipeline package.
The graph compiles with a MemorySaver checkpointer so that every
intermediate state is persisted and pipeline runs can be resumed
after failures.
"""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.checkpoint.memory import MemorySaver
from typing import TypedDict

from aegis_discovery.core.schemas import (
    CanonicalEvent,
    PolicyRecommendation,
    RiskFinding,
    SourceType,
)
from aegis_discovery.core.store import StoreBackend


# ── Pipeline State ────────────────────────────────────────────────────


class PipelineState(TypedDict, total=False):
    """State object flowing through the LangGraph pipeline.

    Each node reads from and writes to this shared state.  The
    ``total=False`` declaration means every key is optional so that
    nodes can be invoked with partial state (e.g., the graph entry
    point only provides ``events``).
    """

    events: list[CanonicalEvent]
    agent_records: list[Any]  # list[AgentRecord] — use Any to avoid circular import
    risk_findings: list[RiskFinding]
    policy_recommendations: list[PolicyRecommendation]
    errors: list[str]
    raw_events: list[dict[str, Any]]  # unprocessed raw event dicts


# ── Module-level store singleton ──────────────────────────────────────

_store_instance: Any = None


def _get_store() -> Any:
    """Return the module-level store singleton.

    Lazily created on first access so that the graph module can be
    imported without immediately constructing a store (important for
    testing where a fresh store is desired per test).
    """
    global _store_instance
    if _store_instance is None:
        from aegis_discovery.core.store import AgentStore

        _store_instance = AgentStore()
    return _store_instance


def set_store(store: StoreBackend) -> None:
    """Replace the module-level store singleton.

    Useful for testing: call ``set_store(AgentStore())`` before each
    test to ensure a clean slate.
    """
    global _store_instance
    _store_instance = store


# ── Pipeline Nodes ────────────────────────────────────────────────────


def ingest(state: PipelineState) -> PipelineState:
    """Validate and route raw events to normalizers."""
    from aegis_discovery.pipeline.ingestion import ingest as _ingest

    result = _ingest(dict(state))

    # Ensure all required keys are present
    result.setdefault("events", [])
    result.setdefault("agent_records", [])
    result.setdefault("risk_findings", [])
    result.setdefault("policy_recommendations", [])
    result.setdefault("errors", [])

    return result  # type: ignore[return-value]


def normalize(state: PipelineState) -> PipelineState:
    """Map raw events to canonical form per source type."""
    from aegis_discovery.pipeline.normalization import normalize_event

    # Ensure defaults
    state.setdefault("events", [])
    state.setdefault("agent_records", [])
    state.setdefault("risk_findings", [])
    state.setdefault("policy_recommendations", [])
    state.setdefault("errors", [])

    normalized_events: list[CanonicalEvent] = []
    errors: list[str] = list(state.get("errors", []))

    for event in state["events"]:
        try:
            normalized = normalize_event(event)
            normalized_events.append(normalized)
        except Exception as exc:
            error_msg = f"Normalization error for event {event.event_id}: {exc}"
            errors.append(error_msg)
            # Still include the original event so downstream nodes can proceed
            normalized_events.append(event)

    return {
        **state,
        "events": normalized_events,
        "errors": errors,
    }


def correlate(state: PipelineState) -> PipelineState:
    """Join events into unified agent identities with confidence scoring."""
    import asyncio

    from aegis_discovery.pipeline.correlation import correlate as _correlate

    store = _get_store()

    # Ensure defaults
    state.setdefault("events", [])
    state.setdefault("agent_records", [])
    state.setdefault("risk_findings", [])
    state.setdefault("policy_recommendations", [])
    state.setdefault("errors", [])

    # The correlate function is async; run it in the current event loop
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop and loop.is_running():
        # We're inside an existing event loop — create a task
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor() as pool:
            result = pool.submit(
                asyncio.run, _correlate(dict(state), store)
            ).result()
    else:
        result = asyncio.run(_correlate(dict(state), store))

    return result


def classify(state: PipelineState) -> PipelineState:
    """Apply fingerprint classifier rules to agent records."""
    import asyncio

    from aegis_discovery.pipeline.classification import classify as _classify

    store = _get_store()

    # Ensure defaults
    state.setdefault("events", [])
    state.setdefault("agent_records", [])
    state.setdefault("risk_findings", [])
    state.setdefault("policy_recommendations", [])
    state.setdefault("errors", [])

    # The classify function is async; run it in the current event loop
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop and loop.is_running():
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor() as pool:
            result = pool.submit(
                asyncio.run, _classify(dict(state), store)
            ).result()
    else:
        result = asyncio.run(_classify(dict(state), store))

    return result


def detect_risk(state: PipelineState) -> PipelineState:
    """Apply three mandatory risk rules and compute composite scores."""
    import asyncio

    from aegis_discovery.pipeline.risk import detect_risk as _detect_risk

    store = _get_store()

    # Ensure defaults
    state.setdefault("events", [])
    state.setdefault("agent_records", [])
    state.setdefault("risk_findings", [])
    state.setdefault("policy_recommendations", [])
    state.setdefault("errors", [])

    # The detect_risk function is async; run it in the current event loop
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop and loop.is_running():
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor() as pool:
            result = pool.submit(
                asyncio.run, _detect_risk(dict(state), store)
            ).result()
    else:
        result = asyncio.run(_detect_risk(dict(state), store))

    return result


def recommend_policy(state: PipelineState) -> PipelineState:
    """Match risk findings against policy templates with evidence chains."""
    import asyncio

    from aegis_discovery.pipeline.policy import recommend as _recommend

    store = _get_store()

    # Ensure defaults
    state.setdefault("events", [])
    state.setdefault("agent_records", [])
    state.setdefault("risk_findings", [])
    state.setdefault("policy_recommendations", [])
    state.setdefault("errors", [])

    # The recommend function is async; run it in the current event loop
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop and loop.is_running():
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor() as pool:
            result = pool.submit(
                asyncio.run, _recommend(dict(state), store)
            ).result()
    else:
        result = asyncio.run(_recommend(dict(state), store))

    return result


# ── Graph Construction ────────────────────────────────────────────────


def build_pipeline_graph() -> StateGraph:
    """Construct the six-node LangGraph pipeline.

    The graph topology is linear:

        START → ingest → normalize → correlate → classify →
        detect_risk → recommend_policy → END

    Returns an **uncompiled** StateGraph so that callers can choose
    whether to compile with a checkpointer or additional configuration.
    """
    graph = StateGraph(PipelineState)

    # Register nodes
    graph.add_node("ingest", ingest)
    graph.add_node("normalize", normalize)
    graph.add_node("correlate", correlate)
    graph.add_node("classify", classify)
    graph.add_node("detect_risk", detect_risk)
    graph.add_node("recommend_policy", recommend_policy)

    # Wire sequential edges
    graph.add_edge(START, "ingest")
    graph.add_edge("ingest", "normalize")
    graph.add_edge("normalize", "correlate")
    graph.add_edge("correlate", "classify")
    graph.add_edge("classify", "detect_risk")
    graph.add_edge("detect_risk", "recommend_policy")
    graph.add_edge("recommend_policy", END)

    return graph


def compile_pipeline() -> Any:
    """Compile the pipeline graph with a MemorySaver checkpointer.

    Returns a ``CompiledGraph`` that can be invoked via
    ``compiled_graph.invoke({})`` or streamed.

    The MemorySaver checkpointer persists state after every node
    execution, enabling:
    - State inspection at any pipeline stage
    - Resumption of failed pipeline runs
    - Time-travel debugging of intermediate states

    Returns:
        A compiled LangGraph with checkpointer.
    """
    graph = build_pipeline_graph()
    checkpointer = MemorySaver()
    return graph.compile(checkpointer=checkpointer)
