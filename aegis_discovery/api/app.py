"""FastAPI application for the Aegis Discovery MVP.

# Traceability: AEGIS-005, AEGIS-024, AEGIS-025

Exposes POST /ingest, GET /agents, GET /agents/{agent_id},
GET /health, and GET /graph endpoints.
Database-backed store integration added for PostgreSQL support.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from aegis_discovery import __version__
from aegis_discovery.core.store import AgentStore, StoreBackend, create_store


# ── Application Lifespan ────────────────────────────────────────────────


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifecycle: initialize store on startup, cleanup on shutdown."""
    # Startup: initialize the store backend
    global _store
    _store = await create_store()
    yield
    # Shutdown: dispose database engine if using PostgreSQL
    from aegis_discovery.core.config import settings
    if settings.store_backend.lower() == "postgres":
        from aegis_discovery.db.init import dispose_engine
        await dispose_engine()


app = FastAPI(
    title="Aegis Discovery MVP",
    version=__version__,
    description=(
        "Converts raw discovery signals from multiple sources into "
        "canonical AI Agent records, detects risk, scores agents, and "
        "recommends policies with evidence."
    ),
    lifespan=lifespan,
)

# ── Module-level store singleton ──────────────────────────────────────
# In production this would be injected via dependency injection;
# for the MVP a module-level singleton suffices.

_store: StoreBackend | None = None


def get_store() -> StoreBackend:
    """Return the application-level store singleton."""
    global _store
    if _store is None:
        _store = AgentStore()  # Fallback; lifespan should set this
    return _store


def set_store(store: StoreBackend) -> None:
    """Replace the application-level store singleton.

    Useful for testing: call ``set_store(AgentStore())`` before each
    test to ensure a clean slate.
    """
    global _store
    _store = store


# ── CORS middleware for local development ───────────────────────────
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Response models ──────────────────────────────────────────────────


class AgentResponse(BaseModel):
    """Agent record returned by the API.

    Wraps the AgentRecord fields and explicitly surfaces the
    correlation confidence from metadata.
    """

    agent_id: str
    name: str
    type: str | None = None
    framework: str | None = None
    capabilities: list[str] = []
    risk_score: int = 0
    risk_tier: str = "low"
    first_seen: str
    last_seen: str
    source_types: list[str] = []
    correlation_confidence: float | None = None
    metadata: dict = {}


class AgentListResponse(BaseModel):
    """Paginated list of agents."""

    agents: list[AgentResponse]
    total: int


class AgentGraphResponse(BaseModel):
    """Agent identity graph showing Agent → Identity → Tools → Data Classes → Policy."""

    agent_id: str
    agent_name: str
    agent_type: str | None = None
    framework: str | None = None
    risk_score: int = 0
    risk_tier: str = "low"
    identity: dict[str, Any] = {}
    tools: list[str] = []
    data_classes: list[str] = []
    policy: list[dict[str, Any]] = []
    evidence: list[str] = []


class IngestRequest(BaseModel):
    """Request body for the POST /ingest endpoint."""

    events: list[dict]


class IngestResponse(BaseModel):
    """Response from the POST /ingest endpoint."""

    status: str
    events_accepted: int
    events_skipped: int
    message: str


# ── Health Check ────────────────────────────────────────────────────


@app.get("/health")
async def health_check() -> dict[str, Any]:
    """Return service health, version, and database status."""
    health_info: dict[str, Any] = {"status": "ok", "version": __version__}
    # Check database health if using PostgresStore
    store = get_store()
    if hasattr(store, "health_check"):
        db_health = await store.health_check()
        health_info["database"] = db_health
    else:
        health_info["database"] = {"backend": "memory"}

    return health_info


# ── Agents ──────────────────────────────────────────────────────────


@app.get("/agents", response_model=AgentListResponse)
async def list_agents(
    risk_tier: str | None = Query(None, description="Filter by risk tier"),
) -> AgentListResponse:
    """Return all agents, optionally filtered by risk tier.

    # Traceability: AEGIS-024
     Each agent response includes ``correlation_confidence``
    extracted from the agent's metadata.
    """
    from aegis_discovery.core.schemas import RiskTier

    store = get_store()
    tier_enum = RiskTier(risk_tier) if risk_tier else None
    agents = await store.list_agents(risk_tier=tier_enum)

    agent_responses = [_agent_to_response(a) for a in agents]
    return AgentListResponse(agents=agent_responses, total=len(agent_responses))


@app.get("/agents/{agent_id}", response_model=AgentResponse)
async def get_agent(agent_id: str) -> AgentResponse:
    """Return a single agent by ID.

    # Traceability: AEGIS-024
     Response includes ``correlation_confidence`` from metadata.
    """
    store = get_store()
    agent = await store.get_agent(agent_id)
    if agent is None:
        raise HTTPException(status_code=404, detail="Agent not found")
    return _agent_to_response(agent)


@app.get("/agents/{agent_id}/graph", response_model=AgentGraphResponse)
async def get_agent_graph(agent_id: str) -> AgentGraphResponse:
    """Return the agent identity graph: Agent → Identity → Tools → Data Classes → Policy.

    # Traceability: AEGIS-024
    Shows how the agent's identity was correlated from
    multiple sources, what tools it uses, what data classes
    it accesses, and what policies are recommended.
    """
    store = get_store()
    agent = await store.get_agent(agent_id)
    if agent is None:
        raise HTTPException(status_code=404, detail="Agent not found")

    metadata = dict(agent.metadata) if agent.metadata else {}

    # Identity keys from correlation metadata
    identity = {
        "nhi_id": metadata.get("nhi_id"),
        "host_id": metadata.get("host_id"),
        "pid": metadata.get("pid"),
        "workload_id": metadata.get("workload_id"),
    }

    # Data sensitivity classes
    data_classes = metadata.get("data_sensitivity", [])
    if not isinstance(data_classes, list):
        data_classes = []

    # Policy recommendations
    policies = await store.get_policy_recommendations(agent_id)
    policy_list = [
        {
            "policy_id": p.policy_id,
            "policy_name": p.policy_name,
            "confidence": p.confidence,
            "priority": p.priority.value,
            "evidence": p.evidence,
        }
        for p in policies
    ]

    # Correlation evidence
    evidence = metadata.get("correlation_evidence", [])
    if not isinstance(evidence, list):
        evidence = []

    return AgentGraphResponse(
        agent_id=agent.agent_id,
        agent_name=agent.name,
        agent_type=agent.type.value if agent.type else None,
        framework=agent.framework.value if agent.framework else None,
        risk_score=agent.risk_score,
        risk_tier=agent.risk_tier.value,
        identity=identity,
        tools=list(agent.capabilities),
        data_classes=data_classes,
        policy=policy_list,
        evidence=evidence,
    )


# ── Ingestion ───────────────────────────────────────────────────────


@app.post("/ingest", response_model=IngestResponse)
async def ingest_events(request: IngestRequest) -> IngestResponse:
    """Ingest raw events into the Aegis Discovery pipeline.

    Accepts a JSON payload containing a list of raw events,
    validates the outer structure (must have events array),
    and invokes the LangGraph pipeline.
    """
    import hashlib
    from datetime import UTC, datetime

    from aegis_discovery.pipeline.graph import compile_pipeline, set_store as set_graph_store

    store = get_store()
    set_graph_store(store)

    compiled = compile_pipeline()

    # Generate a unique run ID for this pipeline invocation
    run_timestamp = datetime.now(UTC)
    run_id = f"run-{hashlib.sha256(f'{run_timestamp.isoformat()}:{len(request.events)}'.encode()).hexdigest()[:12]}"

    initial_state = {
        "events": [],
        "raw_events": request.events,
        "agent_records": [],
        "risk_findings": [],
        "policy_recommendations": [],
        "errors": [],
    }

    invoke_config: dict[str, Any] = {
        "configurable": {"thread_id": run_id},
    }

    # Record pipeline run start
    from aegis_discovery.api.run_recorder import record_pipeline_run_start
    record_pipeline_run_start(
        run_id=run_id,
        thread_id=run_id,
        started_at=run_timestamp,
    )

    try:
        result = compiled.invoke(
            initial_state,
            config=invoke_config,
        )
    except Exception as exc:
        # Record pipeline run failure
        from aegis_discovery.api.run_recorder import record_pipeline_run_end
        record_pipeline_run_end(
            run_id=run_id, status="failed",
            completed_at=datetime.now(UTC),
            errors_count=1,
            metadata={"error": str(exc)},
        )
        raise

    accepted = len(result.get("events", []))
    skipped = len(request.events) - accepted
    agents_count = len(result.get("agent_records", []))
    findings_count = len(result.get("risk_findings", []))
    policies_count = len(result.get("policy_recommendations", []))
    errors_count = len(result.get("errors", []))

    # Record pipeline run completion
    from aegis_discovery.api.run_recorder import record_pipeline_run_end
    record_pipeline_run_end(
        run_id=run_id,
        status="completed" if errors_count == 0 else "completed_with_errors",
        completed_at=datetime.now(UTC),
        events_accepted=accepted,
        events_skipped=skipped,
        agents_created=agents_count,
        risk_findings=findings_count,
        policies_generated=policies_count,
        errors_count=errors_count,
    )

    return IngestResponse(
        status="accepted",
        events_accepted=accepted,
        events_skipped=skipped,
        message=f"Pipeline invoked: {accepted} events accepted, {skipped} skipped",
    )


# ── Graph Visualization ───────────────────────────────────────────


@app.get("/graph")
async def get_pipeline_graph() -> dict[str, str]:
    """Return the LangGraph pipeline state as a Mermaid diagram string.

    # Traceability: AEGIS-025
     Enables visualization of the current pipeline
    execution graph and data flow. The Mermaid diagram shows
    the six-stage pipeline topology with node names and edges.
    """
    from aegis_discovery.pipeline.graph import build_pipeline_graph

    graph = build_pipeline_graph()

    # Generate Mermaid diagram using LangGraph's built-in method
    try:
        mermaid_str = graph.get_graph().draw_mermaid()
    except Exception:
        # Fallback: manually construct a Mermaid diagram
        mermaid_str = (
            "graph TD\n"
            "    START --> ingest\n"
            "    ingest --> normalize\n"
            "    normalize --> correlate\n"
            "    correlate --> classify\n"
            "    classify --> detect_risk\n"
            "    detect_risk --> recommend_policy\n"
            "    recommend_policy --> END\n"
        )

    return {"mermaid": mermaid_str}


@app.get("/runs")
async def list_pipeline_runs(
    limit: int = Query(20, ge=1, le=100, description="Max runs to return"),
) -> list[dict[str, Any]]:
    """Return recent pipeline run records.

    When using PostgreSQL, queries the pipeline_runs table.
    Falls back to in-memory records for the memory store backend.
    """
    from aegis_discovery.core.config import settings

    if settings.store_backend.lower() == "postgres":
        try:
            from aegis_discovery.db.init import get_engine
            from aegis_discovery.db.models import PipelineRunModel
            from sqlalchemy import select
            from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

            engine = await get_engine()
            session_factory = async_sessionmaker(engine, expire_on_commit=False)
            async with session_factory() as session:
                result = await session.execute(
                    select(PipelineRunModel)
                    .order_by(PipelineRunModel.started_at.desc())
                    .limit(limit)
                )
                runs = result.scalars().all()
                return [
                    {
                        "run_id": r.run_id,
                        "status": r.status,
                        "thread_id": r.thread_id,
                        "events_accepted": r.events_accepted,
                        "events_skipped": r.events_skipped,
                        "agents_created": r.agents_created,
                        "risk_findings": r.risk_findings,
                        "policies_generated": r.policies_generated,
                        "errors_count": r.errors_count,
                        "started_at": r.started_at.isoformat() if r.started_at else None,
                        "completed_at": r.completed_at.isoformat() if r.completed_at else None,
                    }
                    for r in runs
                ]
        except Exception as exc:
            return [{"error": f"Failed to query pipeline runs: {exc}"}]

    from aegis_discovery.api.run_recorder import get_recent_runs

    # In-memory fallback
    return get_recent_runs(limit)


# ── Helper ──────────────────────────────────────────────────────────


def _agent_to_response(record: Any) -> AgentResponse:
    """Convert an AgentRecord to an AgentResponse, extracting confidence.

    The ``correlation_confidence`` is read from metadata (if present).
    It is surfaced as a top-level field in the API response and removed
    from metadata to avoid duplication.  If no confidence was recorded
    in metadata, the API returns None to distinguish "no correlation
    data" from "correlated with 100% confidence".
    """
    metadata = dict(record.metadata) if record.metadata else {}
    # Extract confidence from metadata if present; if not, return None
    # (the field default of 1.0 is an internal storage value, not meant
    # to be surfaced when no explicit confidence was ever recorded)
    confidence = metadata.pop("correlation_confidence", None)

    return AgentResponse(
        agent_id=record.agent_id,
        name=record.name,
        type=record.type.value if record.type else None,
        framework=record.framework.value if record.framework else None,
        capabilities=list(record.capabilities),
        risk_score=record.risk_score,
        risk_tier=record.risk_tier.value,
        first_seen=record.first_seen.isoformat(),
        last_seen=record.last_seen.isoformat(),
        source_types=[st.value for st in record.source_types],
        correlation_confidence=confidence,
        metadata=metadata,
    )


# ── Main entry point ────────────────────────────────────────────────


def main() -> None:
    """Run the Aegis Discovery API server or CLI.

    # Traceability: AEGIS-025
     Supports both API server mode and CLI output mode.
    Use --format flag to choose output format (json or rich).
    """
    import sys

    # Check if CLI mode is requested
    if len(sys.argv) > 1 and sys.argv[1] in ("--format", "agents", "graph"):
        _run_cli(sys.argv[1:])
    else:
        _run_server()


def _run_server() -> None:
    """Start the FastAPI server via uvicorn."""
    import uvicorn

    from aegis_discovery.core.config import settings

    uvicorn.run(
        "aegis_discovery.api.app:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.debug,
    )


def _run_cli(args: list[str]) -> None:
    """Run the Aegis Discovery CLI with Rich-formatted output.

    # Traceability: AEGIS-025
     Provides terminal output with color-coded risk tiers,
    pipeline progress bars, agent tables, risk finding summaries,
    and policy recommendation cards.

    Usage:
        aegis-discovery agents [--format json|rich]
        aegis-discovery graph
    """
    import asyncio
    import json

    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text

    console = Console()

    # Parse arguments
    format_type = "rich"  # Default
    command = args[0] if args else "agents"

    # Parse --format flag
    i = 1
    while i < len(args):
        if args[i] == "--format" and i + 1 < len(args):
            format_type = args[i + 1]
            i += 2
        else:
            i += 1

    store = get_store()

    if command == "graph":
        # Display pipeline graph
        from aegis_discovery.pipeline.graph import build_pipeline_graph

        graph = build_pipeline_graph()
        try:
            mermaid = graph.get_graph().draw_mermaid()
        except Exception:
            mermaid = (
                "graph TD\n"
                "    START --> ingest\n"
                "    ingest --> normalize\n"
                "    normalize --> correlate\n"
                "    correlate --> classify\n"
                "    classify --> detect_risk\n"
                "    detect_risk --> recommend_policy\n"
                "    recommend_policy --> END\n"
            )

        if format_type == "json":
            print(json.dumps({"mermaid": mermaid}))
        else:
            console.print(Panel(mermaid, title="Aegis Discovery Pipeline Graph", border_style="blue"))

    elif command == "agents":
        # Display agents with risk-tier color coding
        agents = asyncio.run(store.list_agents())

        if format_type == "json":
            agent_data = []
            for a in agents:
                agent_data.append(_agent_to_response(a).model_dump())
            print(json.dumps(agent_data, indent=2))
        else:
            # Rich-formatted table
            table = Table(title="Aegis Discovery — AI Agent Inventory")

            table.add_column("Agent ID", style="cyan", no_wrap=True)
            table.add_column("Name", style="white")
            table.add_column("Type", style="magenta")
            table.add_column("Framework", style="blue")
            table.add_column("Risk Score", justify="right")
            table.add_column("Risk Tier")
            table.add_column("Confidence", justify="right")

            tier_colors = {
                "low": "green",
                "medium": "yellow",
                "high": "bold red",
            }

            for agent in agents:
                tier_str = agent.risk_tier.value
                tier_style = tier_colors.get(tier_str, "white")

                confidence = agent.correlation_confidence
                if isinstance(confidence, float):
                    confidence_str = f"{confidence:.2f}"
                else:
                    confidence_str = str(confidence)

                table.add_row(
                    agent.agent_id,
                    agent.name,
                    agent.type.value if agent.type else "—",
                    agent.framework.value if agent.framework else "—",
                    str(agent.risk_score),
                    f"[{tier_style}]{tier_str}[/{tier_style}]",
                    confidence_str,
                )

            console.print(table)

            # Risk findings summary
            for agent in agents:
                findings = asyncio.run(store.get_risk_findings(agent.agent_id))
                if findings:
                    console.print(
                        Panel(
                            "\n".join(
                                f"  [{tier_colors.get(f.severity.value, 'white')}]●[/{tier_colors.get(f.severity.value, 'white')}] "
                                f"{f.rule_id} ({f.severity.value}): {f.description}"
                                for f in findings
                            ),
                            title=f"Risk Findings — {agent.name}",
                            border_style="yellow",
                        )
                    )

            # Policy recommendation cards
            for agent in agents:
                policies = asyncio.run(store.get_policy_recommendations(agent.agent_id))
                if policies:
                    console.print(
                        Panel(
                            "\n".join(
                                f"  📋 {p.policy_name} (priority={p.priority.value})\n"
                                f"     {p.rationale[:100]}..."
                                for p in policies
                            ),
                            title=f"Policy Recommendations — {agent.name}",
                            border_style="green",
                        )
                    )

    else:
        console.print(f"[bold red]Unknown command: {command}[/]")
        console.print("Usage: aegis-discovery [agents|graph] [--format json|rich]")


if __name__ == "__main__":
    main()
