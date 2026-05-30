"""Pipeline run tracking: persistence for pipeline invocation records.

Extracted from app.py so that HTTP routes and persistence logic
are in separate modules.  Supports both PostgreSQL (via ORM) and
in-memory (via list) backends, selected by AEGIS_STORE_BACKEND.
"""

from __future__ import annotations

from typing import Any

# Module-level storage for pipeline run records.
# In production with PostgreSQL, these are persisted to the database.
# Falls back to in-memory list for the in-memory store backend.
_pipeline_runs: list[dict[str, Any]] = []


def record_pipeline_run_start(
    run_id: str,
    thread_id: str | None = None,
    started_at: Any | None = None,
) -> None:
    """Record the start of a pipeline run.

    If using the PostgresStore, persists the run record to the
    pipeline_runs table.  Otherwise, stores in memory.
    """
    from datetime import UTC, datetime

    start_time = started_at or datetime.now(UTC)
    run_record: dict[str, Any] = {
        "run_id": run_id,
        "status": "running",
        "thread_id": thread_id,
        "events_accepted": 0,
        "events_skipped": 0,
        "agents_created": 0,
        "risk_findings": 0,
        "policies_generated": 0,
        "errors_count": 0,
        "metadata": {},
        "started_at": start_time,
        "completed_at": None,
    }

    # Try to persist to PostgreSQL if available
    try:
        from aegis_discovery.core.config import settings

        if settings.store_backend.lower() == "postgres":
            import asyncio

            from aegis_discovery.db.init import get_engine
            from aegis_discovery.db.models import PipelineRunModel
            from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

            async def _persist() -> None:
                engine = await get_engine()
                session_factory = async_sessionmaker(engine, expire_on_commit=False)
                async with session_factory() as session:
                    run = PipelineRunModel(
                        run_id=run_id,
                        status="running",
                        thread_id=thread_id,
                        started_at=start_time,
                    )
                    session.add(run)
                    await session.commit()

            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None

            if loop and loop.is_running():
                import concurrent.futures

                with concurrent.futures.ThreadPoolExecutor() as pool:
                    pool.submit(asyncio.run, _persist()).result()
            else:
                asyncio.run(_persist())
            return
    except Exception:
        pass  # Fall through to in-memory storage

    _pipeline_runs.append(run_record)


def record_pipeline_run_end(
    run_id: str,
    status: str = "completed",
    completed_at: Any | None = None,
    events_accepted: int = 0,
    events_skipped: int = 0,
    agents_created: int = 0,
    risk_findings: int = 0,
    policies_generated: int = 0,
    errors_count: int = 0,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Record the completion of a pipeline run."""
    from datetime import UTC, datetime

    end_time = completed_at or datetime.now(UTC)

    # Try to update PostgreSQL record
    try:
        from aegis_discovery.core.config import settings

        if settings.store_backend.lower() == "postgres":
            import asyncio

            from aegis_discovery.db.init import get_engine
            from aegis_discovery.db.models import PipelineRunModel
            from sqlalchemy import update as sa_update
            from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

            async def _update() -> None:
                engine = await get_engine()
                session_factory = async_sessionmaker(engine, expire_on_commit=False)
                async with session_factory() as session:
                    update_data: dict[str, Any] = {
                        "status": status,
                        "completed_at": end_time,
                        "events_accepted": events_accepted,
                        "events_skipped": events_skipped,
                        "agents_created": agents_created,
                        "risk_findings": risk_findings,
                        "policies_generated": policies_generated,
                        "errors_count": errors_count,
                    }
                    if metadata:
                        update_data["metadata_"] = metadata
                    await session.execute(
                        sa_update(PipelineRunModel)
                        .where(PipelineRunModel.run_id == run_id)
                        .values(**update_data)
                    )
                    await session.commit()

            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None

            if loop and loop.is_running():
                import concurrent.futures

                with concurrent.futures.ThreadPoolExecutor() as pool:
                    pool.submit(asyncio.run, _update()).result()
            else:
                asyncio.run(_update())
            return
    except Exception:
        pass  # Fall through to in-memory update

    # Update in-memory record
    for run in _pipeline_runs:
        if run["run_id"] == run_id:
            run.update({
                "status": status,
                "completed_at": end_time,
                "events_accepted": events_accepted,
                "events_skipped": events_skipped,
                "agents_created": agents_created,
                "risk_findings": risk_findings,
                "policies_generated": policies_generated,
                "errors_count": errors_count,
            })
            if metadata:
                run["metadata"].update(metadata)
            break


def get_recent_runs(limit: int) -> list[dict[str, Any]]:
    """Return the most recent in-memory pipeline run records."""
    return list(reversed(_pipeline_runs[-limit:]))
