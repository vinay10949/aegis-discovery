"""Database initialization and engine lifecycle management.

Provides functions to:
  - Create the async SQLAlchemy engine
  - Create all tables (for dev/Docker first-run)
  - Dispose the engine cleanly on shutdown
"""

from __future__ import annotations

import logging
from typing import Any

from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from aegis_discovery.core.config import settings
from aegis_discovery.db.models import Base

logger = logging.getLogger("aegis_discovery.db.init")

# Module-level engine reference for lifecycle management
_engine: AsyncEngine | None = None


async def get_engine() -> AsyncEngine:
    """Return the shared async engine, creating it on first call."""
    global _engine
    if _engine is None:
        _engine = create_async_engine(
            settings.database_url,
            pool_size=settings.database_pool_size,
            max_overflow=settings.database_max_overflow,
            echo=settings.database_echo,
        )
        logger.info(
            "Database engine created: %s",
            settings.database_url.split("@")[-1] if "@" in settings.database_url else "(local)",
        )
    return _engine


async def init_db() -> AsyncEngine:
    """Initialize the database: create engine and tables.

    This is called at application startup.  In production, Alembic
    handles migrations; here we ensure tables exist for first-run
    scenarios (Docker, local dev).
    """
    engine = await get_engine()
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    logger.info("Database tables verified/created")
    return engine


async def dispose_engine() -> None:
    """Dispose the async engine, closing all connections.

    Called at application shutdown.
    """
    global _engine
    if _engine is not None:
        await _engine.dispose()
        _engine = None
        logger.info("Database engine disposed")
