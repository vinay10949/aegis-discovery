"""Core package: schemas, store, and configuration.

Re-exports the most commonly used symbols for convenience::

    from aegis_discovery.core import schemas, store, config
    from aegis_discovery.core import AgentRecord, Settings, create_store
"""

from aegis_discovery.core.schemas import (
    AgentFramework,
    AgentId,
    AgentRecord,
    AgentType,
    CanonicalEvent,
    EventId,
    FindingId,
    HostId,
    NhiId,
    PipelineState,
    PolicyId,
    PolicyPriority,
    PolicyRecommendation,
    RawEvent,
    RiskFinding,
    RiskTier,
    SCHEMA_VERSION,
    Severity,
    SourceType,
    WorkloadId,
    export_json_schemas,
)
from aegis_discovery.core.store import (
    AgentStore,
    StoreBackend,
    create_store,
)
from aegis_discovery.core.config import Settings, settings

__all__ = [
    # schemas
    "AgentFramework",
    "AgentId",
    "AgentRecord",
    "AgentType",
    "CanonicalEvent",
    "EventId",
    "FindingId",
    "HostId",
    "NhiId",
    "PipelineState",
    "PolicyId",
    "PolicyPriority",
    "PolicyRecommendation",
    "RawEvent",
    "RiskFinding",
    "RiskTier",
    "SCHEMA_VERSION",
    "Severity",
    "SourceType",
    "WorkloadId",
    "export_json_schemas",
    # store
    "AgentStore",
    "StoreBackend",
    "create_store",
    # config
    "Settings",
    "settings",
]
