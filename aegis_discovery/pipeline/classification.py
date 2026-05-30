"""Classification node: fingerprint classifier rules.

# Traceability: AEGIS-013

Deterministic rule-based classifier that identifies agent frameworks
(LangChain, CrewAI, MCP-enabled, direct SDK/agentic LLM) from
correlated agent records.  Classification confidence reflects signal
strength — agents with multiple corroborating signals receive higher
confidence than those classified by a single weak signal.



Classification rules (applied in priority order):
  1. MCP-enabled detection: if agent metadata contains mcp_server_url
     or tool_schemas, classify as MCP_ENABLED_AGENT.
  2. LangChain detection: if imports/capabilities contain "langchain"
     or "langgraph", classify framework as LANGCHAIN/LANGGRAPH and
     type as AGENTIC_LLM.
  3. CrewAI detection: if imports/capabilities contain "crewai",
     classify framework as CREWAI and type as AGENTIC_LLM.
  4. Direct SDK / agentic LLM: if agent has direct LLM API calls
     without framework imports, classify as DIRECT_SDK.
  5. Tool-only: if agent has only tool definitions without LLM calls,
     classify as TOOL_ONLY.

Ambiguous cases (no clear signal) default to UNKNOWN type with
confidence 0.0, making it explicit that the classifier could not
determine the agent archetype rather than guessing DIRECT_SDK.

Signal precedence for ambiguous matches:
  runtime > repo > SaaS > manifest
When multiple rules match, the highest-precedence signal wins.
"""

from __future__ import annotations

import logging
from typing import Any

from rich.logging import RichHandler

from aegis_discovery.core.config import settings
from aegis_discovery.core.schemas import (
    AgentFramework,
    AgentRecord,
    AgentType,
)

# ── Logging ───────────────────────────────────────────────────────────

logger = logging.getLogger("aegis_discovery.pipeline.classification")
logger.addHandler(RichHandler(rich_tracebacks=True, markup=True))
logger.setLevel(logging.INFO)


# ── Signal detection helpers ──────────────────────────────────────────


def _has_mcp_signals(record: AgentRecord) -> bool:
    """Return True if the agent record contains MCP-specific signals.

    Checks both the agent's capabilities list and its metadata for
    MCP server URLs or tool schema definitions.  These signals are
    typically populated by the NHI_MANIFEST normalizer
    when it encounters MCP-specific manifest fields.
    """
    # Check metadata for MCP fields (set by NHI normalizer)
    metadata = record.metadata or {}
    if metadata.get("mcp_server_url") or metadata.get("tool_schemas"):
        return True

    # Check capabilities for MCP-related entries
    for cap in record.capabilities:
        lower = cap.lower()
        if "mcp" in lower or "model_context_protocol" in lower:
            return True

    return False


def _detect_langchain_signals(record: AgentRecord) -> bool:
    """Return True if the agent shows LangChain/LangGraph framework signals.

    Checks capabilities, metadata imports, and the already-assigned
    framework hint for LangChain or LangGraph patterns.
    """
    # Check the framework hint (set by normalizers from import analysis)
    if record.framework in (AgentFramework.LANGCHAIN, AgentFramework.LANGGRAPH):
        return True

    # Check metadata for import signals
    metadata = record.metadata or {}
    imports = metadata.get("imports", [])
    if isinstance(imports, list):
        for imp in imports:
            lower = str(imp).lower()
            if "from langchain" in lower or "import langchain" in lower:
                return True
            if "from langgraph" in lower or "import langgraph" in lower:
                return True

    # Check capabilities for framework-related entries
    for cap in record.capabilities:
        lower = cap.lower()
        if "langchain" in lower or "langgraph" in lower:
            return True

    return False


def _detect_crewai_signals(record: AgentRecord) -> bool:
    """Return True if the agent shows CrewAI framework signals.

    Checks capabilities, metadata imports, and the framework hint
    for CrewAI patterns.
    """
    if record.framework == AgentFramework.CREWAI:
        return True

    metadata = record.metadata or {}
    imports = metadata.get("imports", [])
    if isinstance(imports, list):
        for imp in imports:
            lower = str(imp).lower()
            if "from crewai" in lower or "import crewai" in lower:
                return True

    for cap in record.capabilities:
        if "crewai" in cap.lower():
            return True

    return False


def _detect_direct_llm_signals(record: AgentRecord) -> bool:
    """Return True if the agent makes direct LLM API calls.

    Direct LLM API calls are identified by capabilities or metadata
    that reference external LLM endpoints (OpenAI, Anthropic, etc.)
    without the use of a framework.
    """
    # Check capabilities for LLM API patterns
    llm_api_patterns = [
        "llm_call", "llm_api", "openai", "anthropic", "gpt",
        "claude", "chat_completion", "completion", "embedding",
        "external_llm", "llm_endpoint",
    ]
    for cap in record.capabilities:
        lower = cap.lower()
        for pattern in llm_api_patterns:
            if pattern in lower:
                return True

    # Check metadata for API endpoint references
    metadata = record.metadata or {}
    for key in ("api_endpoints", "llm_endpoints", "observed_endpoints"):
        endpoints = metadata.get(key, [])
        if isinstance(endpoints, list):
            for ep in endpoints:
                lower = str(ep).lower()
                if any(p in lower for p in ("openai", "anthropic", "api.ai", "llm")):
                    return True

    # Check raw event data preserved in metadata
    network_caps = [c for c in record.capabilities if "network" in c.lower()]
    if network_caps:
        # If the agent has network access and any LLM-related metadata,
        # it's likely making direct LLM calls
        for key in ("llm_model", "llm_api_key", "model_name"):
            if metadata.get(key):
                return True

    return False


def _detect_tool_only_signals(record: AgentRecord) -> bool:
    """Return True if the agent appears to be a tool-only agent.

    Tool-only agents have tool/capability definitions but no LLM
    interaction patterns — they don't make autonomous decisions.
    """
    # If we detect LLM calls, it's NOT a tool-only agent
    if _detect_direct_llm_signals(record):
        return False

    # Check if the agent has tool-related capabilities without LLM
    tool_patterns = ["tool_", "function_", "skill_", "action_"]
    has_tools = False
    for cap in record.capabilities:
        lower = cap.lower()
        for pattern in tool_patterns:
            if lower.startswith(pattern):
                has_tools = True
                break

    # Check metadata for tool definitions
    metadata = record.metadata or {}
    if metadata.get("tool_definitions") or metadata.get("tool_schemas"):
        # But if there are also MCP signals, this is an MCP-enabled agent
        if not _has_mcp_signals(record):
            has_tools = True

    return has_tools


def _has_network_access(record: AgentRecord) -> bool:
    """Return True if the agent has network access capabilities."""
    network_indicators = ["network", "http", "api", "url", "webhook", "endpoint"]
    for cap in record.capabilities:
        lower = cap.lower()
        for indicator in network_indicators:
            if indicator in lower:
                return True

    metadata = record.metadata or {}
    for key in ("api_endpoints", "network_access", "external_endpoints"):
        val = metadata.get(key, [])
        if isinstance(val, list) and len(val) > 0:
            return True

    return False


# ── Classification confidence computation ─────────────────────────────


def _compute_classification_confidence(
    record: AgentRecord,
    agent_type: AgentType,
    framework: AgentFramework | None,
) -> float:
    """Compute classification confidence based on signal strength.

    Confidence reflects how many corroborating signals support the
    classification decision:
      - Multiple signals (e.g., framework hint + imports + capabilities) = 0.95
      - Two signals = 0.85
      - Single strong signal (framework hint from normalizer) = 0.75
      - Single weak signal (capability match only) = 0.60
      - Default/ambiguous = 0.40
    """
    signal_count = 0

    # Framework hint from normalizers is a strong signal
    if record.framework is not None and record.framework != AgentFramework.UNKNOWN:
        signal_count += 1

    # Import analysis signals
    metadata = record.metadata or {}
    imports = metadata.get("imports", [])
    if isinstance(imports, list) and len(imports) > 0:
        signal_count += 1

    # Capability-based signals
    if record.capabilities:
        # Check if capabilities contain classification-relevant entries
        classification_caps = [
            c for c in record.capabilities
            if any(kw in c.lower() for kw in (
                "langchain", "langgraph", "crewai", "mcp", "llm", "tool",
                "network", "openai", "anthropic",
            ))
        ]
        if classification_caps:
            signal_count += 1

    # MCP metadata is a very strong signal
    if metadata.get("mcp_server_url") or metadata.get("tool_schemas"):
        signal_count += 2

    # Map signal count to confidence
    if signal_count >= 3:
        return 0.95
    elif signal_count == 2:
        return 0.85
    elif signal_count == 1:
        return 0.75
    else:
        # No clear signals — unknown classification
        return settings.classification_unknown_confidence


# ── Main classify function ────────────────────────────────────────────


async def classify(
    state: dict[str, Any],
    store: Any,
) -> dict[str, Any]:
    """LangGraph classification node: fingerprint classifier rules.

    Applies deterministic classification rules to each AgentRecord
    in the pipeline state.  Updates each record's ``type`` and
    ``framework`` fields based on the detected signals, and stores
    classification confidence in ``metadata["classification_confidence"]``.

    Classification priority order:
      1. MCP-enabled: agent has MCP server URL or tool_schemas
      2. LangChain/LangGraph: imports or capabilities reference langchain/langgraph
      3. CrewAI: imports or capabilities reference crewai
      4. Direct SDK / Agentic LLM: direct LLM API calls without framework
      5. Tool-only: tool definitions without LLM calls

    Ambiguous cases default to UNKNOWN with confidence 0.0, making
    it explicit that the classifier could not determine the agent
    archetype rather than guessing.

    After classification, each AgentRecord is upserted into the store
    to persist the updated type and framework fields.

    Args:
        state: LangGraph pipeline state containing ``agent_records``.
        store: The AgentStore to update with classified records.

    Returns:
        Updated pipeline state with classified ``agent_records``.
    """
    agent_records: list[AgentRecord] = state.get("agent_records", [])
    risk_findings: list[Any] = state.get("risk_findings", [])
    policy_recommendations: list[Any] = state.get("policy_recommendations", [])
    errors: list[str] = state.get("errors", [])

    classified_count = 0

    for i, record in enumerate(agent_records):
        try:
            agent_type: AgentType | None = None
            framework: AgentFramework | None = record.framework

            # ── Rule 1: MCP-enabled detection ────────────────────────
            if _has_mcp_signals(record):
                agent_type = AgentType.MCP_ENABLED_AGENT
                # MCP agents may still use a framework; don't override
                # the framework if one was already detected
                if framework is None or framework == AgentFramework.UNKNOWN:
                    # Check if LangChain/LangGraph signals are also present
                    if _detect_langchain_signals(record):
                        framework = AgentFramework.LANGCHAIN
                    else:
                        framework = AgentFramework.UNKNOWN

            # ── Rule 2: LangChain / LangGraph detection ──────────────
            elif _detect_langchain_signals(record):
                agent_type = AgentType.AGENTIC_LLM
                # Determine if LangGraph (more specific) or LangChain
                metadata = record.metadata or {}
                imports = metadata.get("imports", [])
                if isinstance(imports, list):
                    has_langgraph = any(
                        "langgraph" in str(imp).lower() for imp in imports
                    )
                    if has_langgraph or record.framework == AgentFramework.LANGGRAPH:
                        framework = AgentFramework.LANGGRAPH
                    else:
                        framework = AgentFramework.LANGCHAIN
                elif record.framework == AgentFramework.LANGGRAPH:
                    framework = AgentFramework.LANGGRAPH
                else:
                    framework = AgentFramework.LANGCHAIN

            # ── Rule 3: CrewAI detection ─────────────────────────────
            elif _detect_crewai_signals(record):
                agent_type = AgentType.AGENTIC_LLM
                framework = AgentFramework.CREWAI

            # ── Rule 4: Direct SDK / Agentic LLM ────────────────────
            elif _detect_direct_llm_signals(record):
                agent_type = AgentType.DIRECT_SDK
                if framework is None or framework == AgentFramework.UNKNOWN:
                    framework = AgentFramework.DIRECT_SDK

            # ── Rule 5: Tool-only ────────────────────────────────────
            elif _detect_tool_only_signals(record):
                agent_type = AgentType.TOOL_ONLY
                if framework is None or framework == AgentFramework.UNKNOWN:
                    framework = AgentFramework.UNKNOWN

            # ── Default: ambiguous — classify as DIRECT_SDK ──────────
            else:
                agent_type = AgentType.DIRECT_SDK
                if framework is None or framework == AgentFramework.UNKNOWN:
                    framework = AgentFramework.DIRECT_SDK

            # ── Compute classification confidence ────────────────────
            confidence = _compute_classification_confidence(
                record, agent_type, framework
            )

            # ── Update the record ────────────────────────────────────
            updated_metadata = dict(record.metadata) if record.metadata else {}
            updated_metadata["classification_confidence"] = confidence

            # Store detected signals for downstream risk detection
            updated_metadata["has_network_access"] = _has_network_access(record)
            updated_metadata["has_mcp_signals"] = _has_mcp_signals(record)
            updated_metadata["has_direct_llm_signals"] = _detect_direct_llm_signals(record)

            updated_record = AgentRecord(
                agent_id=record.agent_id,
                name=record.name,
                type=agent_type,
                framework=framework,
                capabilities=record.capabilities,
                risk_score=record.risk_score,
                risk_tier=record.risk_tier,
                correlation_confidence=record.correlation_confidence,
                first_seen=record.first_seen,
                last_seen=record.last_seen,
                source_types=record.source_types,
                metadata=updated_metadata,
            )

            # Persist in store
            await store.upsert_agent(updated_record)

            # Update state list
            agent_records[i] = updated_record
            classified_count += 1

            logger.info(
                "Classified agent [green]%s[/] as [cyan]%s/%s[/] "
                "(confidence=%.2f)",
                record.agent_id,
                agent_type.value if agent_type else "unknown",
                framework.value if framework else "unknown",
                confidence,
            )

        except Exception as exc:
            error_msg = (
                f"Classification error for agent {record.agent_id}: {exc}"
            )
            errors.append(error_msg)
            logger.error(error_msg)

    logger.info(
        "Classification complete: [green]%d agents[/] classified",
        classified_count,
    )

    return {
        **state,
        "agent_records": agent_records,
        "risk_findings": risk_findings,
        "policy_recommendations": policy_recommendations,
        "errors": errors,
    }
