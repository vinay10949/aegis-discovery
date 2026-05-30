"""Normalization node: raw-to-canonical mapping per event type.

# Traceability: AEGIS-007, AEGIS-008, AEGIS-009, AEGIS-010

Transforms validated raw events into CanonicalEvent objects using
per-source-type field mapping dictionaries and enum resolution.

Four normalizer classes handle different source types:
  - Runtime: extract agent_name, nhi_id, host+pid, workload, capabilities
  - NHI Manifest: extract identity, framework, MCP fields
  - Capability Hint: extract capabilities from static analysis, framework hints
  - SaaS Audit: extract OAuth scopes, data sensitivity, integration patterns
"""

from __future__ import annotations

import logging
import os
from typing import Any

from rich.logging import RichHandler

from aegis_discovery.core.schemas import (
    AgentFramework,
    CanonicalEvent,
    SourceType,
)

# ── Logging ───────────────────────────────────────────────────────────

logger = logging.getLogger("aegis_discovery.pipeline.normalization")
logger.addHandler(RichHandler(rich_tracebacks=True, markup=True))
logger.setLevel(logging.INFO)


# ── Runtime Event Normalizer ──────────────────────────────────────

# Mapping from raw tool call identifiers to canonical capability names.
# Raw identifiers observed in runtime telemetry are mapped to a smaller
# set of canonical capability strings used throughout the pipeline.
_TOOL_CALL_CAPABILITY_MAP: dict[str, str] = {
    "file_read": "file_access",
    "file_write": "file_access",
    "file_access": "file_access",
    "file_delete": "file_access",
    "network_access": "network",
    "network": "network",
    "http_request": "network",
    "http_post": "network",
    "http_get": "network",
    "api_call": "network",
    "subprocess_exec": "subprocess",
    "subprocess": "subprocess",
    "shell_exec": "subprocess",
    "command_exec": "subprocess",
}


def _extract_agent_name(payload: dict[str, Any]) -> str | None:
    """Extract agent_name from process.args or process.executable.

    Priority order:
      1. First element of ``process.args`` — typically the command name
         or the human-friendly agent identifier passed as arg 0.
      2. ``process.executable`` — the binary path; the basename is used
         so that ``/usr/bin/agent_bin`` becomes ``agent_bin``.

    Returns ``None`` when neither source yields a non-empty string.
    """
    process = payload.get("process", {})
    if not isinstance(process, dict):
        return None

    # Try process.args first — the first argument is usually the
    # program name or an explicit agent name override.
    args = process.get("args", [])
    if isinstance(args, list) and len(args) > 0:
        first_arg = args[0]
        if isinstance(first_arg, str) and first_arg.strip():
            return first_arg.strip()

    # Fallback to process.executable — use basename to strip path.
    executable = process.get("executable")
    if isinstance(executable, str) and executable.strip():
        return os.path.basename(executable).strip()

    return None


def _extract_nhi_id(payload: dict[str, Any]) -> str | None:
    """Extract NHI ID from environment variables.

    Looks for the following keys (in priority order):
      1. ``environment.NHI_ID`` — direct NHI identifier
      2. ``environment.AEGIS_NHI_ID`` — Aegis-prefixed variant
      3. Any other environment variable whose key contains ``nhi``
         (case-insensitive) — catch-all for custom naming conventions

    Returns ``None`` when no matching variable is found.
    """
    environment = payload.get("environment", {})
    if not isinstance(environment, dict):
        return None

    # Direct NHI_ID variable (highest priority)
    for key in ("NHI_ID", "AEGIS_NHI_ID"):
        value = environment.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()

    # Look for any key containing "nhi" (case-insensitive)
    for key, value in environment.items():
        if isinstance(key, str) and "nhi" in key.lower():
            if isinstance(value, str) and value.strip():
                return value.strip()

    return None


def _extract_host_and_pid(payload: dict[str, Any]) -> tuple[str | None, int | None]:
    """Extract host_id and pid from runtime metadata.

    Looks in two nested locations (in priority order):
      1. ``runtime.host_id`` / ``runtime.pid`` — the canonical
         location for runtime telemetry metadata.
      2. Top-level ``host_id`` / ``pid`` — fallback for events
         that flatten their structure.

    Returns a ``(host_id, pid)`` tuple where either or both may be
    ``None`` if the corresponding field is absent or invalid.
    """
    runtime = payload.get("runtime", {})
    if not isinstance(runtime, dict):
        runtime = {}

    host_id = runtime.get("host_id") or payload.get("host_id")
    pid_raw = runtime.get("pid") or payload.get("pid")

    # Validate host_id
    host_id = host_id if isinstance(host_id, str) and host_id.strip() else None
    if host_id is not None:
        host_id = host_id.strip()

    # Validate and convert pid to int
    pid: int | None = None
    if isinstance(pid_raw, int):
        pid = pid_raw
    elif isinstance(pid_raw, str) and pid_raw.strip().isdigit():
        pid = int(pid_raw.strip())

    return host_id, pid


def _extract_workload_id(payload: dict[str, Any]) -> str | None:
    """Extract workload_id from container/pod labels.

    Looks in the following locations (in priority order):
      1. ``container.labels.workload_id`` — explicit workload label
      2. ``container.workload_id`` — direct container-level field
      3. ``container.pod_name`` — Kubernetes pod name as fallback
      4. Top-level ``workload_id`` — flat-structure fallback

    Returns ``None`` when no workload identifier is found.
    """
    container = payload.get("container", {})
    if not isinstance(container, dict):
        container = {}

    # Check labels first — the most explicit source
    labels = container.get("labels", {})
    if isinstance(labels, dict):
        workload_id = labels.get("workload_id")
        if isinstance(workload_id, str) and workload_id.strip():
            return workload_id.strip()

    # Check container-level workload_id
    workload_id = container.get("workload_id")
    if isinstance(workload_id, str) and workload_id.strip():
        return workload_id.strip()

    # Check pod_name as fallback
    pod_name = container.get("pod_name")
    if isinstance(pod_name, str) and pod_name.strip():
        return pod_name.strip()

    # Top-level fallback
    workload_id = payload.get("workload_id")
    if isinstance(workload_id, str) and workload_id.strip():
        return workload_id.strip()

    return None


def _extract_capabilities(payload: dict[str, Any]) -> list[str]:
    """Extract capabilities from detected tool calls.

    Collects raw tool call identifiers from multiple payload locations:
      1. ``tool_calls`` — list of observed tool invocations
      2. ``detected_tools`` — alternative key for the same data
      3. ``capabilities`` — direct list of canonical capability strings

    Raw identifiers are mapped through :data:`_TOOL_CALL_CAPABILITY_MAP`
    to canonical capability names.  Unmapped identifiers are preserved
    as-is.  Duplicates (after mapping) are removed while preserving
    insertion order.
    """
    capabilities: list[str] = []
    seen: set[str] = set()

    # Collect raw tool call identifiers from all sources
    raw_tools: list[str] = []

    for key in ("tool_calls", "detected_tools"):
        tools = payload.get(key, [])
        if isinstance(tools, list):
            raw_tools.extend(str(t) for t in tools if t is not None)

    # Direct capabilities list — already canonical, add first
    direct_caps = payload.get("capabilities", [])
    if isinstance(direct_caps, list):
        for cap in direct_caps:
            if isinstance(cap, str) and cap.strip():
                canonical = cap.strip()
                if canonical not in seen:
                    capabilities.append(canonical)
                    seen.add(canonical)

    # Map raw tool calls to canonical capability names
    for raw_tool in raw_tools:
        canonical = _TOOL_CALL_CAPABILITY_MAP.get(raw_tool, raw_tool)
        if canonical not in seen:
            capabilities.append(canonical)
            seen.add(canonical)

    return capabilities


# ── NHI Manifest Normalizer ───────────────────────────────────────

# Mapping from NHI manifest runtime_class values to AgentFramework enums.
_RUNTIME_CLASS_FRAMEWORK_MAP: dict[str, AgentFramework] = {
    "langchain_app": AgentFramework.LANGCHAIN,
    "langgraph_agent": AgentFramework.LANGGRAPH,
    "crewai_agent": AgentFramework.CREWAI,
    "crewai": AgentFramework.CREWAI,
    "direct_sdk": AgentFramework.DIRECT_SDK,
    "langchain": AgentFramework.LANGCHAIN,
    "langgraph": AgentFramework.LANGGRAPH,
}


def _extract_nhi_agent_name(payload: dict[str, Any]) -> str | None:
    """Extract agent_name from NHI manifest name or description.

    Priority order:
      1. ``manifest.name`` — the explicit manifest name field
      2. ``manifest.description`` — fallback when name is absent
      3. Top-level ``name`` — flat-structure fallback
      4. Top-level ``description`` — last resort

    Returns ``None`` when no source yields a non-empty string.
    """
    manifest = payload.get("manifest", {})
    if isinstance(manifest, dict):
        name = manifest.get("name")
        if isinstance(name, str) and name.strip():
            return name.strip()

        desc = manifest.get("description")
        if isinstance(desc, str) and desc.strip():
            return desc.strip()

    # Top-level fallbacks
    for key in ("name", "description"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()

    return None


def _extract_nhi_id_from_manifest(payload: dict[str, Any]) -> str | None:
    """Extract NHI ID from manifest identifier fields.

    Priority order:
      1. ``manifest.identifier`` — canonical manifest identifier
      2. ``manifest_id`` — top-level manifest ID
      3. ``identifier`` — flat-structure fallback
      4. ``nhi_id`` — direct NHI ID field

    Returns ``None`` when no identifier is found.
    """
    manifest = payload.get("manifest", {})
    if isinstance(manifest, dict):
        mid = manifest.get("identifier")
        if isinstance(mid, str) and mid.strip():
            return mid.strip()

    for key in ("manifest_id", "identifier", "nhi_id"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()

    return None


def _extract_nhi_capabilities(payload: dict[str, Any]) -> list[str]:
    """Extract capabilities from NHI manifest permissions/capabilities.

    Collects capabilities from:
      1. ``manifest.capabilities`` — the canonical capabilities list
      2. ``permissions`` — granted permissions (alternative key)
      3. ``manifest.permissions`` — nested permissions
      4. ``capabilities`` — top-level direct list

    Items are deduplicated while preserving insertion order.
    """
    capabilities: list[str] = []
    seen: set[str] = set()

    sources: list[list[str]] = []

    # Nested manifest capabilities
    manifest = payload.get("manifest", {})
    if isinstance(manifest, dict):
        for key in ("capabilities", "permissions"):
            items = manifest.get(key, [])
            if isinstance(items, list):
                sources.append([str(t) for t in items if t is not None])

    # Top-level capabilities and permissions
    for key in ("capabilities", "permissions"):
        items = payload.get(key, [])
        if isinstance(items, list):
            sources.append([str(t) for t in items if t is not None])

    for source in sources:
        for cap in source:
            if cap.strip() and cap.strip() not in seen:
                capabilities.append(cap.strip())
                seen.add(cap.strip())

    return capabilities


def _extract_nhi_workload_id(payload: dict[str, Any]) -> str | None:
    """Extract workload_id from NHI manifest deployment context.

    Priority order:
      1. ``deployment.workload_id`` — explicit workload ID in deployment
      2. ``deployment.name`` — deployment name as fallback
      3. ``workload_id`` — top-level fallback

    Returns ``None`` when no workload identifier is found.
    """
    deployment = payload.get("deployment", {})
    if isinstance(deployment, dict):
        wid = deployment.get("workload_id")
        if isinstance(wid, str) and wid.strip():
            return wid.strip()

        name = deployment.get("name")
        if isinstance(name, str) and name.strip():
            return name.strip()

    # Top-level fallback
    wid = payload.get("workload_id")
    if isinstance(wid, str) and wid.strip():
        return wid.strip()

    return None


def _map_runtime_class_to_framework(payload: dict[str, Any]) -> AgentFramework | None:
    """Map runtime_class from NHI manifest to AgentFramework enum.

    Looks in:
      1. ``manifest.runtime_class`` — canonical location
      2. ``runtime_class`` — top-level fallback

    If the runtime_class matches a known mapping, returns the
    corresponding :class:`AgentFramework`.  Otherwise returns ``None``.
    """
    manifest = payload.get("manifest", {})
    runtime_class: str | None = None

    if isinstance(manifest, dict):
        rc = manifest.get("runtime_class")
        if isinstance(rc, str) and rc.strip():
            runtime_class = rc.strip()

    if runtime_class is None:
        rc = payload.get("runtime_class")
        if isinstance(rc, str) and rc.strip():
            runtime_class = rc.strip()

    if runtime_class is None:
        return None

    return _RUNTIME_CLASS_FRAMEWORK_MAP.get(runtime_class.lower())


def _extract_mcp_fields(payload: dict[str, Any]) -> dict[str, Any]:
    """Extract MCP-specific fields from NHI manifest payload.

    MCP (Model Context Protocol) fields indicate an agent that
    operates as or connects to an MCP server.  Extract:
      - ``mcp_server_url``: URL of the MCP server
      - ``tool_schemas``: list of tool schema definitions

    Returns a dict with any found MCP fields.  Empty dict if none.
    """
    mcp: dict[str, Any] = {}

    manifest = payload.get("manifest", {})
    if not isinstance(manifest, dict):
        manifest = {}

    # Check both manifest-level and top-level for MCP fields
    for source in (manifest, payload):
        url = source.get("mcp_server_url")
        if isinstance(url, str) and url.strip() and "mcp_server_url" not in mcp:
            mcp["mcp_server_url"] = url.strip()

        schemas = source.get("tool_schemas")
        if isinstance(schemas, list) and "tool_schemas" not in mcp:
            mcp["tool_schemas"] = schemas

    return mcp


def normalize_nhi(event: CanonicalEvent) -> CanonicalEvent:
    """Normalize an NHI_MANIFEST-type CanonicalEvent.

    Extracts ``agent_name``, ``nhi_id``, ``capabilities``,
    ``workload_id``, and ``framework_hint`` from the event's
    ``raw_payload`` and returns a new :class:`CanonicalEvent` with
    the normalized fields populated.

    NHI manifests may also contain MCP-specific fields
    (``mcp_server_url``, ``tool_schemas``).  When present, these are
    preserved in the normalized payload and the ``framework_hint``
    is set to reflect the MCP-enabled nature of the agent.

    The ``runtime_class`` field in the manifest is mapped to the
    appropriate :class:`AgentFramework` enum value using a lookup
    table.  Unknown runtime classes result in ``framework_hint=None``.

    Missing optional fields are set to ``None`` with a Rich-formatted
    warning.  Required fields (``event_id``, ``source_type``,
    ``timestamp``) are always preserved from the input event.

    The function only processes events with ``source_type=NHI_MANIFEST``;
    passing a different source type raises :class:`ValueError`.

    Args:
        event: A :class:`CanonicalEvent` with ``source_type=NHI_MANIFEST``.

    Returns:
        A new :class:`CanonicalEvent` with normalized fields populated
        from the raw payload.

    Raises:
        ValueError: If ``event.source_type`` is not ``NHI_MANIFEST``.
    """
    if event.source_type != SourceType.NHI_MANIFEST:
        raise ValueError(
            f"normalize_nhi expects source_type=NHI_MANIFEST, "
            f"got {event.source_type!r}"
        )

    payload = event.raw_payload

    # ── Extract normalized fields ──────────────────────────────────
    agent_name = _extract_nhi_agent_name(payload)
    nhi_id = _extract_nhi_id_from_manifest(payload)
    capabilities = _extract_nhi_capabilities(payload)
    workload_id = _extract_nhi_workload_id(payload)
    framework_hint = _map_runtime_class_to_framework(payload)
    mcp_fields = _extract_mcp_fields(payload)

    # If MCP fields are present and no framework was detected from
    # runtime_class, the agent is MCP-enabled — we don't set a
    # specific framework but preserve the MCP metadata for the
    # classification stage to use.
    has_mcp = bool(mcp_fields)

    # ── Log warnings for missing fields ────────────────────────────
    if agent_name is None:
        logger.warning(
            "NHI manifest event [cyan]%s[/]: missing agent_name "
            "(no manifest.name, manifest.description, or top-level name)",
            event.event_id,
        )

    if nhi_id is None:
        logger.warning(
            "NHI manifest event [cyan]%s[/]: missing nhi_id "
            "(no manifest.identifier, manifest_id, or identifier)",
            event.event_id,
        )

    if workload_id is None:
        logger.info(
            "NHI manifest event [cyan]%s[/]: no workload_id found "
            "in deployment context",
            event.event_id,
        )

    if framework_hint is None:
        logger.info(
            "NHI manifest event [cyan]%s[/]: no runtime_class mapped "
            "to a known framework",
            event.event_id,
        )

    if has_mcp:
        logger.info(
            "NHI manifest event [cyan]%s[/]: MCP fields detected "
            "(mcp_server_url=%s, tool_schemas=%d)",
            event.event_id,
            mcp_fields.get("mcp_server_url", "N/A"),
            len(mcp_fields.get("tool_schemas", [])),
        )

    # ── Preserve MCP fields in raw_payload ─────────────────────────
    # MCP fields are preserved in the raw_payload so the classification
    # stage can detect MCP-enabled agents.  They are also added to the
    # normalized payload dict for downstream access.
    enriched_payload = {**payload}
    if has_mcp:
        for key, value in mcp_fields.items():
            enriched_payload[key] = value

    # ── Construct normalized event ─────────────────────────────────
    return CanonicalEvent(
        event_id=event.event_id,
        source_type=event.source_type,
        timestamp=event.timestamp,
        raw_payload=enriched_payload,
        agent_name=agent_name,
        nhi_id=nhi_id,
        host_id=event.host_id,  # NHI manifests typically don't have host_id
        pid=event.pid,  # NHI manifests typically don't have pid
        workload_id=workload_id,
        capabilities=capabilities,
        framework_hint=framework_hint,
        data_sensitivity=event.data_sensitivity,
        confidence=0.95,  # NHI manifests have high confidence (declarative identity)
    )


# ── Capability Hint Normalizer ────────────────────────────────────

# Mapping from import patterns to AgentFramework enums.
_IMPORT_PATTERN_FRAMEWORK_MAP: dict[str, AgentFramework] = {
    "langchain": AgentFramework.LANGCHAIN,
    "langgraph": AgentFramework.LANGGRAPH,
    "crewai": AgentFramework.CREWAI,
}


def _extract_capability_agent_name(payload: dict[str, Any]) -> str | None:
    """Extract agent_name from capability hint scan metadata.

    Priority order:
      1. ``scan_metadata.agent_name`` — explicit agent name from scan
      2. ``scan_metadata.name`` — alternative name field
      3. ``agent_name`` — top-level fallback
      4. ``name`` — flat-structure last resort

    Returns ``None`` when no source yields a non-empty string.
    """
    scan_metadata = payload.get("scan_metadata", {})
    if isinstance(scan_metadata, dict):
        for key in ("agent_name", "name"):
            value = scan_metadata.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()

    # Top-level fallbacks
    for key in ("agent_name", "name"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()

    return None


def _extract_hint_capabilities(payload: dict[str, Any]) -> list[str]:
    """Extract capabilities from capability hint payload.

    Collects capabilities from multiple hint payload locations:
      1. ``tool_names`` — list of tool identifiers detected by scan
      2. ``permissions`` — granted permission identifiers
      3. ``api_endpoints`` — observed API endpoint patterns
      4. ``capabilities`` — direct list of canonical capability strings

    Items from ``tool_names`` are mapped through
    :data:`_TOOL_CALL_CAPABILITY_MAP` to canonical names (shared with
    the runtime normalizer).  Items from ``permissions`` and
    ``api_endpoints`` are preserved as-is.  Duplicates are removed
    while preserving insertion order.
    """
    capabilities: list[str] = []
    seen: set[str] = set()

    # Direct capabilities list — already canonical, add first
    direct_caps = payload.get("capabilities", [])
    if isinstance(direct_caps, list):
        for cap in direct_caps:
            if isinstance(cap, str) and cap.strip():
                canonical = cap.strip()
                if canonical not in seen:
                    capabilities.append(canonical)
                    seen.add(canonical)

    # Tool names — map through the canonical mapping
    tool_names = payload.get("tool_names", [])
    if isinstance(tool_names, list):
        for tool in tool_names:
            raw_name = str(tool) if tool is not None else ""
            if raw_name.strip():
                canonical = _TOOL_CALL_CAPABILITY_MAP.get(
                    raw_name.strip(), raw_name.strip()
                )
                if canonical not in seen:
                    capabilities.append(canonical)
                    seen.add(canonical)

    # Permissions — preserved as-is
    permissions = payload.get("permissions", [])
    if isinstance(permissions, list):
        for perm in permissions:
            if isinstance(perm, str) and perm.strip():
                p = perm.strip()
                if p not in seen:
                    capabilities.append(p)
                    seen.add(p)

    # API endpoints — preserved as-is
    api_endpoints = payload.get("api_endpoints", [])
    if isinstance(api_endpoints, list):
        for endpoint in api_endpoints:
            if isinstance(endpoint, str) and endpoint.strip():
                e = endpoint.strip()
                if e not in seen:
                    capabilities.append(e)
                    seen.add(e)

    return capabilities


def _detect_framework_from_imports(payload: dict[str, Any]) -> AgentFramework | None:
    """Detect framework from import analysis in capability hint payload.

    Looks in:
      1. ``imports`` — list of import statements detected by scan
      2. ``import_analysis`` — list of analyzed import patterns

    Scans for known patterns like ``"from langchain"``,
    ``"import langchain"``, ``"from crewai"``, etc.  Returns the
    first matching :class:`AgentFramework` or ``None``.
    """
    # Collect all import strings from both sources
    import_strings: list[str] = []

    for key in ("imports", "import_analysis"):
        items = payload.get(key, [])
        if isinstance(items, list):
            import_strings.extend(
                str(item) for item in items if item is not None
            )

    # Scan for known framework patterns
    for import_str in import_strings:
        lower = import_str.lower()
        for pattern, framework in _IMPORT_PATTERN_FRAMEWORK_MAP.items():
            if f"from {pattern}" in lower or f"import {pattern}" in lower:
                return framework

    return None


def normalize_capability(event: CanonicalEvent) -> CanonicalEvent:
    """Normalize a CAPABILITY_HINT-type CanonicalEvent.

    Extracts ``agent_name``, ``capabilities``, ``workload_id``,
    and ``framework_hint`` from the event's ``raw_payload`` and
    returns a new :class:`CanonicalEvent` with the normalized fields
    populated.

    Capability hints are **lower-confidence signals** compared to
    runtime events and NHI manifests.  They are derived from static
    analysis (repo scans, import analysis) rather than direct
    observation.  The ``confidence`` field is set to ``0.6`` to
    reflect this lower signal quality.

    Framework detection is performed by scanning import statements
    for known patterns (e.g., ``from langchain`` → LANGCHAIN).
    If a framework is detected, it is set in ``framework_hint``.

    Missing optional fields are set to ``None`` with a Rich-formatted
    warning.  Required fields (``event_id``, ``source_type``,
    ``timestamp``) are always preserved from the input event.

    The function only processes events with
    ``source_type=CAPABILITY_HINT``; passing a different source type
    raises :class:`ValueError`.

    Args:
        event: A :class:`CanonicalEvent` with
            ``source_type=CAPABILITY_HINT``.

    Returns:
        A new :class:`CanonicalEvent` with normalized fields populated
        from the raw payload.

    Raises:
        ValueError: If ``event.source_type`` is not
            ``CAPABILITY_HINT``.
    """
    if event.source_type != SourceType.CAPABILITY_HINT:
        raise ValueError(
            f"normalize_capability expects source_type=CAPABILITY_HINT, "
            f"got {event.source_type!r}"
        )

    payload = event.raw_payload

    # ── Extract normalized fields ──────────────────────────────────
    agent_name = _extract_capability_agent_name(payload)
    capabilities = _extract_hint_capabilities(payload)
    framework_hint = _detect_framework_from_imports(payload)

    # Source repo from scan context
    source_repo: str | None = None
    scan_metadata = payload.get("scan_metadata", {})
    if isinstance(scan_metadata, dict):
        repo = scan_metadata.get("source_repo")
        if isinstance(repo, str) and repo.strip():
            source_repo = repo.strip()
    if source_repo is None:
        repo = payload.get("source_repo")
        if isinstance(repo, str) and repo.strip():
            source_repo = repo.strip()

    # ── Log warnings for missing fields ────────────────────────────
    if agent_name is None:
        logger.warning(
            "Capability hint event [cyan]%s[/]: missing agent_name "
            "(no scan_metadata.agent_name or top-level name)",
            event.event_id,
        )

    if not capabilities:
        logger.info(
            "Capability hint event [cyan]%s[/]: no capabilities detected "
            "(no tool_names, permissions, api_endpoints, or capabilities)",
            event.event_id,
        )

    if framework_hint is None:
        logger.info(
            "Capability hint event [cyan]%s[/]: no framework detected "
            "from import analysis",
            event.event_id,
        )

    if source_repo is None:
        logger.info(
            "Capability hint event [cyan]%s[/]: no source_repo found "
            "in scan context",
            event.event_id,
        )

    # ── Enrich raw_payload with extracted metadata ─────────────────
    enriched_payload = {**payload}
    if source_repo is not None:
        enriched_payload["source_repo"] = source_repo

    # ── Construct normalized event ─────────────────────────────────
    # Capability hints carry lower confidence because they are
    # derived from static analysis rather than direct observation.
    return CanonicalEvent(
        event_id=event.event_id,
        source_type=event.source_type,
        timestamp=event.timestamp,
        raw_payload=enriched_payload,
        agent_name=agent_name,
        nhi_id=event.nhi_id,  # Not typically present in capability hints
        host_id=event.host_id,
        pid=event.pid,
        workload_id=event.workload_id,
        capabilities=capabilities,
        framework_hint=framework_hint,
        data_sensitivity=event.data_sensitivity,
        confidence=0.6,  # Capability hints are lower-confidence signals
    )


def normalize_runtime(event: CanonicalEvent) -> CanonicalEvent:
    """Normalize a RUNTIME-type CanonicalEvent.

    Extracts ``agent_name``, ``nhi_id``, ``host_id``, ``pid``,
    ``workload_id``, and ``capabilities`` from the event's
    ``raw_payload`` and returns a new :class:`CanonicalEvent` with
    the normalized fields populated.

    Missing optional fields are set to ``None`` with a Rich-formatted
    warning.  Required fields (``event_id``, ``source_type``,
    ``timestamp``) are always preserved from the input event.

    The function only processes events with ``source_type=RUNTIME``;
    passing a different source type raises :class:`ValueError`.

    Args:
        event: A :class:`CanonicalEvent` with ``source_type=RUNTIME``.

    Returns:
        A new :class:`CanonicalEvent` with normalized fields populated
        from the raw payload.

    Raises:
        ValueError: If ``event.source_type`` is not ``RUNTIME``.
    """
    if event.source_type != SourceType.RUNTIME:
        raise ValueError(
            f"normalize_runtime expects source_type=RUNTIME, "
            f"got {event.source_type!r}"
        )

    payload = event.raw_payload

    # ── Extract normalized fields ──────────────────────────────────
    agent_name = _extract_agent_name(payload)
    nhi_id = _extract_nhi_id(payload)
    host_id, pid = _extract_host_and_pid(payload)
    workload_id = _extract_workload_id(payload)
    capabilities = _extract_capabilities(payload)

    # ── Log warnings for missing fields ────────────────────────────
    if agent_name is None:
        logger.warning(
            "Runtime event [cyan]%s[/]: missing agent_name "
            "(no process.args or process.executable in payload)",
            event.event_id,
        )

    if nhi_id is None:
        logger.info(
            "Runtime event [cyan]%s[/]: no NHI ID found in environment",
            event.event_id,
        )

    if host_id is None:
        logger.warning(
            "Runtime event [cyan]%s[/]: missing host_id",
            event.event_id,
        )

    if pid is None:
        logger.warning(
            "Runtime event [cyan]%s[/]: missing pid",
            event.event_id,
        )

    if workload_id is None:
        logger.info(
            "Runtime event [cyan]%s[/]: no workload_id found",
            event.event_id,
        )

    # ── Construct normalized event ─────────────────────────────────
    # Payload-derived values take precedence over any pre-existing
    # normalized fields.  framework_hint and data_sensitivity are not
    # extracted from runtime events (they come from other sources or
    # the classification stage).
    return CanonicalEvent(
        event_id=event.event_id,
        source_type=event.source_type,
        timestamp=event.timestamp,
        raw_payload=payload,
        agent_name=agent_name,
        nhi_id=nhi_id,
        host_id=host_id,
        pid=pid,
        workload_id=workload_id,
        capabilities=capabilities,
        framework_hint=event.framework_hint,
        data_sensitivity=event.data_sensitivity,
        confidence=1.0,  # Runtime events have high confidence (direct observation)
    )


# ── SaaS Audit Normalizer ────────────────────────────────────────

# Mapping from OAuth scope prefixes to canonical capability names.
_OAUTH_SCOPE_CAPABILITY_MAP: dict[str, str] = {
    "read": "data_read",
    "write": "data_write",
    "delete": "data_write",
    "admin": "admin",
    "manage": "admin",
    "execute": "subprocess",
    "send": "network",
    "receive": "network",
    "upload": "data_write",
    "download": "data_read",
    "list": "data_read",
    "search": "data_read",
    "share": "data_write",
}

# Mapping from scope substrings to data sensitivity tags.
_SCOPE_SENSITIVITY_MAP: dict[str, str] = {
    "phi": "phi",
    "pii": "pii",
    "hipaa": "phi",
    "gdpr": "pii",
    "pci": "pci",
    "financial": "financial",
    "health": "phi",
    "medical": "phi",
    "ssn": "pii",
    "email": "pii",
    "phone": "pii",
    "address": "pii",
    "confidential": "confidential",
    "secret": "confidential",
    "internal": "internal",
    "sensitive": "sensitive",
    "private": "sensitive",
}


def _extract_saas_agent_name(payload: dict[str, Any]) -> str | None:
    """Extract agent_name from SaaS audit metadata.

    Priority order:
      1. ``audit_metadata.agent_name`` — explicit agent name from audit
      2. ``audit_metadata.name`` — alternative name field
      3. ``app_name`` — top-level OAuth application name
      4. ``client_name`` — OAuth client display name
      5. ``service_name`` — service account name
      6. ``name`` — flat-structure last resort

    Returns ``None`` when no source yields a non-empty string.
    """
    audit_metadata = payload.get("audit_metadata", {})
    if isinstance(audit_metadata, dict):
        for key in ("agent_name", "name"):
            value = audit_metadata.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()

    # Top-level fallbacks in priority order
    for key in ("app_name", "client_name", "service_name", "name"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()

    return None


def _extract_saas_nhi_id(payload: dict[str, Any]) -> str | None:
    """Extract NHI ID from SaaS audit OAuth client identifiers.

    Priority order:
      1. ``audit_metadata.service_account_id`` — explicit service account
      2. ``audit_metadata.client_id`` — nested OAuth client ID
      3. ``client_id`` — top-level OAuth client ID
      4. ``service_account_id`` — top-level service account
      5. ``app_id`` — application identifier fallback
      6. ``oauth_client_id`` — alternative OAuth client ID key

    Returns ``None`` when no identifier is found.
    """
    audit_metadata = payload.get("audit_metadata", {})
    if isinstance(audit_metadata, dict):
        for key in ("service_account_id", "client_id"):
            value = audit_metadata.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()

    # Top-level fallbacks
    for key in ("client_id", "service_account_id", "app_id", "oauth_client_id"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()

    return None


def _extract_saas_capabilities(payload: dict[str, Any]) -> list[str]:
    """Extract capabilities from SaaS audit scopes and permissions.

    Collects capabilities from multiple SaaS audit payload locations:
      1. ``scopes`` — list of OAuth scope strings (e.g., "read:data")
      2. ``permissions`` — list of granted permission strings
      3. ``api_endpoints`` — observed API endpoint patterns
      4. ``audit_metadata.scopes`` — nested scope list
      5. ``capabilities`` — direct list of canonical capability strings

    OAuth scope strings are parsed: the prefix before the colon (if any)
    is mapped through :data:`_OAUTH_SCOPE_CAPABILITY_MAP`.  Scope strings
    without a colon are checked for known prefixes.  Items from
    ``api_endpoints`` are preserved as-is.  Duplicates are removed while
    preserving insertion order.
    """
    capabilities: list[str] = []
    seen: set[str] = set()

    # Direct capabilities list — already canonical, add first
    direct_caps = payload.get("capabilities", [])
    if isinstance(direct_caps, list):
        for cap in direct_caps:
            if isinstance(cap, str) and cap.strip():
                canonical = cap.strip()
                if canonical not in seen:
                    capabilities.append(canonical)
                    seen.add(canonical)

    # Collect OAuth scopes from all sources
    scope_sources: list[list[str]] = []

    scopes = payload.get("scopes", [])
    if isinstance(scopes, list):
        scope_sources.append([str(s) for s in scopes if s is not None])

    permissions = payload.get("permissions", [])
    if isinstance(permissions, list):
        scope_sources.append([str(p) for p in permissions if p is not None])

    audit_metadata = payload.get("audit_metadata", {})
    if isinstance(audit_metadata, dict):
        nested_scopes = audit_metadata.get("scopes", [])
        if isinstance(nested_scopes, list):
            scope_sources.append([str(s) for s in nested_scopes if s is not None])

    # Parse and map OAuth scope strings to canonical capabilities
    for source in scope_sources:
        for scope in source:
            scope = scope.strip()
            if not scope or scope in seen:
                continue

            # Try to extract the prefix before colon (e.g., "read:data" → "read")
            prefix = scope.split(":")[0].split(".")[0].lower() if scope else ""
            mapped = _OAUTH_SCOPE_CAPABILITY_MAP.get(prefix)

            if mapped and mapped not in seen:
                capabilities.append(mapped)
                seen.add(mapped)
            elif scope not in seen:
                # Preserve unmapped scopes as-is
                capabilities.append(scope)
                seen.add(scope)

    # API endpoints — preserved as-is
    api_endpoints = payload.get("api_endpoints", [])
    if isinstance(api_endpoints, list):
        for endpoint in api_endpoints:
            if isinstance(endpoint, str) and endpoint.strip():
                e = endpoint.strip()
                if e not in seen:
                    capabilities.append(e)
                    seen.add(e)

    return capabilities


def _extract_saas_data_sensitivity(payload: dict[str, Any]) -> list[str]:
    """Extract data sensitivity tags from SaaS audit scope analysis.

    Scans OAuth scopes and permissions for known sensitivity-indicating
    substrings and maps them to canonical sensitivity tags.  Also checks
    a direct ``data_sensitivity`` field.

    Returns a deduplicated list of sensitivity tags.
    """
    sensitivity: list[str] = []
    seen: set[str] = set()

    # Direct data_sensitivity list
    direct = payload.get("data_sensitivity", [])
    if isinstance(direct, list):
        for tag in direct:
            if isinstance(tag, str) and tag.strip():
                t = tag.strip().lower()
                if t not in seen:
                    sensitivity.append(t)
                    seen.add(t)

    # Scan scopes for sensitivity indicators
    all_scope_strings: list[str] = []

    for key in ("scopes", "permissions"):
        items = payload.get(key, [])
        if isinstance(items, list):
            all_scope_strings.extend(str(s) for s in items if s is not None)

    audit_metadata = payload.get("audit_metadata", {})
    if isinstance(audit_metadata, dict):
        nested = audit_metadata.get("scopes", [])
        if isinstance(nested, list):
            all_scope_strings.extend(str(s) for s in nested if s is not None)

    for scope_str in all_scope_strings:
        lower = scope_str.lower()
        for pattern, tag in _SCOPE_SENSITIVITY_MAP.items():
            if pattern in lower and tag not in seen:
                sensitivity.append(tag)
                seen.add(tag)

    return sensitivity


def _detect_saas_integration_patterns(payload: dict[str, Any]) -> dict[str, Any]:
    """Detect SaaS integration patterns from audit payload.

    Identifies patterns that indicate how the agent interacts with
    SaaS platforms:
      - API key usage (``api_key_present``)
      - Webhook endpoints (``webhook_urls``)
      - OAuth token type (``token_type``)
      - Integration type indicators (``integration_type``)

    Returns a dict with any detected integration pattern fields.
    """
    patterns: dict[str, Any] = {}

    # Check for API key presence (don't expose the key value)
    api_key = payload.get("api_key") or payload.get("api_key_id")
    if api_key is not None:
        patterns["api_key_present"] = True

    # Check audit_metadata for API key info
    audit_metadata = payload.get("audit_metadata", {})
    if isinstance(audit_metadata, dict):
        ak = audit_metadata.get("api_key") or audit_metadata.get("api_key_id")
        if ak is not None:
            patterns["api_key_present"] = True

    # Check for webhook URLs
    webhooks = payload.get("webhook_urls", [])
    if isinstance(webhooks, list) and webhooks:
        patterns["webhook_urls"] = webhooks

    # Check for OAuth token type
    token_type = payload.get("token_type")
    if isinstance(token_type, str) and token_type.strip():
        patterns["token_type"] = token_type.strip()

    # Check for integration type
    integration_type = payload.get("integration_type")
    if isinstance(integration_type, str) and integration_type.strip():
        patterns["integration_type"] = integration_type.strip()

    return patterns


def normalize_saas(event: CanonicalEvent) -> CanonicalEvent:
    """Normalize a SAAS_AUDIT-type CanonicalEvent.

    Extracts ``agent_name``, ``nhi_id``, ``capabilities``,
    ``data_sensitivity``, and integration patterns from the event's
    ``raw_payload`` and returns a new :class:`CanonicalEvent` with
    the normalized fields populated.

    SaaS audit events carry **moderate confidence** (0.80) compared to
    runtime events (1.0) and NHI manifests (0.95).  Audit logs provide
    indirect evidence of agent activity — they record what the agent
    *accessed* rather than directly observing the agent process.

    OAuth scopes are parsed and mapped to canonical capability names.
    Scope prefixes (before the colon) are mapped through
    :data:`_OAUTH_SCOPE_CAPABILITY_MAP`.  For example, ``"read:data"``
    maps to ``"data_read"`` and ``"admin:users"`` maps to ``"admin"``.

    Data sensitivity is inferred from scope strings by scanning for
    known patterns (e.g., ``"phi"`` → ``"phi"``, ``"pii"`` → ``"pii"``).

    Integration patterns (API key usage, webhooks, token type) are
    detected and preserved in the enriched raw_payload for downstream
    risk analysis.

    Missing optional fields are set to ``None`` with a Rich-formatted
    warning.  Required fields (``event_id``, ``source_type``,
    ``timestamp``) are always preserved from the input event.

    The function only processes events with ``source_type=SAAS_AUDIT``;
    passing a different source type raises :class:`ValueError`.

    Args:
        event: A :class:`CanonicalEvent` with ``source_type=SAAS_AUDIT``.

    Returns:
        A new :class:`CanonicalEvent` with normalized fields populated
        from the raw payload.

    Raises:
        ValueError: If ``event.source_type`` is not ``SAAS_AUDIT``.
    """
    if event.source_type != SourceType.SAAS_AUDIT:
        raise ValueError(
            f"normalize_saas expects source_type=SAAS_AUDIT, "
            f"got {event.source_type!r}"
        )

    payload = event.raw_payload

    # ── Extract normalized fields ──────────────────────────────────
    agent_name = _extract_saas_agent_name(payload)
    nhi_id = _extract_saas_nhi_id(payload)
    capabilities = _extract_saas_capabilities(payload)
    data_sensitivity = _extract_saas_data_sensitivity(payload)
    integration_patterns = _detect_saas_integration_patterns(payload)

    has_patterns = bool(integration_patterns)

    # ── Log warnings for missing fields ────────────────────────────
    if agent_name is None:
        logger.warning(
            "SaaS audit event [cyan]%s[/]: missing agent_name "
            "(no audit_metadata.agent_name, app_name, or client_name)",
            event.event_id,
        )

    if nhi_id is None:
        logger.warning(
            "SaaS audit event [cyan]%s[/]: missing nhi_id "
            "(no client_id, service_account_id, or app_id)",
            event.event_id,
        )

    if not capabilities:
        logger.info(
            "SaaS audit event [cyan]%s[/]: no capabilities detected "
            "(no scopes, permissions, or api_endpoints)",
            event.event_id,
        )

    if not data_sensitivity:
        logger.info(
            "SaaS audit event [cyan]%s[/]: no data sensitivity tags "
            "inferred from scopes",
            event.event_id,
        )

    if has_patterns:
        logger.info(
            "SaaS audit event [cyan]%s[/]: integration patterns detected "
            "(%s)",
            event.event_id,
            ", ".join(f"{k}={v!r}" for k, v in integration_patterns.items()),
        )

    # ── Enrich raw_payload with integration patterns ───────────────
    enriched_payload = {**payload}
    if has_patterns:
        for key, value in integration_patterns.items():
            enriched_payload[f"saas_{key}"] = value

    # ── Construct normalized event ─────────────────────────────────
    # Merge data_sensitivity: combine event-level with scope-inferred
    merged_sensitivity = list(event.data_sensitivity)
    for tag in data_sensitivity:
        if tag not in merged_sensitivity:
            merged_sensitivity.append(tag)

    return CanonicalEvent(
        event_id=event.event_id,
        source_type=event.source_type,
        timestamp=event.timestamp,
        raw_payload=enriched_payload,
        agent_name=agent_name,
        nhi_id=nhi_id,
        host_id=event.host_id,  # SaaS audits typically don't have host_id
        pid=event.pid,  # SaaS audits typically don't have pid
        workload_id=event.workload_id,
        capabilities=capabilities,
        framework_hint=event.framework_hint,  # No framework detection from SaaS audit
        data_sensitivity=merged_sensitivity,
        confidence=0.80,  # SaaS audits are moderate confidence (indirect signal)
    )


# ── Normalize dispatch ──────────────────────────────────────────────


def normalize_event(event: CanonicalEvent) -> CanonicalEvent:
    """Dispatch a CanonicalEvent to the appropriate source-type normalizer.

    Routes events to their source-type-specific normalizer:

    - RUNTIME → :func:`normalize_runtime`
    - NHI_MANIFEST → :func:`normalize_nhi`
    - CAPABILITY_HINT → :func:`normalize_capability`
    - SAAS_AUDIT → :func:`normalize_saas`

    Args:
        event: A :class:`CanonicalEvent` to normalize.

    Returns:
        A normalized :class:`CanonicalEvent`, or the original event
        if no normalizer is available for its source type.
    """
    if event.source_type == SourceType.RUNTIME:
        return normalize_runtime(event)

    if event.source_type == SourceType.NHI_MANIFEST:
        return normalize_nhi(event)

    if event.source_type == SourceType.CAPABILITY_HINT:
        return normalize_capability(event)

    if event.source_type == SourceType.SAAS_AUDIT:
        return normalize_saas(event)

    # Unknown source type — pass through unchanged
    logger.info(
        "No normalizer for source_type [cyan]%s[/], "
        "passing event [cyan]%s[/] through unchanged",
        event.source_type.value,
        event.event_id,
    )
    return event
