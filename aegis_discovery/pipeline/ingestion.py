"""Ingestion node: validate and route incoming events to normalizers.

# Traceability: AEGIS-006

Validates raw events against source-type schemas, assigns deterministic
event IDs, and routes events to the appropriate normalization handler.
Invalid events are logged and skipped so they don't crash the pipeline.
"""

from __future__ import annotations

import hashlib
import logging
from datetime import datetime
from typing import Any

from rich.logging import RichHandler

from aegis_discovery.core.schemas import (
    CanonicalEvent,
    SourceType,
)

# ── Logging ───────────────────────────────────────────────────────────

logger = logging.getLogger("aegis_discovery.pipeline.ingestion")
logger.addHandler(RichHandler(rich_tracebacks=True, markup=True))
logger.setLevel(logging.INFO)


# ── Validation helpers ─────────────────────────────────────────────────


def _validate_raw_event(raw: dict[str, Any]) -> tuple[bool, str]:
    """Validate a raw event payload for structural correctness.

    Returns a ``(is_valid, reason)`` tuple.  When ``is_valid`` is
    ``False``, ``reason`` contains a human-readable explanation.
    """
    # Must have a source_type
    source_type_str = raw.get("source_type")
    if not source_type_str:
        return False, "missing required field: source_type"

    # source_type must be a valid enum value
    try:
        SourceType(source_type_str)
    except ValueError:
        valid = ", ".join(st.value for st in SourceType)
        return False, (
            f"invalid source_type '{source_type_str}'; "
            f"expected one of: {valid}"
        )

    # Must have a timestamp
    timestamp = raw.get("timestamp")
    if timestamp is None:
        return False, "missing required field: timestamp"

    # Timestamp must be parseable
    if isinstance(timestamp, str):
        try:
            datetime.fromisoformat(timestamp)
        except (ValueError, TypeError):
            return False, f"invalid timestamp format: {timestamp!r}"

    return True, ""


def _generate_event_id(source_type: str, timestamp: str | datetime, identifier: str) -> str:
    """Generate a deterministic event_id by hashing key fields.

    The hash is computed from ``(source_type, timestamp, identifier)``
    to ensure that the same raw event always produces the same
    event_id, enabling idempotent processing.

    Args:
        source_type: The event source type string.
        timestamp: The event timestamp (ISO string or datetime).
        identifier: A source-specific unique identifier (e.g., a
            combination of host+pid, nhi_id, or audit trail ID).

    Returns:
        A deterministic event_id string like ``evt-<hex>``.
    """
    ts_str = timestamp.isoformat() if isinstance(timestamp, datetime) else str(timestamp)
    raw = f"{source_type}:{ts_str}:{identifier}"
    hex_digest = hashlib.sha256(raw.encode()).hexdigest()[:12]
    return f"evt-{hex_digest}"


def _extract_source_identifier(raw: dict[str, Any], source_type: SourceType) -> str:
    """Extract a source-specific identifier for deterministic event_id generation.

    Uses the best available unique identifier based on source type:
      - RUNTIME: host_id + pid, or process.executable
      - NHI_MANIFEST: manifest identifier
      - CAPABILITY_HINT: scan source + repo
      - SAAS_AUDIT: OAuth client_id + app_name

    Falls back to a string representation of the raw payload keys.
    """
    payload = raw.get("raw_payload", raw)

    if source_type == SourceType.RUNTIME:
        runtime = payload.get("runtime", {})
        host_id = runtime.get("host_id", "") if isinstance(runtime, dict) else ""
        pid = runtime.get("pid", "") if isinstance(runtime, dict) else ""
        if host_id and pid:
            return f"{host_id}:{pid}"
        process = payload.get("process", {})
        if isinstance(process, dict):
            exe = process.get("executable", "")
            if exe:
                return str(exe)
        return str(sorted(payload.keys()))

    if source_type == SourceType.NHI_MANIFEST:
        manifest_id = payload.get("manifest_id", payload.get("identifier", ""))
        return str(manifest_id) if manifest_id else str(sorted(payload.keys()))

    if source_type == SourceType.CAPABILITY_HINT:
        source_repo = payload.get("source_repo", "")
        return str(source_repo) if source_repo else str(sorted(payload.keys()))

    if source_type == SourceType.SAAS_AUDIT:
        client_id = payload.get("client_id", payload.get("app_name", ""))
        return str(client_id) if client_id else str(sorted(payload.keys()))

    return str(sorted(payload.keys()))


def _parse_timestamp(ts: Any) -> datetime:
    """Parse a timestamp value into a datetime object.

    Accepts ISO-format strings and datetime objects.
    """
    if isinstance(ts, datetime):
        return ts
    if isinstance(ts, str):
        return datetime.fromisoformat(ts)
    raise ValueError(f"Cannot parse timestamp: {ts!r}")


def ingest_event(raw: dict[str, Any]) -> CanonicalEvent | None:
    """Ingest a single raw event, returning a CanonicalEvent or None.

    This function performs validation, assigns a deterministic event_id,
    creates a :class:`CanonicalEvent`, and returns it.  Invalid events
    are logged and skipped (returns ``None``).

    Args:
        raw: A raw event dict with at least ``source_type`` and
            ``timestamp`` fields, plus an optional ``raw_payload``
            dict containing the source-specific data.

    Returns:
        A :class:`CanonicalEvent` on success, or ``None`` if the
        event is invalid.
    """
    # ── Validate ───────────────────────────────────────────────────
    is_valid, reason = _validate_raw_event(raw)
    if not is_valid:
        logger.warning(
            "Skipping invalid event: [bold red]%s[/]", reason
        )
        return None

    source_type = SourceType(raw["source_type"])
    timestamp = _parse_timestamp(raw["timestamp"])

    # ── Build raw_payload ──────────────────────────────────────────
    # If the raw event has an explicit raw_payload key, use it;
    # otherwise, the entire raw event (minus meta fields) is the payload.
    if "raw_payload" in raw and isinstance(raw["raw_payload"], dict):
        payload = raw["raw_payload"]
    else:
        # Strip ingestion meta fields, keep the rest as payload
        meta_keys = {"source_type", "timestamp", "event_id", "raw_payload"}
        payload = {k: v for k, v in raw.items() if k not in meta_keys}

    # ── Generate deterministic event_id ────────────────────────────
    # If the caller already provided an event_id, honor it
    existing_id = raw.get("event_id")
    if isinstance(existing_id, str) and existing_id.strip():
        event_id = existing_id.strip()
    else:
        identifier = _extract_source_identifier(raw, source_type)
        event_id = _generate_event_id(
            source_type.value, timestamp, identifier
        )

    # ── Create CanonicalEvent ──────────────────────────────────────
    try:
        event = CanonicalEvent(
            event_id=event_id,
            source_type=source_type,
            timestamp=timestamp,
            raw_payload=payload,
        )
    except Exception as exc:
        logger.error(
            "Failed to create CanonicalEvent from raw event: %s", exc
        )
        return None

    return event


def ingest(state: dict[str, Any]) -> dict[str, Any]:
    """LangGraph ingestion node: validates and routes raw events.

    Processes a list of raw event dicts from ``state["raw_events"]``,
    validates each one, creates :class:`CanonicalEvent` instances, and
    appends them to ``state["events"]``.  Invalid events are logged
    and skipped.  The function also produces Rich-formatted ingestion
    statistics.

    The node reads from:
      - ``state["raw_events"]``: list of raw event dicts (new in this node)
      - ``state["events"]``: existing CanonicalEvents (preserved)

    The node writes to:
      - ``state["events"]``: validated CanonicalEvents

    Args:
        state: LangGraph pipeline state dict.

    Returns:
        Updated pipeline state with validated events.
    """
    events: list[CanonicalEvent] = list(state.get("events", []))
    raw_events: list[dict[str, Any]] = state.get("raw_events", [])
    errors: list[str] = list(state.get("errors", []))

    accepted = 0
    skipped = 0

    for raw in raw_events:
        event = ingest_event(raw)
        if event is not None:
            events.append(event)
            accepted += 1
        else:
            skipped += 1

    # ── Log ingestion stats ────────────────────────────────────────
    logger.info(
        "Ingestion complete: [green]%d accepted[/], "
        "[bold red]%d skipped[/] out of %d raw events",
        accepted,
        skipped,
        len(raw_events),
    )

    return {
        **state,
        "events": events,
        "errors": errors,
    }
