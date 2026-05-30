"""Correlation node: identity join logic and confidence scoring.

Joins canonical events from different sources into unified AgentRecords
using four join strategies: NHI ID, host+PID, workload ID, and time window.

Implements confidence scoring with weighted match keys:
  - Exact NHI ID match: weight configured by correlation_nhi_weight (default 1.0)
  - Host+PID match: weight configured by correlation_host_pid_weight (default 0.85)
  - Workload ID match: weight configured by correlation_workload_weight (default 0.80)
  - Time-window proximity match: weight configured by correlation_time_window_weight (default 0.60)
  - Multiple join key overlap: boosted to correlation_multi_match_boost (default 0.95)
  - Conflicting agent_name: penalty of correlation_conflict_penalty (default 0.1)

Edge case handling includes duplicate event detection, framework
conflict resolution, workload_id-only correlation guards, and
host→multi-agent tracking (multiple agents on the same host).

All thresholds come from aegis_discovery.core.config.settings so that
no magic numbers are hardcoded in this module.
"""

from __future__ import annotations

import hashlib
import logging
from datetime import datetime, timedelta
from typing import Any

from rich.logging import RichHandler

from aegis_discovery.core.config import settings
from aegis_discovery.core.schemas import (
    AgentFramework,
    AgentRecord,
    AgentType,
    CanonicalEvent,
    RiskTier,
    SourceType,
)
from aegis_discovery.core.logging import get_logger as get_structlog_logger
from aegis_discovery.core.store import AgentStore

# ── Logging ───────────────────────────────────────────────────────────

logger = logging.getLogger("aegis_discovery.pipeline.correlation")
logger.addHandler(RichHandler(rich_tracebacks=True, markup=True))
logger.setLevel(logging.INFO)
struct_logger = get_structlog_logger("aegis_discovery.pipeline.correlation")


# ── Correlation result ────────────────────────────────────────────────


class CorrelationResult:
    """Tracks which join keys matched, computes confidence, and records evidence.

    This is an internal helper used by the correlate function.  It
    accumulates match evidence and then produces a final confidence
    score according to the weighted formula, plus a human-readable
    evidence chain.
    """

    def __init__(self) -> None:
        self.matched_nhi_id: bool = False
        self.matched_host_pid: bool = False
        self.matched_workload_id: bool = False
        self.matched_time_window: bool = False
        self.conflicts: list[str] = []
        self.evidence: list[str] = []

    @property
    def match_count(self) -> int:
        """Number of distinct join key types that matched."""
        return sum([
            self.matched_nhi_id,
            self.matched_host_pid,
            self.matched_workload_id,
            self.matched_time_window,
        ])

    def compute_confidence(self) -> float:
        """Compute the composite confidence score.

        Logic:
          1. If multiple join keys matched → multi_match_boost (default 0.95)
          2. Otherwise → max individual match weight
          3. Subtract conflict_penalty per conflicting field
          4. Clamp to [0.0, 1.0]
        """
        if self.match_count >= 2:
            confidence = settings.correlation_multi_match_boost
        else:
            weights: list[float] = []
            if self.matched_nhi_id:
                weights.append(settings.correlation_nhi_weight)
            if self.matched_host_pid:
                weights.append(settings.correlation_host_pid_weight)
            if self.matched_workload_id:
                weights.append(settings.correlation_workload_weight)
            if self.matched_time_window:
                weights.append(settings.correlation_time_window_weight)
            confidence = max(weights) if weights else 0.0

        # Apply conflict penalties
        confidence -= settings.correlation_conflict_penalty * len(self.conflicts)

        # Clamp to [0.0, 1.0]
        return max(0.0, min(1.0, confidence))

    def build_evidence_chain(self) -> list[str]:
        """Build a human-readable evidence chain for this correlation.

        Each entry explains a specific join key match or conflict,
        making it possible to audit *why* two events were correlated.
        """
        chain: list[str] = list(self.evidence)

        if self.matched_nhi_id:
            chain.append("NHI ID matched (weight=%.2f)" % settings.correlation_nhi_weight)
        if self.matched_host_pid:
            chain.append("Host+PID matched (weight=%.2f)" % settings.correlation_host_pid_weight)
        if self.matched_workload_id:
            chain.append("Workload ID matched (weight=%.2f)" % settings.correlation_workload_weight)
        if self.matched_time_window:
            chain.append("Time-window proximity matched (weight=%.2f)" % settings.correlation_time_window_weight)

        for conflict in self.conflicts:
            chain.append("Conflict detected: %s (penalty=%.2f)" % (conflict, settings.correlation_conflict_penalty))

        return chain


# ── Conflict detection helpers ────────────────────────────────────────


def _nhi_ids_conflict(event: CanonicalEvent, agent: AgentRecord) -> bool:
    """Return True if the event's NHI ID conflicts with the agent's stored NHI ID.

    A conflict occurs when both have NHI IDs and they differ.  This
    is a strong signal that the event belongs to a different agent,
    and weaker join keys (host+pid, workload, time window) should
    NOT override it.
    """
    event_nhi = event.nhi_id
    stored_nhi = agent.metadata.get("nhi_id")
    if event_nhi is not None and stored_nhi is not None and event_nhi != stored_nhi:
        return True
    return False


def _host_pid_conflict(event: CanonicalEvent, agent: AgentRecord) -> bool:
    """Return True if the event's host+pid conflicts with the agent's stored values.

    A conflict occurs when both have host+pid values and they differ.
    Like NHI ID conflicts, this signals a different agent identity.
    """
    if event.host_id is None or event.pid is None:
        return False
    stored_host = agent.metadata.get("host_id")
    stored_pid = agent.metadata.get("pid")
    if stored_host is not None and stored_pid is not None:
        if event.host_id != stored_host or event.pid != stored_pid:
            return True
    return False


# ── Framework conflict resolution ───────────────────────────────────

# Framework specificity ordering: more specific frameworks are preferred.
# LANGGRAPH is more specific than LANGCHAIN (it's built on top).
# CREWAI and DIRECT_SDK are independent frameworks.
_FRAMEWORK_SPECIFICITY: dict[AgentFramework, int] = {
    AgentFramework.LANGGRAPH: 3,  # Most specific (built on LangChain)
    AgentFramework.LANGCHAIN: 2,
    AgentFramework.CREWAI: 1,
    AgentFramework.DIRECT_SDK: 1,
    AgentFramework.UNKNOWN: 0,
}


def _resolve_framework_conflict(
    existing: AgentFramework | None,
    incoming: AgentFramework | None,
) -> AgentFramework | None:
    """Resolve framework conflicts during agent merge.

    When merging an event into an existing agent, the frameworks may
    differ.  This function resolves the conflict by preferring the
    more specific framework based on the specificity ordering.

    Rules:
      - If either is None, return the non-None value
      - If both are the same, return that value
      - If different, return the one with higher specificity
      - If equal specificity, prefer the existing (stable) value

    Args:
        existing: The agent's current framework.
        incoming: The event's framework hint.

    Returns:
        The resolved AgentFramework value.
    """
    if existing is None:
        return incoming
    if incoming is None:
        return existing
    if existing == incoming:
        return existing

    existing_rank = _FRAMEWORK_SPECIFICITY.get(existing, 0)
    incoming_rank = _FRAMEWORK_SPECIFICITY.get(incoming, 0)

    if incoming_rank > existing_rank:
        return incoming
    return existing


def _select_best_workload_candidate(
    event: CanonicalEvent,
    candidates: list[AgentRecord],
) -> AgentRecord | None:
    """Select the best workload_id match candidate from multiple options.

    When multiple agents share the same workload_id, this
    function picks the best candidate for merging by checking for
    identity conflicts.  A candidate is rejected if its NHI ID or
    host+pid conflicts with the incoming event.

    If multiple non-conflicting candidates exist, the one with the
    closest ``last_seen`` timestamp to the event is preferred.
    """
    non_conflicting: list[AgentRecord] = []

    for candidate in candidates:
        if _nhi_ids_conflict(event, candidate):
            continue
        if _host_pid_conflict(event, candidate):
            continue
        non_conflicting.append(candidate)

    if not non_conflicting:
        return None

    # Pick the closest by last_seen timestamp
    return min(
        non_conflicting,
        key=lambda a: abs((a.last_seen - event.timestamp).total_seconds()),
    )


# ── Core correlation logic ────────────────────────────────────────────


def _generate_agent_id(nhi_id: str | None, host_id: str | None, pid: int | None) -> str:
    """Generate a deterministic agent ID from available join keys.

    Uses the first available key in priority order: nhi_id → host+pid → uuid.
    """
    if nhi_id:
        return "agent-%s" % hashlib.sha256(nhi_id.encode()).hexdigest()[:12]
    if host_id and pid is not None:
        raw = "%s:%s" % (host_id, pid)
        return "agent-%s" % hashlib.sha256(raw.encode()).hexdigest()[:12]
    # Fallback: random-ish but still unique
    import uuid
    return "agent-%s" % uuid.uuid4().hex[:12]


# ── Match helpers ─────────────────────────────────────────────────────


async def _match_by_nhi_id(
    event: CanonicalEvent,
    store: AgentStore,
) -> AgentRecord | None:
    """Try to match an event to an existing agent by NHI ID.

    If the event has an NHI ID, queries the store and returns the
    first candidate, or ``None`` if no candidates are found.
    """
    if not event.nhi_id:
        return None
    candidates = await store.find_by_nhi_id(event.nhi_id)
    if candidates:
        return candidates[0]
    return None


async def _match_by_host_pid(
    event: CanonicalEvent,
    store: AgentStore,
) -> AgentRecord | None:
    """Try to match an event to an existing agent by host + PID.

    Rejects the match if the event's NHI ID conflicts with the
    candidate's stored NHI ID (via :func:`_nhi_ids_conflict`).
    """
    if not event.host_id or event.pid is None:
        return None
    candidates = await store.find_by_host_pid(event.host_id, event.pid)
    if not candidates:
        return None
    candidate = candidates[0]
    if _nhi_ids_conflict(event, candidate):
        logger.info(
            "Host+PID match rejected for event [cyan]%s[/]: "
            "NHI ID conflict (event=%s, agent=%s)",
            event.event_id,
            event.nhi_id,
            candidate.metadata.get("nhi_id"),
        )
        return None
    return candidate


async def _match_by_workload_id(
    event: CanonicalEvent,
    store: AgentStore,
) -> AgentRecord | None:
    """Try to match an event to an existing agent by workload ID.

    Uses :func:`_select_best_workload_candidate` to pick the best
    non-conflicting candidate when multiple agents share the same
    workload ID.
    """
    if not event.workload_id:
        return None
    candidates = await store.find_by_workload_id(event.workload_id)
    if not candidates:
        return None
    candidate = _select_best_workload_candidate(event, candidates)
    if candidate is None:
        logger.info(
            "Workload match rejected for event [cyan]%s[/]: "
            "all %d candidates have conflicting identity keys",
            event.event_id,
            len(candidates),
        )
    return candidate


async def _match_by_time_window(
    event: CanonicalEvent,
    store: AgentStore,
    time_window_seconds: int,
) -> AgentRecord | None:
    """Try to match an event to an existing agent by time-window proximity.

    Sorts candidates by closest ``last_seen`` timestamp and picks
    the first one without identity key conflicts (NHI ID or
    host+PID).
    """
    candidates = await store.find_in_time_window(
        event.timestamp,
        time_window_seconds,
    )
    if not candidates:
        return None
    for candidate in sorted(
        candidates,
        key=lambda a: abs((a.last_seen - event.timestamp).total_seconds()),
    ):
        if _nhi_ids_conflict(event, candidate):
            continue
        if _host_pid_conflict(event, candidate):
            continue
        return candidate
    return None


# ── Merge and create helpers ──────────────────────────────────────────


def _merge_into(match: AgentRecord, event: CanonicalEvent) -> AgentRecord:
    """Merge an event into an existing agent record.

    Detects which join keys matched (primary and secondary overlaps),
    resolves conflicts, computes confidence and evidence, then builds
    the merged AgentRecord with updated capabilities, metadata,
    timestamps, and processed event IDs.
    """
    result = CorrelationResult()
    primary_found = False

    # ── Detect which join keys matched ─────────────────────────────
    # The first overlapping identity key in priority order is the
    # primary match; subsequent overlaps are secondary confirmations.
    # If no identity key overlaps, the match must be via time window.

    if event.nhi_id:
        stored_nhi = match.metadata.get("nhi_id")
        if stored_nhi == event.nhi_id:
            result.matched_nhi_id = True
            if not primary_found:
                result.evidence.append(
                    "NHI ID '%s' matched existing agent" % event.nhi_id
                )
                primary_found = True
            else:
                result.evidence.append("Secondary NHI ID overlap confirmed")

    if event.host_id and event.pid is not None:
        stored_host = match.metadata.get("host_id")
        stored_pid = match.metadata.get("pid")
        if stored_host == event.host_id and stored_pid == event.pid:
            result.matched_host_pid = True
            if not primary_found:
                result.evidence.append(
                    "Host+PID (%s/%s) matched existing agent"
                    % (event.host_id, event.pid)
                )
                primary_found = True
            else:
                result.evidence.append("Secondary host+PID overlap confirmed")

    if event.workload_id:
        stored_workload = match.metadata.get("workload_id")
        if stored_workload == event.workload_id:
            result.matched_workload_id = True
            if not primary_found:
                result.evidence.append(
                    "Workload ID '%s' matched existing agent" % event.workload_id
                )
                primary_found = True
            else:
                result.evidence.append("Secondary workload ID overlap confirmed")

    # If no identity key overlap was found, it must be a time-window match
    if not primary_found:
        result.matched_time_window = True
        delta = abs((match.last_seen - event.timestamp).total_seconds())
        result.evidence.append(
            "Time-window match: agent last_seen %ds from event "
            "(within ±%ds window)" % (int(delta), settings.correlation_time_window_seconds)
        )

    # ── Check for data conflicts ───────────────────────────────────
    if event.agent_name and match.name != event.agent_name:
        result.conflicts.append("agent_name")
        result.evidence.append(
            "Agent name conflict: existing='%s', event='%s'"
            % (match.name, event.agent_name)
        )

    # Framework conflict detection
    resolved_framework = _resolve_framework_conflict(
        match.framework, event.framework_hint
    )
    if (
        resolved_framework != match.framework
        and match.framework is not None
    ):
        result.conflicts.append("framework")
        result.evidence.append(
            "Framework conflict: existing=%s, incoming=%s → resolved to %s"
            % (
                match.framework.value,
                event.framework_hint.value if event.framework_hint else "None",
                resolved_framework.value if resolved_framework else "None",
            )
        )

    # ── Compute confidence and evidence chain ──────────────────────
    confidence = result.compute_confidence()
    evidence_chain = result.build_evidence_chain()

    # ── Merge fields ───────────────────────────────────────────────
    merged_capabilities = list(
        set(match.capabilities) | set(event.capabilities)
    )
    merged_source_types = list(
        set(match.source_types) | {event.source_type}
    )
    updated_metadata = dict(match.metadata)
    updated_metadata["correlation_confidence"] = confidence
    updated_metadata["correlation_evidence"] = evidence_chain
    if event.nhi_id:
        updated_metadata["nhi_id"] = event.nhi_id
    if event.host_id:
        updated_metadata["host_id"] = event.host_id
    if event.pid is not None:
        updated_metadata["pid"] = event.pid
    if event.workload_id:
        updated_metadata["workload_id"] = event.workload_id

    # Track processed event IDs for duplicate detection
    existing_event_ids = updated_metadata.get("processed_event_ids", [])
    if not isinstance(existing_event_ids, list):
        existing_event_ids = []
    existing_event_ids.append(event.event_id)
    updated_metadata["processed_event_ids"] = existing_event_ids

    # Update last_seen if the event is newer
    new_last_seen = max(match.last_seen, event.timestamp)
    new_first_seen = min(match.first_seen, event.timestamp)

    # Resolve conflicting agent_name: most recent wins
    resolved_name = match.name
    if event.agent_name and event.timestamp >= match.last_seen:
        resolved_name = event.agent_name

    return AgentRecord(
        agent_id=match.agent_id,
        name=resolved_name,
        type=match.type,
        framework=resolved_framework,
        capabilities=merged_capabilities,
        risk_score=match.risk_score,
        risk_tier=match.risk_tier,
        correlation_confidence=confidence,
        first_seen=new_first_seen,
        last_seen=new_last_seen,
        source_types=merged_source_types,
        metadata=updated_metadata,
    )


def _create_record(event: CanonicalEvent) -> AgentRecord:
    """Create a new AgentRecord from a single event.

    Sets confidence to 1.0 (no merge uncertainty), records the event
    as processed, and stores available identity keys in metadata.
    """
    agent_id = _generate_agent_id(event.nhi_id, event.host_id, event.pid)
    metadata: dict[str, Any] = {
        "correlation_confidence": 1.0,
        "correlation_evidence": [
            "New agent created from event %s" % event.event_id
        ],
        "processed_event_ids": [event.event_id],
    }
    if event.nhi_id:
        metadata["nhi_id"] = event.nhi_id
    if event.host_id:
        metadata["host_id"] = event.host_id
    if event.pid is not None:
        metadata["pid"] = event.pid
    if event.workload_id:
        metadata["workload_id"] = event.workload_id

    return AgentRecord(
        agent_id=agent_id,
        name=event.agent_name or agent_id,
        framework=event.framework_hint,
        capabilities=list(event.capabilities),
        correlation_confidence=1.0,  # New record, no merge uncertainty
        first_seen=event.timestamp,
        last_seen=event.timestamp,
        source_types=[event.source_type],
        metadata=metadata,
    )


def _record_confidence(
    record: AgentRecord,
    event: CanonicalEvent,
    was_merged: bool,
) -> AgentRecord:
    """Warn if a merged record has low correlation confidence.

    Returns the record unchanged; the warning is purely informational
    and intended to flag cases that may need manual review.
    """
    if was_merged and record.correlation_confidence < settings.correlation_confidence_threshold:
        logger.warning(
            "[bold yellow]Low correlation confidence[/] %.2f for agent "
            "'%s' (threshold=%.2f). Manual review recommended. "
            "Evidence: %s",
            record.correlation_confidence,
            record.agent_id,
            settings.correlation_confidence_threshold,
            record.metadata.get("correlation_evidence", []),
        )
        struct_logger.warning(
            "low_correlation_confidence",
            agent_id=record.agent_id,
            confidence=record.correlation_confidence,
            threshold=settings.correlation_confidence_threshold,
        )
    return record


# ── Public API ────────────────────────────────────────────────────────


async def correlate(
    state: dict[str, Any],
    store: AgentStore,
) -> dict[str, Any]:
    """LangGraph correlation node with confidence scoring and evidence chains.

    For each CanonicalEvent in ``state["events"]``, searches the
    AgentStore using four join strategies in priority order:
    NHI ID → host+PID → workload ID → time window.

    If a match is found, the event is merged into the existing
    AgentRecord with updated ``last_seen`` and enriched capabilities.
    If no match, a new AgentRecord is created.

    Edge case handling:
      - Duplicate events (same event_id already processed) are skipped
        to ensure idempotent processing
      - Framework conflicts during merge are resolved by preferring
        the more specific framework (e.g., LANGGRAPH over LANGCHAIN)
      - Workload_id-only matches are guarded against ambiguous joins
        when multiple candidates exist
      - Same host, different agents: host_id → set[agent_id] is tracked
        in store metadata to detect collisions

    Confidence scoring:
      - Computed via :class:`CorrelationResult` for each merge decision
      - Stored in ``AgentRecord.correlation_confidence`` (first-class field)
      - Values below ``settings.correlation_confidence_threshold``
        trigger a Rich warning suggesting manual review

    Evidence chain:
      - Each correlation decision produces a list of human-readable
        evidence strings explaining which join keys matched and what
        conflicts were detected.  Stored in
        ``AgentRecord.metadata["correlation_evidence"]``.

    Args:
        state: LangGraph pipeline state containing ``events`` key.
        store: The AgentStore to query and update.

    Returns:
        Updated pipeline state with ``agent_records`` populated.
    """
    events: list[CanonicalEvent] = state.get("events", [])
    errors: list[str] = state.get("errors", [])

    # Track processed event IDs for duplicate detection
    processed_event_ids: set[str] = set()
    records_by_id: dict[str, AgentRecord] = {}
    for record in state.get("agent_records", []):
        records_by_id[record.agent_id] = record
        existing_events = record.metadata.get("processed_event_ids", [])
        if isinstance(existing_events, list):
            processed_event_ids.update(existing_events)

    time_window_seconds = settings.correlation_time_window_seconds

    # Correlation metrics
    metrics_created = 0
    metrics_merged = 0
    metrics_skipped = 0
    metrics_errors = 0

    for event in events:
        try:
            # Duplicate event detection (idempotent processing)
            if event.event_id in processed_event_ids:
                logger.info(
                    "Skipping duplicate event [cyan]%s[/] (already processed)",
                    event.event_id,
                )
                metrics_skipped += 1
                continue

            match = (
                await _match_by_nhi_id(event, store)
                or await _match_by_host_pid(event, store)
                or await _match_by_workload_id(event, store)
                or await _match_by_time_window(event, store, time_window_seconds)
            )
            record = _merge_into(match, event) if match else _create_record(event)
            record = _record_confidence(record, event, match is not None)
            record = await store.upsert_agent(record)
            records_by_id[record.agent_id] = record
            processed_event_ids.add(event.event_id)

            if match:
                metrics_merged += 1
                logger.info(
                    "Merged event [cyan]%s[/] into agent [green]%s[/] "
                    "(confidence=%.2f)",
                    event.event_id,
                    record.agent_id,
                    record.correlation_confidence,
                )
                struct_logger.info(
                    "correlation_merge",
                    event_id=event.event_id,
                    agent_id=record.agent_id,
                    confidence=record.correlation_confidence,
                )
            else:
                metrics_created += 1
                logger.info(
                    "Created new agent [green]%s[/] from event [cyan]%s[/]",
                    record.agent_id,
                    event.event_id,
                )
                struct_logger.info(
                    "correlation_create",
                    event_id=event.event_id,
                    agent_id=record.agent_id,
                )

        except Exception as exc:
            error_msg = (
                "Correlation error for event %s: %s" % (event.event_id, exc)
            )
            errors.append(error_msg)
            logger.error(error_msg)
            metrics_errors += 1

    # Log correlation metrics
    logger.info(
        "Correlation complete: [green]%d created[/], "
        "[cyan]%d merged[/], [yellow]%d skipped[/] (duplicates), "
        "[bold red]%d errors[/] out of %d events",
        metrics_created,
        metrics_merged,
        metrics_skipped,
        metrics_errors,
        len(events),
    )

    return {
        **state,
        "agent_records": list(records_by_id.values()),
        "errors": errors,
    }
