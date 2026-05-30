# Aegis Discovery

**Convert raw discovery signals into canonical AI Agent records, detect risk, score agents, and recommend policies — with evidence.**

Aegis receives raw signals from four sources — runtime telemetry (eBPF / network capture), cloud identity / IAM events, repository scan findings, and SaaS / audit events. These signals are incomplete and arrive in different schemas. A runtime event may only carry `host_id + pid`. A repo scan may only carry `repo + framework_hint`. This service normalizes, correlates, classifies, and evaluates all incoming signals to produce unified agent records with risk scores and policy recommendations.

---

## Quick Start (60 seconds)

```bash
git clone https://github.com/vinay10949/aegis-discovery.git
cd aegis-discovery
uv sync --extra dev
uv run uvicorn aegis_discovery.api.app:app --reload
```

Then in another terminal:

```bash
curl http://localhost:8000/health
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d @samples/input/partial_events.json
curl http://localhost:8000/agents
```

No Docker, no Postgres, no `.env` required. The default store is in-memory — everything works out of the box.

---

## Architecture

The pipeline is a linear six-node LangGraph:

```
START → ingest → normalize → correlate → classify → detect_risk → recommend_policy → END
```

**Ingestion** validates raw events and generates deterministic `event_id` values for idempotency. Four source types are supported: `Runtime`, `NHIManifest`, `CapabilityHint`, `SaaSAudit`. See `pipeline/ingestion.py`.

**Normalization** maps each source type into a single `CanonicalEvent` schema (`core/schemas.py`). Each normalizer produces a confidence score reflecting how reliable that source type is (runtime observation = 1.0, repo scan = 0.6, etc.). See `pipeline/normalization.py`.

**Correlation** joins events from different sources into unified `AgentRecord` identities using four join keys. See `pipeline/correlation.py`.

**Classification** applies deterministic fingerprint rules (no ML) to assign `AgentType` and `AgentFramework`. See `pipeline/classification.py`.

**Risk detection** applies three mandatory rules, each producing an evidence chain, then computes a four-factor composite score (0–100) mapped to LOW / MEDIUM / HIGH tiers. See `pipeline/risk.py`.

**Policy recommendation** matches risk findings against a template library, merges evidence chains, and produces confidence-scored `PolicyRecommendation` objects. See `pipeline/policy.py`.

---

## Correlation Deep-Dive

The correlation engine merges events using four join keys in priority order:

| Join Key | Weight | What it means |
|---|---|---|
| Exact NHI ID | 1.0 | Strongest identity signal — declarative identity |
| Host + PID | 0.85 | Direct runtime observation, but PID reuse possible |
| Workload ID | 0.80 | Container/pod co-location |
| Time-window proximity | 0.60 | Weakest signal — configurable ±5 min window |

When two or more keys match, confidence is boosted to 0.95. When fields conflict (e.g., different `agent_name`), a penalty of 0.1 is applied per conflict.

**Edge cases handled:**

- **Partial keys** — one event may carry only two of the four keys. The engine tries each key in order; the first match wins. (`test_correlation_edge_cases.py::TestPartialKeyJoin`)
- **Multiple agents on the same host** — host+PID matches are rejected if the NHI IDs conflict, preventing cross-agent merges. (`test_correlation_edge_cases.py::TestMultiAgentSameHost`)
- **Duplicate events** — processed event IDs are tracked; duplicates are skipped for idempotent processing. (`test_correlation_edge_cases.py::TestDuplicateEventDetection`)
- **Framework conflict** — when merging an event with a different `framework_hint`, the more specific framework wins (LangGraph > LangChain > CrewAI > DirectSDK). (`test_correlation_edge_cases.py::TestFrameworkConflictResolution`)
- **Out-of-order events** — `first_seen` and `last_seen` are updated with min/max, not assumed to arrive chronologically. (`test_correlation_edge_cases.py::TestOutOfOrderEvents`)

---

## Risk + Policy

### Three mandatory risk rules

| Rule | ID | Severity | Condition |
|---|---|---|---|
| PHI + External LLM | `phi-external-llm` | HIGH | PHI access + external LLM calls + no redaction |
| No Aegis SDK | `no-aegis-sdk` | MEDIUM | Autonomous agent + no SDK + network access |
| Unexpected Tool Use | `unexpected-tool-use` | MEDIUM/HIGH | Undeclared capabilities + escalation + recent |

Each finding includes an **evidence chain** — a list of human-readable strings explaining exactly why the rule triggered. The three evidence helpers (`_phi_evidence_chain`, `_no_sdk_evidence_chain`, `_tool_use_evidence_chain` in `risk.py`) construct these chains.

### Four-factor composite score

| Factor | What it captures | Score bands |
|---|---|---|
| Scope | Breadth of access | Internal only=5, External API=15, Internet=25 |
| Sensitivity | Data classification | Public=5, Internal=10, Confidential=20, Restricted=25 |
| Autonomy | Degree of independence | Human-approval=5, Supervised=15, Fully autonomous=25 |
| Drift | Deviation from declared | None=0, Minor=10, Significant=20, Severe=25 |

Formula: `score = scope*w₁ + sensitivity*w₂ + autonomy*w₃ + drift*w₄` (weights default to 1.0, giving max 100).

Tier mapping: 0–39 = LOW, 40–69 = MEDIUM, 70–100 = HIGH.

### Policy templates

| Risk Rule | Policy | Confidence |
|---|---|---|
| `phi-external-llm` | `phi-handling-v3` | ~0.95 |
| `no-aegis-sdk` | `audit-all-llm-calls` | ~0.85 |
| `unexpected-tool-use` | `external-egress-redact` | ~0.90 |
| Unknown rule | `review-{rule_id}` | 0.50 |

Each recommendation inherits the finding's evidence chain, prefixed with the rule ID for traceability.

---

## Sample Run

```bash
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d @samples/input/partial_events.json
```

Response:

```json
{
  "status": "accepted",
  "events_accepted": 4,
  "events_skipped": 0,
  "message": "Pipeline invoked: 4 events accepted, 0 skipped"
}
```

Then retrieve the discovered agent:

```bash
curl http://localhost:8000/agents
```

The response includes `correlation_confidence`, `risk_score`, `risk_tier`, and all metadata. Use `GET /agents/{id}/graph` for the full Agent → Identity → Tools → Data → Policy identity graph.

---

## Optional: Postgres

Set `AEGIS_STORE_BACKEND=postgres` and `AEGIS_DATABASE_URL` to persist data across restarts. Migrations are managed with Alembic:

```bash
AEGIS_STORE_BACKEND=postgres uv run alembic upgrade head
AEGIS_STORE_BACKEND=postgres uv run uvicorn aegis_discovery.api.app:app --reload
```

---

## Optional: Docker

```bash
docker compose up -d --build
curl http://localhost:8000/health
```

---

## Known Limitations

- **Time-window correlation uses `last_seen`.** A long-running agent with sporadic events outside the 5-minute window could be split into two records. A streaming buffer in front of correlation would solve this.
- **`framework_hint` conflict resolution picks the most specific** (LangGraph > LangChain > CrewAI > DirectSDK). A genuine multi-framework agent would be mislabelled.
- **Drift detection compares to the declared manifest only.** Agents without a manifest get drift score 0 by default — no baseline means no drift.
- **No ML.** All classification and pattern detection is keyword-based. Obfuscated imports or proxied endpoints will evade classification.
- **Single-process in-memory store.** No horizontal scale. Use Postgres for production.

---

## What I'd Build Next

- **ML fingerprint classifier** trained on labelled repo+runtime pairs; keyword rules become the bootstrap labels.
- **Real eBPF capture + streaming buffer** in front of correlation so the time-window join works on live data instead of batch.
- **`RiskRule` protocol** once there are >3 rules. Three functions with identical shape is fine today; a protocol pays for itself at rule #4.
- **Policy engine** — today templates, tomorrow OPA/Rego with the same evidence chain as input.
- **Multi-tenancy + auth.**
- **Re-introduce LangGraph callbacks + observability** once an LLM-based classifier actually lands — right now there are zero LLM calls in the hot path.

---

## Trade-offs I Made

- **In-memory by default vs Postgres.** Chose simplicity for the test; Postgres is one env var away. The `pipeline_runs` table is kept because it's the only durable audit trail even without observability traces.
- **Deterministic classifier vs ML.** The brief asked for rules; production would be a hybrid with the ML model as the primary and rules as the fallback/override.
- **Correlation confidence as a single 0–1 score vs per-key.** Chose a single score for simplicity; per-key breakdowns would be the next iteration if reviewers wanted to see why a specific confidence was assigned.
- **Keeping `normalization.py` as one file (1,328 LOC).** It's boring boilerplate, not bad code. Splitting it into a package adds import indirection without making the reviewer's life easier.
