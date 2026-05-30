# Aegis Discovery — Refactoring Plan (Brief-Aligned)

> The brief is a take-home test scored on five rubric areas, with an explicit
> "stop building infrastructure" rule. This plan optimises for the rubric and
> for the debrief that follows submission — **not** for clean-code purity in
> the abstract.
>
> A line-by-line audit of the current code against the brief shows every
> required and bonus item is already implemented. The remaining work is to
> **remove gold-plating that distracts the reviewer** and **tighten the few
> hot-spots the rubric will look at hardest** (correlation, risk, evidence).
>
> Total estimated effort: **2–3 days**, sequenced so the repo stays green
> after each step.

---

## 1. Audit: how the current code maps to the brief

| Brief requirement | Status | Evidence |
|---|---|---|
| 4 event types ingested (Runtime, NHIManifest, CapabilityHint, SaaSAudit) | ✅ | `core/schemas.py:77‑80`, `pipeline/normalization.py:1292` dispatcher |
| Canonical schemas (Event, Agent, RiskFinding, PolicyRecommendation) | ✅ | `core/schemas.py:139‑438` |
| 4 join keys (nhi_id, host+pid, workload_id, ±5 min) | ✅ | `pipeline/correlation.py:136‑424`, `settings.time_window_seconds=300` |
| 5 correlation edge cases | ✅ | covered in `correlation.py` and `tests/test_correlation_edge_cases.py` (951 LOC) |
| Rule-based classifier (langchain / crewai / direct-LLM / MCP) | ✅ | `pipeline/classification.py:59‑173` |
| 3 required risk rules with evidence chains | ✅ | `pipeline/risk.py:189‑589` |
| 4-factor composite score → LOW/MED/HIGH tier | ✅ | `pipeline/risk.py:597‑791` |
| 3 sample policies with evidence chain output | ✅ | `pipeline/policy.py:80‑149`, evidence merger at 241‑266 |
| Sample inputs + sample end-to-end output | ✅ | `samples/input/*.json` (10 files), `samples/output/expected_output.json` |
| README sections (setup, architecture, limitations, next) | ✅ | all present |
| **Bonus** — `GET /agents`, `GET /agents/{id}` | ✅ | `api/app.py:177‑208` |
| **Bonus** — Agent → Identity → Tools → Data → Policy graph | ✅ | `GET /agents/{id}/graph` at `api/app.py:211‑270` (Mermaid) |
| **Bonus** — correlation edge-case tests | ✅ | `tests/test_correlation_edge_cases.py` |
| **Bonus** — correlation confidence | ✅ | `AgentRecord.correlation_confidence`, `CorrelationResult.compute_confidence()` |

**There is no functional gap against the brief.** Refactor goal is now
"reviewer can read the code in 30 minutes and the rubric items light up." That
means removing distractions and making the four rubric-critical modules
(`correlation`, `risk`, `policy`, `api`) read clearly.

---

## 2. Things to remove (gold-plating)

The brief says: *"If you find yourself setting up infrastructure instead of
building correlation and risk logic, stop."* These are the bits that violate
that rule today.

### 2.1 Langfuse + LangSmith observability — **remove entirely**

Why: pure LLM-tracing tooling, and the pipeline has zero LLM calls in the hot
path (deterministic classification, correlation, scoring). It's surface area
the reviewer must read past to find the actual logic.

Files touched:

| File | Change |
|---|---|
| `aegis_discovery/observability.py` | **delete** (364 LOC) |
| `aegis_discovery/api/app.py` | drop `from …observability import get_callbacks` (line 289); drop `callbacks=` arg on pipeline invoke; drop the observability block inside `health_check` (164‑169); delete `GET /observability` (614‑622); drop `langfuse_trace_id` / `langsmith_run_id` keys in `_record_pipeline_run_start`/`_end` and `list_pipeline_runs` response |
| `aegis_discovery/core/config.py` | delete `langsmith_*` and `langfuse_*` settings (88‑97); update module docstring |
| `aegis_discovery/db/models.py` | drop columns `langfuse_trace_id`, `langsmith_run_id` from `PipelineRunModel` and the `ix_pipeline_runs_langfuse_trace` index |
| `alembic/versions/003_drop_observability_trace_ids.py` | **new migration** dropping the two columns + index (don't edit 002 — migrations are immutable) |
| `aegis_discovery/pipeline/graph.py` | drop unused `callbacks` parameter from `compile_pipeline()` |
| `pyproject.toml` | remove `langsmith`, `langfuse`, `langfuse-langchain`; remove `langsmith.*` from mypy override |
| `uv.lock` | regenerate (`uv lock`) |
| `.env.example` | delete LangSmith/Langfuse blocks (lines 27‑38) |
| `docker-compose.yml` | delete `langfuse`, `langfuse-db` services, `langfuse_db_data` volume, and related env vars under the app service |
| `Dockerfile` | delete LangSmith/Langfuse `ENV` lines (87‑95) |
| `README.md` | drop the Observability TOC entry, the `/observability` curl example, langfuse rows from the services table, the "self-hosted Langfuse" paragraph |
| `tests/test_health.py` | trim any assertion on the observability key in `/health` response |

**Do NOT touch:** the string `missing_observability_signals` inside `risk.py`
and `evals/*` — that's about the *target agent* lacking Aegis SDK
integration, not pipeline tracing. Different concept; tests depend on it.

Net effect: ~400 LOC removed, 3 dependencies dropped, 1 endpoint removed,
2 unused columns dropped from the schema. Pipeline behaviour identical.

### 2.2 LLM-judge evaluation harness — **keep but stop running by default**

`evals/eval_llm_judge.py` (308 LOC) uses Claude to grade pipeline outputs.
Not in the brief, but it's useful to mention in the debrief as *evidence that
you thought about evaluation*.

- Leave the code in place.
- Add a `pytest` marker `@pytest.mark.llm_judge` to those tests.
- Default `pytest` config skips that marker; CI and reviewer's `pytest` run
  stay deterministic and offline.
- README "What I'd build next" calls it out: *"Evals harness already drafted
  in `evals/eval_llm_judge.py`; needs golden corpus + CI gating before it
  belongs in the dev loop."*

### 2.3 Postgres + Alembic — **keep, but make in-memory the default**

The brief explicitly allows Postgres, but the reviewer should be able to run
`pip install -e . && uvicorn …` and have it work without docker-compose. Today
the API tries to talk to Postgres on startup if `AEGIS_DATABASE_URL` is set in
`.env`.

- Default `AEGIS_STORE_BACKEND=memory` in `core/config.py`.
- `api/app.py:lifespan()` only initializes the engine when
  `settings.store_backend == "postgres"`.
- README "Quick start" leads with the in-memory path (one command); Postgres
  is a separate "Run with persistence" section.

---

## 3. Things to tighten (rubric-critical hot-spots)

These four modules are where the 30% + 25% + 20% rubric weights land. The
reviewer **will** read them. Each one is too long today.

### 3.1 `pipeline/correlation.py` — `correlate()` is 165 LOC

Goal: the function reads like a 6-line script that mirrors the brief's join
strategy.

Refactor to:

```python
async def correlate(state: PipelineState) -> PipelineState:
    store = _get_store()
    new_records: list[AgentRecord] = []
    for event in state["events"]:
        match = (
            await _match_by_nhi_id(event, store)
            or await _match_by_host_pid(event, store)
            or await _match_by_workload_id(event, store)
            or await _match_by_time_window(event, store)
        )
        record = _merge_into(match, event) if match else _create_record(event)
        record = _record_confidence(record, event, match is not None)
        new_records.append(await store.upsert_agent(record))
    return {**state, "agent_records": new_records}
```

Move each `_match_by_*` helper, `_merge_into`, `_create_record`,
`_record_confidence` into the same file but as short focused functions. Keep
`_nhi_ids_conflict`, `_host_pid_conflict`, `_resolve_framework_conflict`,
`_select_best_workload_candidate` exactly as they are — they're already
well-named.

Why this matters: the reviewer wants to see the four-key strategy at a glance.
A 4-line `or`-chain *is* the architecture.

### 3.2 `pipeline/risk.py` — three 100‑LOC rule functions

Goal: every rule reads as "trigger condition → evidence chain → finding."

Two small moves, no new files:

1.  Extract scoring magic numbers (`5/15/25`) into a module-level block at
    the top of `risk.py`:

    ```python
    # ── Score bands (kept inline so the file is self-contained) ──
    SCOPE_INTERNAL_ONLY, SCOPE_EXTERNAL_API, SCOPE_INTERNET = 5, 15, 25
    SENSITIVITY_PUBLIC, SENSITIVITY_INTERNAL = 5, 10
    SENSITIVITY_CONFIDENTIAL, SENSITIVITY_RESTRICTED = 20, 25
    AUTONOMY_HUMAN_APPROVAL, AUTONOMY_SUPERVISED, AUTONOMY_FULL = 5, 15, 25
    DRIFT_NONE, DRIFT_MINOR, DRIFT_SIGNIFICANT, DRIFT_SEVERE = 0, 10, 20, 25
    ```

    Use them in `_score_scope`, `_score_sensitivity`, `_score_autonomy`,
    `_score_drift`. Reviewer reads "what's the scope band?" → finds the
    answer at the top of the file, not buried in a return statement.

2.  Inside each `_check_*` function, extract the evidence-chain construction
    into a small named helper local to that section:

    ```python
    def _phi_evidence_chain(record, data_hits, llm_hits) -> list[str]: ...
    def _no_sdk_evidence_chain(record, missing_signals) -> list[str]: ...
    def _tool_use_evidence_chain(record, declared, observed) -> list[str]: ...
    ```

    Each becomes ~10 LOC; the rule function shrinks to ~40 LOC and reads as
    "guard → build evidence → return finding." This directly serves the
    "explainable findings, evidence chain" rubric line.

**Do not** introduce a `RiskRule` protocol / abstract class today. There are
three rules; the abstraction costs more than it pays for now. Mention it in
the "Next" section as the obvious extension for rule #4+.

### 3.3 `pipeline/policy.py` — `PolicyTemplate` class has no methods

It's a glorified namedtuple. Convert to `@dataclass(frozen=True, slots=True)`.
Move the three template instances into a module-level
`POLICY_TEMPLATES: dict[str, PolicyTemplate]` so `recommend()` reads as
"finding.rule_id → template lookup → evidence merge → return."

`recommend()` itself is 98 LOC and acceptable, but pull
`_build_rationale` + `_compute_policy_confidence` calls into one helper
`_apply_template(finding, template) -> PolicyRecommendation` so the main loop
is 5 lines.

### 3.4 `api/app.py` — 840 LOC, mostly fine after the gold-plating removal

After section 2.1 deletes the observability endpoint, observability calls
inside `health_check`, and the trace-ID fields in `_record_pipeline_run_*`,
the file drops to roughly **640 LOC**. That's still long but readable; the
endpoints are short.

One additional move: extract the two `_record_pipeline_run_start` (70 LOC)
and `_record_pipeline_run_end` (84 LOC) into a sibling module
`api/run_recorder.py` (~120 LOC after gold-plating removal). The two
functions are pure persistence — they don't belong next to the HTTP routes.

No other API changes. Keep the CLI mode (`main()`), CORS, lifespan as-is.

---

## 4. Sequencing

| Day | Step | What | Verifies |
|---|---|---|---|
| 1 AM | 1 | Remove observability (§2.1) | tests/test_health.py adjustment; `pytest` green |
| 1 PM | 2 | In-memory default + opt-in Postgres (§2.3) | one-command quick-start works |
| 1 PM | 3 | `eval_llm_judge` marker (§2.2) | default `pytest` skips it |
| 2 AM | 4 | `correlate()` decomposition (§3.1) | all `test_correlation*` still green |
| 2 PM | 5 | `risk.py` constants + evidence helpers (§3.2) | `test_risk.py` + `evals/test_risk.py` green |
| 3 AM | 6 | `policy.py` dataclass + template map (§3.3) | `test_policy.py` green |
| 3 AM | 7 | Pull `run_recorder.py` out of `app.py` (§3.4) | `test_health.py`, integration tests green |
| 3 PM | 8 | README rewrite (§5) | reviewer can land + run in 5 minutes |

Each step ships as its own commit. `pytest -q && ruff check && mypy aegis_discovery/core`
must pass after every commit.

---

## 5. README rewrite

The current README is large and well-structured but spends weight on
observability and Docker that won't move the rubric. Refocus it on what the
reviewer is grading on. Target ~400 lines, not the current bulk.

Proposed section order (replace top-of-file TOC):

1.  **What this is** — one paragraph: 4 sources → canonical → correlate →
    risk → policy, with the expected JSON example from the brief.
2.  **Quick start (60 seconds)** — `uv sync && uvicorn …`, then
    `curl /ingest` with one sample, then `curl /agents/{id}`. In-memory store,
    no Docker, no Postgres.
3.  **Architecture in five paragraphs** — one per pipeline stage. Mention the
    canonical schemas (link to `core/schemas.py`), the four join keys
    (link to `correlation.py`), the three rules (link to `risk.py`), the
    three policies (link to `policy.py`). This is the "Architecture
    Thinking" 30% slice; make it your own words.
4.  **Correlation deep-dive** — how partial keys, multi-agent-same-host,
    duplicates, conflicting `framework_hint`, and out-of-order events are
    each handled. One sentence per case, with a `tests/test_correlation_edge_cases.py::TestName`
    pointer so the reviewer can verify in seconds. This is the 25% slice.
5.  **Risk + policy** — how the four factors compose, where the band numbers
    live, how the evidence chain is built. This is the 20% slice.
6.  **Sample run** — paste the actual command + actual output from
    `samples/input/partial_events.json` so the reviewer doesn't have to run
    the code to see it work.
7.  **Optional: Postgres** — one sub-section, opt-in via `AEGIS_STORE_BACKEND`.
8.  **Optional: Docker** — one sub-section, two lines.
9.  **Known limitations** — short, specific:
    -   Time-window correlation uses `last_seen`; a long-running agent with
        sporadic events outside the 5-min window could be split.
    -   `framework_hint` conflict resolution picks the most specific (LangGraph
        > LangChain > CrewAI > DirectSDK); a genuine multi-framework agent
        would be mis-labelled.
    -   Drift detection compares to the declared manifest only; agents
        without a manifest get drift score 0 by default.
    -   No ML — patterns are keyword-based; obfuscated imports or proxied
        endpoints will evade classification.
    -   Single-process in-memory store; no horizontal scale.
10. **What I'd build next** (the 10% product-judgement slice — written in
    your own words):
    -   ML fingerprint classifier trained on labelled repo+runtime pairs;
        keyword rules become the bootstrap labels.
    -   Real eBPF capture + a streaming buffer in front of correlation so
        the time-window join works on live data.
    -   `RiskRule` protocol once you have >3 rules; today YAGNI.
    -   Policy engine: today templates, tomorrow OPA/Rego with the same
        evidence chain as the input.
    -   Multi-tenancy + auth.
    -   Re-introduce LangGraph callbacks + Langfuse once any LLM stage
        (e.g. an LLM-based classifier) lands.
11. **Trade-offs I made** (for the debrief):
    -   In-memory by default vs Postgres — chose simplicity for the test;
        Postgres is one env var away.
    -   Deterministic classifier vs ML — brief asked for rules; production
        would be a hybrid.
    -   Correlation confidence as a single 0‑1 score vs per-key — chose
        single score; per-key would be the next iteration if reviewers
        wanted to see why.
    -   Postgres `pipeline_runs` table kept — it's the only durable audit
        trail; useful even without observability traces.

The "Known limitations" + "What I'd build next" + "Trade-offs" sections are
the **debrief script in disguise**. Write them in plain English, in your own
words. The brief explicitly warns the debrief is as important as the code.

---

## 6. Definition of Done

For the whole refactor:

1.  `pytest -q` and `pytest evals -q -m "not llm_judge"` both green.
2.  `ruff check`, `ruff format --check` pass.
3.  `mypy aegis_discovery/core aegis_discovery/pipeline/correlation.py aegis_discovery/pipeline/risk.py aegis_discovery/pipeline/policy.py` strict — covers the rubric-critical modules.
4.  Cold-start path works: `uv sync && uvicorn aegis_discovery.api.app:app` with no `.env`, no Docker, no Postgres — `/health` returns 200, sample ingest round-trips.
5.  `samples/output/expected_output.json` regenerates byte-identical from
    `samples/input/partial_events.json` (sanity that no behaviour changed).
6.  `grep -RIn "langfuse\|langsmith\|observability" aegis_discovery/` returns
    only the unrelated `missing_observability_signals` evidence key in
    `risk.py` and `evals/`.
7.  No public route changes: `/health`, `/ingest`, `/agents`, `/agents/{id}`,
    `/agents/{id}/graph`, `/pipeline/runs` all behave as before, minus the
    trace-ID fields and `/observability`.

---

## 7. Explicitly NOT in this plan

These were in the previous refactor draft. They're real long-term improvements
but the wrong work for this submission:

-   **Splitting `normalization.py` (1,328 LOC) into a per-source-type
    package.** Why skip: reviewer reads `risk.py` and `correlation.py`, not
    the normalizers. The big file is boring boilerplate, not bad code; it
    stays one `Cmd-F` away.
-   **`RiskRule` protocol / `pipeline/risk/rules/*.py` package.** Premature
    abstraction for three rules. Promote it in "What I'd build next."
-   **`StoreBackend` Protocol class + ABC.** Duck typing works fine for two
    implementations; the rubric does not reward type-level ceremony.
-   **`SchemaModelMapper` generic** for `db/pg_store.py`. Six conversion
    functions are tedious but obvious; abstracting them makes the file
    harder to read, not easier.
-   **`ObservabilityContext` injection.** Moot once observability is
    deleted.
-   **Module-wide `core/constants.py`.** Per-domain constants near where
    they're used (top of `risk.py`) read better than a far-away constants
    module the reviewer has to chase imports into.
-   **Splitting `test_normalization.py` (1,997 LOC).** Tests work; reorganising
    them costs reviewer trust ("are these the same tests?") without rubric
    gain.

If the debrief reveals the reviewer wants any of these, ship them in a
follow-up; don't pre-pay the cost on a take-home.
