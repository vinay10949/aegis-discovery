"""Evaluation harness using LangChain evaluation primitives.

Provides three evaluator classes for testing pipeline stages:
  - Evaluator: Abstract base class that wraps a pipeline node
  - AssertionEvaluator: For deterministic nodes (normalization, correlation,
    classification, risk detection)
  - LLMJudgeEvaluator: For generative nodes (policy recommendation)

All evaluators produce structured EvalResult objects with pass/fail status
and detailed feedback.

Populated by AEGIS-019.
"""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from aegis_discovery.core.schemas import (
    AgentRecord,
    CanonicalEvent,
    PolicyRecommendation,
    RiskFinding,
)
from aegis_discovery.core.store import AgentStore


# ── Structured Evaluation Result ────────────────────────────────────


@dataclass
class EvalResult:
    """Structured result from an evaluation run.

    Attributes:
        name: Human-readable name of the evaluation.
        passed: Whether the evaluation passed.
        details: Detailed feedback message.
        score: Numeric score (0.0-1.0 for assertion, 1-5 for LLM judge).
        node: The pipeline node that was evaluated.
        input_summary: Brief description of the test input.
        errors: List of error messages if any.
    """

    name: str
    passed: bool
    details: str
    score: float = 0.0
    node: str = ""
    input_summary: str = ""
    errors: list[str] = field(default_factory=list)


@dataclass
class EvalSuiteResult:
    """Aggregated results from a suite of evaluations.

    Attributes:
        results: List of individual EvalResult objects.
        total: Total number of evaluations.
        passed_count: Number of evaluations that passed.
        failed_count: Number of evaluations that failed.
        pass_rate: Fraction of evaluations that passed.
    """

    results: list[EvalResult] = field(default_factory=list)

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def passed_count(self) -> int:
        return sum(1 for r in self.results if r.passed)

    @property
    def failed_count(self) -> int:
        return sum(1 for r in self.results if not r.passed)

    @property
    def pass_rate(self) -> float:
        if self.total == 0:
            return 0.0
        return self.passed_count / self.total

    def add(self, result: EvalResult) -> None:
        """Add a result to the suite."""
        self.results.append(result)

    def summary(self) -> str:
        """Return a human-readable summary of the suite."""
        lines = [
            f"Eval Suite: {self.total} tests, "
            f"{self.passed_count} passed, "
            f"{self.failed_count} failed "
            f"({self.pass_rate:.0%})"
        ]
        for r in self.results:
            status = "PASS" if r.passed else "FAIL"
            lines.append(f"  [{status}] {r.name}: {r.details}")
        return "\n".join(lines)


# ── Base Evaluator ──────────────────────────────────────────────────


class Evaluator(ABC):
    """Abstract base class for pipeline node evaluators.

    Wraps a pipeline node function and provides a standard interface
    for running it against test inputs and comparing outputs against
    expected values.

    Subclasses must implement :meth:`evaluate`, which takes test input,
    runs the pipeline node, and returns an :class:`EvalResult`.
    """

    @abstractmethod
    def evaluate(
        self,
        node_name: str,
        input_data: Any,
        expected: Any,
        store: AgentStore | None = None,
    ) -> EvalResult:
        """Run the pipeline node on test input and return an EvalResult.

        Args:
            node_name: Name of the pipeline node being evaluated.
            input_data: The test input to feed to the node.
            expected: The expected output or assertion criteria.
            store: Optional AgentStore for nodes that require it.

        Returns:
            An :class:`EvalResult` with pass/fail and details.
        """


# ── Assertion Evaluator ─────────────────────────────────────────────


class AssertionEvaluator(Evaluator):
    """Evaluator for deterministic pipeline nodes.

    Uses exact-match or predicate-based assertions to verify that
    pipeline node outputs conform to expected values. Suitable for
    stages with well-defined inputs and outputs: ingestion,
    normalization, correlation, classification, and risk detection.

    Assertion types:
      - ``"exact"``: Output must equal the expected value exactly.
      - ``"contains"``: Output must contain all expected keys/values.
      - ``"schema_valid"``: Output must pass Pydantic schema validation.
      - ``"predicate"``: A callable that returns True if the output is valid.
      - ``"field_match"``: Specific fields in the output must match
        corresponding fields in the expected dict.
    """

    def evaluate(
        self,
        node_name: str,
        input_data: Any,
        expected: Any,
        store: AgentStore | None = None,
    ) -> EvalResult:
        """Evaluate a deterministic pipeline node against expected output.

        Args:
            node_name: Name of the pipeline node (e.g., "ingest", "normalize").
            input_data: The test input to feed to the node.
            expected: Dict with ``"assertion_type"`` and ``"expected_value"``
                keys, or a callable predicate.
            store: Optional AgentStore for nodes that require it.

        Returns:
            An :class:`EvalResult` with pass/fail status and details.
        """
        # Run the pipeline node
        try:
            actual = self._run_node(node_name, input_data, store)
        except Exception as exc:
            return EvalResult(
                name=f"{node_name}_evaluation",
                passed=False,
                details=f"Node raised exception: {exc}",
                node=node_name,
                input_summary=str(input_data)[:100],
                errors=[str(exc)],
            )

        # Apply assertion
        if callable(expected):
            return self._apply_predicate(node_name, actual, expected)

        if not isinstance(expected, dict):
            return EvalResult(
                name=f"{node_name}_evaluation",
                passed=False,
                details=f"Expected must be a dict or callable, got {type(expected)}",
                node=node_name,
            )

        assertion_type = expected.get("assertion_type", "field_match")
        expected_value = expected.get("expected_value", expected)

        if assertion_type == "exact":
            return self._assert_exact(node_name, actual, expected_value)
        elif assertion_type == "contains":
            return self._assert_contains(node_name, actual, expected_value)
        elif assertion_type == "schema_valid":
            return self._assert_schema_valid(node_name, actual)
        elif assertion_type == "field_match":
            return self._assert_field_match(node_name, actual, expected_value)
        else:
            return EvalResult(
                name=f"{node_name}_evaluation",
                passed=False,
                details=f"Unknown assertion type: {assertion_type}",
                node=node_name,
            )

    def _run_node(
        self, node_name: str, input_data: Any, store: AgentStore | None
    ) -> Any:
        """Execute the named pipeline node with the given input."""
        if node_name == "ingest":
            from aegis_discovery.pipeline.ingestion import ingest
            return ingest(input_data)

        elif node_name == "normalize":
            from aegis_discovery.pipeline.normalization import normalize_event
            if isinstance(input_data, CanonicalEvent):
                return normalize_event(input_data)
            return None

        elif node_name == "normalize_runtime":
            from aegis_discovery.pipeline.normalization import normalize_runtime
            if isinstance(input_data, CanonicalEvent):
                return normalize_runtime(input_data)
            return None

        elif node_name == "normalize_nhi":
            from aegis_discovery.pipeline.normalization import normalize_nhi
            if isinstance(input_data, CanonicalEvent):
                return normalize_nhi(input_data)
            return None

        elif node_name == "normalize_capability":
            from aegis_discovery.pipeline.normalization import normalize_capability
            if isinstance(input_data, CanonicalEvent):
                return normalize_capability(input_data)
            return None

        elif node_name == "normalize_saas":
            from aegis_discovery.pipeline.normalization import normalize_saas
            if isinstance(input_data, CanonicalEvent):
                return normalize_saas(input_data)
            return None

        elif node_name == "correlate":
            from aegis_discovery.pipeline.correlation import correlate
            if store is not None:
                return asyncio.run(correlate(input_data, store))
            return None

        elif node_name == "classify":
            from aegis_discovery.pipeline.classification import classify
            if store is not None:
                return asyncio.run(classify(input_data, store))
            return None

        elif node_name == "detect_risk":
            from aegis_discovery.pipeline.risk import detect_risk
            if store is not None:
                return asyncio.run(detect_risk(input_data, store))
            return None

        elif node_name == "recommend_policy":
            from aegis_discovery.pipeline.policy import recommend
            if store is not None:
                return asyncio.run(recommend(input_data, store))
            return None

        else:
            raise ValueError(f"Unknown node name: {node_name}")

    def _apply_predicate(
        self, node_name: str, actual: Any, predicate: Any
    ) -> EvalResult:
        """Apply a callable predicate to the actual output."""
        try:
            result = predicate(actual)
            passed = bool(result)
            details = "Predicate passed" if passed else "Predicate failed"
        except Exception as exc:
            passed = False
            details = f"Predicate raised exception: {exc}"

        return EvalResult(
            name=f"{node_name}_predicate",
            passed=passed,
            details=details,
            score=1.0 if passed else 0.0,
            node=node_name,
        )

    def _assert_exact(
        self, node_name: str, actual: Any, expected_value: Any
    ) -> EvalResult:
        """Assert that actual output equals expected value exactly."""
        passed = actual == expected_value
        return EvalResult(
            name=f"{node_name}_exact_match",
            passed=passed,
            details=(
                "Output matches expected value"
                if passed
                else f"Output does not match: got {actual!r}, expected {expected_value!r}"
            ),
            score=1.0 if passed else 0.0,
            node=node_name,
        )

    def _assert_contains(
        self, node_name: str, actual: Any, expected_value: Any
    ) -> EvalResult:
        """Assert that actual output contains the expected keys/values."""
        missing = []
        if isinstance(expected_value, dict) and isinstance(actual, dict):
            for key, val in expected_value.items():
                if key not in actual:
                    missing.append(f"missing key: {key}")
                elif actual[key] != val:
                    missing.append(f"key '{key}': got {actual[key]!r}, expected {val!r}")
        elif isinstance(expected_value, list) and isinstance(actual, list):
            for item in expected_value:
                if item not in actual:
                    missing.append(f"missing item: {item!r}")
        else:
            return EvalResult(
                name=f"{node_name}_contains",
                passed=False,
                details=f"Cannot check contains for types {type(actual)} vs {type(expected_value)}",
                node=node_name,
            )

        passed = len(missing) == 0
        details = "All expected items present" if passed else "; ".join(missing)
        return EvalResult(
            name=f"{node_name}_contains",
            passed=passed,
            details=details,
            score=1.0 if passed else 0.0,
            node=node_name,
        )

    def _assert_schema_valid(self, node_name: str, actual: Any) -> EvalResult:
        """Assert that the actual output passes Pydantic schema validation."""
        if isinstance(actual, (CanonicalEvent, AgentRecord, RiskFinding, PolicyRecommendation)):
            # Pydantic v2 models are always valid if they were constructed
            # successfully; check model_validate round-trip
            try:
                data = actual.model_dump()
                type(actual).model_validate(data)
                return EvalResult(
                    name=f"{node_name}_schema_valid",
                    passed=True,
                    details=f"Output passes {type(actual).__name__} schema validation",
                    score=1.0,
                    node=node_name,
                )
            except Exception as exc:
                return EvalResult(
                    name=f"{node_name}_schema_valid",
                    passed=False,
                    details=f"Schema validation failed: {exc}",
                    score=0.0,
                    node=node_name,
                )
        elif isinstance(actual, dict):
            # Check if it's a pipeline state dict with valid entries
            events = actual.get("events", [])
            agent_records = actual.get("agent_records", [])
            errors = actual.get("errors", [])
            has_content = len(events) > 0 or len(agent_records) > 0
            return EvalResult(
                name=f"{node_name}_schema_valid",
                passed=has_content or len(errors) == 0,
                details=(
                    f"State has {len(events)} events, "
                    f"{len(agent_records)} agents, "
                    f"{len(errors)} errors"
                ),
                score=1.0 if has_content else 0.0,
                node=node_name,
            )
        else:
            return EvalResult(
                name=f"{node_name}_schema_valid",
                passed=False,
                details=f"Output is not a recognized schema type: {type(actual)}",
                node=node_name,
            )

    def _assert_field_match(
        self, node_name: str, actual: Any, expected: dict[str, Any]
    ) -> EvalResult:
        """Assert that specific fields in the output match expected values."""
        if isinstance(actual, dict):
            actual_dict = actual
        elif hasattr(actual, "model_dump"):
            actual_dict = actual.model_dump()
        else:
            return EvalResult(
                name=f"{node_name}_field_match",
                passed=False,
                details=f"Cannot extract fields from {type(actual)}",
                node=node_name,
            )

        mismatches = []
        for field_path, expected_val in expected.items():
            # Support nested field access via dot notation
            parts = field_path.split(".")
            current = actual_dict
            try:
                for part in parts:
                    if isinstance(current, dict):
                        current = current[part]
                    elif isinstance(current, list) and part.isdigit():
                        current = current[int(part)]
                    elif hasattr(current, part):
                        current = getattr(current, part)
                    else:
                        raise KeyError(part)
            except (KeyError, IndexError, AttributeError):
                mismatches.append(f"{field_path}: missing")
                continue

            if current != expected_val:
                mismatches.append(
                    f"{field_path}: got {current!r}, expected {expected_val!r}"
                )

        passed = len(mismatches) == 0
        details = "All fields match" if passed else "; ".join(mismatches)
        return EvalResult(
            name=f"{node_name}_field_match",
            passed=passed,
            details=details,
            score=1.0 if passed else 0.0,
            node=node_name,
        )


# ── LLM Judge Evaluator ────────────────────────────────────────────


class LLMJudgeEvaluator(Evaluator):
    """Evaluator for generative pipeline nodes using LLM-as-judge.

    Uses an LLM to score policy recommendation quality across three
    dimensions: relevance, completeness, and actionability. Each
    dimension is scored on a 1-5 scale with justification.

    The judge LLM receives a structured prompt containing:
      - The risk finding that triggered the recommendation
      - The generated policy recommendation
      - A rubric defining scoring criteria for each dimension

    This evaluator requires LangChain's ChatModel abstraction to
    interact with the judge LLM.
    """

    # Rubric for scoring policy recommendation quality
    JUDGE_RUBRIC = """You are an expert evaluator for AI governance policy recommendations.

Given a risk finding and a policy recommendation, score the recommendation
on three dimensions using a 1-5 scale:

1. **Relevance** (1-5): Does the policy directly address the specific risk finding?
   - 1: Completely irrelevant to the risk finding
   - 2: Tangentially related but misses the core risk
   - 3: Partially addresses the risk but has gaps
   - 4: Mostly addresses the risk with minor gaps
   - 5: Directly and precisely addresses the risk

2. **Completeness** (1-5): Does the recommendation include all required elements?
   Required elements: rationale, evidence references, priority, actionable steps.
   - 1: Missing most required elements
   - 2: Has some elements but missing key ones
   - 3: Has most elements but some are shallow
   - 4: Has all elements with adequate depth
   - 5: Has all elements with thorough depth and detail

3. **Actionability** (1-5): Can an operator implement this without ambiguity?
   - 1: Too vague to implement
   - 2: Has direction but lacks specifics
   - 3: Implementable with some interpretation needed
   - 4: Clear implementation path with minor gaps
   - 5: Precise, unambiguous, ready for immediate implementation

Respond in the following JSON format only:
{
    "relevance": <1-5>,
    "relevance_justification": "<brief explanation>",
    "completeness": <1-5>,
    "completeness_justification": "<brief explanation>",
    "actionability": <1-5>,
    "actionability_justification": "<brief explanation>"
}"""

    def __init__(self, llm: Any = None) -> None:
        """Initialize the LLM judge evaluator.

        Args:
            llm: A LangChain ChatModel instance for scoring. If None,
                the evaluator will use mock scoring (for testing without
                an actual LLM).
        """
        self._llm = llm

    def evaluate(
        self,
        node_name: str,
        input_data: Any,
        expected: Any,
        store: AgentStore | None = None,
    ) -> EvalResult:
        """Evaluate a generative pipeline node using LLM-as-judge.

        Args:
            node_name: Name of the pipeline node (should be "recommend_policy").
            input_data: Tuple of (risk_finding, policy_recommendation).
            expected: Dict with min scores per dimension, e.g.,
                ``{"relevance": 3, "completeness": 3, "actionability": 3}``.
            store: Unused (kept for interface consistency).

        Returns:
            An :class:`EvalResult` with scores and justifications.
        """
        if not isinstance(input_data, tuple) or len(input_data) != 2:
            return EvalResult(
                name=f"{node_name}_llm_judge",
                passed=False,
                details="input_data must be (risk_finding, policy_recommendation) tuple",
                node=node_name,
            )

        risk_finding, policy_rec = input_data

        # Get judge scores
        scores = self._get_judge_scores(risk_finding, policy_rec)

        # Check against minimum thresholds
        min_thresholds = expected if isinstance(expected, dict) else {
            "relevance": 3, "completeness": 3, "actionability": 3
        }

        failed_dims = []
        for dim, min_score in min_thresholds.items():
            actual_score = scores.get(dim, 0)
            if actual_score < min_score:
                failed_dims.append(
                    f"{dim}: got {actual_score}, minimum {min_score}"
                )

        passed = len(failed_dims) == 0
        avg_score = sum(scores.get(d, 0) for d in ("relevance", "completeness", "actionability")) / 3.0

        details_parts = []
        for dim in ("relevance", "completeness", "actionability"):
            score = scores.get(dim, 0)
            justification = scores.get(f"{dim}_justification", "")
            details_parts.append(f"{dim}={score} ({justification})")

        return EvalResult(
            name=f"{node_name}_llm_judge",
            passed=passed,
            details="; ".join(details_parts),
            score=avg_score,
            node=node_name,
            errors=failed_dims if not passed else [],
        )

    def _get_judge_scores(
        self, risk_finding: RiskFinding, policy_rec: PolicyRecommendation
    ) -> dict[str, Any]:
        """Get scores from the LLM judge.

        If no LLM is available, uses heuristic-based mock scoring
        that provides reasonable scores based on the recommendation's
        structural completeness.
        """
        if self._llm is not None:
            return self._score_with_llm(risk_finding, policy_rec)
        return self._score_heuristic(risk_finding, policy_rec)

    def _score_with_llm(
        self, risk_finding: RiskFinding, policy_rec: PolicyRecommendation
    ) -> dict[str, Any]:
        """Score using an actual LLM via LangChain."""
        prompt = (
            f"{self.JUDGE_RUBRIC}\n\n"
            f"## Risk Finding\n"
            f"- Rule ID: {risk_finding.rule_id}\n"
            f"- Severity: {risk_finding.severity.value}\n"
            f"- Description: {risk_finding.description}\n"
            f"- Evidence: {risk_finding.evidence}\n\n"
            f"## Policy Recommendation\n"
            f"- Policy Name: {policy_rec.policy_name}\n"
            f"- Description: {policy_rec.description}\n"
            f"- Rationale: {policy_rec.rationale}\n"
            f"- Evidence Refs: {policy_rec.evidence_refs}\n"
            f"- Priority: {policy_rec.priority.value}\n"
        )

        try:
            response = self._llm.invoke(prompt)
            import json
            content = response.content if hasattr(response, "content") else str(response)
            # Try to parse JSON from the response
            start = content.find("{")
            end = content.rfind("}") + 1
            if start >= 0 and end > start:
                parsed = json.loads(content[start:end])
                return {
                    "relevance": int(parsed.get("relevance", 3)),
                    "relevance_justification": parsed.get("relevance_justification", ""),
                    "completeness": int(parsed.get("completeness", 3)),
                    "completeness_justification": parsed.get("completeness_justification", ""),
                    "actionability": int(parsed.get("actionability", 3)),
                    "actionability_justification": parsed.get("actionability_justification", ""),
                }
        except Exception:
            pass

        # Fallback to heuristic if LLM fails
        return self._score_heuristic(risk_finding, policy_rec)

    def _score_heuristic(
        self, risk_finding: RiskFinding, policy_rec: PolicyRecommendation
    ) -> dict[str, Any]:
        """Heuristic-based scoring for when no LLM is available.

        Scores are based on structural completeness of the recommendation
        and how well it maps to the risk finding's rule_id.
        """
        # Relevance: does the policy name map to the risk rule?
        rule_to_policy = {
            "phi-external-llm": "phi-handling-v3",
            "no-aegis-sdk": "audit-all-llm-calls",
            "unexpected-tool-use": "external-egress-redact",
        }
        expected_policy = rule_to_policy.get(risk_finding.rule_id, "")
        if policy_rec.policy_name == expected_policy:
            relevance = 5
            rel_just = "Policy directly maps to the triggering risk rule"
        elif risk_finding.rule_id in policy_rec.rationale.lower() or risk_finding.description.lower() in policy_rec.rationale.lower():
            relevance = 3
            rel_just = "Policy partially relates to the risk finding"
        else:
            relevance = 2
            rel_just = "Policy may not directly address the risk finding"

        # Completeness: does the recommendation have all required elements?
        has_rationale = bool(policy_rec.rationale and len(policy_rec.rationale) > 20)
        has_evidence = bool(policy_rec.evidence_refs)
        has_priority = bool(policy_rec.priority)
        has_description = bool(policy_rec.description and len(policy_rec.description) > 30)

        completeness_count = sum([has_rationale, has_evidence, has_priority, has_description])
        if completeness_count == 4:
            completeness = 5
            comp_just = "All required elements present with detail"
        elif completeness_count == 3:
            completeness = 4
            comp_just = "Most elements present, minor gaps"
        elif completeness_count == 2:
            completeness = 3
            comp_just = "Some elements missing"
        else:
            completeness = 2
            comp_just = "Multiple elements missing"

        # Actionability: can an operator implement this?
        has_specific_steps = any(
            kw in policy_rec.description.lower()
            for kw in ("require", "must", "enforce", "implement", "mandate", "restrict", "block", "alert")
        )
        if has_specific_steps and has_description:
            actionability = 4
            act_just = "Clear implementation direction with specifics"
        elif has_description:
            actionability = 3
            act_just = "Direction provided but lacks specific steps"
        else:
            actionability = 2
            act_just = "Too vague for implementation"

        return {
            "relevance": relevance,
            "relevance_justification": rel_just,
            "completeness": completeness,
            "completeness_justification": comp_just,
            "actionability": actionability,
            "actionability_justification": act_just,
        }


# ── Convenience function ────────────────────────────────────────────


def run_eval_suite(results: list[EvalResult]) -> EvalSuiteResult:
    """Aggregate a list of EvalResults into an EvalSuiteResult.

    Args:
        results: List of individual evaluation results.

    Returns:
        An :class:`EvalSuiteResult` with aggregated statistics.
    """
    suite = EvalSuiteResult()
    for r in results:
        suite.add(r)
    return suite
