#!/usr/bin/env python3
"""End-to-end pipeline demo script.

Reads sample input events, runs the full Aegis Discovery pipeline,
and prints the results including agent records, risk findings, and
policy recommendations.

Usage:
    uv run python scripts/run_pipeline.py
    python scripts/run_pipeline.py --input samples/input/partial_events.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

# Ensure the package is importable when running from the project root
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from aegis_discovery.pipeline.graph import compile_pipeline, set_store
from aegis_discovery.core.store import AgentStore


def load_events(path: str) -> list[dict]:
    """Load events from a JSON file.

    The file can be either:
      - A dict with an "events" key containing a list
      - A bare list of event dicts
      - A single event dict (wrapped in a list)
    """
    with open(path) as f:
        data = json.load(f)

    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        if "events" in data:
            return data["events"]
        return [data]
    raise ValueError(f"Unexpected data format in {path}")


def print_separator(title: str) -> None:
    """Print a visual separator with a title."""
    print(f"\n{'=' * 70}")
    print(f"  {title}")
    print(f"{'=' * 70}\n")


def main() -> None:
    parser = argparse.
    (
        description="Run the Aegis Discovery pipeline end-to-end"
    )
    parser.add_argument(
        "--input",
        default=str(project_root / "samples" / "input" / "partial_events.json"),
        help="Path to input JSON file (default: samples/input/partial_events.json)",
    )
    parser.add_argument(
        "--format",
        choices=["rich", "json"],
        default="rich",
        help="Output format (default: rich)",
    )
    args = parser.parse_args()

    # Load sample events
    events = load_events(args.input)
    print(f"Loaded {len(events)} events from {args.input}")

    # Create a fresh store and compile the pipeline
    store = AgentStore()
    set_store(store)

    pipeline = compile_pipeline()

    # Build initial state
    initial_state = {
        "raw_events": events,
        "events": [],
        "agent_records": [],
        "risk_findings": [],
        "policy_recommendations": [],
        "errors": [],
    }

    # Run the pipeline
    print("\nRunning Aegis Discovery pipeline...")
    result = pipeline.invoke(
        initial_state,
        config={"configurable": {"thread_id": "demo-run"}},
    )

    errors = result.get("errors", [])
    if errors:
        print(f"\nPipeline completed with {len(errors)} errors:")
        for err in errors:
            print(f"  - {err}")

    # Output results
    if args.format == "json":
        output = {
            "agent_records": [
                {
                    "agent_id": a.agent_id,
                    "name": a.name,
                    "type": a.type.value if a.type else None,
                    "framework": a.framework.value if a.framework else None,
                    "capabilities": list(a.capabilities),
                    "risk_score": a.risk_score,
                    "risk_tier": a.risk_tier.value,
                    "first_seen": a.first_seen.isoformat(),
                    "last_seen": a.last_seen.isoformat(),
                    "source_types": [st.value for st in a.source_types],
                    "correlation_confidence": a.metadata.get("correlation_confidence"),
                    "risk_score_breakdown": {
                        "scope": a.metadata.get("risk_score_scope"),
                        "sensitivity": a.metadata.get("risk_score_sensitivity"),
                        "autonomy": a.metadata.get("risk_score_autonomy"),
                        "drift": a.metadata.get("risk_score_drift"),
                    },
                }
                for a in result["agent_records"]
            ],
            "risk_findings": [
                {
                    "finding_id": f.finding_id,
                    "agent_id": f.agent_id,
                    "rule_id": f.rule_id,
                    "severity": f.severity.value,
                    "description": f.description,
                    "evidence": f.evidence,
                }
                for f in result["risk_findings"]
            ],
            "policy_recommendations": [
                {
                    "policy_id": p.policy_id,
                    "policy_name": p.policy_name,
                    "description": p.description[:100] + "...",
                    "rationale": p.rationale[:150] + "...",
                    "evidence_refs": p.evidence_refs,
                    "priority": p.priority.value,
                }
                for p in result["policy_recommendations"]
            ],
            "errors": errors,
        }
        print(json.dumps(output, indent=2))
    else:
        # Rich-formatted output
        print_separator("DISCOVERED AGENTS")
        for agent in result["agent_records"]:
            tier_emoji = {"low": "🟢", "medium": "🟡", "high": "🔴"}
            tier_str = agent.risk_tier.value
            emoji = tier_emoji.get(tier_str, "⚪")

            print(f"{emoji} Agent: {agent.name} ({agent.agent_id})")
            print(f"   Type:       {agent.type.value if agent.type else 'unknown'}")
            print(f"   Framework:  {agent.framework.value if agent.framework else 'unknown'}")
            print(f"   Risk Score: {agent.risk_score}/100 ({tier_str.upper()})")
            print(f"   Confidence: {agent.metadata.get('correlation_confidence', 'N/A')}")
            print(f"   Capabilities: {', '.join(agent.capabilities)}")
            print(f"   Sources:    {', '.join(st.value for st in agent.source_types)}")
            print(f"   Score Breakdown:")
            print(f"     Scope:      {agent.metadata.get('risk_score_scope', '?')}/25")
            print(f"     Sensitivity:{agent.metadata.get('risk_score_sensitivity', '?')}/25")
            print(f"     Autonomy:   {agent.metadata.get('risk_score_autonomy', '?')}/25")
            print(f"     Drift:      {agent.metadata.get('risk_score_drift', '?')}/25")
            print()

        print_separator("RISK FINDINGS")
        for finding in result["risk_findings"]:
            sev_emoji = {"low": "🟢", "medium": "🟡", "high": "🔴", "critical": "🚨"}
            sev_str = finding.severity.value
            emoji = sev_emoji.get(sev_str, "⚪")

            print(f"{emoji} [{finding.rule_id}] {sev_str.upper()}")
            print(f"   Agent: {finding.agent_id}")
            print(f"   {finding.description}")
            if finding.evidence:
                print(f"   Evidence:")
                for key, value in finding.evidence.items():
                    if isinstance(value, list):
                        print(f"     {key}: {', '.join(str(v) for v in value)}")
                    else:
                        print(f"     {key}: {value}")
            print()

        print_separator("POLICY RECOMMENDATIONS")
        for policy in result["policy_recommendations"]:
            pri_emoji = {"low": "🟢", "medium": "🟡", "high": "🔴", "critical": "🚨"}
            pri_str = policy.priority.value
            emoji = pri_emoji.get(pri_str, "⚪")

            print(f"{emoji} {policy.policy_name} (priority={pri_str})")
            print(f"   {policy.rationale[:200]}")
            print(f"   Evidence refs: {', '.join(policy.evidence_refs)}")
            print()

        # Summary
        print_separator("SUMMARY")
        total_agents = len(result["agent_records"])
        total_findings = len(result["risk_findings"])
        total_policies = len(result["policy_recommendations"])
        high_risk = sum(1 for a in result["agent_records"] if a.risk_tier.value == "high")
        med_risk = sum(1 for a in result["agent_records"] if a.risk_tier.value == "medium")
        low_risk = sum(1 for a in result["agent_records"] if a.risk_tier.value == "low")

        print(f"Agents discovered:    {total_agents}")
        print(f"  HIGH risk:          {high_risk}")
        print(f"  MEDIUM risk:        {med_risk}")
        print(f"  LOW risk:           {low_risk}")
        print(f"Risk findings:        {total_findings}")
        print(f"Policy recommendations:{total_policies}")
        print(f"Pipeline errors:      {len(errors)}")

        # Build evidence chain for each agent
        print_separator("EVIDENCE CHAINS")
        for agent in result["agent_records"]:
            agent_findings = [f for f in result["risk_findings"] if f.agent_id == agent.agent_id]
            agent_policies = [p for p in result["policy_recommendations"] if agent.agent_id in str(p.evidence_refs)]

            print(f"Agent: {agent.name}")
            evidence_items = []
            for f in agent_findings:
                if f.rule_id == "phi-external-llm":
                    evidence_items.append("Agent accessed PHI")
                    evidence_items.append("Agent called external LLM provider")
                if f.rule_id == "no-aegis-sdk":
                    evidence_items.append("Agent does not use aegislib")
                if f.rule_id == "unexpected-tool-use":
                    undeclared = f.evidence.get("undeclared_capabilities", [])
                    if undeclared:
                        evidence_items.append(f"Agent uses undeclared tools: {', '.join(undeclared)}")

            policy_name = agent_policies[0].policy_name if agent_policies else "none"
            confidence = agent.metadata.get("correlation_confidence", 0.0)

            print(f"  Recommended Policy: {policy_name}")
            print(f"  Confidence: {confidence:.2f}")
            print(f"  Evidence:")
            for item in evidence_items:
                print(f"    - {item}")
            print()


if __name__ == "__main__":
    main()
