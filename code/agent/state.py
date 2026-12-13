"""Typed state definition for the LangGraph marketing decision agent."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, TypedDict


class AgentState(TypedDict, total=False):
    request: Dict[str, Any]
    requirements: Dict[str, Any]
    evidence: Dict[str, Any]
    candidate_metrics: List[Dict[str, Any]]
    creative_observations: List[Dict[str, Any]]
    creative_authorizations: Dict[str, Dict[str, Any]]
    trace_nodes: List[Dict[str, Any]]
    creative_recommendations: List[Dict[str, Any]]
    comparisons: List[Dict[str, Any]]
    evaluated_candidates: List[Dict[str, Any]]
    allocations: List[Dict[str, Any]]
    unallocated_budget_usd: float
    proposed_experiments: List[Dict[str, Any]]
    evidence_refs: List[str]
    rationale: str
    output_row: Dict[str, Any]
    validation_errors: List[str]
    execution_trace: Dict[str, Any]
    token_usage: Dict[str, Any]
    use_llm: bool
    tracker: Any
