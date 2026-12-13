"""Prompt templates for optional LLM-assisted request understanding and rationale synthesis."""

UNDERSTAND_REQUEST_PROMPT = """Extract structured requirements from this marketing request.
Return ONLY valid JSON with boolean/list keys:
- needs_creative_analysis (bool)
- needs_ab_comparison (bool)
- needs_experiment_proposal (bool)
- subquestions (list of strings)

Question: {question}
"""

RATIONALE_PROMPT = """Write a concise, evidence-backed marketing decision rationale (2-4 sentences).
Use ONLY the provided deterministic facts and evidence IDs. Do not invent numbers or citations.

Question: {question}
Allocations: {allocations}
Unallocated budget: ${unallocated_budget_usd}
Comparisons: {comparisons}
Evidence IDs: {evidence_refs}
Deterministic gate notes (preserve these facts exactly): {gate_notes}
"""
