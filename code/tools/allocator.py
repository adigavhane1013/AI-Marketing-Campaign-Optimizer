"""Deterministic Budget Optimization Engine for HackerRank Orchestrate December 2026."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple


def _rank_key(candidate: Dict[str, Any], objective: str) -> Tuple[float, str, str]:
    """Return a deterministic sort key (lower is better) for the given objective."""
    ad_id = str(candidate.get("ad_id", ""))
    scope_id = str(candidate.get("scope_id", ""))
    if objective == "cost_per_outcome":
        cpo = candidate.get("cost_per_outcome")
        score = float(cpo) if cpo is not None else float("inf")
        return (score, ad_id, scope_id)
    if objective == "max_confirmed_outcomes":
        op100 = candidate.get("outcomes_per_100_usd")
        score = -float(op100) if op100 is not None else float("inf")
        return (score, ad_id, scope_id)
    if objective in ("net_value", "net"):
        npd = candidate.get("net_contribution_per_dollar")
        score = -float(npd) if npd is not None else float("inf")
        return (score, ad_id, scope_id)
    raise ValueError(f"Unsupported objective: {objective}")


def allocate_budget(
    evaluated_candidates: List[Dict[str, Any]],
    budget_usd: float,
    objective: str = "cost_per_outcome",
) -> Dict[str, Any]:
    """Greedily allocate budget_usd across qualified candidates respecting scope and ad caps."""
    remaining_budget = float(budget_usd)
    qualified = [c for c in evaluated_candidates if c.get("constraint", {}).get("qualified") is True]
    rejected = [c for c in evaluated_candidates if c.get("constraint", {}).get("qualified") is not True]

    ranked = sorted(qualified, key=lambda c: _rank_key(c, objective))

    scope_spent: Dict[str, float] = {}
    allocations: List[Dict[str, Any]] = []

    for cand in ranked:
        if remaining_budget <= 1e-9:
            break
        c_info = cand["constraint"]
        scope_id = cand["scope_id"]
        ad_id = cand["ad_id"]

        # Available under scope cap
        scope_cap = c_info.get("scope_max_spend_usd")
        scope_avail = (
            float(scope_cap) - scope_spent.get(scope_id, 0.0)
            if scope_cap is not None
            else remaining_budget
        )

        # Available under ad cap
        ad_cap = c_info.get("ad_max_spend_usd")
        ad_avail = float(ad_cap) if ad_cap is not None else remaining_budget

        alloc = min(remaining_budget, scope_avail, ad_avail)
        if alloc <= 1e-9:
            continue

        alloc_rounded = round(alloc, 2)
        remaining_budget = round(remaining_budget - alloc_rounded, 2)
        scope_spent[scope_id] = scope_spent.get(scope_id, 0.0) + alloc_rounded

        allocations.append(
            {
                "ad_id": ad_id,
                "scope_id": scope_id,
                "spend_usd": alloc_rounded,
                "cost_per_outcome": cand.get("cost_per_outcome"),
                "outcomes_per_100_usd": cand.get("outcomes_per_100_usd"),
                "net_contribution_per_dollar": cand.get("net_contribution_per_dollar"),
                "evidence_ids": c_info.get("evidence_ids", []),
            }
        )

    return {
        "objective": objective,
        "budget_usd": float(budget_usd),
        "allocated_usd": round(sum(a["spend_usd"] for a in allocations), 2),
        "unallocated_usd": round(remaining_budget, 2),
        "allocations": allocations,
        "rejected": [
            {
                "ad_id": r["ad_id"],
                "scope_id": r["scope_id"],
                "reasons": r.get("constraint", {}).get("reasons", []),
                "evidence_ids": r.get("constraint", {}).get("evidence_ids", []),
            }
            for r in rejected
        ],
    }
