"""A/B Testing Engine for HackerRank Orchestrate December 2026."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any, Dict, List, Optional

from tools.metrics import (
    combined_metrics,
    percentage_point_diff,
    relative_improvement_pct,
)


def _is_confounded(changed_element: str, held_fixed: str) -> bool:
    """Heuristic check for whether multiple elements changed or confounders are noted."""
    text = f"{changed_element} {held_fixed}".lower()
    if "confound" in text or "both " in changed_element.lower():
        return True
    return False


def analyze_ab_comparisons(
    evidence: Dict[str, Any],
    delivery_metrics_by_id: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Analyze completed A/B comparisons from evidence.ab_tests."""
    ab_rows = evidence.get("ab_tests", [])
    by_comp: Dict[str, List[Dict[str, Any]]] = {}
    for r in ab_rows:
        by_comp.setdefault(r["comparison_id"], []).append(r)

    results: List[Dict[str, Any]] = []
    for comp_id, rows in sorted(by_comp.items()):
        by_arm: Dict[str, List[Dict[str, Any]]] = {}
        for r in rows:
            by_arm.setdefault(r["arm_id"], []).append(r)

        arm_summaries: List[Dict[str, Any]] = []
        for arm_id, arm_rows in sorted(by_arm.items()):
            del_ids = [ar["delivery_id"] for ar in arm_rows]
            d_metrics = [delivery_metrics_by_id[did] for did in del_ids if did in delivery_metrics_by_id]
            agg = combined_metrics(d_metrics)
            arm_summaries.append(
                {
                    "arm_id": arm_id,
                    "delivery_ids": del_ids,
                    "changed_element": arm_rows[0].get("changed_element", ""),
                    "held_fixed": arm_rows[0].get("held_fixed", ""),
                    "metrics": agg,
                }
            )

        diff_pp: Optional[float] = None
        rel_imp_pct: Optional[float] = None
        if len(arm_summaries) >= 2:
            m0 = arm_summaries[0]["metrics"]
            m1 = arm_summaries[1]["metrics"]
            diff_pp = percentage_point_diff(m1.get("secondary_rate_pct"), m0.get("secondary_rate_pct"))
            rel_imp_pct = relative_improvement_pct(m0.get("cost_per_outcome"), m1.get("cost_per_outcome"))

        confounded = any(
            _is_confounded(a["changed_element"], a["held_fixed"]) for a in arm_summaries
        )

        results.append(
            {
                "comparison_id": comp_id,
                "arms": arm_summaries,
                "secondary_rate_diff_pp": diff_pp,
                "cost_per_outcome_rel_change_pct": rel_imp_pct,
                "effect_type": "confounded" if confounded else "isolated",
            }
        )
    return results


def propose_experiment(
    name: str,
    varied_element: str,
    held_fixed: List[str],
    arm_a_spend_usd: float,
    arm_b_spend_usd: float,
    one_time_fee_usd: float,
    remaining_budget_usd: float,
    as_of: str,
    decision_deadline: str,
    delivery_days: int,
    reporting_days: int,
    decision_rule: str,
) -> Dict[str, Any]:
    """Construct a future A/B experiment proposal with cost and deadline feasibility."""
    total_cost = round(float(arm_a_spend_usd) + float(arm_b_spend_usd) + float(one_time_fee_usd), 2)
    budget_feasible = total_cost <= float(remaining_budget_usd) + 1e-9

    as_of_dt = date.fromisoformat(as_of)
    deadline_dt = date.fromisoformat(decision_deadline)
    completion_dt = as_of_dt + timedelta(days=int(delivery_days) + int(reporting_days))
    deadline_feasible = completion_dt <= deadline_dt

    return {
        "name": name,
        "varied_element": varied_element,
        "held_fixed": held_fixed,
        "arms": [
            {"arm": "A (Control)", "spend_usd": float(arm_a_spend_usd)},
            {"arm": "B (Treatment)", "spend_usd": float(arm_b_spend_usd)},
        ],
        "one_time_fee_usd": float(one_time_fee_usd),
        "total_cost_usd": total_cost,
        "budget_feasible": budget_feasible,
        "completion_date": completion_dt.isoformat(),
        "deadline_feasible": deadline_feasible,
        "decision_rule": decision_rule,
    }
