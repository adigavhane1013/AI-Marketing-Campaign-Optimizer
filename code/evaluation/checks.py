"""Independent verification checks for generated output CSVs."""

from __future__ import annotations

import json
from typing import Any, Dict, List

from schemas import CSV_COLUMNS
from tools.evidence import retrieve_case_evidence
from tools.metrics import compute_candidate_metrics, parse_fixed_cohort_uncertainty


def evaluate_case_row(
    request: Dict[str, Any],
    output_row: Dict[str, Any],
) -> Dict[str, Any]:
    """Independently verify a single output row against the original dataset."""
    case_id = str(request.get("case_id", ""))
    reasons: List[str] = []
    warnings: List[str] = []

    # 1. Schema check
    missing_cols = [c for c in CSV_COLUMNS if c not in output_row]
    if missing_cols:
        reasons.append(f"Missing CSV columns: {missing_cols}")

    try:
        allocs = json.loads(output_row.get("allocations_json", "[]"))
        unalloc = round(float(output_row.get("unallocated_budget_usd", 0.0)), 2)
        _ = json.loads(output_row.get("decision_metrics_json", "[]"))
        _ = json.loads(output_row.get("creative_recommendations_json", "[]"))
        _ = json.loads(output_row.get("comparisons_json", "[]"))
        ev_refs = json.loads(output_row.get("evidence_refs_json", "[]"))
    except Exception as exc:
        return {"case_id": case_id, "verdict": "FAIL", "reasons": [f"Invalid JSON: {exc}"]}

    # 2. Budget reconciliation
    budget = round(float(request["budget_usd"]), 2)
    alloc_sum = round(sum(float(a.get("allocation_usd", 0.0)) for a in allocs), 2)
    if round(alloc_sum + unalloc, 2) != budget:
        reasons.append(f"Budget mismatch: {alloc_sum} + {unalloc} != {budget}")

    # 3. Independent evidence & scope/ad eligibility check
    ev = retrieve_case_evidence(request)
    scopes_by_id = {s["scope_id"]: s for s in ev.get("scopes", [])}
    ads_by_id = {a["ad_id"]: a for a in ev.get("ads", {}).get("all", [])}
    cands = compute_candidate_metrics(ev)
    cands_by_key = {(c["ad_id"], c["scope_id"]): c for c in cands}

    for a in allocs:
        ad_id = a.get("ad_variant_id")
        scope_id = (a.get("scope") or {}).get("scope_id")
        spend = float(a.get("allocation_usd", 0.0))
        scope = scopes_by_id.get(scope_id)
        ad = ads_by_id.get(ad_id)
        if not scope or scope.get("eligible") != 1:
            reasons.append(f"Ineligible or missing scope {scope_id}")
        if not ad or ad.get("ad_source") != "campaign":
            reasons.append(f"Non-campaign or missing ad {ad_id}")
        cand = cands_by_key.get((ad_id, scope_id))
        if cand and cand.get("secondary_status") == "confirmed" and cand.get("meets_limit") is False:
            reasons.append(f"Secondary constraint failed for ({ad_id}, {scope_id})")
        if cand and cand.get("secondary_status") == "pending":
            limit_pct = (
                float(request["secondary_limit_pct"])
                if request.get("secondary_limit_pct") not in (None, "")
                else None
            )
            unc = parse_fixed_cohort_uncertainty(
                str(request.get("question", "")), request.get("secondary_operator"), limit_pct
            )
            if not unc or unc.get("worst_case_meets_limit") is not True:
                reasons.append(
                    f"Pending secondary allocated without passing worst-case authorization for ({ad_id}, {scope_id})"
                )
        if scope and scope.get("max_spend_usd") is not None and spend > float(scope["max_spend_usd"]) + 1e-6:
            reasons.append(f"Scope cap exceeded for {scope_id}: {spend} > {scope['max_spend_usd']}")

    if not ev_refs:
        warnings.append("No evidence_refs cited.")
    if not str(output_row.get("rationale", "")).strip():
        warnings.append("Empty rationale.")

    if reasons:
        verdict = "FAIL"
    elif warnings:
        verdict = "PARTIAL"
    else:
        verdict = "PASS"

    return {"case_id": case_id, "verdict": verdict, "reasons": reasons + warnings}
