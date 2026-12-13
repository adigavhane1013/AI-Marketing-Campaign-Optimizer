"""Deterministic Constraint Engine for HackerRank Orchestrate December 2026."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from tools.metrics import parse_fixed_cohort_uncertainty


def evaluate_candidate_constraints(
    candidate: Dict[str, Any],
    scope: Optional[Dict[str, Any]],
    ad: Optional[Dict[str, Any]],
    ad_limit: Optional[Dict[str, Any]],
    as_of: str,
    uncertainty: Optional[Dict[str, Any]] = None,
    creative_authorization: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Evaluate all eligibility, ownership, metric, and cap constraints for a candidate."""
    reasons: List[str] = []
    evidence_ids: List[str] = []

    ad_id = candidate.get("ad_id")
    scope_id = candidate.get("scope_id")
    if scope_id:
        evidence_ids.append(scope_id)
    if ad_id:
        evidence_ids.append(ad_id)

    # 1. Scope eligibility (missing eligibility is NOT approved)
    if not scope or scope.get("eligible") != 1:
        reasons.append(f"Scope {scope_id} is ineligible or missing eligibility (eligible={scope.get('eligible') if scope else None}).")

    # 2. Campaign ad ownership vs peer ad
    if not ad or ad.get("ad_source") != "campaign":
        reasons.append(f"Ad {ad_id} is not a campaign-owned ad (ad_source={ad.get('ad_source') if ad else None}).")

    # 3. Primary & secondary metric availability
    if candidate.get("primary_status") != "confirmed":
        reasons.append(f"Primary outcome metric is {candidate.get('primary_status')}.")
        evidence_ids.extend(candidate.get("outcome_report_ids", []))

    sec_status = candidate.get("secondary_status")
    uncertainty_authorized = bool(
        uncertainty
        and uncertainty.get("worst_case_meets_limit") is True
        and uncertainty.get("operator") == "<="
    )
    if sec_status != "confirmed":
        if uncertainty_authorized:
            evidence_ids.extend(candidate.get("secondary_report_ids", []))
        elif uncertainty and sec_status == "pending":
            reasons.append(
                f"Secondary metric is pending and worst-case rate "
                f"{uncertainty.get('worst_case_rate_pct')}% exceeds limit "
                f"{uncertainty.get('limit_pct')}% (best {uncertainty.get('best_case_rate_pct')}%)."
            )
            evidence_ids.extend(candidate.get("secondary_report_ids", []))
        else:
            reasons.append(f"Secondary metric is {sec_status}.")
            evidence_ids.extend(candidate.get("secondary_report_ids", []))

    # 4b. Creative address authorization (visible-address production rule)
    if creative_authorization and creative_authorization.get("triggered"):
        if not creative_authorization.get("authorized", False):
            reasons.append(
                "Creative address authorization failed: "
                f"{creative_authorization.get('mode')} "
                f"(address={creative_authorization.get('address_text')!r}, "
                f"scope_region={creative_authorization.get('scope_region')!r})."
            )
            evidence_ids.extend(creative_authorization.get("evidence_ids", []))

    # 4. Secondary metric threshold compliance
    meets_limit = candidate.get("meets_limit")
    if sec_status == "confirmed" and meets_limit is not True:
        reasons.append(
            f"Secondary metric ({candidate.get('secondary_rate_pct')}) fails constraint (meets_limit={meets_limit})."
        )
        evidence_ids.extend(candidate.get("secondary_report_ids", []))

    # 5. Scope-level max spend (None means no cap; 0.0 means explicit zero cap)
    scope_cap: Optional[float] = None
    if scope and scope.get("max_spend_usd") is not None:
        scope_cap = float(scope["max_spend_usd"])
        if scope_cap <= 0.0:
            reasons.append(f"Scope {scope_id} has explicit zero spend cap ($0.00).")

    # 6. Ad-specific limit (effective_on <= as_of and reported_on <= as_of)
    ad_cap: Optional[float] = None
    remaining_capacity: Optional[int] = None
    if ad_limit:
        eff = str(ad_limit.get("effective_on") or "")
        rep = str(ad_limit.get("reported_on") or "")
        if eff <= as_of and rep <= as_of:
            evidence_ids.append(ad_limit["limit_id"])
            if ad_limit.get("max_spend_usd") is not None:
                ad_cap = float(ad_limit["max_spend_usd"])
                if ad_cap <= 0.0:
                    reasons.append(
                        f"Ad limit {ad_limit['limit_id']} sets explicit zero cap ($0.00): {ad_limit.get('reason', '')}"
                    )
            if ad_limit.get("remaining_capacity") is not None:
                remaining_capacity = int(ad_limit["remaining_capacity"])
                if remaining_capacity <= 0:
                    reasons.append(
                        f"Ad limit {ad_limit['limit_id']} has zero remaining capacity."
                    )

    # Effective max spend cap is the minimum of non-None caps
    caps = [c for c in (scope_cap, ad_cap) if c is not None]
    effective_max_spend = min(caps) if caps else None

    qualified = len(reasons) == 0
    return {
        "ad_id": ad_id,
        "scope_id": scope_id,
        "qualified": qualified,
        "reasons": reasons,
        "evidence_ids": sorted(set(evidence_ids)),
        "scope_max_spend_usd": scope_cap,
        "ad_max_spend_usd": ad_cap,
        "effective_max_spend_usd": effective_max_spend,
        "remaining_capacity": remaining_capacity,
        "uncertainty_bounds": uncertainty if sec_status == "pending" else None,
        "creative_authorization": creative_authorization,
    }


def evaluate_all_candidates(
    candidates: List[Dict[str, Any]],
    evidence: Dict[str, Any],
    creative_authorizations: Optional[Dict[str, Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Evaluate constraints for all candidate (ad_id, scope_id) pairs."""
    request = evidence.get("request", {})
    as_of = str(request.get("as_of", "")).strip()
    scopes_by_id = {s["scope_id"]: s for s in evidence.get("scopes", [])}
    ads_by_id = {a["ad_id"]: a for a in evidence.get("ads", {}).get("all", [])}
    limits_by_key = {
        (l["scope_id"], l["ad_id"]): l
        for l in evidence.get("ad_limits", {}).get("latest", [])
    }
    limit_pct = (
        float(request["secondary_limit_pct"])
        if request.get("secondary_limit_pct") not in (None, "")
        else None
    )
    uncertainty = parse_fixed_cohort_uncertainty(
        str(request.get("question", "")),
        request.get("secondary_operator"),
        limit_pct,
    )
    auth_by_ad = creative_authorizations or {}

    evaluated: List[Dict[str, Any]] = []
    for cand in candidates:
        key = (cand["scope_id"], cand["ad_id"])
        res = evaluate_candidate_constraints(
            candidate=cand,
            scope=scopes_by_id.get(cand["scope_id"]),
            ad=ads_by_id.get(cand["ad_id"]),
            ad_limit=limits_by_key.get(key),
            as_of=as_of,
            uncertainty=uncertainty if cand.get("secondary_status") == "pending" else None,
            creative_authorization=auth_by_ad.get(cand["ad_id"]),
        )
        merged = dict(cand)
        merged["constraint"] = res
        if res.get("uncertainty_bounds"):
            merged["uncertainty_bounds"] = res["uncertainty_bounds"]
        if res.get("creative_authorization"):
            merged["creative_authorization"] = res["creative_authorization"]
        evaluated.append(merged)
    return evaluated
