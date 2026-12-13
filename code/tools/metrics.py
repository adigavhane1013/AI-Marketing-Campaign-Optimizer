"""Deterministic Metric Calculation Engine for HackerRank Orchestrate December 2026."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Tuple


VALID_STATUSES = ("confirmed", "pending", "unavailable", "partial_window", "projected")


def cost_per_outcome(spend_usd: Optional[float], outcomes: Optional[int]) -> Optional[float]:
    """Calculate cost per qualifying outcome. Returns None if missing or zero outcomes."""
    if spend_usd is None or outcomes is None or outcomes <= 0:
        return None
    return float(spend_usd) / float(outcomes)


def secondary_metric_pct(numerator: Optional[int], denominator: Optional[int]) -> Optional[float]:
    """Calculate secondary metric percentage (numerator / denominator * 100)."""
    if numerator is None or denominator is None or denominator <= 0:
        return None
    return (float(numerator) / float(denominator)) * 100.0


def click_through_rate_pct(clicks: Optional[int], impressions: Optional[int]) -> Optional[float]:
    """Calculate click-through rate percentage (clicks / impressions * 100)."""
    if clicks is None or impressions is None or impressions <= 0:
        return None
    return (float(clicks) / float(impressions)) * 100.0


def outcomes_per_100_usd(outcomes: Optional[int], spend_usd: Optional[float]) -> Optional[float]:
    """Calculate qualifying outcomes per $100 spent."""
    if outcomes is None or spend_usd is None or spend_usd <= 0:
        return None
    return (float(outcomes) / float(spend_usd)) * 100.0


def net_contribution(
    outcomes: Optional[int],
    outcome_value_usd: Optional[float],
    spend_usd: Optional[float],
    incentive_cost_usd: Optional[float] = 0.0,
) -> Optional[float]:
    """Calculate net contribution = outcomes * (outcome_value_usd - incentive_cost_usd) - spend_usd."""
    if outcomes is None or outcome_value_usd is None or spend_usd is None:
        return None
    inc = 0.0 if incentive_cost_usd is None else float(incentive_cost_usd)
    return float(outcomes) * (float(outcome_value_usd) - inc) - float(spend_usd)


def net_contribution_per_dollar(
    net_contrib: Optional[float], spend_usd: Optional[float]
) -> Optional[float]:
    """Calculate net contribution per dollar spent."""
    if net_contrib is None or spend_usd is None or spend_usd <= 0:
        return None
    return float(net_contrib) / float(spend_usd)


def video_segment_cta_per_100_playbacks(
    cta_clicks: Optional[int], playbacks_at_start: Optional[int]
) -> Optional[float]:
    """Calculate video segment CTA clicks per 100 playbacks at start."""
    if cta_clicks is None or playbacks_at_start is None or playbacks_at_start <= 0:
        return None
    return (float(cta_clicks) / float(playbacks_at_start)) * 100.0


def percentage_point_diff(rate_a: Optional[float], rate_b: Optional[float]) -> Optional[float]:
    """Calculate percentage-point difference (rate_a - rate_b)."""
    if rate_a is None or rate_b is None:
        return None
    return float(rate_a) - float(rate_b)


def relative_improvement_pct(baseline: Optional[float], treatment: Optional[float]) -> Optional[float]:
    """Calculate relative improvement percentage ((treatment - baseline) / baseline * 100)."""
    if baseline is None or treatment is None or baseline == 0:
        return None
    return ((float(treatment) - float(baseline)) / float(baseline)) * 100.0


def cohort_rate_bounds_pct(
    observed_numerator: int,
    pending_count: int,
    denominator: int,
) -> Tuple[Optional[float], Optional[float]]:
    """Calculate best-case and worst-case rate bounds (%) for a fixed cohort."""
    if denominator <= 0 or pending_count < 0:
        return (None, None)
    best_case = (float(observed_numerator) / float(denominator)) * 100.0
    worst_case = (float(observed_numerator + pending_count) / float(denominator)) * 100.0
    return (best_case, worst_case)


def max_allowable_adverse_events(denominator: int, limit_pct: float) -> Optional[int]:
    """Calculate maximum integer adverse events allowed under <= limit_pct."""
    if denominator <= 0 or limit_pct < 0:
        return None
    return int((float(limit_pct) / 100.0) * float(denominator) + 1e-12)


def additional_adverse_events_allowed(
    observed_numerator: int, denominator: int, limit_pct: float
) -> Optional[int]:
    """Calculate how many additional adverse events can occur without exceeding limit_pct."""
    max_allowed = max_allowable_adverse_events(denominator, limit_pct)
    if max_allowed is None:
        return None
    return max_allowed - int(observed_numerator)


def validate_secondary_constraint(
    rate_pct: Optional[float],
    operator: Optional[str],
    limit_pct: Optional[float],
) -> Optional[bool]:
    """Validate secondary constraint at full precision. Returns None if undetermined."""
    if rate_pct is None or not operator or limit_pct is None:
        return None
    op = operator.strip()
    if op == "<=":
        return float(rate_pct) <= float(limit_pct)
    if op == ">=":
        return float(rate_pct) >= float(limit_pct)
    return None


_NUMBER_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
}


def _cohort_int(token: str) -> Optional[int]:
    token = token.strip().lower()
    if token.isdigit():
        return int(token)
    return _NUMBER_WORDS.get(token)


def parse_fixed_cohort_uncertainty(
    question: str,
    operator: Optional[str],
    limit_pct: Optional[float],
) -> Optional[Dict[str, Any]]:
    """Parse a fixed-cohort worst-case authorization from a request question.

    Applies only when the question itself supplies every input: a fixed
    cohort denominator, an adjudicated count, an unresolved count, the
    observed adverse count among adjudicated cases, a per-unresolved cap of
    one additional adverse event, and a worst-case limit requirement.
    Returns None when any input is missing (fail-safe: caller stays pending).
    """
    import re

    q = question or ""
    ql = q.lower()
    if "worst-case" not in ql or "unresolved" not in ql or limit_pct is None:
        return None
    m_den = re.search(r"fixed\s+(\d+)\s*[- ]\s*(?:checkout|case|cohort)", ql)
    m_adj = re.search(r"(\d+)\s+have been adjudicated and\s+(\w+)\s+are unresolved", ql)
    m_obs = re.search(r"records?\s+(\d+)\s+(?:misroutes?|error|adverse events?|events?)\s+among", ql)
    if not (m_den and m_adj and m_obs):
        return None
    if "at most one" not in ql and "at most 1" not in ql:
        return None
    denominator = int(m_den.group(1))
    adjudicated = int(m_adj.group(1))
    unresolved = _cohort_int(m_adj.group(2))
    observed = int(m_obs.group(1))
    if unresolved is None or denominator <= 0 or adjudicated + unresolved != denominator:
        return None
    best, worst = cohort_rate_bounds_pct(observed, unresolved, denominator)
    op = (operator or "<=").strip()
    worst_meets = None
    if op == "<=":
        worst_meets = worst is not None and float(worst) <= float(limit_pct)
    return {
        "cohort_denominator": denominator,
        "adjudicated_count": adjudicated,
        "unresolved_count": unresolved,
        "observed_adverse_events": observed,
        "best_case_rate_pct": best,
        "worst_case_rate_pct": worst,
        "operator": op,
        "limit_pct": float(limit_pct),
        "worst_case_meets_limit": worst_meets,
        "max_allowable_adverse_events": max_allowable_adverse_events(denominator, float(limit_pct)),
        "additional_adverse_events_allowed": additional_adverse_events_allowed(
            observed, denominator, float(limit_pct)
        ),
        "basis": "fixed cohort; each unresolved case adds at most one adverse event; denominator constant",
    }


def combined_metrics(deliveries_metrics: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate metrics across comparable deliveries using summed numerators/denominators."""
    total_spend = 0.0
    total_impressions = 0
    total_clicks = 0
    total_outcomes = 0
    has_outcomes = False
    sec_num = 0
    sec_den = 0
    has_sec = False
    any_pending_sec = False

    for m in deliveries_metrics:
        total_spend += float(m.get("spend_usd") or 0.0)
        total_impressions += int(m.get("impressions") or 0)
        total_clicks += int(m.get("clicks") or 0)
        if m.get("outcomes") is not None:
            total_outcomes += int(m["outcomes"])
            has_outcomes = True
        if m.get("secondary_status") == "pending":
            any_pending_sec = True
        if m.get("secondary_numerator") is not None and m.get("secondary_denominator") is not None:
            sec_num += int(m["secondary_numerator"])
            sec_den += int(m["secondary_denominator"])
            has_sec = True

    outcomes_val = total_outcomes if has_outcomes else None
    sec_rate = None if any_pending_sec or not has_sec else secondary_metric_pct(sec_num, sec_den)

    return {
        "total_spend_usd": total_spend,
        "total_impressions": total_impressions,
        "total_clicks": total_clicks,
        "total_outcomes": outcomes_val,
        "cost_per_outcome": cost_per_outcome(total_spend, outcomes_val),
        "ctr_pct": click_through_rate_pct(total_clicks, total_impressions),
        "outcomes_per_100_usd": outcomes_per_100_usd(outcomes_val, total_spend),
        "secondary_numerator": sec_num if has_sec else None,
        "secondary_denominator": sec_den if has_sec else None,
        "secondary_rate_pct": sec_rate,
    }


def _determine_outcome_status(report: Optional[Dict[str, Any]], as_of: str) -> str:
    if report is None:
        return "unavailable"
    if report.get("count") is None:
        settles_on = report.get("settles_on")
        if settles_on and as_of and settles_on > as_of:
            return "pending"
        return "pending"
    return "confirmed"


def _determine_secondary_status(report: Optional[Dict[str, Any]], as_of: str) -> str:
    if report is None:
        return "unavailable"
    if report.get("numerator") is None or report.get("denominator") is None:
        return "pending"
    settles_on = report.get("settles_on")
    if settles_on and as_of and settles_on > as_of:
        return "partial_window"
    return "confirmed"


def compute_candidate_metrics(evidence: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Compute candidate-level metrics grouped by (ad_id, scope_id) from an evidence package."""
    request = evidence.get("request", {})
    as_of = str(request.get("as_of", "")).strip()
    success_event = request.get("success_event")
    secondary_metric = request.get("secondary_metric")
    secondary_op = request.get("secondary_operator")
    secondary_limit = (
        float(request["secondary_limit_pct"])
        if request.get("secondary_limit_pct") not in (None, "")
        else None
    )
    outcome_value_usd = (
        float(request["outcome_value_usd"])
        if request.get("outcome_value_usd") not in (None, "")
        else None
    )
    incentive_cost_usd = (
        float(request["incentive_cost_usd"])
        if request.get("incentive_cost_usd") not in (None, "")
        else 0.0
    )

    outcomes_by_del: Dict[str, Dict[str, Any]] = {}
    for r in evidence.get("outcome_reports", {}).get("latest", []):
        if r.get("event") == success_event:
            outcomes_by_del[r["delivery_id"]] = r

    sec_by_del: Dict[str, Dict[str, Any]] = {}
    for r in evidence.get("secondary_reports", {}).get("latest", []):
        if r.get("metric") == secondary_metric:
            sec_by_del[r["delivery_id"]] = r

    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for d in evidence.get("deliveries", []):
        key = (d["ad_id"], d["scope_id"])
        grouped.setdefault(key, []).append(d)

    results: List[Dict[str, Any]] = []
    for (ad_id, scope_id), dels in sorted(grouped.items()):
        total_spend = sum(float(d.get("spend_usd") or 0.0) for d in dels)
        total_impressions = sum(int(d.get("impressions") or 0) for d in dels)
        total_clicks = sum(int(d.get("clicks") or 0) for d in dels)

        delivery_ids = [d["delivery_id"] for d in dels]
        outcome_recs = [outcomes_by_del.get(did) for did in delivery_ids]
        sec_recs = [sec_by_del.get(did) for did in delivery_ids]

        # Outcome aggregation
        outcome_statuses = [_determine_outcome_status(r, as_of) for r in outcome_recs]
        if all(s == "confirmed" for s in outcome_statuses) and outcome_recs:
            total_outcomes: Optional[int] = sum(int(r["count"]) for r in outcome_recs if r is not None)
            primary_status = "confirmed"
        elif any(s == "pending" for s in outcome_statuses):
            total_outcomes = None
            primary_status = "pending"
        else:
            total_outcomes = None
            primary_status = "unavailable"

        # Secondary aggregation
        sec_statuses = [_determine_secondary_status(r, as_of) for r in sec_recs]
        if all(s == "confirmed" for s in sec_statuses) and sec_recs:
            sec_num: Optional[int] = sum(int(r["numerator"]) for r in sec_recs if r is not None)
            sec_den: Optional[int] = sum(int(r["denominator"]) for r in sec_recs if r is not None)
            sec_status = "confirmed"
        elif any(s == "pending" for s in sec_statuses):
            sec_num = None
            sec_den = None
            sec_status = "pending"
        elif any(s == "partial_window" for s in sec_statuses):
            sec_num = None
            sec_den = None
            sec_status = "partial_window"
        else:
            sec_num = None
            sec_den = None
            sec_status = "unavailable"

        sec_rate = secondary_metric_pct(sec_num, sec_den)
        meets_limit = validate_secondary_constraint(sec_rate, secondary_op, secondary_limit)
        cpo = cost_per_outcome(total_spend, total_outcomes)
        net_val = net_contribution(total_outcomes, outcome_value_usd, total_spend, incentive_cost_usd)

        results.append(
            {
                "ad_id": ad_id,
                "scope_id": scope_id,
                "delivery_ids": delivery_ids,
                "outcome_report_ids": [r["report_id"] for r in outcome_recs if r is not None],
                "secondary_report_ids": [r["report_id"] for r in sec_recs if r is not None],
                "spend_usd": total_spend,
                "impressions": total_impressions,
                "clicks": total_clicks,
                "ctr_pct": click_through_rate_pct(total_clicks, total_impressions),
                "outcomes": total_outcomes,
                "primary_status": primary_status,
                "cost_per_outcome": cpo,
                "outcomes_per_100_usd": outcomes_per_100_usd(total_outcomes, total_spend),
                "net_contribution": net_val,
                "net_contribution_per_dollar": net_contribution_per_dollar(net_val, total_spend),
                "secondary_numerator": sec_num,
                "secondary_denominator": sec_den,
                "secondary_rate_pct": sec_rate,
                "secondary_status": sec_status,
                "meets_limit": meets_limit,
            }
        )

    return results
