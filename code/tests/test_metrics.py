"""Tests for the Deterministic Metric Calculation Engine (code/tools/metrics.py)."""

import csv
from pathlib import Path
import sys
import pytest

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from tools.evidence import DATASET_DIR, retrieve_case_evidence  # noqa: E402
from tools.metrics import (  # noqa: E402
    additional_adverse_events_allowed,
    click_through_rate_pct,
    cohort_rate_bounds_pct,
    combined_metrics,
    compute_candidate_metrics,
    cost_per_outcome,
    max_allowable_adverse_events,
    net_contribution,
    net_contribution_per_dollar,
    outcomes_per_100_usd,
    percentage_point_diff,
    relative_improvement_pct,
    secondary_metric_pct,
    validate_secondary_constraint,
    video_segment_cta_per_100_playbacks,
)


def _load_sample_request(case_id: str) -> dict:
    csv_path = DATASET_DIR / "sample_marketing_requests.csv"
    with csv_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["case_id"] == case_id:
                return row
    raise AssertionError(f"{case_id} not found")


def test_case_01_candidate_metrics():
    req = _load_sample_request("case_01")
    ev = retrieve_case_evidence(req)
    candidates = compute_candidate_metrics(ev)
    by_key = {(c["ad_id"], c["scope_id"]): c for c in candidates}

    # Boston video: ad_13, scope_110 -> CPO $6, uninstall 12%, fails
    bv = by_key[("ad_13", "scope_110")]
    assert bv["cost_per_outcome"] == pytest.approx(6.0)
    assert bv["secondary_rate_pct"] == pytest.approx(12.0)
    assert bv["meets_limit"] is False

    # Boston text: ad_12, scope_110 -> CPO $9, uninstall 4%, passes
    bt = by_key[("ad_12", "scope_110")]
    assert bt["cost_per_outcome"] == pytest.approx(9.0)
    assert bt["secondary_rate_pct"] == pytest.approx(4.0)
    assert bt["meets_limit"] is True

    # Seattle video: ad_13, scope_29 -> CPO $6, uninstall ~3.33%, passes
    sv = by_key[("ad_13", "scope_29")]
    assert sv["cost_per_outcome"] == pytest.approx(6.0)
    assert sv["secondary_rate_pct"] == pytest.approx(100.0 / 30.0)
    assert sv["meets_limit"] is True

    # Seattle text: ad_12, scope_29 -> CPO $10, uninstall pending, meets_limit=None
    st = by_key[("ad_12", "scope_29")]
    assert st["cost_per_outcome"] == pytest.approx(10.0)
    assert st["secondary_status"] == "pending"
    assert st["secondary_rate_pct"] is None
    assert st["meets_limit"] is None


def test_zero_denominators_and_none_safety():
    assert cost_per_outcome(100.0, 0) is None
    assert cost_per_outcome(100.0, None) is None
    assert secondary_metric_pct(0, 0) is None
    assert secondary_metric_pct(None, 25) is None
    assert click_through_rate_pct(10, 0) is None
    assert outcomes_per_100_usd(5, 0.0) is None
    assert net_contribution_per_dollar(50.0, 0.0) is None
    assert video_segment_cta_per_100_playbacks(10, 0) is None
    assert relative_improvement_pct(0.0, 10.0) is None


def test_secondary_operators_and_uncertainty_bounds():
    assert validate_secondary_constraint(10.0, "<=", 10.0) is True
    assert validate_secondary_constraint(10.0001, "<=", 10.0) is False
    assert validate_secondary_constraint(85.0, ">=", 85.0) is True
    assert validate_secondary_constraint(84.99, ">=", 85.0) is False
    assert validate_secondary_constraint(None, "<=", 10.0) is None

    best, worst = cohort_rate_bounds_pct(observed_numerator=1, pending_count=2, denominator=25)
    assert best == pytest.approx(4.0)
    assert worst == pytest.approx(12.0)
    assert max_allowable_adverse_events(25, 10.0) == 2
    assert additional_adverse_events_allowed(1, 25, 10.0) == 1


def test_net_contribution_and_combined_metrics():
    nc = net_contribution(outcomes=10, outcome_value_usd=25.0, spend_usd=80.0, incentive_cost_usd=5.0)
    assert nc == pytest.approx(120.0)
    assert net_contribution_per_dollar(nc, 80.0) == pytest.approx(1.5)

    agg = combined_metrics([
        {"spend_usd": 72.0, "impressions": 6400, "clicks": 168, "outcomes": 12, "secondary_numerator": 3, "secondary_denominator": 25, "secondary_status": "confirmed"},
        {"spend_usd": 90.0, "impressions": 7550, "clicks": 193, "outcomes": 15, "secondary_numerator": 1, "secondary_denominator": 30, "secondary_status": "confirmed"},
    ])
    assert agg["total_spend_usd"] == pytest.approx(162.0)
    assert agg["total_outcomes"] == 27
    assert agg["cost_per_outcome"] == pytest.approx(6.0)
    assert agg["secondary_rate_pct"] == pytest.approx((4 / 55) * 100.0)


def test_diffs_and_video_cta():
    assert percentage_point_diff(12.0, 4.0) == pytest.approx(8.0)
    assert relative_improvement_pct(10.0, 12.0) == pytest.approx(20.0)
    assert video_segment_cta_per_100_playbacks(36, 690) == pytest.approx((36 / 690) * 100.0)
