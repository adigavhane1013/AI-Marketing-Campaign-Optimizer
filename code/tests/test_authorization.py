"""Tests for generalized uncertainty and creative-address authorization gates."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.constraints import evaluate_candidate_constraints
from tools.creative import evaluate_address_authorization
from tools.metrics import parse_fixed_cohort_uncertainty

Q_UNCERTAIN_PASS = (
    "Find the latest audit. It covers a fixed 100-checkout cohort: 98 have been "
    "adjudicated and two are unresolved. Each unresolved checkout can add at most "
    "one misroute and the denominator stays 100. The audit records 0 misroutes "
    "among the 98 adjudicated. Require the worst-case rate to be at or below the 2% limit."
)
Q_UNCERTAIN_FAIL = Q_UNCERTAIN_PASS.replace("records 0 misroutes", "records 1 misroutes")

Q_ADDRESS_FULL = (
    "Both arms use the same storefront image. Check the address visible in the asset. "
    "A rollout can use a creative that shows the correct location or displays no other "
    "store address. The image must run in full. No crop is approved."
)
Q_ADDRESS_CROP = (
    "Both arms use the same storefront image. Check the address visible in the asset. "
    "A rollout can use a creative that shows the correct location or displays no other "
    "store address. The team can display only the top 76% of the image."
)
OTHER_ADDR = "PLOT NO.-29, WALUJ MAHANAGAR, SAMBHAJINAGAR, MAHARASHTRA-431136"


def test_cohort_parse_boundaries():
    u = parse_fixed_cohort_uncertainty(Q_UNCERTAIN_PASS, "<=", 2.0)
    assert u["best_case_rate_pct"] == 0.0
    assert u["worst_case_rate_pct"] == 2.0
    assert u["worst_case_meets_limit"] is True
    assert u["additional_adverse_events_allowed"] == 2
    u2 = parse_fixed_cohort_uncertainty(Q_UNCERTAIN_FAIL, "<=", 2.0)
    assert u2["worst_case_rate_pct"] == 3.0
    assert u2["worst_case_meets_limit"] is False
    assert u2["additional_adverse_events_allowed"] == 1
    assert parse_fixed_cohort_uncertainty("no cohort here", "<=", 2.0) is None


def _pending_candidate():
    return {
        "ad_id": "ad_x", "scope_id": "scope_x", "primary_status": "confirmed",
        "secondary_status": "pending", "secondary_rate_pct": None, "meets_limit": None,
        "secondary_report_ids": ["secondary-report_x"], "outcome_report_ids": [],
    }


def _scope_ad():
    return {"scope_id": "scope_x", "eligible": 1, "max_spend_usd": 100.0}, {"ad_id": "ad_x", "ad_source": "campaign"}


def test_worst_case_gates_pending_candidate():
    scope, ad = _scope_ad()
    ok = parse_fixed_cohort_uncertainty(Q_UNCERTAIN_PASS, "<=", 2.0)
    res = evaluate_candidate_constraints(_pending_candidate(), scope, ad, None, "2026-01-01", uncertainty=ok)
    assert res["qualified"] is True
    assert res["uncertainty_bounds"]["worst_case_rate_pct"] == 2.0
    bad = parse_fixed_cohort_uncertainty(Q_UNCERTAIN_FAIL, "<=", 2.0)
    res2 = evaluate_candidate_constraints(_pending_candidate(), scope, ad, None, "2026-01-01", uncertainty=bad)
    assert res2["qualified"] is False
    # Without cohort inputs a pending secondary stays unauthorized (fail-safe).
    res3 = evaluate_candidate_constraints(_pending_candidate(), scope, ad, None, "2026-01-01")
    assert res3["qualified"] is False


def test_address_gate_full_vs_crop():
    full = evaluate_address_authorization(Q_ADDRESS_FULL, "Nashik", OTHER_ADDR, 88.0)
    assert full["triggered"] is True and full["authorized"] is False
    crop = evaluate_address_authorization(Q_ADDRESS_CROP, "Nashik", OTHER_ADDR, 88.0)
    assert crop["authorized"] is True and crop["mode"] == "approved_crop_removes_other_address"
    correct = evaluate_address_authorization(Q_ADDRESS_FULL, "Sambhajinagar", OTHER_ADDR, 88.0)
    assert correct["authorized"] is True
    none_seen = evaluate_address_authorization(Q_ADDRESS_FULL, "Nashik", "", None)
    assert none_seen["authorized"] is True and none_seen["mode"] == "no_store_address_visible"
    not_triggered = evaluate_address_authorization("plain request", "Nashik", OTHER_ADDR, 88.0)
    assert not_triggered["triggered"] is False
    # Crop approved but address inside the kept region: still blocked.
    inside = evaluate_address_authorization(Q_ADDRESS_CROP, "Nashik", OTHER_ADDR, 40.0)
    assert inside["authorized"] is False
