"""Tests for the Deterministic Constraint Engine (code/tools/constraints.py)."""

import csv
from pathlib import Path
import sys

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from tools.constraints import evaluate_all_candidates, evaluate_candidate_constraints  # noqa: E402
from tools.evidence import DATASET_DIR, retrieve_case_evidence  # noqa: E402
from tools.metrics import compute_candidate_metrics  # noqa: E402


def _load_sample_request(case_id: str) -> dict:
    csv_path = DATASET_DIR / "sample_marketing_requests.csv"
    with csv_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["case_id"] == case_id:
                return row
    raise AssertionError(f"{case_id} not found")


def test_case_01_constraints():
    req = _load_sample_request("case_01")
    ev = retrieve_case_evidence(req)
    cands = compute_candidate_metrics(ev)
    evaluated = evaluate_all_candidates(cands, ev)
    by_key = {(c["ad_id"], c["scope_id"]): c["constraint"] for c in evaluated}

    # Boston video (ad_13, scope_110): fails secondary constraint (12% > 10%)
    assert by_key[("ad_13", "scope_110")]["qualified"] is False
    # Boston text (ad_12, scope_110): passes, ad_limit $55, scope_limit $70 -> effective $55
    bt = by_key[("ad_12", "scope_110")]
    assert bt["qualified"] is True
    assert bt["effective_max_spend_usd"] == 55.0
    assert bt["remaining_capacity"] == 12
    # Seattle video (ad_13, scope_29): passes, scope_limit $110
    sv = by_key[("ad_13", "scope_29")]
    assert sv["qualified"] is True
    assert sv["effective_max_spend_usd"] == 110.0
    # Seattle text (ad_12, scope_29): pending secondary -> not qualified
    assert by_key[("ad_12", "scope_29")]["qualified"] is False


def test_missing_eligibility_and_zero_caps():
    cand = {
        "ad_id": "ad_1",
        "scope_id": "scope_1",
        "primary_status": "confirmed",
        "secondary_status": "confirmed",
        "meets_limit": True,
        "secondary_rate_pct": 2.0,
    }
    # Missing eligibility -> rejected
    res_missing = evaluate_candidate_constraints(
        cand, scope={"scope_id": "scope_1", "eligible": None}, ad={"ad_id": "ad_1", "ad_source": "campaign"}, ad_limit=None, as_of="2026-06-05"
    )
    assert res_missing["qualified"] is False

    # Peer ad -> rejected
    res_peer = evaluate_candidate_constraints(
        cand, scope={"scope_id": "scope_1", "eligible": 1}, ad={"ad_id": "ad_1", "ad_source": "peer"}, ad_limit=None, as_of="2026-06-05"
    )
    assert res_peer["qualified"] is False

    # Explicit zero cap -> rejected
    res_zero = evaluate_candidate_constraints(
        cand,
        scope={"scope_id": "scope_1", "eligible": 1, "max_spend_usd": None},
        ad={"ad_id": "ad_1", "ad_source": "campaign"},
        ad_limit={"limit_id": "lim_1", "max_spend_usd": 0.0, "effective_on": "2026-06-01", "reported_on": "2026-06-01", "reason": "Blocked"},
        as_of="2026-06-05",
    )
    assert res_zero["qualified"] is False
    assert "lim_1" in res_zero["evidence_ids"]
