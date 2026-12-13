"""Tests for the A/B Testing Engine (code/tools/comparisons.py)."""

import csv
from pathlib import Path
import sys
import pytest

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from tools.comparisons import analyze_ab_comparisons, propose_experiment  # noqa: E402
from tools.evidence import DATASET_DIR, retrieve_case_evidence  # noqa: E402
from tools.metrics import compute_candidate_metrics  # noqa: E402


def _load_sample_request(case_id: str) -> dict:
    csv_path = DATASET_DIR / "sample_marketing_requests.csv"
    with csv_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["case_id"] == case_id:
                return row
    raise AssertionError(f"{case_id} not found")


def test_case_01_ab_comparison():
    req = _load_sample_request("case_01")
    ev = retrieve_case_evidence(req)
    cands = compute_candidate_metrics(ev)
    # Map delivery_id -> metrics dict for arm aggregation
    by_del = {}
    for c in cands:
        for did in c["delivery_ids"]:
            by_del[did] = c

    comps = analyze_ab_comparisons(ev, by_del)
    assert len(comps) == 1
    c0 = comps[0]
    assert c0["comparison_id"] == "ab-test_01"
    assert len(c0["arms"]) == 2
    assert c0["effect_type"] == "isolated"
    # Arm A (video, 12%) vs Arm B (text, 4%) -> -8.0 pp
    assert c0["secondary_rate_diff_pp"] == pytest.approx(-8.0)


def test_propose_experiment_feasibility():
    prop = propose_experiment(
        name="Seattle opening-shot test",
        varied_element="opening_shot_0_3000ms",
        held_fixed=["copy", "cta", "audience", "placement"],
        arm_a_spend_usd=7.0,
        arm_b_spend_usd=7.0,
        one_time_fee_usd=0.0,
        remaining_budget_usd=15.0,
        as_of="2026-06-05",
        decision_deadline="2026-06-07",
        delivery_days=1,
        reporting_days=1,
        decision_rule="Adopt treatment if 0-3000ms retention improves and uninstall rate <= 10%.",
    )
    assert prop["total_cost_usd"] == pytest.approx(14.0)
    assert prop["budget_feasible"] is True
    assert prop["deadline_feasible"] is True
