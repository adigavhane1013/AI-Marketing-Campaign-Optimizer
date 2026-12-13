"""Tests for the Deterministic Budget Optimization Engine (code/tools/allocator.py)."""

import csv
from pathlib import Path
import sys
import pytest

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from tools.allocator import allocate_budget  # noqa: E402
from tools.constraints import evaluate_all_candidates  # noqa: E402
from tools.evidence import DATASET_DIR, retrieve_case_evidence  # noqa: E402
from tools.metrics import compute_candidate_metrics  # noqa: E402


def _load_sample_request(case_id: str) -> dict:
    csv_path = DATASET_DIR / "sample_marketing_requests.csv"
    with csv_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["case_id"] == case_id:
                return row
    raise AssertionError(f"{case_id} not found")


def test_case_01_allocation():
    req = _load_sample_request("case_01")
    ev = retrieve_case_evidence(req)
    cands = compute_candidate_metrics(ev)
    evaluated = evaluate_all_candidates(cands, ev)
    plan = allocate_budget(evaluated, budget_usd=float(req["budget_usd"]), objective=req["objective"])

    # Seattle video (ad_13, scope_29) gets $110 (scope cap), Boston text (ad_12, scope_110) gets $55 (ad limit), $15 unallocated
    allocs = {(a["ad_id"], a["scope_id"]): a["spend_usd"] for a in plan["allocations"]}
    assert allocs[("ad_13", "scope_29")] == pytest.approx(110.0)
    assert allocs[("ad_12", "scope_110")] == pytest.approx(55.0)
    assert plan["allocated_usd"] == pytest.approx(165.0)
    assert plan["unallocated_usd"] == pytest.approx(15.0)
    assert len(plan["rejected"]) == 2


def test_objectives_max_outcomes_and_net_value():
    evaluated = [
        {
            "ad_id": "ad_a",
            "scope_id": "s_1",
            "cost_per_outcome": 10.0,
            "outcomes_per_100_usd": 10.0,
            "net_contribution_per_dollar": 0.5,
            "constraint": {"qualified": True, "scope_max_spend_usd": 50.0, "ad_max_spend_usd": None, "evidence_ids": ["s_1"]},
        },
        {
            "ad_id": "ad_b",
            "scope_id": "s_2",
            "cost_per_outcome": 5.0,
            "outcomes_per_100_usd": 20.0,
            "net_contribution_per_dollar": 2.0,
            "constraint": {"qualified": True, "scope_max_spend_usd": 60.0, "ad_max_spend_usd": None, "evidence_ids": ["s_2"]},
        },
    ]
    p_max = allocate_budget(evaluated, budget_usd=80.0, objective="max_confirmed_outcomes")
    assert p_max["allocations"][0]["ad_id"] == "ad_b"
    assert p_max["allocations"][0]["spend_usd"] == pytest.approx(60.0)
    assert p_max["allocations"][1]["spend_usd"] == pytest.approx(20.0)

    p_net = allocate_budget(evaluated, budget_usd=80.0, objective="net_value")
    assert p_net["allocations"][0]["ad_id"] == "ad_b"
    assert p_net["allocated_usd"] == pytest.approx(80.0)
