"""Benchmark deterministic pipeline against all 37 worked examples in sample_marketing_requests.csv."""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from tools.allocator import allocate_budget  # noqa: E402
from tools.constraints import evaluate_all_candidates  # noqa: E402
from tools.evidence import DATASET_DIR, retrieve_case_evidence  # noqa: E402
from tools.metrics import compute_candidate_metrics  # noqa: E402


def _normalize_allocs(allocs: List[Dict[str, Any]]) -> List[Tuple[str, str, float]]:
    items = []
    for a in allocs:
        ad_id = str(a.get("ad_id") or a.get("ad_variant_id") or "")
        scope_obj = a.get("scope")
        scope_id = str(
            a.get("scope_id")
            or (scope_obj.get("scope_id") if isinstance(scope_obj, dict) else "")
            or ""
        )
        spend = round(float(a.get("spend_usd") if "spend_usd" in a else a.get("allocation_usd", 0.0)), 2)
        if spend > 0:
            items.append((ad_id, scope_id, spend))
    return sorted(items)


def run_benchmark() -> None:
    t0 = time.perf_counter()
    req_path = DATASET_DIR / "sample_marketing_requests.csv"
    out_path = DATASET_DIR / "sample_output.csv"

    with req_path.open(newline="", encoding="utf-8") as f:
        requests = list(csv.DictReader(f))

    expected_by_case: Dict[str, Dict[str, Any]] = {}
    with out_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            expected_by_case[row["case_id"]] = {
                "allocations": json.loads(row["allocations_json"]),
                "unallocated_budget_usd": float(row["unallocated_budget_usd"]),
            }

    total = len(requests)
    exact_matches = 0
    budget_failures = 0
    mismatches: List[Dict[str, Any]] = []

    for req in requests:
        cid = req["case_id"]
        ev = retrieve_case_evidence(req)
        cands = compute_candidate_metrics(ev)
        evaluated = evaluate_all_candidates(cands, ev)
        plan = allocate_budget(
            evaluated,
            budget_usd=float(req["budget_usd"]),
            objective=req["objective"],
        )

        exp = expected_by_case[cid]
        exp_allocs = _normalize_allocs(exp.get("allocations", []))
        gen_allocs = _normalize_allocs(plan["allocations"])
        exp_unalloc = round(float(exp.get("unallocated_budget_usd", 0.0)), 2)
        gen_unalloc = round(float(plan["unallocated_usd"]), 2)

        if round(plan["allocated_usd"] + plan["unallocated_usd"], 2) != round(float(req["budget_usd"]), 2):
            budget_failures += 1

        if exp_allocs == gen_allocs and exp_unalloc == gen_unalloc:
            exact_matches += 1
        else:
            mismatches.append({
                "case_id": cid,
                "objective": req["objective"],
                "expected": exp_allocs,
                "exp_unalloc": exp_unalloc,
                "generated": gen_allocs,
                "gen_unalloc": gen_unalloc,
                "rejected": [(r["ad_id"], r["scope_id"], r["reasons"]) for r in plan["rejected"]],
            })

    dt = time.perf_counter() - t0
    acc = (exact_matches / total * 100.0) if total else 0.0
    print(f"Total cases processed: {total}")
    print(f"Exact allocation matches: {exact_matches}")
    print(f"Allocation accuracy: {acc:.2f}%")
    print(f"Budget reconciliation failures: {budget_failures}")
    print(f"Execution time: {dt:.3f}s")
    print(f"Mismatches ({len(mismatches)}):")
    for m in mismatches:
        print(f"  {m['case_id']} ({m['objective']}): exp={m['expected']} (unalloc={m['exp_unalloc']}) | gen={m['generated']} (unalloc={m['gen_unalloc']})")


if __name__ == "__main__":
    run_benchmark()
