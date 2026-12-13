"""Integration tests for the LangGraph marketing decision agent (code/agent/graph.py)."""

import csv
from pathlib import Path
import sys
import pytest

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent.graph import run_case  # noqa: E402
from tools.evidence import DATASET_DIR  # noqa: E402


def _load_request(filename: str, case_id: str) -> dict:
    with (DATASET_DIR / filename).open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["case_id"] == case_id:
                return row
    raise AssertionError(f"{case_id} not found in {filename}")


@pytest.mark.parametrize("case_id", ["case_01", "case_13", "case_32", "case_33", "case_34", "case_636", "case_637"])
def test_sample_cases_end_to_end(case_id):
    req = _load_request("sample_marketing_requests.csv", case_id)
    res = run_case(req, use_llm=False)
    assert res["validation_errors"] == []
    assert res["output_row"]["case_id"] == case_id


@pytest.mark.parametrize("case_id", ["case_639", "case_642", "case_643"])
def test_scored_cases_end_to_end(case_id):
    req = _load_request("marketing_requests.csv", case_id)
    res = run_case(req, use_llm=False)
    assert res["validation_errors"] == []
    assert res["output_row"]["case_id"] == case_id
