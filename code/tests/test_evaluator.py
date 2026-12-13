"""Tests for the Independent Evaluator (code/evaluation/checks.py & main.py)."""

import csv
from pathlib import Path
import sys

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent.graph import run_case  # noqa: E402
from evaluation.checks import evaluate_case_row  # noqa: E402
from tools.evidence import DATASET_DIR  # noqa: E402


def test_evaluator_passes_valid_case_01():
    with (DATASET_DIR / "sample_marketing_requests.csv").open(newline="", encoding="utf-8") as f:
        req = next(r for r in csv.DictReader(f) if r["case_id"] == "case_01")
    res = run_case(req, use_llm=False)
    verdict = evaluate_case_row(req, res["output_row"])
    assert verdict["verdict"] == "PASS"
    assert verdict["reasons"] == []
