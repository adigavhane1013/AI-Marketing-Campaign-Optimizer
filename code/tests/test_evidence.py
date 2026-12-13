"""Tests for the Evidence Retrieval Engine (code/tools/evidence.py)."""

import csv
from pathlib import Path
import sys

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from tools.evidence import (  # noqa: E402
    DATASET_DIR,
    get_ab_tests,
    get_ad_limits,
    get_ads,
    get_campaign_brief,
    get_case_scopes,
    get_deliveries,
    get_outcome_reports,
    get_secondary_reports,
    get_video_segments,
    retrieve_case_evidence,
)


def _load_sample_request(case_id: str) -> dict:
    csv_path = DATASET_DIR / "sample_marketing_requests.csv"
    with csv_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["case_id"] == case_id:
                return row
    raise AssertionError(f"{case_id} not found in sample_marketing_requests.csv")


def test_case_01_evidence_and_cutoff():
    req = _load_sample_request("case_01")
    ev = retrieve_case_evidence(req)

    assert ev["campaign_brief"] is not None
    assert ev["campaign_brief"]["file"] == "starbucks.md"
    assert len(ev["scopes"]) == 2
    assert len(ev["deliveries"]) == 4
    assert len(ev["ab_tests"]) == 2
    assert len(ev["video_segments"]) == 4
    assert len(ev["ad_limits"]["latest"]) == 1
    assert len(ev["outcome_reports"]["latest"]) == 8

    sec_ids = {r["report_id"]: r for r in ev["secondary_reports"]["history"]}
    assert "secondary-report_04" in sec_ids
    assert sec_ids["secondary-report_04"]["numerator"] is None
    assert sec_ids["secondary-report_04"]["settles_on"] == "2026-06-08"
    assert "secondary-report_05" not in sec_ids


def test_ineligible_scopes_preserved():
    # case_10 has an ineligible scope (scope_01, eligible=0)
    scopes = get_case_scopes("case_10")
    assert len(scopes) > 0
    ineligible = [s for s in scopes if s.get("eligible") == 0]
    assert len(ineligible) >= 1


def test_peer_ads_distinguished():
    # Find a campaign with peer ads
    req = _load_sample_request("case_01")
    ads = get_ads(req["campaign_id"])
    assert len(ads["campaign"]) >= 1
    assert isinstance(ads["peer"], list)


def test_empty_and_missing_inputs_safe():
    assert get_campaign_brief("nonexistent_campaign") is None
    assert get_case_scopes("nonexistent_case") == []
    assert get_ads("") == {"all": [], "campaign": [], "peer": []}
    assert get_deliveries([], "2026-06-05") == []
    assert get_outcome_reports([], "2026-06-05") == {"history": [], "latest": []}
    assert get_secondary_reports([], "2026-06-05") == {"history": [], "latest": []}
    assert get_ad_limits([], "2026-06-05") == {"history": [], "latest": []}
    assert get_ab_tests([], "2026-06-05") == []
    assert get_video_segments([], "2026-06-05") == []


def test_report_revisions_without_double_counting():
    # delivery_04 has secondary-report_04 (2026-06-05, pending) and secondary-report_05 (2026-06-08, 0/28)
    # At as_of=2026-06-08, both are in history, but only secondary-report_05 is latest.
    res = get_secondary_reports(["delivery_04"], "2026-06-08")
    assert len(res["history"]) == 2
    assert len(res["latest"]) == 1
    assert res["latest"][0]["report_id"] == "secondary-report_05"
    assert res["latest"][0]["is_latest"] is True
    assert res["history"][0]["is_latest"] is False

