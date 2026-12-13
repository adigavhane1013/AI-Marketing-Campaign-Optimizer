"""Read-only Evidence Retrieval Engine for HackerRank Orchestrate December 2026."""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

DATASET_DIR = Path(__file__).resolve().parents[2] / "dataset"


def _connect_ro(db_name: str, dataset_dir: Optional[Path] = None) -> sqlite3.Connection:
    """Open a read-only SQLite connection with Row factory."""
    base = dataset_dir or DATASET_DIR
    db_path = (base / db_name).resolve()
    conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _rows_to_dicts(rows: Iterable[sqlite3.Row]) -> List[Dict[str, Any]]:
    return [dict(r) for r in rows]


def _normalize_brand_slug(brand: str) -> str:
    slug = brand.strip().lower()
    slug = slug.replace("&", "-and-")
    slug = re.sub(r"[^a-z0-9]+", "-", slug)
    return slug.strip("-")


def get_campaign_brief(
    campaign_id: str, dataset_dir: Optional[Path] = None
) -> Optional[Dict[str, Any]]:
    """Retrieve the campaign brief markdown for a campaign_id via its brand in ads.sqlite."""
    if not campaign_id:
        return None
    base = dataset_dir or DATASET_DIR
    briefs_dir = base / "campaign_briefs"

    brand: Optional[str] = None
    with _connect_ro("ads.sqlite", base) as conn:
        row = conn.execute(
            "SELECT DISTINCT brand FROM ads WHERE campaign_id = ? LIMIT 1",
            (campaign_id,),
        ).fetchone()
        if row:
            brand = row["brand"]

    if not brand or not briefs_dir.exists():
        return None

    candidates = [
        _normalize_brand_slug(brand),
        re.sub(r"[^a-z0-9]+", "", brand.lower()),
    ]
    for slug in candidates:
        candidate_path = briefs_dir / f"{slug}.md"
        if candidate_path.is_file():
            return {
                "campaign_id": campaign_id,
                "brand": brand,
                "file": candidate_path.name,
                "content": candidate_path.read_text(encoding="utf-8"),
            }
    return None


def get_case_scopes(
    case_id: str, dataset_dir: Optional[Path] = None
) -> List[Dict[str, Any]]:
    """Retrieve all scopes (both eligible and ineligible) for a case_id."""
    if not case_id:
        return []
    with _connect_ro("case_scopes.sqlite", dataset_dir) as conn:
        rows = conn.execute(
            "SELECT * FROM case_scopes WHERE case_id = ? ORDER BY scope_id",
            (case_id,),
        ).fetchall()
    return _rows_to_dicts(rows)


def get_ads(
    campaign_id: str, dataset_dir: Optional[Path] = None
) -> Dict[str, List[Dict[str, Any]]]:
    """Retrieve ads for a campaign_id, distinguishing campaign ads from peer ads."""
    if not campaign_id:
        return {"all": [], "campaign": [], "peer": []}
    with _connect_ro("ads.sqlite", dataset_dir) as conn:
        rows = conn.execute(
            "SELECT * FROM ads WHERE campaign_id = ? ORDER BY ad_id",
            (campaign_id,),
        ).fetchall()
    all_ads = _rows_to_dicts(rows)
    campaign_ads = [a for a in all_ads if a.get("ad_source") == "campaign"]
    peer_ads = [a for a in all_ads if a.get("ad_source") != "campaign"]
    return {"all": all_ads, "campaign": campaign_ads, "peer": peer_ads}


def get_deliveries(
    scope_ids: List[str], as_of: str, dataset_dir: Optional[Path] = None
) -> List[Dict[str, Any]]:
    """Retrieve delivery_report rows for scope_ids with delivery_date <= as_of."""
    if not scope_ids or not as_of:
        return []
    ph = ",".join("?" * len(scope_ids))
    with _connect_ro("delivery_report.sqlite", dataset_dir) as conn:
        rows = conn.execute(
            f"SELECT * FROM delivery_report "
            f"WHERE scope_id IN ({ph}) AND delivery_date <= ? "
            f"ORDER BY delivery_date, delivery_id",
            (*scope_ids, as_of),
        ).fetchall()
    return _rows_to_dicts(rows)


def _mark_latest_revisions(
    records: List[Dict[str, Any]], key_fields: tuple[str, ...], order_fields: tuple[str, ...]
) -> Dict[str, List[Dict[str, Any]]]:
    """Group revisions by key_fields, mark is_latest, and return both history and latest."""
    latest_by_key: Dict[tuple, Dict[str, Any]] = {}
    sorted_recs = sorted(
        records,
        key=lambda r: tuple(str(r.get(f) or "") for f in order_fields),
    )
    for rec in sorted_recs:
        rec["is_latest"] = False
        k = tuple(rec.get(f) for f in key_fields)
        latest_by_key[k] = rec
    for rec in latest_by_key.values():
        rec["is_latest"] = True
    return {
        "history": sorted_recs,
        "latest": list(latest_by_key.values()),
    }


def get_outcome_reports(
    delivery_ids: List[str], as_of: str, dataset_dir: Optional[Path] = None
) -> Dict[str, List[Dict[str, Any]]]:
    """Retrieve outcome_reports with reported_on <= as_of, handling revisions."""
    if not delivery_ids or not as_of:
        return {"history": [], "latest": []}
    ph = ",".join("?" * len(delivery_ids))
    with _connect_ro("outcome_reports.sqlite", dataset_dir) as conn:
        rows = conn.execute(
            f"SELECT * FROM outcome_reports "
            f"WHERE delivery_id IN ({ph}) AND reported_on <= ? "
            f"ORDER BY reported_on, report_id",
            (*delivery_ids, as_of),
        ).fetchall()
    return _mark_latest_revisions(
        _rows_to_dicts(rows),
        key_fields=("delivery_id", "event", "stage"),
        order_fields=("reported_on", "report_id"),
    )


def get_secondary_reports(
    delivery_ids: List[str], as_of: str, dataset_dir: Optional[Path] = None
) -> Dict[str, List[Dict[str, Any]]]:
    """Retrieve secondary_reports with reported_on <= as_of, preserving pending None."""
    if not delivery_ids or not as_of:
        return {"history": [], "latest": []}
    ph = ",".join("?" * len(delivery_ids))
    with _connect_ro("secondary_reports.sqlite", dataset_dir) as conn:
        rows = conn.execute(
            f"SELECT * FROM secondary_reports "
            f"WHERE delivery_id IN ({ph}) AND reported_on <= ? "
            f"ORDER BY reported_on, report_id",
            (*delivery_ids, as_of),
        ).fetchall()
    return _mark_latest_revisions(
        _rows_to_dicts(rows),
        key_fields=("delivery_id", "metric", "window_days"),
        order_fields=("reported_on", "report_id"),
    )


def get_ad_limits(
    scope_ids: List[str], as_of: str, dataset_dir: Optional[Path] = None
) -> Dict[str, List[Dict[str, Any]]]:
    """Retrieve ad_limits with effective_on <= as_of AND reported_on <= as_of."""
    if not scope_ids or not as_of:
        return {"history": [], "latest": []}
    ph = ",".join("?" * len(scope_ids))
    with _connect_ro("ad_limits.sqlite", dataset_dir) as conn:
        rows = conn.execute(
            f"SELECT * FROM ad_limits "
            f"WHERE scope_id IN ({ph}) AND effective_on <= ? AND reported_on <= ? "
            f"ORDER BY effective_on, reported_on, limit_id",
            (*scope_ids, as_of, as_of),
        ).fetchall()
    return _mark_latest_revisions(
        _rows_to_dicts(rows),
        key_fields=("scope_id", "ad_id"),
        order_fields=("effective_on", "reported_on", "limit_id"),
    )


def get_ab_tests(
    delivery_ids: List[str], as_of: str, dataset_dir: Optional[Path] = None
) -> List[Dict[str, Any]]:
    """Retrieve complete A/B comparison arms for any matching delivery_id with reported_on <= as_of."""
    if not delivery_ids or not as_of:
        return []
    ph = ",".join("?" * len(delivery_ids))
    with _connect_ro("ab_tests.sqlite", dataset_dir) as conn:
        comp_rows = conn.execute(
            f"SELECT DISTINCT comparison_id FROM ab_tests "
            f"WHERE delivery_id IN ({ph}) AND reported_on <= ?",
            (*delivery_ids, as_of),
        ).fetchall()
        comp_ids = [r["comparison_id"] for r in comp_rows]
        if not comp_ids:
            return []
        c_ph = ",".join("?" * len(comp_ids))
        rows = conn.execute(
            f"SELECT * FROM ab_tests "
            f"WHERE comparison_id IN ({c_ph}) AND reported_on <= ? "
            f"ORDER BY comparison_id, arm_id, delivery_id",
            (*comp_ids, as_of),
        ).fetchall()
    return _rows_to_dicts(rows)


def get_video_segments(
    delivery_ids: List[str], as_of: str, dataset_dir: Optional[Path] = None
) -> List[Dict[str, Any]]:
    """Retrieve video_segment_metrics for delivery_ids with reported_on <= as_of."""
    if not delivery_ids or not as_of:
        return []
    ph = ",".join("?" * len(delivery_ids))
    with _connect_ro("video_segment_metrics.sqlite", dataset_dir) as conn:
        rows = conn.execute(
            f"SELECT * FROM video_segment_metrics "
            f"WHERE delivery_id IN ({ph}) AND reported_on <= ? "
            f"ORDER BY delivery_id, segment_start_ms, segment_report_id",
            (*delivery_ids, as_of),
        ).fetchall()
    return _rows_to_dicts(rows)


def retrieve_case_evidence(
    request: Dict[str, Any], dataset_dir: Optional[Path] = None
) -> Dict[str, Any]:
    """Retrieve the full structured evidence package for a marketing request."""
    case_id = str(request.get("case_id", "")).strip()
    campaign_id = str(request.get("campaign_id", "")).strip()
    as_of = str(request.get("as_of", "")).strip()

    brief = get_campaign_brief(campaign_id, dataset_dir=dataset_dir)
    scopes = get_case_scopes(case_id, dataset_dir=dataset_dir)
    scope_ids = [s["scope_id"] for s in scopes]

    ads = get_ads(campaign_id, dataset_dir=dataset_dir)
    deliveries = get_deliveries(scope_ids, as_of, dataset_dir=dataset_dir)
    delivery_ids = [d["delivery_id"] for d in deliveries]

    outcome_reports = get_outcome_reports(delivery_ids, as_of, dataset_dir=dataset_dir)
    secondary_reports = get_secondary_reports(delivery_ids, as_of, dataset_dir=dataset_dir)
    ad_limits = get_ad_limits(scope_ids, as_of, dataset_dir=dataset_dir)
    ab_tests = get_ab_tests(delivery_ids, as_of, dataset_dir=dataset_dir)
    video_segments = get_video_segments(delivery_ids, as_of, dataset_dir=dataset_dir)

    return {
        "request": dict(request),
        "campaign_brief": brief,
        "scopes": scopes,
        "ads": ads,
        "deliveries": deliveries,
        "outcome_reports": outcome_reports,
        "secondary_reports": secondary_reports,
        "ad_limits": ad_limits,
        "ab_tests": ab_tests,
        "video_segments": video_segments,
    }
