"""Pydantic output schemas matching dataset/output_json.md."""

from __future__ import annotations

import json
from typing import Any, Dict, List
from pydantic import BaseModel, Field


CSV_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


class OutputRow(BaseModel):
    case_id: str
    allocations: List[Dict[str, Any]] = Field(default_factory=list)
    unallocated_budget_usd: float = 0.0
    decision_metrics: List[Dict[str, Any]] = Field(default_factory=list)
    creative_recommendations: List[Dict[str, Any]] = Field(default_factory=list)
    comparisons: List[Dict[str, Any]] = Field(default_factory=list)
    evidence_refs: List[str] = Field(default_factory=list)
    rationale: str = ""

    def to_csv_dict(self) -> Dict[str, Any]:
        return {
            "case_id": self.case_id,
            "allocations_json": json.dumps(self.allocations, separators=(",", ":"), ensure_ascii=False),
            "unallocated_budget_usd": round(float(self.unallocated_budget_usd), 2),
            "decision_metrics_json": json.dumps(self.decision_metrics, separators=(",", ":"), ensure_ascii=False),
            "creative_recommendations_json": json.dumps(self.creative_recommendations, separators=(",", ":"), ensure_ascii=False),
            "comparisons_json": json.dumps(self.comparisons, separators=(",", ":"), ensure_ascii=False),
            "evidence_refs_json": json.dumps(self.evidence_refs, separators=(",", ":"), ensure_ascii=False),
            "rationale": self.rationale,
        }
