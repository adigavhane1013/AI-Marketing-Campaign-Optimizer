"""Structured per-case execution tracing (never logs credentials)."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class CaseTrace:
    case_id: str
    nodes: List[Dict[str, Any]] = field(default_factory=list)
    evidence_ids: List[str] = field(default_factory=list)
    validation_errors: List[str] = field(default_factory=list)
    usage: Dict[str, Any] = field(default_factory=dict)
    started_at: float = field(default_factory=time.perf_counter)

    def record_node(self, name: str, duration_s: float, summary: Optional[Dict[str, Any]] = None) -> None:
        self.nodes.append(
            {
                "node": name,
                "duration_s": round(float(duration_s), 4),
                "summary": summary or {},
            }
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "case_id": self.case_id,
            "total_duration_s": round(time.perf_counter() - self.started_at, 4),
            "nodes": self.nodes,
            "evidence_ids": sorted(set(self.evidence_ids)),
            "validation_errors": self.validation_errors,
            "usage": self.usage,
        }

    def save(self, trace_dir: Path) -> Path:
        trace_dir.mkdir(parents=True, exist_ok=True)
        out = trace_dir / f"{self.case_id}.json"
        out.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        return out
