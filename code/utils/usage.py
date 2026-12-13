"""Token usage and latency tracking."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class UsageTracker:
    """Tracks token counts, call counts, and latency per model."""

    calls: List[Dict[str, Any]] = field(default_factory=list)

    def record(
        self,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        latency_s: float,
        cached: bool = False,
        kind: str = "text",
    ) -> None:
        self.calls.append(
            {
                "model": model,
                "kind": kind,
                "prompt_tokens": int(prompt_tokens),
                "completion_tokens": int(completion_tokens),
                "total_tokens": int(prompt_tokens) + int(completion_tokens),
                "latency_s": round(float(latency_s), 4),
                "cached": cached,
            }
        )

    def summary(self) -> Dict[str, Any]:
        total_in = sum(c["prompt_tokens"] for c in self.calls)
        total_out = sum(c["completion_tokens"] for c in self.calls)
        total_lat = sum(c["latency_s"] for c in self.calls)
        per_model: Dict[str, Any] = {}
        per_kind: Dict[str, Any] = {}
        for c in self.calls:
            for bucket, key in ((per_model, c["model"]), (per_kind, c.get("kind") or "text")):
                b = bucket.setdefault(
                    key,
                    {
                        "calls": 0,
                        "cached_calls": 0,
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "total_tokens": 0,
                    },
                )
                if c.get("cached"):
                    b["cached_calls"] += 1
                else:
                    b["calls"] += 1
                    b["prompt_tokens"] += c["prompt_tokens"]
                    b["completion_tokens"] += c["completion_tokens"]
                    b["total_tokens"] += c["total_tokens"]
        return {
            "total_calls": sum(1 for c in self.calls if not c.get("cached")),
            "cached_calls": sum(1 for c in self.calls if c["cached"]),
            "prompt_tokens": total_in,
            "completion_tokens": total_out,
            "total_tokens": total_in + total_out,
            "total_latency_s": round(total_lat, 4),
            "per_model": per_model,
            "per_kind": per_kind,
        }
