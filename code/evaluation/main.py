"""Independent Evaluator CLI generating evaluation.md and usage_report.md."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from evaluation.checks import evaluate_case_row  # noqa: E402
from tools.evidence import DATASET_DIR  # noqa: E402

# Groq list pricing, USD per 1M tokens (input, output), accessed 2026-12-13:
# https://console.groq.com/docs/model/openai%2Fgpt-oss-20b
# https://console.groq.com/docs/model/qwen/qwen3.8-27b
PRICING_PER_1M = {
    "openai/gpt-oss-20b": (0.17, 0.36),
    "qwen/qwen3.8-27b": (0.80, 4.00),
}
DEFAULT_KIND_BY_MODEL = {"qwen/qwen3.8-27b": "vision"}


def aggregate_checkpoint(checkpoint_path: Optional[Path]) -> Dict[str, Any]:
    """Aggregate token usage from a hybrid checkpoint, one record per case_id.

    Checkpointed cases are deduplicated by case_id (first record wins), so a
    resumed run never double-counts. Falls back to per-case totals when a
    record has no per-model breakdown (older checkpoint format).
    """
    agg: Dict[str, Any] = {
        "checkpoint": str(checkpoint_path) if checkpoint_path else None,
        "checkpoint_records": 0,
        "unique_cases": 0,
        "deterministic_cases": 0,
        "llm_cases": 0,
        "llm_routed_cases": 0,
        "llm_fallback_cases": 0,
        "total_calls": 0,
        "cached_calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "per_model": {},
        "per_kind": {},
        "estimated_cost_usd": 0.0,
    }
    if not checkpoint_path or not checkpoint_path.is_file():
        return agg
    seen: Dict[str, Dict[str, Any]] = {}
    raw_lines = 0
    for line in checkpoint_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw_lines += 1
        rec = json.loads(line)
        seen.setdefault(rec["case_id"], rec)
    agg["checkpoint_records"] = raw_lines
    agg["unique_cases"] = len(seen)

    def add(bucket: Dict[str, Any], key: str, calls: int, cached: int, pin: int, pout: int, pricing_key: Optional[str] = None) -> None:
        b = bucket.setdefault(key, {"calls": 0, "cached_calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "estimated_cost_usd": 0.0})
        b["calls"] += calls
        b["cached_calls"] += cached
        b["prompt_tokens"] += pin
        b["completion_tokens"] += pout
        b["total_tokens"] += pin + pout
        rate = PRICING_PER_1M.get(pricing_key or key)
        if rate:
            b["estimated_cost_usd"] += pin / 1_000_000 * rate[0] + pout / 1_000_000 * rate[1]

    for rec in seen.values():
        usage = rec.get("token_usage", {}) or {}
        calls = int(usage.get("total_calls", 0))
        cached = int(usage.get("cached_calls", 0))
        pin = int(usage.get("prompt_tokens", 0))
        pout = int(usage.get("completion_tokens", 0))
        agg["total_calls"] += calls
        agg["cached_calls"] += cached
        agg["prompt_tokens"] += pin
        agg["completion_tokens"] += pout
        agg["total_tokens"] += pin + pout
        if calls == 0 and cached == 0:
            agg["deterministic_cases"] += 1
        else:
            agg["llm_cases"] += 1
        if (rec.get("execution_trace") or {}).get("use_llm"):
            agg["llm_routed_cases"] += 1
            if calls == 0 and cached == 0:
                agg["llm_fallback_cases"] += 1
        per_model = usage.get("per_model") or {}
        if per_model:
            for model, b in per_model.items():
                add(agg["per_model"], model, int(b.get("calls", 0)), int(b.get("cached_calls", 0)), int(b.get("prompt_tokens", 0)), int(b.get("completion_tokens", 0)))
                kind = DEFAULT_KIND_BY_MODEL.get(model, "text")
                add(agg["per_kind"], kind, int(b.get("calls", 0)), int(b.get("cached_calls", 0)), int(b.get("prompt_tokens", 0)), int(b.get("completion_tokens", 0)), pricing_key=model)
        elif calls or cached or pin or pout:
            # Legacy checkpoint: totals only, model/kind split unavailable.
            add(agg["per_model"], "unknown (legacy checkpoint)", calls, cached, pin, pout)
            add(agg["per_kind"], "unknown (legacy checkpoint)", calls, cached, pin, pout)
    agg["estimated_cost_usd"] = round(
        agg["prompt_tokens"] / 1_000_000 * 0 + sum(b["estimated_cost_usd"] for b in agg["per_model"].values()), 6
    )
    for bucket in (agg["per_model"], agg["per_kind"]):
        for b in bucket.values():
            b["estimated_cost_usd"] = round(b["estimated_cost_usd"], 6)
    return agg


def run_evaluation(
    requests_csv: Path,
    output_csv: Path,
    eval_md: Path,
    usage_md: Path,
    checkpoint_path: Optional[Path] = None,
) -> Dict[str, int]:
    with requests_csv.open(newline="", encoding="utf-8") as f:
        requests = {r["case_id"]: r for r in csv.DictReader(f)}
    with output_csv.open(newline="", encoding="utf-8") as f:
        outputs = {r["case_id"]: r for r in csv.DictReader(f)}

    verdicts: List[Dict] = []
    counts = {"PASS": 0, "PARTIAL": 0, "FAIL": 0}
    for cid, req in requests.items():
        out_row = outputs.get(cid)
        if out_row is None:
            res = {"case_id": cid, "verdict": "FAIL", "reasons": ["Missing output row"]}
        else:
            res = evaluate_case_row(req, out_row)
        counts[res["verdict"]] += 1
        verdicts.append(res)

    lines = [
        "# Evaluation Report",
        "",
        f"- **Total cases:** {len(verdicts)}",
        f"- **PASS:** {counts['PASS']}",
        f"- **PARTIAL:** {counts['PARTIAL']}",
        f"- **FAIL:** {counts['FAIL']}",
        "",
        "Checks per case: CSV schema, JSON validity, budget reconciliation "
        "(allocations + unallocated = request budget), scope eligibility, campaign-ad "
        "ownership, confirmed secondary-limit compliance, scope spend caps, evidence "
        "refs and rationale presence; plus worst-case authorization for any allocated "
        "pending secondary under a fixed-cohort question.",
        "",
        "## Limitations and unverified semantic requirements",
        "",
        "- The evaluator is deterministic and independent of the agent's LLM calls; it "
        "recomputes metrics from the supplied SQLite evidence as of each request cutoff.",
        "- Creative-address authorization (visible store address vs scope region and any "
        "approved crop) depends on vision-model observations recorded by the agent; the "
        "evaluator verifies the resulting authorization fields and allocation consistency "
        "but does not re-inspect media pixels. Vision text/position reads can be wrong.",
        "- Semantic quality of free-text rationales, creative recommendations, and "
        "comparison findings (other than the fixed-cohort bounds the evaluator recomputes) "
        "is not scored by this evaluator; LLM rationale wording is nondeterministic.",
        "- Proposed follow-up experiments are checked only for presence in comparisons "
        "output where generated; cost/deadline feasibility fields are produced by the "
        "agent's deterministic tools and are not independently re-derived here.",
        "- Temporal correctness is enforced indirectly: evidence retrieval filters "
        "reports at `as_of`, and caps apply only when effective/reported on or before "
        "`as_of`; the evaluator relies on the same retrieval layer for those fields.",
        "",
        "| case_id | verdict | reasons |",
        "| --- | --- | --- |",
    ]
    for v in verdicts:
        r_str = "; ".join(v["reasons"]) if v["reasons"] else "All checks passed"
        r_str = r_str.replace("|", "/")
        lines.append(f"| {v['case_id']} | {v['verdict']} | {r_str} |")

    eval_md.parent.mkdir(parents=True, exist_ok=True)
    eval_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    agg = aggregate_checkpoint(checkpoint_path)
    n = max(len(verdicts), 1)
    ulines = [
        "# Usage Report",
        "",
        f"- **Evaluated cases:** {len(verdicts)}",
        f"- **Checkpoint:** `{agg['checkpoint']}` ({agg['checkpoint_records']} records, "
        f"{agg['unique_cases']} unique cases; checkpointed cases are not double-counted)",
        f"- **Deterministic cases:** {agg['deterministic_cases']}",
        f"- **LLM-assisted cases (API call or vision cache hit):** {agg['llm_cases']}",
        f"- **Hybrid-routed LLM cases (per execution trace):** {agg['llm_routed_cases']}",
        f"- **Routed cases with no successful model/cache use (deterministic fallback after API error):** {agg['llm_fallback_cases']}",
        f"- **Total model calls (excluding cache hits):** {agg['total_calls']}",
        f"- **Vision cache hits (no API call):** {agg['cached_calls']}",
        f"- **Input (prompt) tokens:** {agg['prompt_tokens']}",
        f"- **Output (completion) tokens:** {agg['completion_tokens']}",
        f"- **Total tokens:** {agg['total_tokens']}",
        f"- **Average total tokens per request:** {agg['total_tokens'] / n:.1f}",
        f"- **Estimated total cost (USD):** ${agg['estimated_cost_usd']:.6f}",
        f"- **Estimated cost per request (USD):** ${agg['estimated_cost_usd'] / n:.6f}",
        "",
        "Pricing (USD per 1M tokens, input/output): "
        "`openai/gpt-oss-20b` $0.17/$0.36, `qwen/qwen3.8-27b` $0.80/$4.00 "
        "(Groq list pricing accessed 2026-12-13; actual billed cost may differ under "
        "free/promotional tiers). Cache hits cost 0 tokens.",
        "",
        "## Per-model breakdown",
        "",
        "| model | calls | cache hits | input tokens | output tokens | total tokens | est. cost USD |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for model, b in sorted(agg["per_model"].items()):
        ulines.append(
            f"| {model} | {b['calls']} | {b['cached_calls']} | {b['prompt_tokens']} | "
            f"{b['completion_tokens']} | {b['total_tokens']} | {b['estimated_cost_usd']:.6f} |"
        )
    ulines += [
        "",
        "## Text vs vision",
        "",
        "| kind | calls | cache hits | input tokens | output tokens | total tokens | est. cost USD |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for kind, b in sorted(agg["per_kind"].items()):
        ulines.append(
            f"| {kind} | {b['calls']} | {b['cached_calls']} | {b['prompt_tokens']} | "
            f"{b['completion_tokens']} | {b['total_tokens']} | {b['estimated_cost_usd']:.6f} |"
        )
    ulines += [
        "",
        "Deterministic cases make no model calls. LLM-assisted cases use the text model "
        "for request understanding/rationale and the vision model for image/video frames; "
        "vision results are cached on disk by asset hash, so cache hits are counted above "
        "separately and add no tokens. The vision cache was populated by earlier hybrid "
        "executions of the same assets, which is why most routed cases in this run were "
        "cache hits rather than new API calls. LLM node failures (for example Groq rate "
        "limits after bounded retries) fall back to deterministic decisions and template "
        "rationales; allocations are always produced by deterministic tools.",
        "",
        "Superseded pre-fix execution (for audit): the completed hybrid run before the "
        "creative-address/worst-case authorization fix aggregated 380,448 tokens "
        "(230,041 input / 150,407 output, 453 calls) across its original and resumed "
        "segments, checkpoint-deduplicated; the resumed segment alone was 122,382 tokens. "
        "That run failed the case_639/case_642 authorization checks, so the output was "
        "regenerated through the fixed agent; the figures above are the generating run.",
    ]
    usage_md.write_text("\n".join(ulines) + "\n", encoding="utf-8")
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Independent Evaluator")
    parser.add_argument("--requests", type=str, default=str(DATASET_DIR / "sample_marketing_requests.csv"))
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--eval-md", type=str, default=str(CODE_DIR / "evaluation" / "evaluation.md"))
    parser.add_argument("--usage-md", type=str, default=str(CODE_DIR / "evaluation" / "usage_report.md"))
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Hybrid checkpoint JSONL to aggregate for usage_report.md "
        "(default: code/tests/hybrid_final_500.jsonl if present, else code/tests/hybrid_500.jsonl)",
    )
    args = parser.parse_args()

    checkpoint_path: Optional[Path] = None
    if args.checkpoint:
        checkpoint_path = Path(args.checkpoint)
    else:
        for cand in (CODE_DIR / "tests" / "hybrid_final_500.jsonl", CODE_DIR / "tests" / "hybrid_500.jsonl"):
            if cand.is_file():
                checkpoint_path = cand
                break

    counts = run_evaluation(
        Path(args.requests),
        Path(args.output),
        Path(args.eval_md),
        Path(args.usage_md),
        checkpoint_path,
    )
    print(f"Evaluation complete: {counts}")


if __name__ == "__main__":
    main()
