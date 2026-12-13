"""CLI entry point for the HackerRank Orchestrate marketing decision agent."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent.graph import run_case  # noqa: E402
from schemas import CSV_COLUMNS  # noqa: E402
from tools.evidence import DATASET_DIR  # noqa: E402


def _requires_llm(question: str) -> bool:
    q = question.lower()
    keywords = (
        "image", "photo", "still", "parlour", "address", "storefront", "sign",
        "video", "shot", "timestamp", "frame", "second",
        "comparison", "a/b", "ab ", "propose", "experiment",
        "worst-case", "best-case", "pending", "counterfactual", "uncertainty",
    )
    return any(k in q for k in keywords)


def _load_requests(csv_path: Path, case_ids: List[str] | None, limit: int | None) -> List[Dict]:
    with csv_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if case_ids:
        wanted = set(case_ids)
        rows = [r for r in rows if r["case_id"] in wanted]
    if limit is not None:
        rows = rows[:limit]
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run HackerRank Orchestrate Marketing Decision Agent")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--sample", action="store_true", help="Run on dataset/sample_marketing_requests.csv")
    group.add_argument("--scored", action="store_true", help="Run on dataset/marketing_requests.csv")
    parser.add_argument("--case-id", type=str, nargs="*", default=None, help="Run specific case_id(s)")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of requests")
    parser.add_argument("--output", type=str, default=None, help="Output CSV path")
    parser.add_argument("--use-llm", action="store_true", help="Enable Groq LLM calls for all cases")
    parser.add_argument("--hybrid", action="store_true", help="Selective LLM routing for complex cases")
    parser.add_argument("--token-budget", type=int, default=500000, help="Max total tokens for hybrid/LLM run")
    parser.add_argument("--checkpoint", type=str, default=None, help="JSONL checkpoint file for resume")
    args = parser.parse_args()

    in_path = DATASET_DIR / ("sample_marketing_requests.csv" if args.sample else "marketing_requests.csv")
    out_path = Path(args.output) if args.output else (
        CODE_DIR.parent / ("sample_agent_output.csv" if args.sample else "output.csv")
    )

    ckpt_path = Path(args.checkpoint) if args.checkpoint else None
    completed: Dict[str, Dict] = {}
    tokens_used = 0
    if ckpt_path and ckpt_path.is_file():
        for line in ckpt_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                if rec["case_id"] in completed:
                    continue  # never double-count a checkpointed case
                completed[rec["case_id"]] = rec["output_row"]
                tokens_used += int(rec.get("token_usage", {}).get("total_tokens", 0))

    requests = _load_requests(in_path, args.case_id, args.limit)
    out_rows = []

    for req in requests:
        cid = req["case_id"]
        if cid in completed:
            out_rows.append(completed[cid])
            continue

        if args.use_llm:
            use_llm = tokens_used < args.token_budget
        elif args.hybrid:
            use_llm = _requires_llm(req.get("question", "")) and (tokens_used < args.token_budget)
        else:
            use_llm = False

        res = run_case(req, use_llm=use_llm)
        usage = res.get("token_usage", {})
        tokens_used += int(usage.get("total_tokens", 0))
        out_rows.append(res["output_row"])

        if ckpt_path:
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            with ckpt_path.open("a", encoding="utf-8") as cf:
                cf.write(json.dumps({"case_id": cid, "output_row": res["output_row"], "token_usage": usage, "execution_trace": res.get("execution_trace", {})}, ensure_ascii=False) + "\n")

        if args.hybrid or args.use_llm:
            mode = "hybrid_llm" if use_llm else "deterministic"
            print(
                f"{cid} | mode={mode} | calls={usage.get('total_calls', 0)} | "
                f"in={usage.get('prompt_tokens', 0)} out={usage.get('completion_tokens', 0)} | "
                f"allocs={res['output_row']['allocations_json']} | errors={res['validation_errors']}"
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(out_rows)

    print(f"Processed {len(out_rows)} case(s) -> {out_path} (total_tokens={tokens_used})")


if __name__ == "__main__":
    main()
