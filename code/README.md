# HackerRank Orchestrate — Marketing Decision Agent

## Architecture

- `tools/evidence.py`: Read-only SQLite evidence retrieval with `as_of` cutoff
  filtering and report-revision handling (latest report per delivery/metric).
- `tools/metrics.py`: Deterministic metric calculations (`cost_per_outcome`,
  `secondary_metric_pct`, `net_contribution`, cohort best/worst-case bounds, and
  fixed-cohort uncertainty parsing from the request question).
- `tools/constraints.py`: Eligibility, campaign-ad ownership, metric
  availability, threshold, spend-cap, zero-cap, worst-case uncertainty, and
  creative-address authorization checks.
- `tools/allocator.py`: Deterministic budget optimization across
  `cost_per_outcome`, `max_confirmed_outcomes`, and `net_value` objectives.
- `tools/creative.py` and `tools/comparisons.py`: OpenCV frame extraction,
  cached Qwen Vision image/video/address analysis, A/B arm aggregation
  (isolated vs confounded), and experiment cost/deadline proposals.
- `agent/graph.py`: 10-node LangGraph workflow
  (understand → retrieve → metrics → creatives → comparisons → constraints →
  allocate → propose experiments → decision → validate). Every node is timed
  into a per-case execution trace.
- `evaluation/main.py` + `evaluation/checks.py`: Independent evaluator that
  re-derives evidence, budgets, eligibility, caps, and confirmed/worst-case
  secondary compliance from the supplied dataset, and aggregates token usage
  from the run checkpoint.

## Setup

Requires Python 3.10. From the repository root:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r code\requirements.txt
Copy-Item code\.env.example code\.env   # then set GROQ_API_KEY in code\.env
```

Model configuration comes from `code/.env` (see `code/.env.example`):
`TEXT_MODEL=openai/gpt-oss-20b` (text) and `VISION_MODEL=qwen/qwen3.8-27b`
(vision), both via Groq. Never commit `code/.env`.

## Reproduce the submitted output

The submitted `output.csv` (repository root, 500 scored cases) was generated
with selective hybrid routing: deterministic allocation for every case, plus
LLM/vision calls only for cases whose question needs creative inspection,
comparison, experiment, or uncertainty reasoning:

```powershell
.\.venv\Scripts\python.exe code\main.py --scored --hybrid --token-budget 500000 --checkpoint code\tests\hybrid_final_500.jsonl --output output.csv
```

Checkpointing: each completed case is appended to the checkpoint JSONL
(`case_id`, `output_row`, `token_usage`, `execution_trace`). Re-running with
the same checkpoint resumes from checkpointed rows without re-calling models
for those cases, and their tokens are not double-counted (case IDs are
deduplicated; the token budget continues from the checkpointed total).
Delete the checkpoint file for a fresh full run.

Caching: vision analyses are cached in `code/.cache/` keyed by asset bytes,
model, and prompt version. Cache hits make no API call, cost 0 tokens, and
are reported separately in the usage report. Delete `code/.cache/` to force
fresh vision calls.

Then regenerate the evaluation and usage reports:

```powershell
.\.venv\Scripts\python.exe code\evaluation\main.py --requests dataset\marketing_requests.csv --output output.csv --checkpoint code\tests\hybrid_final_500.jsonl
```

This writes `code/evaluation/evaluation.md` (one verdict per scored case) and
`code/evaluation/usage_report.md` (full-run token/cost aggregation from the
checkpoint, deduplicated by case).

## Tests and benchmark

```powershell
.\.venv\Scripts\pytest.exe code\tests -v
.\.venv\Scripts\python.exe code\tests/benchmark_samples.py
```

The benchmark checks the deterministic pipeline against all 37 worked sample
plans (exact allocation matches).

## How comparisons are used

Completed A/B results from `ab_tests.sqlite` are aggregated per arm
(spend, impressions, clicks, qualifying outcomes, secondary counts) and
pooled across an arm's deliveries. The agent reports whether the effect is
isolated or confounded, the secondary-rate difference, and the relative
cost-per-outcome change, and only credits a single creative element when the
comparison holds audience, placement, and offer fixed. When evidence is
insufficient, a follow-up experiment is proposed with both arm costs, any
one-time fee, budget fit after the recommended rollout, and delivery +
reporting time checked against the decision deadline. Proposed-test cost is
never subtracted from `unallocated_budget_usd`.

## Authorization gates (generalized)

- **Worst-case uncertainty:** when a request supplies a fixed cohort
  (denominator, adjudicated count, unresolved count, observed adverse events,
  at most one additional adverse event per unresolved case), the agent
  computes best/worst-case secondary rates and the number of additional
  adverse events tolerated. A pending variant is authorized only if its
  worst case satisfies the secondary limit; the bounds are reported in
  `decision_metrics_json` and `comparisons_json`.
- **Creative address:** when a request conditions spend on the address
  visible in the creative, vision reads the printed address and its vertical
  position. Rollout is authorized only if the creative shows the correct
  (scope-region) location, shows no store address, or an approved crop
  (e.g. top N%) removes the other address. Otherwise the candidate is
  disqualified and the budget stays unallocated.

## Evaluator

`evaluation/checks.py` independently verifies, per scored case: output schema
and JSON validity, budget reconciliation, scope eligibility, campaign-ad
ownership, confirmed secondary-limit compliance, pending-secondary worst-case
authorization, scope spend caps, and presence of evidence refs/rationale.
Read the Limitations section of the generated `evaluation.md`: creative
address reads, free-text rationale/comparison semantics, and proposed-test
feasibility are not independently re-derived by the evaluator.

## Cost and nondeterminism

- Groq list pricing used for estimates (USD per 1M tokens, input/output):
  `openai/gpt-oss-20b` $0.17/$0.36, `qwen/qwen3.8-27b` $0.80/$4.00 (accessed
  2026-12-13). Actual billed cost may differ under free/promotional tiers.
- Deterministic cases (no model calls) reproduce exactly. LLM-assisted
  cases call the text model at temperature 0.0 for request understanding
  and rationale wording, and the vision model for creative reads; model
  outputs can still vary between runs, so rationale text and vision reads
  (and therefore the checkpoint token totals) may differ on reproduction.
  Allocations are produced by deterministic tools (metrics, constraints,
  allocator) and are not written by the LLM.
- The hybrid token budget (`--token-budget`, default 500000) caps total
  tokens across the run including resumed checkpoint tokens; cases beyond
  the budget fall back to deterministic decisions.
