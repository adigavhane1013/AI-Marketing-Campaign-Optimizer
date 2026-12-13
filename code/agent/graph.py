"""LangGraph 10-node workflow for the marketing decision agent."""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Optional

from langgraph.graph import END, StateGraph

from agent.prompts import RATIONALE_PROMPT, UNDERSTAND_REQUEST_PROMPT
from agent.state import AgentState
from schemas import OutputRow
from tools.allocator import allocate_budget as run_allocator
from tools.comparisons import analyze_ab_comparisons, propose_experiment
from tools.constraints import evaluate_all_candidates
from tools.creative import (
    analyze_image_address,
    analyze_image_asset,
    analyze_video_asset,
    build_creative_recommendations,
    evaluate_address_authorization,
)
from tools.evidence import retrieve_case_evidence
from tools.metrics import compute_candidate_metrics, parse_fixed_cohort_uncertainty
from utils.cache import PersistentCache
from utils.llm import GroqLLMClient, parse_json_response
from utils.tracing import CaseTrace
from utils.usage import UsageTracker


def _get_llm(state: AgentState) -> Optional[GroqLLMClient]:
    if not state.get("use_llm", False):
        return None
    tracker = state.get("tracker")
    try:
        return GroqLLMClient(tracker=tracker)
    except Exception:
        return None


def understand_request_node(state: AgentState) -> Dict[str, Any]:
    req = state["request"]
    q = str(req.get("question", ""))
    ql = q.lower()
    reqs: Dict[str, Any] = {
        "needs_creative_analysis": any(k in ql for k in ("video", "shot", "timestamp", "image", "creative", "parlour", "address", "frame")),
        "needs_ab_comparison": any(k in ql for k in ("comparison", "a/b", "ab ", "arm", "test", "confound")),
        "needs_experiment_proposal": any(k in ql for k in ("propose", "test", "experiment", "opening-shot", "opening shot")),
        "subquestions": [q],
    }
    llm = _get_llm(state)
    if llm is not None:
        try:
            raw = llm.chat_text(
                [{"role": "user", "content": UNDERSTAND_REQUEST_PROMPT.format(question=q)}],
                max_tokens=300,
            )
            parsed = parse_json_response(raw)
            if isinstance(parsed, dict):
                for k in ("needs_creative_analysis", "needs_ab_comparison", "needs_experiment_proposal"):
                    if k in parsed:
                        reqs[k] = bool(parsed[k])
                if isinstance(parsed.get("subquestions"), list) and parsed["subquestions"]:
                    reqs["subquestions"] = [str(s) for s in parsed["subquestions"]]
        except Exception:
            pass
    return {"requirements": reqs}


def retrieve_evidence_node(state: AgentState) -> Dict[str, Any]:
    ev = retrieve_case_evidence(state["request"])
    return {"evidence": ev}


def calculate_metrics_node(state: AgentState) -> Dict[str, Any]:
    cands = compute_candidate_metrics(state["evidence"])
    return {"candidate_metrics": cands}


def analyze_creatives_node(state: AgentState) -> Dict[str, Any]:
    ev = state["evidence"]
    req = state["request"]
    reqs = state.get("requirements", {})
    question = str(req.get("question", ""))
    ql = question.lower()
    address_triggered = "address visible" in ql and "no other store address" in ql
    if not reqs.get("needs_creative_analysis", False) and not address_triggered:
        return {"creative_observations": [], "creative_recommendations": [], "creative_authorizations": {}}

    observations: List[Dict[str, Any]] = []
    recs: List[Dict[str, Any]] = []
    vid_segs = ev.get("video_segments", [])
    if vid_segs:
        first_seg = vid_segs[0]
        recs.append(
            build_creative_recommendations(
                ad={"ad_id": ev["deliveries"][0]["ad_id"] if ev.get("deliveries") else ""},
                scope_id=ev["deliveries"][0]["scope_id"] if ev.get("deliveries") else "",
                element="opening_shot",
                recommendation="Test an alternative opening shot in the 0-3000ms segment.",
                observed_evidence=f"Playbacks dropped from {first_seg['playbacks_at_start']} to {first_seg['playbacks_at_end']} in 0-3000ms.",
                evidence_ids=[first_seg["segment_report_id"], first_seg["delivery_id"]],
                timestamp_ms=int(first_seg["segment_end_ms"]),
            )
        )

    llm = _get_llm(state)
    auth_by_ad: Dict[str, Dict[str, Any]] = {}
    if llm is not None:
        cache = PersistentCache()
        scopes_by_id = {s["scope_id"]: s for s in ev.get("scopes", [])}
        ads_by_id = {a["ad_id"]: a for a in ev.get("ads", {}).get("all", [])}
        # Candidate ads (from deliveries) when the address rule triggers;
        # otherwise keep the bounded first-two campaign ads.
        if address_triggered:
            seen_ads: List[Dict[str, Any]] = []
            seen_ids = set()
            for d in ev.get("deliveries", []):
                ad = ads_by_id.get(d["ad_id"])
                if ad and ad["ad_id"] not in seen_ids:
                    seen_ids.add(ad["ad_id"])
                    seen_ads.append(ad)
            target_ads = seen_ads
        else:
            target_ads = ev.get("ads", {}).get("campaign", [])[:2]
        media_obs: Dict[str, Dict[str, Any]] = {}
        media_addr: Dict[str, Dict[str, Any]] = {}
        for ad in target_ads:
            media_path = str(ad.get("media_path") or "").strip()
            if not media_path:
                continue
            try:
                if media_path.lower().endswith(".mp4"):
                    ts = [int(s["segment_start_ms"]) for s in vid_segs[:3]] or [0, 3000]
                    observations.append(analyze_video_asset(media_path, ts, llm, cache=cache))
                elif media_path.lower().endswith((".jpg", ".jpeg", ".png")):
                    if media_path not in media_obs:
                        media_obs[media_path] = analyze_image_asset(media_path, llm, cache=cache)
                    observations.append(media_obs[media_path])
                    if address_triggered and media_path not in media_addr:
                        media_addr[media_path] = analyze_image_address(media_path, llm, cache=cache)
            except Exception as exc:
                observations.append({"media_path": media_path, "error": str(exc)})

        if address_triggered:
            # Region per ad from its eligible delivery scope (fallback: any delivery scope).
            region_by_ad: Dict[str, str] = {}
            scope_by_ad: Dict[str, str] = {}
            for d in ev.get("deliveries", []):
                sc = scopes_by_id.get(d["scope_id"], {})
                if sc.get("eligible") == 1 and d["ad_id"] not in region_by_ad:
                    region_by_ad[d["ad_id"]] = str(sc.get("region", ""))
                    scope_by_ad[d["ad_id"]] = d["scope_id"]
            for d in ev.get("deliveries", []):
                region_by_ad.setdefault(d["ad_id"], str(scopes_by_id.get(d["scope_id"], {}).get("region", "")))
                scope_by_ad.setdefault(d["ad_id"], d["scope_id"])
            rec_done_media: set = set()
            for ad in target_ads:
                media_path = str(ad.get("media_path") or "").strip()
                if not media_path.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue
                addr_obs = (media_addr.get(media_path) or {}).get("observed", {})
                img_obs = (media_obs.get(media_path) or {}).get("observed", {})
                visible = img_obs.get("visible_text", []) if isinstance(img_obs, dict) else []
                vert = addr_obs.get("address_vertical_start_pct") if isinstance(addr_obs, dict) else None
                try:
                    vert_f = float(vert) if vert is not None else None
                except Exception:
                    vert_f = None
                auth = evaluate_address_authorization(
                    question=question,
                    scope_region=region_by_ad.get(ad["ad_id"], ""),
                    address_text=str(addr_obs.get("address_text", "")) if isinstance(addr_obs, dict) else "",
                    address_vertical_start_pct=vert_f,
                    visible_lines=[str(v) for v in visible],
                )
                auth["media_path"] = media_path
                auth["evidence_ids"] = [ad["ad_id"], scope_by_ad.get(ad["ad_id"], "")]
                auth_by_ad[ad["ad_id"]] = auth
                if media_path not in rec_done_media:
                    rec_done_media.add(media_path)
                    if auth.get("authorized") and auth.get("mode") == "approved_crop_removes_other_address":
                        change = (
                            f"Display only the top {auth['approved_crop_top_pct']}% of the storefront image "
                            f"(address starts at ~{vert_f}%), removing the other store address "
                            f"'{auth.get('address_text')}'; keep copy and CTA unchanged."
                        )
                    elif auth.get("authorized"):
                        continue
                    else:
                        change = (
                            f"Do not run this storefront image in full: the visible address "
                            f"'{auth.get('address_text')}' is not the {auth.get('scope_region')} location, "
                            "and no crop or alternate artwork is approved for this flight."
                        )
                    rec = build_creative_recommendations(
                        ad={"ad_id": ad["ad_id"]},
                        scope_id=scope_by_ad.get(ad["ad_id"], ""),
                        element="storefront_image_address",
                        recommendation=change,
                        observed_evidence=f"Visible address: {auth.get('address_text')} (starts ~{vert_f}% from top).",
                        evidence_ids=auth["evidence_ids"],
                    )
                    rec["proposed_change"] = change
                    rec["reference"] = auth.get("address_text")
                    recs.append(rec)
    elif address_triggered:
        # Fail-safe: address rule cannot be verified without vision.
        for d in ev.get("deliveries", []):
            auth_by_ad[d["ad_id"]] = {
                "triggered": True,
                "authorized": False,
                "mode": "address_unverified_no_vision",
                "scope_region": "",
                "address_text": None,
                "evidence_ids": [d["ad_id"], d["scope_id"]],
            }

    return {
        "creative_observations": observations,
        "creative_recommendations": recs,
        "creative_authorizations": auth_by_ad,
    }


def analyze_comparisons_node(state: AgentState) -> Dict[str, Any]:
    ev = state["evidence"]
    if not ev.get("ab_tests"):
        return {"comparisons": []}
    by_del: Dict[str, Dict[str, Any]] = {}
    for c in state.get("candidate_metrics", []):
        for did in c.get("delivery_ids", []):
            by_del[did] = c
    comps = analyze_ab_comparisons(ev, by_del)
    req = state["request"]
    limit_pct = (
        float(req["secondary_limit_pct"]) if req.get("secondary_limit_pct") not in (None, "") else None
    )
    unc = parse_fixed_cohort_uncertainty(str(req.get("question", "")), req.get("secondary_operator"), limit_pct)
    if unc:
        for comp in comps:
            comp["uncertainty_bounds"] = unc
            comp["finding"] = (
                f"Fixed-cohort secondary bounds: best case {unc['best_case_rate_pct']}%, "
                f"worst case {unc['worst_case_rate_pct']}% (limit {unc['limit_pct']}%, "
                f"additional adverse events tolerated: {unc['additional_adverse_events_allowed']}). "
                f"Worst case {'meets' if unc['worst_case_meets_limit'] else 'exceeds'} the limit, "
                "so today's authorization "
                f"{'allows' if unc['worst_case_meets_limit'] else 'does not allow'} the pending variant."
            )
    return {"comparisons": comps}


def validate_constraints_node(state: AgentState) -> Dict[str, Any]:
    evaluated = evaluate_all_candidates(
        state["candidate_metrics"],
        state["evidence"],
        creative_authorizations=state.get("creative_authorizations") or {},
    )
    return {"evaluated_candidates": evaluated}


def allocate_budget_node(state: AgentState) -> Dict[str, Any]:
    req = state["request"]
    plan = run_allocator(
        state["evaluated_candidates"],
        budget_usd=float(req["budget_usd"]),
        objective=str(req.get("objective", "cost_per_outcome")),
    )
    formatted_allocs = [
        {
            "ad_variant_id": a["ad_id"],
            "scope": {"scope_id": a["scope_id"]},
            "allocation_usd": a["spend_usd"],
        }
        for a in plan["allocations"]
    ]
    return {
        "allocations": formatted_allocs,
        "unallocated_budget_usd": plan["unallocated_usd"],
    }


def propose_experiments_node(state: AgentState) -> Dict[str, Any]:
    reqs = state.get("requirements", {})
    if not reqs.get("needs_experiment_proposal", False):
        return {"proposed_experiments": []}
    req = state["request"]
    rem = float(state.get("unallocated_budget_usd", 0.0))
    if rem <= 0:
        return {"proposed_experiments": []}
    arm_spend = round(rem / 2.0, 2)
    prop = propose_experiment(
        name="Follow-up creative test",
        varied_element="opening_shot",
        held_fixed=["copy", "cta", "audience", "placement"],
        arm_a_spend_usd=arm_spend,
        arm_b_spend_usd=arm_spend,
        one_time_fee_usd=0.0,
        remaining_budget_usd=rem,
        as_of=str(req["as_of"]),
        decision_deadline=str(req["decision_deadline"]),
        delivery_days=1,
        reporting_days=1,
        decision_rule="Adopt treatment if primary metric improves and secondary constraint holds.",
    )
    return {"proposed_experiments": [prop]}


def generate_decision_node(state: AgentState) -> Dict[str, Any]:
    req = state["request"]
    ev_refs: List[str] = []
    for c in state.get("evaluated_candidates", []):
        ev_refs.extend(c.get("constraint", {}).get("evidence_ids", []))
    for comp in state.get("comparisons", []):
        ev_refs.append(comp["comparison_id"])
    for rec in state.get("creative_recommendations", []):
        ev_refs.extend(rec.get("evidence_ids", []))
    ev_refs = sorted(set(ev_refs))

    decision_metrics = []
    for c in state.get("evaluated_candidates", []):
        entry: Dict[str, Any] = {
            "ad_id": c["ad_id"],
            "scope_id": c["scope_id"],
            "cost_per_outcome": c["cost_per_outcome"],
            "secondary_rate_pct": c["secondary_rate_pct"],
            "secondary_status": c["secondary_status"],
            "meets_limit": c["meets_limit"],
            "qualified": c["constraint"]["qualified"],
        }
        if c.get("uncertainty_bounds"):
            entry["uncertainty_bounds"] = c["uncertainty_bounds"]
        if c.get("creative_authorization", {}).get("triggered"):
            entry["creative_authorization"] = c["creative_authorization"]
        decision_metrics.append(entry)

    allocs = state.get("allocations", [])
    unalloc = float(state.get("unallocated_budget_usd", 0.0))
    rationale = (
        f"Allocated ${round(float(req['budget_usd']) - unalloc, 2):.2f} across "
        f"{len(allocs)} qualified candidate(s) under {req.get('objective')} with "
        f"${unalloc:.2f} unallocated. Evidence refs: {', '.join(ev_refs[:8])}."
    )
    gate_notes: List[str] = []
    for c in state.get("evaluated_candidates", []):
        unc = c.get("uncertainty_bounds")
        if unc:
            gate_notes.append(
                f"Pending secondary for {c['ad_id']}: fixed-cohort best {unc['best_case_rate_pct']}%, "
                f"worst {unc['worst_case_rate_pct']}% vs {unc['limit_pct']}% limit "
                f"({unc['additional_adverse_events_allowed']} additional adverse events tolerated); "
                f"worst-case authorization {'granted' if unc['worst_case_meets_limit'] else 'denied'}."
            )
        auth = c.get("creative_authorization") or {}
        if auth.get("triggered"):
            gate_notes.append(
                f"Creative address for {c['ad_id']}: mode={auth.get('mode')}, "
                f"address='{auth.get('address_text')}', authorized={auth.get('authorized')}."
            )
    if gate_notes:
        rationale = rationale + " " + " ".join(gate_notes)

    llm = _get_llm(state)
    if llm is not None:
        try:
            prompt = RATIONALE_PROMPT.format(
                question=req.get("question", ""),
                allocations=json.dumps(allocs),
                unallocated_budget_usd=unalloc,
                comparisons=json.dumps(state.get("comparisons", [])),
                evidence_refs=ev_refs,
                gate_notes=" ".join(gate_notes),
            )
            llm_rationale = llm.chat_text([{"role": "user", "content": prompt}], max_tokens=400)
            if llm_rationale:
                rationale = llm_rationale
                if gate_notes:
                    rationale = rationale.rstrip() + " " + " ".join(gate_notes)
        except Exception:
            pass

    row = OutputRow(
        case_id=str(req["case_id"]),
        allocations=allocs,
        unallocated_budget_usd=unalloc,
        decision_metrics=decision_metrics,
        creative_recommendations=state.get("creative_recommendations", []),
        comparisons=state.get("comparisons", []),
        evidence_refs=ev_refs,
        rationale=rationale,
    )
    return {
        "evidence_refs": ev_refs,
        "rationale": rationale,
        "output_row": row.to_csv_dict(),
    }


def validate_output_node(state: AgentState) -> Dict[str, Any]:
    req = state["request"]
    errors: List[str] = []
    budget = round(float(req["budget_usd"]), 2)
    alloc_sum = round(sum(float(a["allocation_usd"]) for a in state.get("allocations", [])), 2)
    unalloc = round(float(state.get("unallocated_budget_usd", 0.0)), 2)
    if round(alloc_sum + unalloc, 2) != budget:
        errors.append(f"Budget reconciliation mismatch: {alloc_sum} + {unalloc} != {budget}")
    return {"validation_errors": errors}


def _traced(name: str, fn):
    def wrapper(state: AgentState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        out = fn(state)
        out = dict(out)
        nodes = list(state.get("trace_nodes", []))
        nodes.append({"node": name, "duration_s": round(time.perf_counter() - t0, 4)})
        out["trace_nodes"] = nodes
        return out

    return wrapper


def build_agent_graph():
    graph = StateGraph(AgentState)
    graph.add_node("understand_request", _traced("understand_request", understand_request_node))
    graph.add_node("retrieve_evidence", _traced("retrieve_evidence", retrieve_evidence_node))
    graph.add_node("calculate_metrics", _traced("calculate_metrics", calculate_metrics_node))
    graph.add_node("analyze_creatives", _traced("analyze_creatives", analyze_creatives_node))
    graph.add_node("analyze_comparisons", _traced("analyze_comparisons", analyze_comparisons_node))
    graph.add_node("validate_constraints", _traced("validate_constraints", validate_constraints_node))
    graph.add_node("allocate_budget", _traced("allocate_budget", allocate_budget_node))
    graph.add_node("propose_experiments", _traced("propose_experiments", propose_experiments_node))
    graph.add_node("generate_decision", _traced("generate_decision", generate_decision_node))
    graph.add_node("validate_output", _traced("validate_output", validate_output_node))

    graph.set_entry_point("understand_request")
    graph.add_edge("understand_request", "retrieve_evidence")
    graph.add_edge("retrieve_evidence", "calculate_metrics")
    graph.add_edge("calculate_metrics", "analyze_creatives")
    graph.add_edge("analyze_creatives", "analyze_comparisons")
    graph.add_edge("analyze_comparisons", "validate_constraints")
    graph.add_edge("validate_constraints", "allocate_budget")
    graph.add_edge("allocate_budget", "propose_experiments")
    graph.add_edge("propose_experiments", "generate_decision")
    graph.add_edge("generate_decision", "validate_output")
    graph.add_edge("validate_output", END)
    return graph.compile()


def run_case(request: Dict[str, Any], use_llm: bool = False) -> AgentState:
    app = build_agent_graph()
    tracker = UsageTracker()
    t0 = time.perf_counter()
    result = app.invoke({"request": request, "use_llm": use_llm, "tracker": tracker})
    usage_summary = tracker.summary()
    result["token_usage"] = usage_summary
    trace = CaseTrace(case_id=str(request.get("case_id", "")))
    for n in result.get("trace_nodes", []):
        trace.record_node(n.get("node", ""), float(n.get("duration_s", 0.0)))
    trace.evidence_ids = list(result.get("evidence_refs", []))
    trace.validation_errors = list(result.get("validation_errors", []))
    trace.usage = usage_summary
    trace_dict = trace.to_dict()
    trace_dict.update(
        {
            "duration_s": round(time.perf_counter() - t0, 4),
            "requirements": result.get("requirements", {}),
            "candidate_count": len(result.get("candidate_metrics", [])),
            "allocations": result.get("allocations", []),
            "unallocated_budget_usd": result.get("unallocated_budget_usd"),
            "creative_authorizations": result.get("creative_authorizations", {}),
            "comparison_ids": [c.get("comparison_id") for c in result.get("comparisons", [])],
            "creative_recommendation_count": len(result.get("creative_recommendations", [])),
            "use_llm": bool(result.get("use_llm", False)),
        }
    )
    # CaseTrace started_at defaults to construction time; duration_s above is authoritative.
    trace_dict.pop("total_duration_s", None)
    result["execution_trace"] = trace_dict
    return result
