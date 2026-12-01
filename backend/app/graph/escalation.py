from __future__ import annotations

import math
import time
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.core.model_registry import (
    TIER1_MODEL_ID,
    TIER2_MODEL_ID,
    TIER3_MODEL_ID,
    clamp_thinking_level,
    compute_cost_usd,
)
from app.graph.state import NeuroRouteState

NEXT_TIER_MAP: dict[str, str | None] = {
    TIER1_MODEL_ID: TIER2_MODEL_ID,
    TIER2_MODEL_ID: TIER3_MODEL_ID,
    TIER3_MODEL_ID: None,
}


class EscalationDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    should_escalate: bool
    from_model: str
    target_model: str | None = None
    target_thinking_level: str | None = None
    target_max_output_tokens: int | None = None
    current_cost_usd: float
    est_next_cost_usd: float = 0.0
    elapsed_ms: float
    budget_downgraded: bool = False
    termination_reason: Literal[
        "confident_pass",
        "escalate_next_tier",
        "escalated_resolved",
        "max_tier_reached",
        "budget_capped",
        "latency_capped",
    ]
    reasons: list[str] = Field(default_factory=list)


def _confidence_reasons(state: NeuroRouteState) -> list[str]:
    confidence_eval = state.get("confidence_eval")
    if confidence_eval is None:
        return []
    reasons = list(confidence_eval.breakdown.reasons)
    if confidence_eval.verifier_result is not None:
        reasons.extend(confidence_eval.verifier_result.reasoning_gaps)
    return reasons


def _estimate_next_cost(
    model_id: str,
    prompt_tokens: int,
    max_output_tokens: int,
) -> float:
    return compute_cost_usd(
        model_id,
        prompt_tokens=prompt_tokens,
        candidates_tokens=max_output_tokens // 2,
        thoughts_tokens=300 if model_id == TIER3_MODEL_ID else 150,
    )


def decide_escalation(
    state: NeuroRouteState,
    *,
    elapsed_ms: float | None = None,
) -> EscalationDecision:
    primary_model = state["primary_model"]
    request = state["request"]
    confidence_eval = state.get("confidence_eval")
    threshold = float(
        state["dag_plan"].decisions.get("stop_confidence_threshold", 0.78)
    )
    current_cost_usd = sum(
        node.usage.cost_usd
        for node in state.get("nodes", [])
        if node.usage is not None
    )
    if elapsed_ms is None:
        started_at_ms = state.get("started_at_ms")
        elapsed_ms = (
            max(0.0, time.perf_counter() * 1000.0 - started_at_ms)
            if started_at_ms is not None
            else 0.0
        )
    reasons = _confidence_reasons(state)

    def stop(
        termination_reason: Literal[
            "confident_pass",
            "escalated_resolved",
            "max_tier_reached",
            "budget_capped",
            "latency_capped",
        ],
        reason: str,
        *,
        est_next_cost_usd: float = 0.0,
    ) -> EscalationDecision:
        return EscalationDecision(
            should_escalate=False,
            from_model=primary_model,
            current_cost_usd=current_cost_usd,
            est_next_cost_usd=est_next_cost_usd,
            elapsed_ms=elapsed_ms,
            termination_reason=termination_reason,
            reasons=[*reasons, reason],
        )

    if confidence_eval is None or (
        not confidence_eval.breakdown.should_escalate
        and confidence_eval.breakdown.composite_score >= threshold
    ):
        return stop("confident_pass", "Confidence threshold passed.")

    if state.get("escalations_used", 0) >= 1:
        return stop(
            "escalated_resolved",
            "The one-hop escalation limit has already been reached.",
        )

    next_model = NEXT_TIER_MAP.get(primary_model)
    if next_model is None:
        return stop(
            "max_tier_reached",
            "No higher model tier is available.",
        )

    if elapsed_ms >= request.max_latency_ms:
        return stop(
            "latency_capped",
            "The request latency budget has been exhausted.",
        )

    prompt = build_escalation_prompt(state)
    prompt_tokens = max(1, math.ceil(len(prompt) / 4))
    thinking_level = clamp_thinking_level(next_model, "MEDIUM")
    max_output_tokens = 1024
    est_next_cost_usd = _estimate_next_cost(
        next_model,
        prompt_tokens,
        max_output_tokens,
    )
    budget_downgraded = False
    if current_cost_usd + est_next_cost_usd > request.max_cost_usd:
        thinking_level = clamp_thinking_level(next_model, "LOW")
        max_output_tokens = 640 if next_model == TIER3_MODEL_ID else 512
        est_next_cost_usd = _estimate_next_cost(
            next_model,
            prompt_tokens,
            max_output_tokens,
        )
        if current_cost_usd + est_next_cost_usd > request.max_cost_usd:
            return stop(
                "budget_capped",
                "The next-tier estimate exceeds the remaining cost budget.",
                est_next_cost_usd=est_next_cost_usd,
            )
        budget_downgraded = True
        reasons.append("Escalation output budget downgraded to fit the cost cap.")

    return EscalationDecision(
        should_escalate=True,
        from_model=primary_model,
        target_model=next_model,
        target_thinking_level=thinking_level,
        target_max_output_tokens=max_output_tokens,
        current_cost_usd=current_cost_usd,
        est_next_cost_usd=est_next_cost_usd,
        elapsed_ms=elapsed_ms,
        budget_downgraded=budget_downgraded,
        termination_reason="escalate_next_tier",
        reasons=reasons,
    )


def build_escalation_prompt(state: NeuroRouteState) -> str:
    sections = [
        "Independently solve the user's request. Treat the prior answer as "
        "untrusted and verify each material claim.",
        f"Original user prompt:\n{state['request'].prompt}",
    ]
    rag_result = state.get("rag_result")
    if rag_result is not None and rag_result.chunks:
        passages = "\n\n".join(
            f"[{chunk.doc_id}] {chunk.title} — {chunk.section}\n{chunk.text}"
            for chunk in rag_result.chunks
        )
        sections.append(f"Already-retrieved RAG passages:\n{passages}")

    sandbox_result = state.get("sandbox_result")
    if sandbox_result is not None:
        sections.append(
            "Already-executed Python sandbox result:\n"
            f"stdout:\n{sandbox_result.stdout}\n"
            f"stderr:\n{sandbox_result.stderr}"
        )

    search_result = state.get("search_result")
    if search_result is not None:
        citation_lines = "\n".join(
            f"- {citation.title}: {citation.url}"
            for citation in search_result.citations
        )
        sections.append(
            "Already-retrieved Google Search result:\n"
            f"{search_result.text}\n"
            f"Citations:\n{citation_lines or '(none)'}"
        )

    sections.append(
        f"Rejected Tier-N draft from {state['primary_model']}:\n"
        f"{state.get('draft_answer', '')}"
    )
    confidence_eval = state.get("confidence_eval")
    if confidence_eval is not None:
        verifier_result = confidence_eval.verifier_result
        reasoning_gaps = (
            verifier_result.reasoning_gaps if verifier_result is not None else []
        )
        sections.append(
            "Verifier reasoning gaps:\n"
            f"{reasoning_gaps or '(none reported)'}"
        )
        sections.append(
            "Confidence reasons:\n"
            f"{confidence_eval.breakdown.reasons or '(none reported)'}"
        )
    sections.append(
        "Do not repeat errors from the rejected draft. Derive the answer "
        "independently, use the supplied evidence and tool results without "
        "rerunning paid tools, and deliver a corrected, verified response."
    )
    return "\n\n".join(sections)
