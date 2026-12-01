from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

from app.core.model_registry import (
    EMBEDDING_MODEL_ID,
    TIER1_MODEL_ID,
    TIER2_MODEL_ID,
    TIER3_MODEL_ID,
    clamp_thinking_level,
    compute_cost_usd,
)
from app.core.schemas import DAGNodeSpec, DAGPlan, InferRequest
from app.router.complexity_estimator import ComplexityEstimate
from app.router.shortfall_matcher import ShortfallMatchResult, match_model

_MODEL_LATENCY_MS = {
    TIER1_MODEL_ID: 1_200,
    TIER2_MODEL_ID: 1_800,
    TIER3_MODEL_ID: 3_600,
}
_BASE_OUTPUT_TOKENS = 256
_BUDGET_OUTPUT_CAP = 128


@dataclass(frozen=True, slots=True)
class _NodeDraft:
    id: str
    kind: str
    label: str
    model_id: str | None = None
    thinking_level: str | None = None
    max_output_tokens: int | None = None
    prompt_tokens: int = 0
    est_latency_ms: int = 0


def _prompt_token_estimate(prompt: str, context_tokens: int = 0) -> int:
    return max(1, math.ceil(len(prompt) / 4)) + context_tokens


def _local_node(
    node_id: str,
    kind: str,
    label: str,
    *,
    latency_ms: int = 0,
) -> _NodeDraft:
    return _NodeDraft(
        id=node_id,
        kind=kind,
        label=label,
        est_latency_ms=latency_ms,
    )


def _generation_node(
    node_id: str,
    label: str,
    model_id: str,
    *,
    prompt_tokens: int,
    output_tokens: int = _BASE_OUTPUT_TOKENS,
    thinking_level: str | None = None,
    kind: str = "generation",
) -> _NodeDraft:
    default_level = {
        TIER1_MODEL_ID: "MINIMAL",
        TIER2_MODEL_ID: "LOW",
        TIER3_MODEL_ID: "MEDIUM",
    }[model_id]
    requested_level = thinking_level or default_level
    return _NodeDraft(
        id=node_id,
        kind=kind,
        label=label,
        model_id=model_id,
        thinking_level=clamp_thinking_level(model_id, requested_level),
        max_output_tokens=output_tokens,
        prompt_tokens=prompt_tokens,
        est_latency_ms=_MODEL_LATENCY_MS[model_id],
    )


def _node_cost(draft: _NodeDraft) -> float:
    if draft.model_id is None:
        return 0.0
    if draft.model_id == EMBEDDING_MODEL_ID:
        return compute_cost_usd(
            draft.model_id,
            prompt_tokens=draft.prompt_tokens,
            candidates_tokens=0,
        )
    if draft.max_output_tokens is None:
        raise ValueError(f"Generative node {draft.id} needs an output token limit")
    return compute_cost_usd(
        draft.model_id,
        prompt_tokens=draft.prompt_tokens,
        candidates_tokens=draft.max_output_tokens,
        thoughts_tokens=draft.max_output_tokens // 4,
    )


def _materialize(draft: _NodeDraft) -> DAGNodeSpec:
    return DAGNodeSpec(
        id=draft.id,
        kind=draft.kind,
        label=draft.label,
        model_id=draft.model_id,
        thinking_level=draft.thinking_level,
        max_output_tokens=draft.max_output_tokens,
        est_cost_usd=_node_cost(draft),
        est_latency_ms=draft.est_latency_ms,
    )


def _verifier_model(primary_model: str) -> str:
    if primary_model == TIER3_MODEL_ID:
        return TIER2_MODEL_ID
    if primary_model == TIER2_MODEL_ID:
        return TIER1_MODEL_ID
    return TIER2_MODEL_ID


def _verification_required(
    request: InferRequest, estimate: ComplexityEstimate
) -> bool:
    return (
        request.tau <= 0.05
        or estimate.capabilities.needs_verification >= 0.50
        or request.force_adversarial_check
    )


def _draft_path(
    request: InferRequest,
    estimate: ComplexityEstimate,
    match: ShortfallMatchResult,
) -> tuple[str, str, list[_NodeDraft]]:
    flags = estimate.layer1_flags
    capabilities = estimate.capabilities
    tokens = _prompt_token_estimate(request.prompt)
    context_tokens = _prompt_token_estimate(request.prompt, context_tokens=128)
    verify = _verification_required(request, estimate)

    multimodal = (
        request.media_id is not None
        or flags.get("HAS_IMAGE") == 1.0
        or flags.get("HAS_AUDIO") == 1.0
        or capabilities.multimodal >= 0.70
    )
    search = (
        estimate.preferred_tool == "search"
        or flags.get("NEEDS_FRESHNESS") == 1.0
    )
    python = estimate.preferred_tool == "python" or (
        capabilities.tool_use >= 0.60
        and (flags.get("HAS_MATH") == 1.0 or flags.get("HAS_CODE") == 1.0)
    )
    rag = (
        capabilities.needs_rag >= 0.55
        or flags.get("CORPUS_KEYWORD_HIT") == 1.0
    )
    high_stakes = (
        match.selected_model == TIER3_MODEL_ID
        or (flags.get("HIGH_RISK_DOMAIN") == 1.0 and request.tau <= 0.05)
        or capabilities.needs_verification >= 0.65
        or request.force_adversarial_check
    )

    if multimodal:
        pathway = "multimodal_native"
        primary_model = match.selected_model
        nodes = [
            _local_node("estimate", "estimator", "Capability estimation"),
            _local_node("multimodal_intake", "media_intake", "Native media intake", latency_ms=40),
            _generation_node(
                "multimodal_generate",
                "Multimodal generation",
                primary_model,
                prompt_tokens=tokens + 128,
            ),
        ]
        if verify:
            verifier_model = _verifier_model(primary_model)
            nodes.append(
                _generation_node(
                    "verify",
                    "Cross-tier multimodal verification",
                    verifier_model,
                    prompt_tokens=context_tokens,
                    output_tokens=160,
                    thinking_level="MINIMAL"
                    if verifier_model == TIER1_MODEL_ID
                    else "LOW",
                    kind="verification",
                )
            )
    elif search:
        pathway = "tool_search"
        primary_model = (
            TIER2_MODEL_ID
            if match.selected_tier_index < 1
            else match.selected_model
        )
        verifier_model = _verifier_model(primary_model)
        nodes = [
            _local_node("estimate", "estimator", "Capability estimation"),
            _generation_node(
                "search_grounding",
                "Isolated Search grounding",
                primary_model,
                prompt_tokens=tokens,
                kind="search_tool",
            ),
            _generation_node(
                "verify",
                "Cross-tier search verification",
                verifier_model,
                prompt_tokens=context_tokens,
                output_tokens=160,
                thinking_level="MINIMAL"
                if verifier_model == TIER1_MODEL_ID
                else "LOW",
                kind="verification",
            ),
        ]
    elif python:
        pathway = "tool_python"
        primary_model = (
            TIER2_MODEL_ID
            if match.selected_tier_index < 1
            else match.selected_model
        )
        nodes = [
            _local_node("estimate", "estimator", "Capability estimation"),
            _generation_node(
                "code_gen",
                "Code generation",
                primary_model,
                prompt_tokens=tokens,
                output_tokens=384,
            ),
            _local_node(
                "python_sandbox",
                "tool",
                "Isolated Python sandbox",
                latency_ms=5_000,
            ),
            _generation_node(
                "synthesize",
                "Result synthesis",
                primary_model,
                prompt_tokens=context_tokens,
            ),
        ]
        if verify:
            verifier_model = _verifier_model(primary_model)
            nodes.append(
                _generation_node(
                    "verify",
                    "Cross-tier numerical verification",
                    verifier_model,
                    prompt_tokens=context_tokens,
                    output_tokens=160,
                    thinking_level="MINIMAL"
                    if verifier_model == TIER1_MODEL_ID
                    else "LOW",
                    kind="verification",
                )
            )
    elif rag:
        pathway = "hybrid_rag"
        primary_model = match.selected_model
        verifier_model = _verifier_model(primary_model)
        nodes = [
            _local_node("estimate", "estimator", "Capability estimation"),
            _NodeDraft(
                id="hybrid_rag",
                kind="retrieval",
                label="Hybrid dense and lexical retrieval",
                model_id=EMBEDDING_MODEL_ID,
                prompt_tokens=tokens,
                est_latency_ms=150,
            ),
            _generation_node(
                "generate",
                "Grounded response generation",
                primary_model,
                prompt_tokens=context_tokens,
            ),
            _generation_node(
                "verify",
                "Cross-tier RAG faithfulness audit",
                verifier_model,
                prompt_tokens=context_tokens + 128,
                output_tokens=160,
                thinking_level="MINIMAL"
                if verifier_model == TIER1_MODEL_ID
                else "LOW",
                kind="verification",
            ),
        ]
    elif high_stakes:
        pathway = "high_stakes_verified"
        primary_model = (
            TIER3_MODEL_ID
            if match.selected_model == TIER3_MODEL_ID
            or (
                flags.get("HIGH_RISK_DOMAIN") == 1.0
                and request.tau <= 0.05
            )
            else match.selected_model
        )
        verifier_model = _verifier_model(primary_model)
        frontier_level = "HIGH" if request.tau <= 0.01 else "MEDIUM"
        nodes = [
            _local_node("estimate", "estimator", "Capability estimation"),
            _generation_node(
                "generate_frontier",
                "Frontier response generation",
                primary_model,
                prompt_tokens=tokens,
                output_tokens=384,
                thinking_level=frontier_level,
            ),
            _generation_node(
                "verify_independent",
                "Independent cross-tier audit",
                verifier_model,
                prompt_tokens=context_tokens,
                output_tokens=192,
                thinking_level="MINIMAL"
                if verifier_model == TIER1_MODEL_ID
                else "LOW",
                kind="verification",
            ),
        ]
    else:
        pathway = "fast_direct"
        primary_model = match.selected_model
        nodes = [
            _local_node("estimate", "estimator", "Capability estimation"),
            _generation_node(
                "generate",
                "Direct response generation",
                primary_model,
                prompt_tokens=tokens,
            ),
        ]

    nodes.append(
        _local_node(
            "confidence_check",
            "confidence",
            "Deterministic confidence check",
            latency_ms=1,
        )
    )
    return pathway, primary_model, nodes


def _apply_budget_guard(
    drafts: list[_NodeDraft], max_cost_usd: float
) -> tuple[list[_NodeDraft], bool]:
    initial_cost = sum(_node_cost(draft) for draft in drafts)
    if initial_cost <= max_cost_usd:
        return drafts, False

    tightened: list[_NodeDraft] = []
    for draft in drafts:
        if draft.thinking_level is None or draft.model_id is None:
            tightened.append(draft)
            continue
        minimum_level = (
            "MINIMAL" if draft.model_id == TIER1_MODEL_ID else "LOW"
        )
        tightened.append(
            replace(
                draft,
                thinking_level=clamp_thinking_level(
                    draft.model_id, minimum_level
                ),
                max_output_tokens=min(
                    draft.max_output_tokens or _BUDGET_OUTPUT_CAP,
                    _BUDGET_OUTPUT_CAP,
                ),
            )
        )
    return tightened, True


def compile_dag(
    request: InferRequest,
    estimate: ComplexityEstimate,
    match: ShortfallMatchResult | None = None,
) -> DAGPlan:
    match_result = (
        match
        if match is not None
        else match_model(estimate.capabilities, tau=request.tau)
    )
    pathway, primary_model, drafts = _draft_path(
        request, estimate, match_result
    )
    drafts, budget_tightened = _apply_budget_guard(
        drafts, request.max_cost_usd
    )
    nodes = [_materialize(draft) for draft in drafts]
    edges = [
        (nodes[index].id, nodes[index + 1].id)
        for index in range(len(nodes) - 1)
    ]

    verifier_nodes = [
        node
        for node in nodes
        if node.id in {"verify", "verify_independent"}
    ]
    primary_node = next(
        node
        for node in nodes
        if node.model_id == primary_model and node.thinking_level is not None
    )
    shortfall_margin = match_result.shortfall_margin
    decisions: dict[str, Any] = {
        "selected_model": primary_model,
        "use_rag": pathway == "hybrid_rag",
        "use_multimodal": pathway == "multimodal_native",
        "tool_type": (
            "search"
            if pathway == "tool_search"
            else "python"
            if pathway == "tool_python"
            else "none"
        ),
        "use_verifier": bool(verifier_nodes),
        "verifier_model": verifier_nodes[0].model_id if verifier_nodes else None,
        "budget_allocated_usd": min(
            request.max_cost_usd,
            sum(node.est_cost_usd for node in nodes),
        ),
        "max_latency_ms": request.max_latency_ms,
        "thinking_level": primary_node.thinking_level,
        "max_output_tokens": primary_node.max_output_tokens,
        "stop_confidence_threshold": (
            0.68
            if request.tau >= 0.10
            else 0.78
            if request.tau >= 0.03
            else 0.85
        ),
        "max_escalations": 1,
        "shortfall_scores": match_result.shortfall_scores,
        "shortfall_margin": shortfall_margin,
        "budget_tightened": budget_tightened,
    }
    estimated_cost = sum(node.est_cost_usd for node in nodes)
    estimated_latency = sum(node.est_latency_ms for node in nodes)
    return DAGPlan(
        pathway=pathway,
        selected_model=primary_model,
        tau=match_result.tau,
        nodes=nodes,
        edges=edges,
        decisions=decisions,
        est_cost_usd=estimated_cost,
        est_latency_ms=estimated_latency,
    )
