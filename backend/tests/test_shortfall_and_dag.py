from __future__ import annotations

import json
import random
from typing import Any, Literal

import pytest

from app.core.model_registry import (
    EMBEDDING_MODEL_ID,
    TIER1_MODEL_ID,
    TIER2_MODEL_ID,
    TIER3_MODEL_ID,
)
from app.core.schemas import CapabilityVector, DAGPlan, InferRequest
from app.router.complexity_estimator import (
    HEAD_NAMES,
    LAYER1_FEATURE_NAMES,
    ComplexityEstimate,
)
from app.router.dag_compiler import compile_dag
from app.router.shortfall_matcher import (
    CAPABILITY_WEIGHTS,
    GENERATIVE_TIERS,
    TAU_PRESETS,
    compute_shortfall,
    match_model,
    route_ladder,
)

_CANONICAL_WORKLOADS: dict[str, tuple[CapabilityVector, tuple[float, ...]]] = {
    "easy_direct": (
        CapabilityVector(
            reasoning=0.10,
            coding=0.10,
            tool_use=0.10,
            multimodal=0.10,
            needs_rag=0.0,
            needs_verification=0.0,
        ),
        (0.0, 0.0, 0.0),
    ),
    "hybrid_rag": (
        CapabilityVector(
            reasoning=0.65,
            coding=0.20,
            tool_use=0.25,
            multimodal=0.10,
            needs_rag=0.80,
            needs_verification=0.20,
        ),
        (0.0455, 0.0, 0.0),
    ),
    "python_computation": (
        CapabilityVector(
            reasoning=0.40,
            coding=0.95,
            tool_use=0.90,
            multimodal=0.10,
            needs_rag=0.0,
            needs_verification=0.20,
        ),
        (0.1525, 0.0255, 0.0),
    ),
    "live_search": (
        CapabilityVector(
            reasoning=0.30,
            coding=0.20,
            tool_use=0.95,
            multimodal=0.10,
            needs_rag=0.10,
            needs_verification=0.10,
        ),
        (0.07, 0.018, 0.002),
    ),
    "native_multimodal": (
        CapabilityVector(
            reasoning=0.20,
            coding=0.10,
            tool_use=0.10,
            multimodal=0.95,
            needs_rag=0.0,
            needs_verification=0.20,
        ),
        (0.054, 0.014, 0.0),
    ),
    "high_stakes": (
        CapabilityVector(
            reasoning=0.99,
            coding=0.20,
            tool_use=0.10,
            multimodal=0.10,
            needs_rag=0.0,
            needs_verification=0.90,
        ),
        (0.1645, 0.0665, 0.0105),
    ),
}
_EXPECTED_TIER_LADDERS = {
    "easy_direct": (0, 0, 0),
    "hybrid_rag": (0, 1, 1),
    "python_computation": (1, 1, 2),
    "live_search": (0, 1, 2),
    "native_multimodal": (0, 1, 2),
    "high_stakes": (1, 2, 2),
}


def _estimate(
    capabilities: CapabilityVector,
    *,
    preferred_tool: Literal["none", "python", "search"] = "none",
    flag_overrides: dict[str, float] | None = None,
) -> ComplexityEstimate:
    flags = {name: 0.0 for name in LAYER1_FEATURE_NAMES}
    flags.update(flag_overrides or {})
    return ComplexityEstimate(
        layer_used=2,
        capabilities=capabilities,
        raw_probabilities={name: 0.2 for name in HEAD_NAMES},
        layer1_flags=flags,
        preferred_tool=preferred_tool,
        override_reasons=[],
        estimator_latency_ms=2.0,
    )


def _assert_valid_graph(plan: DAGPlan) -> None:
    node_ids = [node.id for node in plan.nodes]
    assert len(node_ids) == len(set(node_ids))
    assert plan.edges == list(zip(node_ids, node_ids[1:]))
    assert all(source in node_ids and target in node_ids for source, target in plan.edges)
    assert sum(node.est_cost_usd for node in plan.nodes) == pytest.approx(
        plan.est_cost_usd
    )
    assert sum(node.est_latency_ms for node in plan.nodes) == plan.est_latency_ms


def test_shortfall_arithmetic_and_monotonic_ladder_for_six_workloads() -> None:
    assert CAPABILITY_WEIGHTS == {
        "reasoning": 0.35,
        "coding": 0.25,
        "tool_use": 0.20,
        "multimodal": 0.20,
    }
    assert TAU_PRESETS == {"Eco": 0.14, "Bal": 0.04, "Perf": 0.01}
    assert GENERATIVE_TIERS == (TIER1_MODEL_ID, TIER2_MODEL_ID, TIER3_MODEL_ID)

    for workload, (capabilities, expected_scores) in _CANONICAL_WORKLOADS.items():
        actual_scores = tuple(
            compute_shortfall(capabilities, model_id)
            for model_id in GENERATIVE_TIERS
        )
        assert actual_scores == pytest.approx(expected_scores), workload
        ladder = route_ladder(capabilities)
        actual_tiers = tuple(
            ladder[preset].selected_tier_index
            for preset in ("Eco", "Bal", "Perf")
        )
        assert actual_tiers == _EXPECTED_TIER_LADDERS[workload]

    example_caps = _CANONICAL_WORKLOADS["hybrid_rag"][0]
    example = match_model(example_caps, tau=0.04)
    print(
        "SAMPLE SHORTFALL:",
        json.dumps(example.shortfall_scores, sort_keys=True),
    )
    print(
        "SAMPLE LADDER:",
        json.dumps(
            {
                name: {
                    "tier": result.selected_tier_index,
                    "model": result.selected_model,
                }
                for name, result in route_ladder(example_caps).items()
            }
        ),
    )


def test_randomized_capability_vectors_keep_ladder_monotonic() -> None:
    rng = random.Random(42)
    for _ in range(25):
        capabilities = CapabilityVector(
            reasoning=rng.random(),
            coding=rng.random(),
            tool_use=rng.random(),
            multimodal=rng.random(),
            needs_rag=rng.random(),
            needs_verification=rng.random(),
        )
        ladder = route_ladder(capabilities)
        assert (
            ladder["Eco"].selected_tier_index
            <= ladder["Bal"].selected_tier_index
            <= ladder["Perf"].selected_tier_index
        )


def test_tau_clamping_fail_open_and_shortfall_margin() -> None:
    high_needs = CapabilityVector(
        reasoning=1.0,
        coding=1.0,
        tool_use=1.0,
        multimodal=1.0,
        needs_rag=0.0,
        needs_verification=0.0,
    )
    failed_open = match_model(high_needs, tau=-1.0)
    assert failed_open.tau == 0.0
    assert failed_open.failed_open is True
    assert failed_open.eligible_models == []
    assert failed_open.selected_model == TIER3_MODEL_ID
    assert failed_open.shortfall_margin == 0.0
    assert match_model(high_needs, tau=1.0).tau == 0.30

    hybrid_caps = _CANONICAL_WORKLOADS["hybrid_rag"][0]
    balanced = match_model(hybrid_caps, tau=0.04)
    assert balanced.selected_model == TIER2_MODEL_ID
    assert balanced.shortfall_margin == pytest.approx(0.0055)


@pytest.mark.parametrize(
    ("pathway", "capabilities", "preferred_tool", "flags", "request_options"),
    [
        (
            "fast_direct",
            CapabilityVector(
                reasoning=0.1,
                coding=0.1,
                tool_use=0.1,
                multimodal=0.1,
                needs_rag=0.0,
                needs_verification=0.0,
            ),
            "none",
            {},
            {"tau": 0.14},
        ),
        (
            "hybrid_rag",
            CapabilityVector(
                reasoning=0.2,
                coding=0.1,
                tool_use=0.1,
                multimodal=0.1,
                needs_rag=0.8,
                needs_verification=0.2,
            ),
            "none",
            {"CORPUS_KEYWORD_HIT": 1.0},
            {"tau": 0.14},
        ),
        (
            "tool_python",
            CapabilityVector(
                reasoning=0.4,
                coding=0.7,
                tool_use=0.8,
                multimodal=0.1,
                needs_rag=0.0,
                needs_verification=0.6,
            ),
            "python",
            {"HAS_MATH": 1.0},
            {"tau": 0.04},
        ),
        (
            "tool_search",
            CapabilityVector(
                reasoning=0.2,
                coding=0.1,
                tool_use=0.8,
                multimodal=0.1,
                needs_rag=0.0,
                needs_verification=0.1,
            ),
            "search",
            {"NEEDS_FRESHNESS": 1.0},
            {"tau": 0.14},
        ),
        (
            "multimodal_native",
            CapabilityVector(
                reasoning=0.2,
                coding=0.1,
                tool_use=0.1,
                multimodal=0.8,
                needs_rag=0.0,
                needs_verification=0.6,
            ),
            "none",
            {"HAS_IMAGE": 1.0},
            {"tau": 0.04, "media_id": "upload-1"},
        ),
        (
            "high_stakes_verified",
            CapabilityVector(
                reasoning=0.99,
                coding=0.2,
                tool_use=0.1,
                multimodal=0.1,
                needs_rag=0.0,
                needs_verification=0.9,
            ),
            "none",
            {"HIGH_RISK_DOMAIN": 1.0},
            {"tau": 0.04},
        ),
    ],
)
def test_all_six_pathways_compile_connected_dags_and_decisions(
    pathway: str,
    capabilities: CapabilityVector,
    preferred_tool: Literal["none", "python", "search"],
    flags: dict[str, float],
    request_options: dict[str, Any],
) -> None:
    request = InferRequest(prompt="Review this representative routing request.", **request_options)
    estimate = _estimate(
        capabilities,
        preferred_tool=preferred_tool,
        flag_overrides=flags,
    )
    matched = match_model(capabilities, tau=request.tau)
    plan = compile_dag(request, estimate, matched)

    assert plan.pathway == pathway
    _assert_valid_graph(plan)
    assert plan.nodes[0].id == "estimate"
    assert plan.nodes[-1].id == "confidence_check"
    assert plan.selected_model == plan.decisions["selected_model"]
    assert plan.decisions["selected_model"]
    assert plan.decisions["use_rag"] is (pathway == "hybrid_rag")
    assert plan.decisions["use_multimodal"] is (pathway == "multimodal_native")
    assert plan.decisions["use_verifier"] is any(
        node.id in {"verify", "verify_independent"} for node in plan.nodes
    )
    expected_tool_type = (
        "search"
        if pathway == "tool_search"
        else "python"
        if pathway == "tool_python"
        else "none"
    )
    assert plan.decisions["tool_type"] == expected_tool_type
    expected_stop_threshold = (
        0.68
        if request.tau >= 0.10
        else 0.78
        if request.tau >= 0.03
        else 0.85
    )
    assert plan.decisions["stop_confidence_threshold"] == expected_stop_threshold
    assert plan.decisions["max_escalations"] == 1
    assert plan.decisions["max_latency_ms"] == request.max_latency_ms
    assert plan.decisions["verifier_model"] == (
        next(
            node.model_id
            for node in plan.nodes
            if node.id in {"verify", "verify_independent"}
        )
        if plan.decisions["use_verifier"]
        else None
    )
    assert set(plan.decisions) >= {
        "selected_model",
        "use_rag",
        "use_multimodal",
        "tool_type",
        "use_verifier",
        "verifier_model",
        "budget_allocated_usd",
        "max_latency_ms",
        "thinking_level",
        "max_output_tokens",
        "stop_confidence_threshold",
        "max_escalations",
        "shortfall_scores",
    }
    assert plan.decisions["shortfall_scores"] == matched.shortfall_scores

    for node in plan.nodes:
        if node.model_id in {TIER2_MODEL_ID, TIER3_MODEL_ID}:
            assert node.thinking_level != "MINIMAL"
        if node.id in {"verify", "verify_independent"}:
            assert node.model_id != plan.selected_model
    if pathway == "hybrid_rag":
        rag_node = next(node for node in plan.nodes if node.id == "hybrid_rag")
        assert rag_node.model_id == EMBEDDING_MODEL_ID
    if pathway == "tool_python":
        sandbox = next(node for node in plan.nodes if node.id == "python_sandbox")
        assert sandbox.model_id is None
        assert sandbox.est_cost_usd == 0.0
    if pathway == "tool_search":
        assert plan.nodes[1].id == "search_grounding"
        assert plan.nodes[1].kind == "search_tool"
        if matched.selected_tier_index == 0:
            assert plan.selected_model == TIER2_MODEL_ID
    if pathway == "tool_python" and matched.selected_tier_index == 0:
        assert plan.selected_model == TIER2_MODEL_ID


def test_every_pathway_and_preset_respects_thinking_and_verifier_guards() -> None:
    variants = [
        (
            _estimate(
                _CANONICAL_WORKLOADS["easy_direct"][0],
                flag_overrides={"HAS_IMAGE": 1.0},
            ),
            {"media_id": "image-1"},
        ),
        (
            _estimate(
                _CANONICAL_WORKLOADS["hybrid_rag"][0],
                flag_overrides={"CORPUS_KEYWORD_HIT": 1.0},
            ),
            {},
        ),
        (
            _estimate(
                _CANONICAL_WORKLOADS["python_computation"][0],
                preferred_tool="python",
                flag_overrides={"HAS_MATH": 1.0},
            ),
            {},
        ),
        (
            _estimate(
                _CANONICAL_WORKLOADS["live_search"][0],
                preferred_tool="search",
                flag_overrides={"NEEDS_FRESHNESS": 1.0},
            ),
            {},
        ),
        (
            _estimate(_CANONICAL_WORKLOADS["high_stakes"][0]),
            {"force_adversarial_check": True},
        ),
    ]
    for estimate, options in variants:
        for tau in TAU_PRESETS.values():
            request = InferRequest(
                prompt="Classify this routing case.",
                tau=tau,
                **options,
            )
            plan = compile_dag(
                request,
                estimate,
                match_model(estimate.capabilities, tau=tau),
            )
            for node in plan.nodes:
                if node.model_id in {TIER2_MODEL_ID, TIER3_MODEL_ID}:
                    assert node.thinking_level != "MINIMAL"
                if node.id in {"verify", "verify_independent"}:
                    assert node.model_id != plan.selected_model


def test_tight_budget_downgrades_thinking_and_caps_output_tokens() -> None:
    capabilities = _CANONICAL_WORKLOADS["high_stakes"][0]
    estimate = _estimate(
        capabilities,
        flag_overrides={"HIGH_RISK_DOMAIN": 1.0},
    )
    request = InferRequest(
        prompt="Review this high-stakes contract and identify legal liability risks.",
        tau=0.01,
        max_cost_usd=0.002,
    )
    plan = compile_dag(request, estimate, match_model(capabilities, tau=request.tau))

    assert plan.decisions["budget_tightened"] is True
    generative_nodes = [
        node for node in plan.nodes if node.thinking_level is not None
    ]
    assert generative_nodes
    assert all(
        node.max_output_tokens is not None and node.max_output_tokens <= 128
        for node in generative_nodes
    )
    assert all(
        node.thinking_level
        == ("MINIMAL" if node.model_id == TIER1_MODEL_ID else "LOW")
        for node in generative_nodes
    )
