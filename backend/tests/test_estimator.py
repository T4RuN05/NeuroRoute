from __future__ import annotations

import ast
import asyncio
import statistics
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import BaseModel

from app.core.model_registry import TIER1_MODEL_ID
from app.core.schemas import TokenUsage
from app.router.complexity_estimator import (
    HEAD_NAMES,
    LAYER1_FEATURE_NAMES,
    Layer3Disambiguation,
    estimate,
    estimate_async,
    extract_layer1_signals,
    predict_layer2,
    resolve_layer3_ambiguity,
    warmup,
)
from app.services.vertex_client import GenerationResult, VertexClient

ROOT = Path(__file__).resolve().parents[2]


def _load_training_extractor() -> Any:
    source_path = ROOT / "scripts" / "train_router.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    wanted_names = {
        "_CODE_RE",
        "_MATH_RE",
        "_FRESHNESS_RE",
        "_RISK_RE",
        "_CORPUS_RE",
        "_STEP_RE",
    }
    selected: list[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id in wanted_names
            for target in node.targets
        ):
            selected.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name == "extract_layer1_features":
            selected.append(node)
    namespace: dict[str, Any] = {"np": np, "re": __import__("re")}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(source_path), "exec"), namespace)
    return namespace["extract_layer1_features"]


def test_training_serving_layer1_feature_parity() -> None:
    training_extractor = _load_training_extractor()
    cases = [
        ("Hello", {}),
        ("Explain eigenvalues in a 3x3 matrix.", {}),
        ("What is the latest Vertex AI price now?", {}),
        ("Review this Python traceback and debug the function.", {}),
        ("Summarize https://example.com for RBI compliance.", {}),
        ("Describe this invoice audio", {"has_image": True, "has_audio": True}),
    ]
    for prompt, media in cases:
        expected = training_extractor(prompt, **media)
        actual, flags = extract_layer1_signals(prompt, **media)
        assert tuple(flags) == LAYER1_FEATURE_NAMES
        assert np.max(np.abs(actual - expected)) == 0.0


@pytest.mark.parametrize(
    "prompt",
    ["Hello", "What is the capital of Maharashtra?"],
)
def test_layer1_fast_exit_skips_embedding_and_is_under_two_ms(
    prompt: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_if_called() -> None:
        raise AssertionError("fast-exit prompts must not initialize FastEmbed")

    monkeypatch.setattr("app.router.complexity_estimator._get_embedding_model", fail_if_called)
    result = estimate(prompt)
    assert result.layer_used == 1
    assert max(result.capabilities.model_dump().values()) <= 0.12
    assert result.preferred_tool == "none"
    assert result.estimator_latency_ms < 2.0


@pytest.mark.parametrize(
    ("prompt", "kwargs", "expected_tool", "expected_head", "minimum"),
    [
        ("Hello there", {}, "none", None, 0.0),
        (
            "Summarize Vertex AI and Cloud Run routing notes.",
            {"corpus_bm25_hit": True},
            "none",
            "needs_rag",
            0.65,
        ),
        (
            "Compute the eigenvalues and IRR for this matrix.",
            {},
            "python",
            "tool_use",
            0.65,
        ),
        (
            "Find the latest 2026 live rate and current model pricing.",
            {},
            "search",
            "tool_use",
            0.78,
        ),
        (
            "Describe the contents of the chart.",
            {"has_image": True},
            "none",
            "multimodal",
            0.72,
        ),
        (
            "Transcribe and explain this voice recording.",
            {"has_audio": True},
            "none",
            "multimodal",
            0.72,
        ),
        (
            "Check this legal compliance policy for liability risk.",
            {},
            "none",
            "needs_verification",
            0.65,
        ),
    ],
)
def test_layer2_archetypes_have_bounded_expected_signals(
    prompt: str,
    kwargs: dict[str, Any],
    expected_tool: str,
    expected_head: str | None,
    minimum: float,
) -> None:
    result = predict_layer2(prompt, **kwargs)
    values = result.capabilities.model_dump()
    assert set(values) == set(HEAD_NAMES)
    assert all(0.0 <= value <= 1.0 for value in values.values())
    assert result.preferred_tool == expected_tool
    if expected_head is not None:
        assert values[expected_head] >= minimum
    if "corpus_bm25_hit" in kwargs:
        assert "needs_rag" in result.override_reasons[0] or any(
            "RAG" in reason for reason in result.override_reasons
        )


def test_warm_layer2_cpu_latency_for_fifty_prompts() -> None:
    prompts = [
        f"Explain the operational trade-offs in distributed systems scenario {index}: "
        "include reliability, cost, and a concise recommendation."
        for index in range(50)
    ]
    warmup()
    durations: list[float] = []
    for prompt in prompts:
        started = time.perf_counter()
        result = predict_layer2(prompt)
        durations.append((time.perf_counter() - started) * 1000.0)
        assert result.layer_used == 2
    ordered = sorted(durations)
    p50 = statistics.median(ordered)
    p95 = float(np.percentile(ordered, 95))
    p99 = float(np.percentile(ordered, 99))
    maximum = max(ordered)
    print(
        f"Layer-2 50-prompt CPU latency: P50={p50:.2f} ms "
        f"P95={p95:.2f} ms P99={p99:.2f} ms max={maximum:.2f} ms"
    )
    assert p95 < 100.0


@pytest.mark.asyncio
async def test_layer3_preview_guard_never_calls_vertex() -> None:
    base = estimate("Explain why leaves are green.")

    class NeverCall:
        async def generate_json(
            self,
            model_id: str,
            contents: Any,
            response_schema: type[BaseModel],
            **kwargs: Any,
        ) -> GenerationResult:
            raise AssertionError("Layer 3 must be disabled for preview")

    result = await resolve_layer3_ambiguity(
        "Explain why leaves are green.",
        base,
        vertex_client=NeverCall(),
        shortfall_margin=0.005,
        allow_layer3=False,
    )
    assert result is base


@pytest.mark.asyncio
async def test_layer3_blends_output_and_preserves_deterministic_risk_floor() -> None:
    prompt = "Check this legal contract for liability risk."
    base = estimate(prompt)

    class FakeVertexClient:
        async def generate_json(
            self,
            model_id: str,
            contents: Any,
            response_schema: type[BaseModel],
            *,
            system_instruction: str | None = None,
            thinking_level: str | None = None,
            temperature: float | None = 0.0,
            max_output_tokens: int = 1024,
        ) -> GenerationResult:
            assert model_id == TIER1_MODEL_ID
            assert response_schema is Layer3Disambiguation
            assert thinking_level == "MINIMAL"
            assert temperature == 0.0
            assert max_output_tokens == 160
            parsed = Layer3Disambiguation(
                reasoning=0.4,
                coding=0.1,
                tool_use=0.2,
                multimodal=0.1,
                needs_rag=0.3,
                needs_verification=0.1,
                preferred_tool="none",
                rationale="uncertain compliance requirements",
            )
            return GenerationResult(
                text=parsed.model_dump_json(),
                usage=TokenUsage(
                    prompt_tokens=10,
                    candidates_tokens=10,
                    total_tokens=20,
                    cost_usd=0.0002,
                ),
                latency_ms=23,
                location_used="global",
                raw_response=None,
                parsed=parsed,
            )

    result = await resolve_layer3_ambiguity(
        prompt,
        base,
        vertex_client=FakeVertexClient(),
        shortfall_margin=0.005,
        allow_layer3=True,
    )
    assert result.layer_used == 3
    assert result.capabilities.needs_verification >= 0.65
    assert result.layer3_cost_usd == pytest.approx(0.0002)


@pytest.mark.asyncio
async def test_estimate_async_offloads_layer2_to_worker_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    main_thread = threading.get_ident()
    worker_threads: list[int] = []
    expected = estimate("Hello")

    def fake_predict(prompt: str, **kwargs: Any) -> Any:
        worker_threads.append(threading.get_ident())
        return expected

    monkeypatch.setattr("app.router.complexity_estimator.predict_layer2", fake_predict)
    result = await estimate_async(
        "Explain an idempotency strategy for payment requests."
    )
    assert result is expected
    assert worker_threads and worker_threads[0] != main_thread


@pytest.mark.asyncio
async def test_layer3_live_smoke() -> None:
    base_estimate = estimate("Explain briefly why leaves are green.")
    assert base_estimate.preferred_tool == "none"
    vertex_client = VertexClient()
    try:
        result = await resolve_layer3_ambiguity(
            "Explain briefly why leaves are green.",
            base_estimate,
            vertex_client=vertex_client,
            shortfall_margin=0.005,
            allow_layer3=True,
        )
    finally:
        await vertex_client.aclose()
    assert result.layer_used == 3
    assert isinstance(result.capabilities, type(base_estimate.capabilities))
    assert all(
        0.0 <= value <= 1.0
        for value in result.capabilities.model_dump().values()
    )
    assert result.layer3_cost_usd > 0.0
    assert result.layer3_cost_usd < 0.001
    print(
        "LIVE LAYER3:"
        f" model={TIER1_MODEL_ID}"
        f" latency_ms={result.estimator_latency_ms:.2f}"
        f" cost_usd={result.layer3_cost_usd:.8f}"
    )


def test_layer3_returns_base_for_wide_shortfall_or_missing_client() -> None:
    base = estimate("Explain the color of a clear sky in one sentence.")
    result = asyncio.run(
        resolve_layer3_ambiguity(
            "Explain the color of a clear sky in one sentence.",
            base,
            vertex_client=None,
            shortfall_margin=0.005,
            allow_layer3=True,
        )
    )
    assert result is base
