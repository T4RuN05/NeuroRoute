import time
from collections.abc import AsyncIterator, Iterator

import pytest
import pytest_asyncio

from app.core.model_registry import (
    EMBEDDING_MODEL_ID,
    GEMINI_4_ARGON_MODEL_ID,
    MODEL_REGISTRY,
    TIER1_MODEL_ID,
    TIER2_MODEL_ID,
    TIER3_MODEL_ID,
    clamp_thinking_level,
    compute_cost_usd,
    get_model_spec,
)
from app.core.schemas import CapabilityVector, TokenUsage, VerifierResult
from app.services.vertex_client import StreamTextEvent, VertexClient

_LIVE_RESULTS: list[tuple[int, TokenUsage]] = []


def _record_live_result(
    latency_ms: int, usage: TokenUsage, location_used: str | None = None
) -> None:
    _LIVE_RESULTS.append((latency_ms, usage))
    print(
        "LIVE CALL:"
        f" latency_ms={latency_ms}"
        f" location_used={location_used or 'not-reported'}"
        f" prompt_tokens={usage.prompt_tokens}"
        f" candidates_tokens={usage.candidates_tokens}"
        f" thoughts_tokens={usage.thoughts_tokens}"
        f" cost_usd={usage.cost_usd:.8f}"
    )


@pytest.fixture(scope="module", autouse=True)
def print_live_summary() -> Iterator[None]:
    yield
    if _LIVE_RESULTS:
        total_usage = [usage for _, usage in _LIVE_RESULTS]
        print(
            "LIVE SUMMARY:"
            f" calls={len(_LIVE_RESULTS)}"
            f" latency_ms={sum(latency for latency, _ in _LIVE_RESULTS)}"
            f" prompt_tokens={sum(item.prompt_tokens for item in total_usage)}"
            f" candidates_tokens={sum(item.candidates_tokens for item in total_usage)}"
            f" thoughts_tokens={sum(item.thoughts_tokens for item in total_usage)}"
            f" cost_usd={sum(item.cost_usd for item in total_usage):.8f}"
        )


@pytest_asyncio.fixture(scope="module")
async def vertex_client() -> AsyncIterator[VertexClient]:
    client = VertexClient()
    try:
        yield client
    finally:
        await client.aclose()


def test_model_registry_contains_only_active_models() -> None:
    assert set(MODEL_REGISTRY) == {
        TIER1_MODEL_ID,
        TIER2_MODEL_ID,
        TIER3_MODEL_ID,
        GEMINI_4_ARGON_MODEL_ID,
        EMBEDDING_MODEL_ID,
    }
    assert all(not spec.supports_logprobs for spec in MODEL_REGISTRY.values())
    with pytest.raises(ValueError, match="Retired"):
        get_model_spec("gemini-2.5-flash")


@pytest.mark.parametrize(
    ("model_id", "expected"),
    [
        ("gemini-3.8-flash", "LOW"),
        ("gemini-4-argon", "LOW"),
    ],
)
def test_minimal_thinking_is_clamped_for_models_that_disallow_it(
    model_id: str, expected: str
) -> None:
    assert clamp_thinking_level(model_id, "MINIMAL") == expected


def test_thoughts_are_billed_additively_and_audio_is_split_from_input() -> None:
    cost = compute_cost_usd(
        "gemini-3.1-flash-lite",
        prompt_tokens=100,
        candidates_tokens=30,
        thoughts_tokens=10,
        audio_input_tokens=20,
    )
    expected = (80 * 0.25 + 20 * 0.50 + (30 + 10) * 1.50) / 1_000_000
    assert cost == pytest.approx(expected)


def test_audio_tokens_cannot_exceed_prompt_tokens() -> None:
    with pytest.raises(ValueError, match="cannot exceed"):
        compute_cost_usd(
            "gemini-3.1-flash-lite",
            prompt_tokens=5,
            candidates_tokens=0,
            audio_input_tokens=6,
        )


def test_gemini_4_regional_pricing_uses_ten_percent_multiplier() -> None:
    global_cost = compute_cost_usd(
        GEMINI_4_ARGON_MODEL_ID,
        prompt_tokens=100,
        candidates_tokens=20,
        thoughts_tokens=10,
    )
    regional_cost = compute_cost_usd(
        GEMINI_4_ARGON_MODEL_ID,
        prompt_tokens=100,
        candidates_tokens=20,
        thoughts_tokens=10,
        location="us",
    )
    assert regional_cost == pytest.approx(global_cost * 1.10)


def test_tier3_preview_has_global_pricing_and_capabilities() -> None:
    spec = get_model_spec(TIER3_MODEL_ID)
    assert spec.input_price_per_1m == 2.00
    assert spec.audio_input_price_per_1m == 2.00
    assert spec.output_price_per_1m == 12.00
    assert spec.non_global_multiplier == 1.0
    assert dict(spec.capabilities) == {
        "reasoning": 0.96,
        "coding": 0.95,
        "tool_use": 0.94,
        "multimodal": 0.95,
    }


def test_canonical_schema_defaults_and_bounds() -> None:
    from app.core.schemas import InferRequest

    request = InferRequest(prompt="hello")
    assert request.tau == 0.04
    assert request.max_cost_usd == 0.08
    assert request.max_latency_ms == 25_000
    with pytest.raises(ValueError):
        CapabilityVector(
            reasoning=1.1,
            coding=0.5,
            tool_use=0.5,
            multimodal=0.5,
            needs_rag=0.0,
            needs_verification=0.0,
        )


@pytest.mark.asyncio
async def test_live_flash_lite_text_and_json(vertex_client: VertexClient) -> None:
    text_result = await vertex_client.generate_text(
        TIER1_MODEL_ID,
        "Reply with one short greeting.",
        thinking_level="MINIMAL",
        max_output_tokens=32,
    )
    assert text_result.text.strip()
    assert text_result.usage.prompt_tokens > 0
    assert text_result.usage.cost_usd > 0
    _record_live_result(
        text_result.latency_ms, text_result.usage, text_result.location_used
    )

    json_result = await vertex_client.generate_json(
        TIER1_MODEL_ID,
        (
            "Return a verifier result for the claim 'Water is H2O'. "
            "Use verdict pass, low factual risk, no reasoning gaps, "
            "confidence 0.9, and should_escalate false."
        ),
        VerifierResult,
        thinking_level="MINIMAL",
        max_output_tokens=96,
    )
    assert isinstance(json_result.parsed, VerifierResult)
    assert json_result.usage.prompt_tokens > 0
    assert json_result.usage.cost_usd > 0
    _record_live_result(
        json_result.latency_ms, json_result.usage, json_result.location_used
    )


@pytest.mark.asyncio
async def test_live_flash_stream_yields_multiple_chunks_and_usage(
    vertex_client: VertexClient,
) -> None:
    events: list[StreamTextEvent] = [
        event
        async for event in vertex_client.stream_text(
            TIER2_MODEL_ID,
            (
                "Write twelve numbered items. Each item must be one complete "
                "sentence of at least twelve words explaining why a developer "
                "should track software spending."
            ),
            thinking_level="LOW",
            max_output_tokens=384,
        )
    ]
    text_events = [event for event in events if event.text]
    final_events = [event for event in events if event.is_final]
    assert len(text_events) > 1
    assert len(final_events) == 1
    final = final_events[0]
    assert final.usage is not None
    assert final.latency_ms is not None
    assert final.usage.prompt_tokens > 0
    assert final.usage.cost_usd > 0
    _record_live_result(final.latency_ms, final.usage, final.location_used)


@pytest.mark.asyncio
async def test_live_tier3_generation(vertex_client: VertexClient) -> None:
    result = await vertex_client.generate_text(
        TIER3_MODEL_ID,
        "Explain what an eigenvalue is in one sentence.",
        thinking_level="LOW",
        max_output_tokens=512,
    )
    assert result.text.strip()
    assert result.usage.prompt_tokens > 0
    assert result.usage.thoughts_tokens >= 0
    assert result.usage.cost_usd > 0
    assert result.location_used == "global"
    _record_live_result(result.latency_ms, result.usage, result.location_used)


@pytest.mark.asyncio
async def test_live_embedding_returns_768_dimensions(
    vertex_client: VertexClient,
) -> None:
    started = time.perf_counter()
    vectors, usage = await vertex_client.embed_texts(
        ["A short embedding smoke-test sentence."]
    )
    latency_ms = int((time.perf_counter() - started) * 1000)
    assert len(vectors) == 1
    assert len(vectors[0]) == 768
    assert usage.prompt_tokens > 0
    assert usage.cost_usd > 0
    _record_live_result(latency_ms, usage)


def test_live_suite_cost_is_below_one_cent() -> None:
    assert _LIVE_RESULTS
    total_cost = sum(usage.cost_usd for _, usage in _LIVE_RESULTS)
    assert total_cost < 0.01
