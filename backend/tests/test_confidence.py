from __future__ import annotations

import asyncio
import math
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import pytest_asyncio

from app.core.model_registry import TIER1_MODEL_ID, TIER2_MODEL_ID, TIER3_MODEL_ID
from app.core.schemas import TokenUsage, VerifierResult
from app.services.rag_engine import RetrievedChunk
from app.tools.search_grounding import (
    GroundingCitation,
    SearchGroundingResult,
)
from app.services.vertex_client import GenerationResult, VertexClient
from app.tools.python_sandbox import PythonSandboxResult
from app.engine import confidence
from app.engine.confidence import (
    SIGNAL_WEIGHTS,
    ConfidenceEngine,
    ConfidenceInput,
    compute_uqlm_logprob_score,
    run_cross_tier_verifier,
    score_blackbox_consistency,
    score_deterministic_grounding,
    score_whitebox_logprobs,
    select_verifier_model,
)


def _usage(
    *,
    prompt_tokens: int = 10,
    candidates_tokens: int = 5,
    cost_usd: float = 0.0001,
) -> TokenUsage:
    return TokenUsage(
        prompt_tokens=prompt_tokens,
        candidates_tokens=candidates_tokens,
        thoughts_tokens=0,
        cached_tokens=0,
        audio_input_tokens=0,
        total_tokens=prompt_tokens + candidates_tokens,
        cost_usd=cost_usd,
    )


def _sandbox_result(
    *,
    allowed: bool = True,
    exit_code: int = 0,
    timed_out: bool = False,
    stdout: str = "2.0\n5.0\n",
) -> PythonSandboxResult:
    return PythonSandboxResult(
        allowed=allowed,
        exit_code=exit_code,
        stdout=stdout,
        stderr="",
        timed_out=timed_out,
        latency_ms=1.0,
        code_executed="print(1)",
    )


def _search_result(*, empty: bool = False, confidence_score: float = 0.9) -> SearchGroundingResult:
    return SearchGroundingResult(
        text="Grounded answer",
        model_id=TIER2_MODEL_ID,
        location_used="global",
        web_search_queries=["query"],
        citations=(
            []
            if empty
            else [GroundingCitation(title="Source", url="https://example.test")]
        ),
        supports=[],
        grounding_confidence=confidence_score,
        grounding_empty=empty,
        usage=_usage(),
        latency_ms=1.0,
    )


class FakeEmbedding:
    def embed(self, texts: list[str]) -> Any:
        for _ in texts:
            yield np.asarray([1.0, 0.0, 0.0], dtype=np.float32)


class FakeVertexClient:
    def __init__(
        self,
        *,
        samples: list[str] | None = None,
        verifier: VerifierResult | None = None,
        concurrent: bool = False,
    ) -> None:
        self.samples = samples or ["Consistent answer.", "Consistent answer."]
        self.verifier = verifier or VerifierResult(
            verdict="pass",
            confidence_score=0.95,
            factual_risk="low",
            reasoning_gaps=[],
            should_escalate=False,
        )
        self.concurrent = concurrent
        self.active_calls = 0
        self.max_active_calls = 0
        self.text_calls = 0
        self.json_calls = 0
        self.json_kwargs: dict[str, Any] = {}

    async def _enter_call(self) -> None:
        self.active_calls += 1
        self.max_active_calls = max(self.max_active_calls, self.active_calls)
        if self.concurrent:
            await asyncio.sleep(0.02)

    async def _exit_call(self) -> None:
        self.active_calls -= 1

    async def generate_text(self, model_id: str, contents: Any, **kwargs: Any) -> GenerationResult:
        await self._enter_call()
        try:
            assert model_id == TIER1_MODEL_ID
            assert kwargs["thinking_level"] == "MINIMAL"
            assert kwargs["temperature"] == 0.7
            assert kwargs["max_output_tokens"] == 220
            text = self.samples[self.text_calls]
            self.text_calls += 1
            return GenerationResult(
                text=text,
                usage=_usage(),
                latency_ms=10,
                location_used="global",
                raw_response=None,
            )
        finally:
            await self._exit_call()

    async def generate_json(
        self,
        model_id: str,
        contents: Any,
        response_schema: type[VerifierResult],
        **kwargs: Any,
    ) -> GenerationResult:
        await self._enter_call()
        try:
            self.json_calls += 1
            self.json_kwargs = {
                "model_id": model_id,
                "contents": contents,
                "response_schema": response_schema,
                **kwargs,
            }
            return GenerationResult(
                text=self.verifier.model_dump_json(),
                usage=_usage(),
                latency_ms=10,
                location_used="global",
                raw_response=None,
                parsed=self.verifier,
            )
        finally:
            await self._exit_call()


def test_uqlm_logprob_score_matches_exact_blend() -> None:
    logprobs = [math.log(0.5), math.log(0.25)]
    expected = 0.65 * math.sqrt(0.5 * 0.25) + 0.35 * 0.25
    assert compute_uqlm_logprob_score(logprobs) == pytest.approx(expected)


def test_whitebox_bypasses_gemini_and_uses_capability_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    score, available, reasons = score_whitebox_logprobs(
        TIER1_MODEL_ID,
        [math.log(0.5)],
    )
    assert score is None
    assert available is False
    assert reasons == [
        "whitebox_logprobs bypassed: model does not support response_logprobs"
    ]

    monkeypatch.setattr(
        confidence,
        "get_model_spec",
        lambda _model_id: SimpleNamespace(supports_logprobs=True),
    )
    active_score, active, _ = score_whitebox_logprobs(
        "logprob-capable-test-model",
        [math.log(0.5), math.log(0.25)],
    )
    assert active is True
    assert active_score == pytest.approx(
        compute_uqlm_logprob_score(
            [math.log(0.5), math.log(0.25)]
        )
    )


@pytest.mark.parametrize(
    ("active_names", "expected_sum"),
    [
        ([], 0.0),
        (["whitebox_logprobs"], 1.0),
        (["deterministic_grounding", "blackbox_consistency"], 1.0),
        (list(SIGNAL_WEIGHTS), 1.0),
    ],
)
def test_active_weight_subsets_renormalize(
    active_names: list[str],
    expected_sum: float,
) -> None:
    weights = confidence._renormalize_active_weights(active_names)
    assert sum(weights.values()) == pytest.approx(expected_sum, abs=1e-12)
    if active_names:
        assert set(weights) == set(active_names)


def test_cross_tier_verifier_model_never_self_verifies() -> None:
    assert select_verifier_model(TIER1_MODEL_ID) == TIER2_MODEL_ID
    assert select_verifier_model(TIER2_MODEL_ID) == TIER1_MODEL_ID
    assert select_verifier_model(TIER3_MODEL_ID) == TIER2_MODEL_ID
    for primary_model in (TIER1_MODEL_ID, TIER2_MODEL_ID, TIER3_MODEL_ID):
        assert select_verifier_model(primary_model) != primary_model


def test_deterministic_sandbox_scoring_and_failure_reasons() -> None:
    base = {
        "prompt": "Compute the values.",
        "draft_answer": "The results are 2 and 5.",
        "primary_model": TIER1_MODEL_ID,
        "pathway": "tool_python",
    }
    score, reasons = score_deterministic_grounding(
        ConfidenceInput(**base, sandbox_result=_sandbox_result())
    )
    assert score == 0.95
    assert reasons

    missing_numbers, _ = score_deterministic_grounding(
        ConfidenceInput(
            **{**base, "draft_answer": "The answer is ready."},
            sandbox_result=_sandbox_result(),
        )
    )
    assert missing_numbers == 0.65

    empty_stdout, _ = score_deterministic_grounding(
        ConfidenceInput(
            **base,
            sandbox_result=_sandbox_result(stdout=""),
        )
    )
    assert empty_stdout == 0.85

    failed, failure_reasons = score_deterministic_grounding(
        ConfidenceInput(
            **base,
            sandbox_result=_sandbox_result(exit_code=-9, timed_out=True),
        )
    )
    assert failed == 0.15
    assert any("timed out" in reason for reason in failure_reasons)


def test_deterministic_search_and_rag_grounding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base = {
        "prompt": "What does this source say?",
        "draft_answer": "Supported statement [vertex_model_tiers].",
        "primary_model": TIER2_MODEL_ID,
        "pathway": "hybrid_rag",
    }
    grounded, grounded_reasons = score_deterministic_grounding(
        ConfidenceInput(**base, search_result=_search_result())
    )
    assert grounded == 0.9
    assert "citations=1" in grounded_reasons[0]

    empty, _ = score_deterministic_grounding(
        ConfidenceInput(**base, search_result=_search_result(empty=True))
    )
    assert empty == 0.45

    chunk = RetrievedChunk(
        chunk_id="vertex_model_tiers::c01",
        doc_id="vertex_model_tiers",
        title="Vertex model tiers",
        domain="vertex_cloudrun_operations",
        section="Pricing",
        text="Supported statement about model prices and thinking levels.",
        rrf_score=0.03,
        dense_score=0.8,
        bm25_score=5.0,
        dense_rank=1,
        bm25_rank=1,
    )
    monkeypatch.setattr(confidence, "_get_embedding_model", lambda: FakeEmbedding())
    rag_score, rag_reasons = score_deterministic_grounding(
        ConfidenceInput(**base, rag_chunks=[chunk])
    )
    without_citation, _ = score_deterministic_grounding(
        ConfidenceInput(
            **{**base, "draft_answer": "Supported statement."},
            rag_chunks=[chunk],
        )
    )
    assert rag_score == 1.0
    assert without_citation == 0.75
    assert "citation_coverage=True" in rag_reasons[0]


def test_no_active_signals_use_fast_exit_prior() -> None:
    client: Any = FakeVertexClient()
    result = asyncio.run(
        ConfidenceEngine().evaluate(
            ConfidenceInput(
                prompt="Hello",
                draft_answer="Hello.",
                primary_model=TIER1_MODEL_ID,
                pathway="fast_direct",
                run_verifier=False,
                run_blackbox=False,
            ),
            vertex_client=client,
        )
    )

    assert result.breakdown.active_signals == {"fast_exit_prior": 0.88}
    assert result.breakdown.weights_used == {"fast_exit_prior": 1.0}
    assert result.breakdown.composite_score == 0.88
    assert result.breakdown.should_escalate is False
    assert result.usage is None


@pytest.mark.asyncio
async def test_failed_sandbox_forces_escalation() -> None:
    client: Any = FakeVertexClient()
    result = await ConfidenceEngine().evaluate(
        ConfidenceInput(
            prompt="Compute this value",
            draft_answer="I could not compute it.",
            primary_model=TIER1_MODEL_ID,
            pathway="tool_python",
            run_verifier=False,
            sandbox_result=_sandbox_result(exit_code=-9, timed_out=True),
        ),
        vertex_client=client,
    )

    assert result.breakdown.active_signals["deterministic_grounding"] == 0.15
    assert result.breakdown.should_escalate is True


@pytest.mark.asyncio
async def test_blackbox_numeric_divergence_is_capped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(confidence, "_get_embedding_model", lambda: FakeEmbedding())
    client = FakeVertexClient(samples=["The ball costs $0.05.", "It is $0.05."])
    vertex_client: Any = client
    score, samples, reasons, usage = await score_blackbox_consistency(
        "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball.",
        "The ball costs $0.10 because $1.10 minus $1.00 is $0.10.",
        vertex_client=vertex_client,
    )

    assert len(samples) == 2
    assert score <= 0.40
    assert "blackbox_numeric_divergence" in reasons
    assert usage.total_tokens == 30


@pytest.mark.asyncio
async def test_verifier_uses_distinct_model_and_coherent_cap(
) -> None:
    verifier = VerifierResult(
        verdict="flag",
        confidence_score=0.95,
        factual_risk="medium",
        reasoning_gaps=["The arithmetic is inconsistent."],
        should_escalate=True,
    )
    client = FakeVertexClient(verifier=verifier)
    vertex_client: Any = client
    inp = ConfidenceInput(
        prompt="Check this result",
        draft_answer="The answer is 0.10.",
        primary_model=TIER1_MODEL_ID,
        pathway="fast_direct",
        run_verifier=True,
        run_blackbox=False,
        rag_chunks=[
            RetrievedChunk(
                chunk_id="doc::c01",
                doc_id="doc",
                title="Evidence",
                domain="test",
                section="Facts",
                text="Evidence text",
                rrf_score=0.03,
                dense_score=0.9,
                bm25_score=4.0,
                dense_rank=1,
                bm25_rank=1,
            )
        ],
    )
    score, parsed, model_id, reasons, usage = await run_cross_tier_verifier(
        inp,
        vertex_client=vertex_client,
    )

    assert score == 0.62
    assert parsed == verifier
    assert model_id == TIER2_MODEL_ID
    assert client.json_kwargs["response_schema"] is VerifierResult
    assert client.json_kwargs["thinking_level"] == "LOW"
    assert client.json_kwargs["temperature"] == 0.0
    assert client.json_kwargs["max_output_tokens"] == 320
    assert "Evidence text" in client.json_kwargs["contents"]
    assert reasons
    assert usage.total_tokens == 15


@pytest.mark.asyncio
async def test_evaluate_parallelizes_blackbox_and_verifier_and_aggregates_usage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(confidence, "_get_embedding_model", lambda: FakeEmbedding())
    client = FakeVertexClient(concurrent=True)
    vertex_client: Any = client
    inp = ConfidenceInput(
        prompt="Explain a current fact.",
        draft_answer="A grounded concise answer.",
        primary_model=TIER1_MODEL_ID,
        pathway="fast_direct",
        run_verifier=True,
        run_blackbox=True,
        search_result=_search_result(),
    )
    result = await ConfidenceEngine().evaluate(
        inp,
        vertex_client=vertex_client,
    )

    assert client.max_active_calls == 3
    assert len(result.blackbox_samples) == 2
    assert set(result.breakdown.active_signals) == {
        "deterministic_grounding",
        "blackbox_consistency",
        "cross_tier_verifier",
    }
    assert sum(result.breakdown.weights_used.values()) == pytest.approx(1.0)
    assert result.usage is not None
    assert result.usage.prompt_tokens == 30
    assert result.usage.candidates_tokens == 15
    assert result.usage.cost_usd == pytest.approx(0.0003)


def _live_rag_chunk() -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id="vertex_model_tiers::c01",
        doc_id="vertex_model_tiers",
        title="Gemini model tiers, pricing, and thinking levels",
        domain="vertex_cloudrun_operations",
        section="Global pricing and supported thinking levels",
        text=(
            "On the global Vertex AI endpoint, gemini-3.1-flash-lite is priced at "
            "$0.25 per one million text input tokens, $0.50 per one million audio "
            "input tokens, and $1.50 per one million output tokens. "
            "gemini-3.8-flash supports LOW, MEDIUM, and HIGH thinking levels; "
            "MINIMAL is unsupported and can return HTTP 400."
        ),
        rrf_score=0.03,
        dense_score=0.9,
        bm25_score=8.0,
        dense_rank=1,
        bm25_rank=1,
    )


@pytest_asyncio.fixture(scope="module")
async def vertex_client() -> AsyncIterator[VertexClient]:
    client = VertexClient()
    try:
        yield client
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_live_verified_factual_answer(
    vertex_client: Any,
    live_spend: list[float],
) -> None:
    inp = ConfidenceInput(
        prompt=(
            "What is the global Vertex AI input and output price per 1M tokens for "
            "gemini-3.1-flash-lite and why is MINIMAL thinking disallowed on "
            "gemini-3.8-flash?"
        ),
        draft_answer=(
            "On the global endpoint, gemini-3.1-flash-lite costs $0.25 per 1M text "
            "input tokens, $0.50 per 1M audio input tokens, and $1.50 per 1M output "
            "tokens. gemini-3.8-flash supports LOW, MEDIUM, and HIGH, not MINIMAL; "
            "MINIMAL is unsupported and may return HTTP 400. [vertex_model_tiers]"
        ),
        primary_model=TIER2_MODEL_ID,
        pathway="hybrid_rag",
        confidence_threshold=0.78,
        run_verifier=True,
        run_blackbox=False,
        rag_chunks=[_live_rag_chunk()],
    )
    result = await ConfidenceEngine().evaluate(inp, vertex_client=vertex_client)
    live_spend[0] += result.usage.cost_usd if result.usage is not None else 0.0
    verifier = result.verifier_result
    print(
        f"verified_pass verifier_model={result.verifier_model} "
        f"active_signals={result.breakdown.active_signals} "
        f"weights_used={result.breakdown.weights_used} "
        f"composite_score={result.breakdown.composite_score:.4f} "
        f"verdict={verifier.verdict if verifier else None} "
        f"should_escalate={result.breakdown.should_escalate} "
        f"reasoning_gaps={verifier.reasoning_gaps if verifier else []} "
        f"latency_ms={result.latency_ms:.2f}"
    )

    assert result.breakdown.whitebox_available is False
    assert result.verifier_model == TIER1_MODEL_ID
    assert result.breakdown.composite_score >= 0.82
    assert result.breakdown.should_escalate is False


@pytest.mark.asyncio
async def test_live_adversarial_draft_escalates(
    vertex_client: Any,
    live_spend: list[float],
) -> None:
    inp = ConfidenceInput(
        prompt=(
            "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than "
            "the ball. How much does the ball cost?"
        ),
        draft_answer=(
            "The ball costs $0.10 because $1.10 minus $1.00 is $0.10."
        ),
        primary_model=TIER1_MODEL_ID,
        pathway="fast_direct",
        run_verifier=True,
        run_blackbox=True,
        force_adversarial_check=True,
    )
    result = await ConfidenceEngine().evaluate(inp, vertex_client=vertex_client)
    live_spend[0] += result.usage.cost_usd if result.usage is not None else 0.0
    verifier = result.verifier_result
    print(
        f"adversarial_gate verifier_model={result.verifier_model} "
        f"active_signals={result.breakdown.active_signals} "
        f"weights_used={result.breakdown.weights_used} "
        f"composite_score={result.breakdown.composite_score:.4f} "
        f"verdict={verifier.verdict if verifier else None} "
        f"should_escalate={result.breakdown.should_escalate} "
        f"reasoning_gaps={verifier.reasoning_gaps if verifier else []} "
        f"latency_ms={result.latency_ms:.2f}"
    )

    assert result.breakdown.whitebox_available is False
    assert result.verifier_model == TIER2_MODEL_ID
    assert result.breakdown.composite_score <= 0.55
    assert result.breakdown.should_escalate is True
    assert verifier is not None
    assert len(verifier.reasoning_gaps) >= 1


@pytest.fixture(scope="module")
def live_spend() -> Any:
    spend = [0.0]
    yield spend
    print(f"total_live_spend_usd={spend[0]:.8f}")
    assert spend[0] < 0.01
