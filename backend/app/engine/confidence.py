from __future__ import annotations

import asyncio
import math
import re
import statistics
import time
from decimal import Decimal
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from app.core.model_registry import (
    TIER1_MODEL_ID,
    TIER2_MODEL_ID,
    TIER3_MODEL_ID,
    get_model_spec,
)
from app.core.schemas import ConfidenceBreakdown, TokenUsage, VerifierResult
from app.router.complexity_estimator import _get_embedding_model
from app.services.multimodal import build_gemini_parts
from app.services.rag_engine import RetrievedChunk
from app.services.vertex_client import VertexClient
from app.tools.python_sandbox import PythonSandboxResult
from app.tools.search_grounding import SearchGroundingResult

SIGNAL_WEIGHTS: dict[str, float] = {
    "whitebox_logprobs": 0.25,
    "deterministic_grounding": 0.30,
    "blackbox_consistency": 0.25,
    "cross_tier_verifier": 0.45,
}

_NUMBER_PATTERN = re.compile(
    r"(?<![\w.])[-+]?\$?\d[\d,]*(?:\.\d+)?%?(?!\w|\.\d)"
)
_NUMERIC_CITATION_PATTERN = re.compile(r"\[\s*\d+\s*\]")


class ConfidenceInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt: str
    draft_answer: str
    primary_model: str
    pathway: str
    confidence_threshold: float = Field(default=0.78, ge=0.0, le=1.0)
    run_verifier: bool = True
    run_blackbox: bool = False
    force_adversarial_check: bool = False
    rag_chunks: list[RetrievedChunk] | None = None
    media_blob: Any | None = None
    sandbox_result: PythonSandboxResult | None = None
    search_result: SearchGroundingResult | None = None
    raw_logprobs: list[float] | None = None


class ConfidenceEvaluationResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    breakdown: ConfidenceBreakdown
    verifier_result: VerifierResult | None = None
    verifier_model: str | None = None
    blackbox_samples: list[str] = Field(default_factory=list)
    usage: TokenUsage | None = None
    latency_ms: float = Field(ge=0.0)


def _clamp_score(value: float) -> float:
    return min(1.0, max(0.0, value))


def compute_uqlm_logprob_score(token_logprobs: list[float]) -> float:
    if not token_logprobs:
        raise ValueError("token_logprobs must not be empty")
    if any(not math.isfinite(value) or value > 0.0 for value in token_logprobs):
        raise ValueError("token_logprobs must be finite log probabilities <= 0")
    length_normalized_probability = math.exp(
        math.fsum(token_logprobs) / len(token_logprobs)
    )
    minimum_token_probability = math.exp(min(token_logprobs))
    return _clamp_score(
        0.65 * length_normalized_probability + 0.35 * minimum_token_probability
    )


def score_whitebox_logprobs(
    model_id: str,
    raw_logprobs: list[float] | None,
) -> tuple[float | None, bool, list[str]]:
    model_supports_logprobs = get_model_spec(model_id).supports_logprobs
    if not model_supports_logprobs or not raw_logprobs:
        return (
            None,
            False,
            [
                "whitebox_logprobs bypassed: model does not support response_logprobs"
            ],
        )
    score = compute_uqlm_logprob_score(raw_logprobs)
    return score, True, [f"whitebox_logprobs score={score:.4f}"]


def _normalized_numbers(text: str) -> list[Decimal]:
    text_without_citations = _NUMERIC_CITATION_PATTERN.sub(" ", text)
    numbers: list[Decimal] = []
    for match in _NUMBER_PATTERN.finditer(text_without_citations):
        normalized = match.group(0).replace("$", "").replace(",", "").rstrip("%")
        value = Decimal(normalized)
        numbers.append(Decimal(0) if value == 0 else value.normalize())
    return numbers


def _numbers_absent_from_prompt(prompt: str, answer: str) -> list[Decimal]:
    prompt_numbers = set(_normalized_numbers(prompt))
    return [
        number
        for number in _normalized_numbers(answer)
        if number not in prompt_numbers
    ]


def _numeric_values_diverge(left: Decimal, right: Decimal) -> bool:
    difference = abs(left - right)
    tolerance = max(
        Decimal("0.01"),
        max(abs(left), abs(right)) * Decimal("0.10"),
    )
    return difference > tolerance


def _encode_texts(texts: list[str]) -> np.ndarray:
    embeddings = list(_get_embedding_model().embed(texts))
    if len(embeddings) != len(texts):
        raise RuntimeError(
            f"FastEmbed returned {len(embeddings)} vectors for {len(texts)} texts"
        )
    matrix = np.asarray(embeddings, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[0] != len(texts):
        raise RuntimeError(f"FastEmbed returned invalid embedding shape: {matrix.shape}")
    if not np.all(np.isfinite(matrix)):
        raise RuntimeError("FastEmbed returned non-finite embeddings")
    return matrix


def _cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    left_norm = float(np.linalg.norm(left))
    right_norm = float(np.linalg.norm(right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return min(
        1.0,
        max(-1.0, float(np.dot(left, right) / (left_norm * right_norm))),
    )


def _rag_grounding_score(
    draft_answer: str,
    rag_chunks: list[RetrievedChunk],
) -> tuple[float, float, bool]:
    texts = [draft_answer, *(chunk.text for chunk in rag_chunks[:5])]
    matrix = _encode_texts(texts)
    answer_embedding = matrix[0]
    similarities = [
        _cosine_similarity(answer_embedding, chunk_embedding)
        for chunk_embedding in matrix[1:]
    ]
    top_similarities = sorted(similarities, reverse=True)[:2]
    mean_similarity = statistics.fmean(top_similarities) if top_similarities else 0.0
    similarity_normalized = _clamp_score((mean_similarity + 1.0) / 2.0)

    answer_lower = draft_answer.lower()
    has_doc_reference = any(
        chunk.doc_id.lower() in answer_lower for chunk in rag_chunks
    )
    has_numbered_reference = _NUMERIC_CITATION_PATTERN.search(draft_answer) is not None
    citation_bonus = has_doc_reference or has_numbered_reference
    score = _clamp_score(
        0.75 * similarity_normalized + 0.25 * float(citation_bonus)
    )
    return score, similarity_normalized, citation_bonus


def score_deterministic_grounding(
    inp: ConfidenceInput,
) -> tuple[float | None, list[str]]:
    sandbox_result = inp.sandbox_result
    if sandbox_result is not None:
        if (
            not sandbox_result.allowed
            or sandbox_result.timed_out
            or sandbox_result.exit_code != 0
        ):
            reasons = ["Python sandbox execution failed"]
            if not sandbox_result.allowed:
                reasons.append("sandbox code was rejected")
            if sandbox_result.timed_out:
                reasons.append("sandbox execution timed out")
            if sandbox_result.exit_code != 0:
                reasons.append(f"sandbox exit_code={sandbox_result.exit_code}")
            return 0.15, reasons
        if not sandbox_result.stdout.strip():
            return 0.85, ["Python sandbox exited cleanly with empty stdout"]
        stdout_numbers = set(_normalized_numbers(sandbox_result.stdout))
        answer_numbers = set(_normalized_numbers(inp.draft_answer))
        if stdout_numbers and not stdout_numbers.intersection(answer_numbers):
            return (
                0.65,
                [
                    "Python sandbox exited cleanly, but its numeric output is absent "
                    "from the draft answer"
                ],
            )
        return 0.95, ["Python sandbox exited cleanly with output"]

    search_result = inp.search_result
    if search_result is not None:
        if search_result.grounding_empty:
            return 0.45, ["Search returned zero citations; used the 0.45 fallback"]
        score = _clamp_score(search_result.grounding_confidence)
        return score, [
            f"Search grounding confidence={score:.4f}; "
            f"citations={len(search_result.citations)}"
        ]

    rag_chunks = inp.rag_chunks
    if rag_chunks:
        score, similarity, citation_bonus = _rag_grounding_score(
            inp.draft_answer,
            rag_chunks,
        )
        return score, [
            f"RAG cosine similarity={similarity:.4f}; "
            f"citation_coverage={citation_bonus}"
        ]
    return None, []


def _semantic_consistency_score(draft_answer: str, samples: list[str]) -> float:
    texts = [draft_answer, *samples]
    vectors: list[np.ndarray | None] = [None] * len(texts)
    nonempty_indices = [
        index for index, text in enumerate(texts) if text.strip()
    ]
    if nonempty_indices:
        encoded = _encode_texts([texts[index] for index in nonempty_indices])
        for index, embedding in zip(nonempty_indices, encoded, strict=True):
            vectors[index] = embedding

    pair_indices = ((0, 1), (0, 2), (1, 2))
    similarities = [
        max(0.0, _cosine_similarity(vectors[left], vectors[right]))
        if vectors[left] is not None and vectors[right] is not None
        else 0.0
        for left, right in pair_indices
    ]
    return _clamp_score(statistics.fmean(similarities))


async def score_blackbox_consistency(
    prompt: str,
    draft_answer: str,
    *,
    vertex_client: VertexClient,
) -> tuple[float, list[str], list[str], TokenUsage]:
    perturbations = (
        "Solve the user request independently from first principles. "
        "Give a concise answer and state any key numeric result clearly.\n"
        f"User request:\n{prompt}",
        "Re-evaluate the user request carefully without relying on another answer. "
        "Check calculations and end with the conclusion.\n"
        f"User request:\n{prompt}",
    )
    generations = await asyncio.gather(
        *(
            vertex_client.generate_text(
                TIER1_MODEL_ID,
                perturbation,
                thinking_level="MINIMAL",
                temperature=0.7,
                max_output_tokens=220,
            )
            for perturbation in perturbations
        )
    )
    samples = [generation.text for generation in generations]
    semantic_score = await asyncio.to_thread(
        _semantic_consistency_score,
        draft_answer,
        samples,
    )
    reasons = [f"blackbox semantic consistency={semantic_score:.4f}"]

    draft_numbers = _numbers_absent_from_prompt(prompt, draft_answer)
    sample_numbers = [
        _numbers_absent_from_prompt(prompt, sample) for sample in samples
    ]
    divergent = bool(draft_numbers) and any(
        numbers
        and _numeric_values_diverge(draft_numbers[-1], numbers[-1])
        for numbers in sample_numbers
    )
    if divergent:
        semantic_score = min(semantic_score, 0.40)
        reasons.append("blackbox_numeric_divergence")

    usage = _aggregate_token_usage([generation.usage for generation in generations])
    return semantic_score, samples, reasons, usage


def select_verifier_model(primary_model: str) -> str:
    verifier_models = {
        TIER1_MODEL_ID: TIER2_MODEL_ID,
        TIER2_MODEL_ID: TIER1_MODEL_ID,
        TIER3_MODEL_ID: TIER2_MODEL_ID,
    }
    if primary_model not in verifier_models:
        get_model_spec(primary_model)
        raise ValueError(f"No cross-tier verifier configured for {primary_model}")
    verifier_model = verifier_models[primary_model]
    if verifier_model == primary_model:
        raise RuntimeError("Cross-tier verifier must differ from the primary model")
    return verifier_model


def _evidence_for_verifier(inp: ConfidenceInput) -> str:
    evidence: list[str] = []
    if inp.rag_chunks:
        evidence.append("Retrieved RAG passages:")
        for chunk in inp.rag_chunks[:5]:
            evidence.append(
                f"[{chunk.doc_id}] {chunk.title}\n{chunk.text[:2000]}"
            )
    if inp.search_result is not None:
        search_result = inp.search_result
        supports = [
            (
                support.segment_text,
                support.chunk_indices,
                support.confidence_scores,
            )
            for support in search_result.supports
        ]
        evidence.append(
            "Google Search result:\n"
            f"{search_result.text[:3000]}\n"
            f"Citations: "
            f"{[(citation.title, citation.url) for citation in search_result.citations]}\n"
            f"Grounding supports: {supports}\n"
            f"grounding_empty={search_result.grounding_empty}; "
            f"grounding_confidence={search_result.grounding_confidence:.4f}"
        )
    if inp.sandbox_result is not None:
        sandbox_result = inp.sandbox_result
        evidence.append(
            "Python sandbox result:\n"
            f"allowed={sandbox_result.allowed}; "
            f"exit_code={sandbox_result.exit_code}; "
            f"timed_out={sandbox_result.timed_out}\n"
            f"stdout:\n{sandbox_result.stdout[:4000]}\n"
            f"stderr:\n{sandbox_result.stderr[:2000]}"
        )
    return "\n\n".join(evidence) if evidence else "No deterministic evidence supplied."


async def run_cross_tier_verifier(
    inp: ConfidenceInput,
    *,
    vertex_client: VertexClient,
) -> tuple[float, VerifierResult, str, list[str], TokenUsage]:
    verifier_model = select_verifier_model(inp.primary_model)
    thinking_level = (
        "MINIMAL" if verifier_model == TIER1_MODEL_ID else "LOW"
    )
    audit_prompt = (
        f"User request:\n{inp.prompt}\n\n"
        f"Draft answer:\n{inp.draft_answer}\n\n"
        f"Evidence:\n{_evidence_for_verifier(inp)}"
    )
    contents: Any = (
        build_gemini_parts(audit_prompt, inp.media_blob)
        if inp.media_blob is not None
        else audit_prompt
    )
    generation = await vertex_client.generate_json(
        verifier_model,
        contents,
        response_schema=VerifierResult,
        system_instruction=(
            "You are an independent auditor. Check the draft answer against the "
            "user request and supplied evidence. Do not assume the draft is "
            "correct. Identify material factual or reasoning errors. Return a "
            "pass verdict only when the answer is supported and correct; use "
            "flag for uncertainty and fail for a material error. "
            "factual_risk measures ONLY the risk that the draft answer contains "
            "factual errors, hallucinations, math mistakes, or unsupported "
            "claims—NOT whether the prompt's domain (finance, legal, medical, "
            "compliance) is sensitive. An accurate, well-reasoned compliance "
            "assessment must receive factual_risk='low'."
        ),
        thinking_level=thinking_level,
        temperature=0.0,
        max_output_tokens=512 if inp.force_adversarial_check else 320,
    )
    verifier_result = generation.parsed
    if not isinstance(verifier_result, VerifierResult):
        raise RuntimeError("Vertex verifier response was not parsed as VerifierResult")

    score = verifier_result.confidence_score
    if verifier_result.verdict == "fail" or verifier_result.factual_risk == "high":
        score = min(score, 0.30)
    elif (
        verifier_result.verdict == "flag"
        or verifier_result.factual_risk == "medium"
    ):
        score = min(score, 0.62)
    score = _clamp_score(score)

    reasons = [
        f"cross-tier verifier={verifier_model}; "
        f"verdict={verifier_result.verdict}; "
        f"factual_risk={verifier_result.factual_risk}"
    ]
    reasons.extend(verifier_result.reasoning_gaps)
    if verifier_result.should_escalate:
        reasons.append("cross-tier verifier requested escalation")
    return score, verifier_result, verifier_model, reasons, generation.usage


def _aggregate_token_usage(usages: list[TokenUsage]) -> TokenUsage:
    if not usages:
        raise ValueError("At least one TokenUsage record is required")
    return TokenUsage(
        prompt_tokens=sum(usage.prompt_tokens for usage in usages),
        candidates_tokens=sum(usage.candidates_tokens for usage in usages),
        thoughts_tokens=sum(usage.thoughts_tokens for usage in usages),
        cached_tokens=sum(usage.cached_tokens for usage in usages),
        audio_input_tokens=sum(usage.audio_input_tokens for usage in usages),
        total_tokens=sum(usage.total_tokens for usage in usages),
        cost_usd=sum(usage.cost_usd for usage in usages),
    )


def _renormalize_active_weights(active_signal_names: list[str]) -> dict[str, float]:
    weights = {
        name: SIGNAL_WEIGHTS[name]
        for name in SIGNAL_WEIGHTS
        if name in active_signal_names
    }
    total_weight = math.fsum(weights.values())
    if total_weight == 0.0:
        return {}
    return {name: weight / total_weight for name, weight in weights.items()}


async def _score_deterministic_async(
    inp: ConfidenceInput,
) -> tuple[float | None, list[str]]:
    if (
        inp.sandbox_result is None
        and inp.search_result is None
        and inp.rag_chunks
    ):
        return await asyncio.to_thread(score_deterministic_grounding, inp)
    return score_deterministic_grounding(inp)


class ConfidenceEngine:
    async def evaluate(
        self,
        inp: ConfidenceInput,
        *,
        vertex_client: VertexClient,
    ) -> ConfidenceEvaluationResult:
        started = time.perf_counter()
        active_signals: dict[str, float] = {}
        reasons: list[str] = []
        usages: list[TokenUsage] = []
        blackbox_samples: list[str] = []
        verifier_result: VerifierResult | None = None
        verifier_model: str | None = None

        whitebox_score, whitebox_available, whitebox_reasons = (
            score_whitebox_logprobs(inp.primary_model, inp.raw_logprobs)
        )
        reasons.extend(whitebox_reasons)
        if whitebox_score is not None:
            active_signals["whitebox_logprobs"] = whitebox_score

        deterministic_score, deterministic_reasons = await _score_deterministic_async(
            inp
        )
        reasons.extend(deterministic_reasons)
        if deterministic_score is not None:
            active_signals["deterministic_grounding"] = deterministic_score

        run_blackbox = inp.run_blackbox or inp.force_adversarial_check
        blackbox_task = (
            score_blackbox_consistency(
                inp.prompt,
                inp.draft_answer,
                vertex_client=vertex_client,
            )
            if run_blackbox
            else None
        )
        verifier_task = (
            run_cross_tier_verifier(inp, vertex_client=vertex_client)
            if inp.run_verifier
            else None
        )

        if blackbox_task is not None and verifier_task is not None:
            blackbox_result, verifier_bundle = await asyncio.gather(
                blackbox_task,
                verifier_task,
            )
        elif blackbox_task is not None:
            blackbox_result = await blackbox_task
            verifier_bundle = None
        elif verifier_task is not None:
            blackbox_result = None
            verifier_bundle = await verifier_task
        else:
            blackbox_result = None
            verifier_bundle = None

        if blackbox_result is not None:
            score, blackbox_samples, blackbox_reasons, usage = blackbox_result
            active_signals["blackbox_consistency"] = score
            reasons.extend(blackbox_reasons)
            usages.append(usage)

        if verifier_bundle is not None:
            (
                score,
                verifier_result,
                verifier_model,
                verifier_reasons,
                usage,
            ) = verifier_bundle
            active_signals["cross_tier_verifier"] = score
            reasons.extend(verifier_reasons)
            usages.append(usage)

        if not active_signals:
            active_signals = {"fast_exit_prior": 0.88}
            weights_used = {"fast_exit_prior": 1.0}
            composite_score = 0.88
            should_escalate = False
            reasons.append("No scoring signals active; used fast-exit prior")
        else:
            weights_used = _renormalize_active_weights(list(active_signals))
            composite_score = _clamp_score(
                math.fsum(
                    active_signals[name] * weights_used[name]
                    for name in weights_used
                )
            )
            sandbox_failed = (
                inp.sandbox_result is not None
                and (
                    not inp.sandbox_result.allowed
                    or inp.sandbox_result.timed_out
                    or inp.sandbox_result.exit_code != 0
                )
            )
            should_escalate = (
                composite_score < inp.confidence_threshold
                or (
                    verifier_result is not None
                    and (
                        verifier_result.should_escalate
                        or verifier_result.verdict == "fail"
                    )
                )
                or sandbox_failed
            )

        breakdown = ConfidenceBreakdown(
            composite_score=composite_score,
            active_signals=active_signals,
            weights_used=weights_used,
            whitebox_available=whitebox_available,
            should_escalate=should_escalate,
            reasons=reasons,
        )
        return ConfidenceEvaluationResult(
            breakdown=breakdown,
            verifier_result=verifier_result,
            verifier_model=verifier_model,
            blackbox_samples=blackbox_samples,
            usage=_aggregate_token_usage(usages) if usages else None,
            latency_ms=(time.perf_counter() - started) * 1000.0,
        )
