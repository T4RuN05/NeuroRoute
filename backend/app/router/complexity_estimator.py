from __future__ import annotations

import asyncio
import json
import logging
import re
import threading
import time
from typing import Any, Literal, Protocol

import numpy as np
from fastembed import TextEmbedding
from pydantic import BaseModel, ConfigDict, Field

from app.core.config import get_settings
from app.core.model_registry import TIER1_MODEL_ID
from app.core.schemas import CapabilityVector
from app.services.vertex_client import GenerationResult

logger = logging.getLogger(__name__)

LAYER1_FEATURE_NAMES = (
    "HAS_IMAGE",
    "HAS_AUDIO",
    "HAS_PDF",
    "HAS_CODE",
    "HAS_MATH",
    "HAS_URL",
    "NEEDS_FRESHNESS",
    "HIGH_RISK_DOMAIN",
    "IS_SHORT",
    "MULTI_STEP_COUNT",
    "CHAR_LEN_NORM",
    "CORPUS_KEYWORD_HIT",
)
HEAD_NAMES = (
    "reasoning",
    "coding",
    "tool_use",
    "multimodal",
    "needs_rag",
    "needs_verification",
)
EMBEDDING_DIM = 384
INPUT_DIM = EMBEDDING_DIM + len(LAYER1_FEATURE_NAMES)

_CODE_RE = re.compile(
    r"```|\b(?:def|class|function|sql|regex|stack[ -]trace|traceback|"
    r"algorithm|coding|code|python|javascript|typescript|debug(?:ging)?|"
    r"compile|program(?:ming)?)\b",
    re.IGNORECASE,
)
_MATH_RE = re.compile(
    r"\\\(|\\\[|\\begin\{|\\frac|\\sum|\\int|\$[^$]+\$|"
    r"\b(?:equation|integral|eigenvalues?|irr|npv|proof|matrix|"
    r"probability|derivative|arithmetic|calculate|compute|solve|"
    r"statistics|variance|standard deviation|square root)\b|"
    r"(?<!\w)\d+\s*(?:\+|-|\*|/|×|÷|=)\s*\d+",
    re.IGNORECASE,
)
_FRESHNESS_RE = re.compile(
    r"\b(?:today|latest|current|currently|2026|price now|recent news|"
    r"who won|live rate|newest|as of now|this week|this month)\b",
    re.IGNORECASE,
)
_RISK_RE = re.compile(
    r"\b(?:legal|lawyer|medical|medicine|diagnosis|dosage|clinical|"
    r"financial compliance|compliance|security|audit|architecture proof|"
    r"prove the architecture|contract|liability|regulatory|policy risk|"
    r"investment advice|tax advice|privacy breach|high.stakes)\b",
    re.IGNORECASE,
)
_CORPUS_RE = re.compile(
    r"\b(?:vertex\s+ai|cloud\s+run|rbi|sebi|distributed systems postmortem|"
    r"hydra|routerbench|llm routing notes|routing architecture|"
    r"internal knowledge corpus)\b",
    re.IGNORECASE,
)
_STEP_RE = re.compile(
    r"\?|(?:^|\n)\s*\d+[.)]\s+|\b(?:first|second|third|finally|then|next|"
    r"step\s+\d+)\b",
    re.IGNORECASE | re.MULTILINE,
)
_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_TRAP_RE = re.compile(
    r"\b(?:prove|paradox|how many r|bat and ball|fallacy|riddle|"
    r"trick question|brain teaser)\b",
    re.IGNORECASE,
)
_SIMPLE_FACT_RE = re.compile(
    r"^\s*(?:what|who|where|when|which|is|are|does|do|can)\b.{0,180}\??\s*$",
    re.IGNORECASE | re.DOTALL,
)
_GREETING_RE = re.compile(
    r"^\s*(?:hi|hello|hey|good morning|good afternoon|good evening|"
    r"how are you|thanks|thank you|goodbye)[.! ]*\s*$",
    re.IGNORECASE,
)
_CODE_TOOL_RE = re.compile(
    r"\b(?:calculate|compute|run|execute|debug|fix|trace|test|benchmark)\b",
    re.IGNORECASE,
)


class Layer3Disambiguation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reasoning: float = Field(ge=0.0, le=1.0)
    coding: float = Field(ge=0.0, le=1.0)
    tool_use: float = Field(ge=0.0, le=1.0)
    multimodal: float = Field(ge=0.0, le=1.0)
    needs_rag: float = Field(ge=0.0, le=1.0)
    needs_verification: float = Field(ge=0.0, le=1.0)
    preferred_tool: Literal["none", "python", "search"]
    rationale: str


class ComplexityEstimate(BaseModel):
    layer_used: Literal[1, 2, 3]
    capabilities: CapabilityVector
    raw_probabilities: dict[str, float]
    layer1_flags: dict[str, float]
    preferred_tool: Literal["none", "python", "search"]
    override_reasons: list[str]
    estimator_latency_ms: float
    layer3_cost_usd: float = 0.0


class _JsonGenerationClient(Protocol):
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
    ) -> GenerationResult: ...


def _load_artifacts() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    artifacts_dir = get_settings().artifacts_dir
    weights_path = artifacts_dir / "router_weights.npz"
    manifest_path = artifacts_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if tuple(manifest.get("head_names", ())) != HEAD_NAMES:
        raise ValueError("Router artifact head_names do not match runtime order")
    if tuple(manifest.get("layer1_feature_names", ())) != LAYER1_FEATURE_NAMES:
        raise ValueError("Router artifact layer-1 feature order does not match runtime")
    if manifest.get("embedding_model") != "BAAI/bge-small-en-v1.5":
        raise ValueError("Router artifact embedding model does not match runtime")
    if manifest.get("embedding_dim") != EMBEDDING_DIM:
        raise ValueError("Router artifact embedding dimension does not match runtime")

    with np.load(weights_path, allow_pickle=False) as artifact:
        weights = np.asarray(artifact["W"], dtype=np.float32)
        bias = np.asarray(artifact["b"], dtype=np.float32)
        scaler_mean = np.asarray(artifact["scaler_mean"], dtype=np.float32)
        scaler_std = np.asarray(artifact["scaler_std"], dtype=np.float32)

    if weights.shape != (INPUT_DIM, len(HEAD_NAMES)):
        raise ValueError(f"Invalid router W shape: {weights.shape}")
    if bias.shape != (len(HEAD_NAMES),):
        raise ValueError(f"Invalid router b shape: {bias.shape}")
    if scaler_mean.shape != (INPUT_DIM,) or scaler_std.shape != (INPUT_DIM,):
        raise ValueError("Invalid router scaler dimensions")
    if not np.all(np.isfinite(scaler_std)) or np.any(scaler_std <= 0.0):
        raise ValueError("Router scaler standard deviations must be finite and positive")
    for array in (weights, bias, scaler_mean, scaler_std):
        array.setflags(write=False)
    return weights, bias, scaler_mean, scaler_std


_W, _B, _SCALER_MEAN, _SCALER_STD = _load_artifacts()
_embedding_model: TextEmbedding | None = None
_embedding_lock = threading.Lock()


def _get_embedding_model() -> TextEmbedding:
    global _embedding_model
    if _embedding_model is None:
        with _embedding_lock:
            if _embedding_model is None:
                _embedding_model = TextEmbedding(
                    model_name="BAAI/bge-small-en-v1.5",
                    cache_dir=str(get_settings().fastembed_cache_dir),
                    threads=1,
                    lazy_load=False,
                )
    return _embedding_model


def warmup() -> None:
    """Load the local ONNX model and initialize its CPU execution path."""
    next(_get_embedding_model().embed(["warmup"]), None)


def extract_layer1_signals(
    prompt: str,
    has_image: bool = False,
    has_audio: bool = False,
    has_pdf: bool = False,
) -> tuple[np.ndarray, dict[str, float]]:
    code = bool(_CODE_RE.search(prompt))
    math_signal = bool(_MATH_RE.search(prompt))
    freshness = bool(_FRESHNESS_RE.search(prompt))
    risk = bool(_RISK_RE.search(prompt))
    media = has_image or has_audio or has_pdf
    word_count = len(re.findall(r"\b[\w'-]+\b", prompt))
    steps = len(_STEP_RE.findall(prompt))
    features = np.asarray(
        [
            float(has_image),
            float(has_audio),
            float(has_pdf),
            float(code),
            float(math_signal),
            float(bool(_URL_RE.search(prompt))),
            float(freshness),
            float(risk),
            float(
                word_count <= 14
                and not (code or math_signal or media or freshness or risk)
            ),
            min(1.0, steps / 4.0),
            min(1.0, len(prompt) / 1500.0),
            float(bool(_CORPUS_RE.search(prompt))),
        ],
        dtype=np.float32,
    )
    if features.shape != (len(LAYER1_FEATURE_NAMES),) or np.any(
        (features < 0.0) | (features > 1.0)
    ):
        raise ValueError("Layer-1 feature vector violated its 12-value bounds")
    flags: dict[str, float] = {
        str(name): float(value)
        for name, value in zip(LAYER1_FEATURE_NAMES, features, strict=True)
    }
    return features, flags


def _is_trivial_prompt(
    prompt: str,
    flags: dict[str, float],
    *,
    corpus_bm25_hit: bool,
) -> bool:
    if not flags["IS_SHORT"] or corpus_bm25_hit or _TRAP_RE.search(prompt):
        return False
    deterministic_flags = (
        "HAS_IMAGE",
        "HAS_AUDIO",
        "HAS_PDF",
        "HAS_CODE",
        "HAS_MATH",
        "HAS_URL",
        "NEEDS_FRESHNESS",
        "HIGH_RISK_DOMAIN",
        "CORPUS_KEYWORD_HIT",
    )
    if any(flags[name] != 0.0 for name in deterministic_flags):
        return False
    if flags["MULTI_STEP_COUNT"] == 0.0:
        return bool(_GREETING_RE.fullmatch(prompt) or _SIMPLE_FACT_RE.fullmatch(prompt))
    # The training regex counts a single question mark as a step; allow it for
    # an otherwise simple fact question without changing the trained feature.
    return (
        flags["MULTI_STEP_COUNT"] == 0.25
        and prompt.count("?") == 1
        and _SIMPLE_FACT_RE.fullmatch(prompt) is not None
    )


def _capabilities(values: dict[str, float]) -> CapabilityVector:
    return CapabilityVector(
        **{
            name: float(np.clip(values[name], 0.0, 1.0))
            for name in HEAD_NAMES
        }
    )


def _fast_estimate(
    flags: dict[str, float], latency_ms: float
) -> ComplexityEstimate:
    probabilities = {name: 0.05 for name in HEAD_NAMES}
    return ComplexityEstimate(
        layer_used=1,
        capabilities=_capabilities(probabilities),
        raw_probabilities=probabilities,
        layer1_flags=flags,
        preferred_tool="none",
        override_reasons=[],
        estimator_latency_ms=latency_ms,
    )


def predict_layer2(
    prompt: str,
    *,
    has_image: bool = False,
    has_audio: bool = False,
    has_pdf: bool = False,
    corpus_bm25_hit: bool = False,
) -> ComplexityEstimate:
    started = time.perf_counter()
    layer1, flags = extract_layer1_signals(
        prompt,
        has_image=has_image,
        has_audio=has_audio,
        has_pdf=has_pdf,
    )
    embedding = np.asarray(
        next(_get_embedding_model().embed([prompt])),
        dtype=np.float32,
    )
    if embedding.shape != (EMBEDDING_DIM,):
        raise ValueError(f"FastEmbed returned invalid shape: {embedding.shape}")
    combined = np.concatenate((embedding, layer1)).astype(np.float32, copy=False)
    z = ((combined - _SCALER_MEAN) / _SCALER_STD) @ _W + _B
    probabilities_array = 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))
    raw_probabilities = {
        name: float(value)
        for name, value in zip(HEAD_NAMES, probabilities_array, strict=True)
    }
    probabilities = raw_probabilities.copy()
    overrides: list[str] = []
    preferred_tool: Literal["none", "python", "search"] = "none"

    if has_image or has_audio:
        probabilities["multimodal"] = max(probabilities["multimodal"], 0.72)
        overrides.append("media input requires multimodal capability")
    if flags["NEEDS_FRESHNESS"] == 1.0:
        probabilities["tool_use"] = max(probabilities["tool_use"], 0.78)
        preferred_tool = "search"
        overrides.append("freshness signal requires search")
    if (
        flags["HAS_MATH"] == 1.0
        or (flags["HAS_CODE"] == 1.0 and _CODE_TOOL_RE.search(prompt))
    ) and preferred_tool != "search":
        probabilities["tool_use"] = max(probabilities["tool_use"], 0.65)
        preferred_tool = "python"
        overrides.append("math or executable code signal requires Python")
    if flags["CORPUS_KEYWORD_HIT"] == 1.0 or corpus_bm25_hit:
        probabilities["needs_rag"] = max(probabilities["needs_rag"], 0.65)
        overrides.append("corpus retrieval signal requires RAG")
    if flags["HIGH_RISK_DOMAIN"] == 1.0:
        probabilities["needs_verification"] = max(
            probabilities["needs_verification"], 0.65
        )
        overrides.append("high-risk domain requires verification")

    latency_ms = (time.perf_counter() - started) * 1000.0
    return ComplexityEstimate(
        layer_used=2,
        capabilities=_capabilities(probabilities),
        raw_probabilities=raw_probabilities,
        layer1_flags=flags,
        preferred_tool=preferred_tool,
        override_reasons=overrides,
        estimator_latency_ms=latency_ms,
    )


def estimate(
    prompt: str,
    *,
    has_image: bool = False,
    has_audio: bool = False,
    has_pdf: bool = False,
    corpus_bm25_hit: bool = False,
) -> ComplexityEstimate:
    started = time.perf_counter()
    _, flags = extract_layer1_signals(
        prompt,
        has_image=has_image,
        has_audio=has_audio,
        has_pdf=has_pdf,
    )
    if _is_trivial_prompt(
        prompt, flags, corpus_bm25_hit=corpus_bm25_hit
    ):
        result = _fast_estimate(flags, 0.0)
        return result.model_copy(
            update={"estimator_latency_ms": (time.perf_counter() - started) * 1000.0}
        )
    return predict_layer2(
        prompt,
        has_image=has_image,
        has_audio=has_audio,
        has_pdf=has_pdf,
        corpus_bm25_hit=corpus_bm25_hit,
    )


async def estimate_async(
    prompt: str,
    *,
    has_image: bool = False,
    has_audio: bool = False,
    has_pdf: bool = False,
    corpus_bm25_hit: bool = False,
    vertex_client: _JsonGenerationClient | None = None,
    shortfall_margin: float = 1.0,
    allow_layer3: bool = False,
) -> ComplexityEstimate:
    started = time.perf_counter()
    _, flags = extract_layer1_signals(
        prompt,
        has_image=has_image,
        has_audio=has_audio,
        has_pdf=has_pdf,
    )
    if _is_trivial_prompt(
        prompt, flags, corpus_bm25_hit=corpus_bm25_hit
    ):
        result = _fast_estimate(flags, 0.0)
        return result.model_copy(
            update={"estimator_latency_ms": (time.perf_counter() - started) * 1000.0}
        )

    base_estimate = await asyncio.to_thread(
        predict_layer2,
        prompt,
        has_image=has_image,
        has_audio=has_audio,
        has_pdf=has_pdf,
        corpus_bm25_hit=corpus_bm25_hit,
    )
    if not allow_layer3:
        return base_estimate
    return await resolve_layer3_ambiguity(
        prompt,
        base_estimate,
        vertex_client=vertex_client,
        shortfall_margin=shortfall_margin,
        allow_layer3=allow_layer3,
    )


async def resolve_layer3_ambiguity(
    prompt: str,
    base_estimate: ComplexityEstimate,
    *,
    vertex_client: _JsonGenerationClient | None,
    shortfall_margin: float,
    allow_layer3: bool = False,
) -> ComplexityEstimate:
    if (
        not allow_layer3
        or shortfall_margin >= 0.015
        or base_estimate.layer1_flags["HAS_IMAGE"] == 1.0
        or base_estimate.layer1_flags["HAS_AUDIO"] == 1.0
        or base_estimate.preferred_tool != "none"
        or vertex_client is None
    ):
        return base_estimate

    try:
        result = await vertex_client.generate_json(
            TIER1_MODEL_ID,
            (
                "Classify the routing capabilities needed for this user prompt. "
                "Return each capability score from 0 to 1, choose a preferred "
                "tool, and briefly state why.\n\nPrompt:\n"
                f"{prompt}"
            ),
            response_schema=Layer3Disambiguation,
            thinking_level="MINIMAL",
            temperature=0.0,
            max_output_tokens=160,
        )
        parsed = result.parsed
        if not isinstance(parsed, Layer3Disambiguation):
            parsed = Layer3Disambiguation.model_validate_json(result.text)
        blended = {
            name: float(
                np.clip(
                    (getattr(base_estimate.capabilities, name) + getattr(parsed, name))
                    / 2.0,
                    0.0,
                    1.0,
                )
            )
            for name in HEAD_NAMES
        }
        flags = base_estimate.layer1_flags
        if flags["HAS_IMAGE"] == 1.0 or flags["HAS_AUDIO"] == 1.0:
            blended["multimodal"] = max(blended["multimodal"], 0.72)
        if flags["NEEDS_FRESHNESS"] == 1.0:
            blended["tool_use"] = max(blended["tool_use"], 0.78)
        if flags["HAS_MATH"] == 1.0:
            blended["tool_use"] = max(blended["tool_use"], 0.65)
        if flags["CORPUS_KEYWORD_HIT"] == 1.0:
            blended["needs_rag"] = max(blended["needs_rag"], 0.65)
        if flags["HIGH_RISK_DOMAIN"] == 1.0:
            blended["needs_verification"] = max(
                blended["needs_verification"], 0.65
            )
        return base_estimate.model_copy(
            update={
                "layer_used": 3,
                "capabilities": _capabilities(blended),
                "preferred_tool": parsed.preferred_tool,
                "override_reasons": [
                    *base_estimate.override_reasons,
                    f"Layer 3 disambiguation: {parsed.rationale}",
                ],
                "estimator_latency_ms": (
                    base_estimate.estimator_latency_ms + float(result.latency_ms)
                ),
                "layer3_cost_usd": float(result.usage.cost_usd),
            }
        )
    except Exception:
        logger.exception("Layer-3 capability disambiguation failed")
        return base_estimate
