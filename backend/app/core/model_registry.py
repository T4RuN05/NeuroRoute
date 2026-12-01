from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Mapping


TIER1_MODEL_ID = "gemini-3.1-flash-lite"
TIER2_MODEL_ID = "gemini-3.8-flash"
TIER3_MODEL_ID = "gemini-3.1-pro-preview"
GEMINI_4_ARGON_MODEL_ID = "gemini-4-argon"
EMBEDDING_MODEL_ID = "gemini-embedding-001"


@dataclass(frozen=True, slots=True)
class ModelSpec:
    model_id: str
    input_price_per_1m: float
    output_price_per_1m: float
    audio_input_price_per_1m: float = 0.0
    non_global_multiplier: float = 1.0
    capabilities: Mapping[str, float] = field(default_factory=dict)
    valid_thinking_levels: tuple[str, ...] = ()
    default_thinking_level: str | None = None
    supports_logprobs: bool = False
    output_dimensionality: int | None = None


MODEL_REGISTRY: Mapping[str, ModelSpec] = MappingProxyType(
    {
        TIER1_MODEL_ID: ModelSpec(
            model_id=TIER1_MODEL_ID,
            input_price_per_1m=0.25,
            audio_input_price_per_1m=0.50,
            output_price_per_1m=1.50,
            capabilities=MappingProxyType(
                {
                    "reasoning": 0.52,
                    "coding": 0.58,
                    "tool_use": 0.60,
                    "multimodal": 0.68,
                }
            ),
            valid_thinking_levels=("MINIMAL", "LOW", "MEDIUM", "HIGH"),
            default_thinking_level="MINIMAL",
        ),
        TIER2_MODEL_ID: ModelSpec(
            model_id=TIER2_MODEL_ID,
            input_price_per_1m=0.75,
            audio_input_price_per_1m=0.75,
            output_price_per_1m=3.75,
            capabilities=MappingProxyType(
                {
                    "reasoning": 0.80,
                    "coding": 0.88,
                    "tool_use": 0.86,
                    "multimodal": 0.88,
                }
            ),
            valid_thinking_levels=("LOW", "MEDIUM", "HIGH"),
            default_thinking_level="MEDIUM",
        ),
        TIER3_MODEL_ID: ModelSpec(
            model_id=TIER3_MODEL_ID,
            input_price_per_1m=2.00,
            audio_input_price_per_1m=2.00,
            output_price_per_1m=12.00,
            capabilities=MappingProxyType(
                {
                    "reasoning": 0.96,
                    "coding": 0.95,
                    "tool_use": 0.94,
                    "multimodal": 0.95,
                }
            ),
            valid_thinking_levels=("LOW", "MEDIUM", "HIGH"),
            default_thinking_level="MEDIUM",
        ),
        GEMINI_4_ARGON_MODEL_ID: ModelSpec(
            model_id=GEMINI_4_ARGON_MODEL_ID,
            input_price_per_1m=4.00,
            audio_input_price_per_1m=4.00,
            output_price_per_1m=20.00,
            non_global_multiplier=1.10,
            capabilities=MappingProxyType(
                {
                    "reasoning": 0.98,
                    "coding": 0.97,
                    "tool_use": 0.96,
                    "multimodal": 0.96,
                }
            ),
            valid_thinking_levels=("LOW", "MEDIUM", "HIGH"),
            default_thinking_level="MEDIUM",
        ),
        EMBEDDING_MODEL_ID: ModelSpec(
            model_id=EMBEDDING_MODEL_ID,
            input_price_per_1m=0.15,
            output_price_per_1m=0.0,
            output_dimensionality=768,
        ),
    }
)

_RETIRED_MODEL_PREFIXES = ("gemini-1.5-", "gemini-2.0-", "gemini-2.5-")


def get_model_spec(model_id: str) -> ModelSpec:
    try:
        return MODEL_REGISTRY[model_id]
    except KeyError:
        if model_id.startswith(_RETIRED_MODEL_PREFIXES):
            raise ValueError(f"Retired model ID is not supported: {model_id}") from None
        raise ValueError(f"Unregistered model ID: {model_id}") from None


def clamp_thinking_level(model_id: str, level: str | None) -> str:
    spec = get_model_spec(model_id)
    if not spec.valid_thinking_levels:
        raise ValueError(f"Model {model_id} does not support thinking levels")

    requested = level.strip().upper() if level is not None else spec.default_thinking_level
    if requested is None:
        raise ValueError(f"Model {model_id} has no default thinking level")

    if requested == "MINIMAL" and model_id in {
        TIER2_MODEL_ID,
        TIER3_MODEL_ID,
        GEMINI_4_ARGON_MODEL_ID,
    }:
        requested = "LOW"

    if requested not in spec.valid_thinking_levels:
        raise ValueError(
            f"Thinking level {requested!r} is not supported by {model_id}"
        )
    return requested


def compute_cost_usd(
    model_id: str,
    prompt_tokens: int,
    candidates_tokens: int,
    thoughts_tokens: int = 0,
    audio_input_tokens: int = 0,
    location: str | None = None,
) -> float:
    spec = get_model_spec(model_id)
    token_counts = {
        "prompt_tokens": prompt_tokens,
        "candidates_tokens": candidates_tokens,
        "thoughts_tokens": thoughts_tokens,
        "audio_input_tokens": audio_input_tokens,
    }
    for name, count in token_counts.items():
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError(f"{name} must be a non-negative integer")
    if audio_input_tokens > prompt_tokens:
        raise ValueError("audio_input_tokens cannot exceed prompt_tokens")

    non_audio_input_tokens = prompt_tokens - audio_input_tokens
    input_cost = (
        non_audio_input_tokens * spec.input_price_per_1m
        + audio_input_tokens * spec.audio_input_price_per_1m
    ) / 1_000_000
    output_cost = (
        (candidates_tokens + thoughts_tokens) * spec.output_price_per_1m
    ) / 1_000_000
    regional_multiplier = (
        spec.non_global_multiplier
        if location is not None and location != "global"
        else 1.0
    )
    return (input_cost + output_cost) * regional_multiplier
