from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from app.core.model_registry import (
    TIER1_MODEL_ID,
    TIER2_MODEL_ID,
    TIER3_MODEL_ID,
    get_model_spec,
)
from app.core.schemas import CapabilityVector

CAPABILITY_WEIGHTS: dict[str, float] = {
    "reasoning": 0.35,
    "coding": 0.25,
    "tool_use": 0.20,
    "multimodal": 0.20,
}
TAU_PRESETS: dict[str, float] = {"Eco": 0.14, "Bal": 0.04, "Perf": 0.01}
GENERATIVE_TIERS: tuple[str, ...] = (
    TIER1_MODEL_ID,
    TIER2_MODEL_ID,
    TIER3_MODEL_ID,
)


class ShortfallMatchResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tau: float = Field(ge=0.0, le=0.30)
    selected_model: str = Field(min_length=1)
    selected_tier_index: int = Field(ge=0, le=2)
    shortfall_scores: dict[str, float]
    eligible_models: list[str]
    shortfall_margin: float = Field(ge=0.0)
    failed_open: bool


def compute_shortfall(capabilities: CapabilityVector, model_id: str) -> float:
    model_capabilities = get_model_spec(model_id).capabilities
    return sum(
        weight
        * max(0.0, getattr(capabilities, name) - model_capabilities[name])
        for name, weight in CAPABILITY_WEIGHTS.items()
    )


def match_model(
    capabilities: CapabilityVector, tau: float = 0.04
) -> ShortfallMatchResult:
    bounded_tau = min(0.30, max(0.0, float(tau)))
    shortfall_scores = {
        model_id: compute_shortfall(capabilities, model_id)
        for model_id in GENERATIVE_TIERS
    }
    eligible_models = [
        model_id
        for model_id in GENERATIVE_TIERS
        if shortfall_scores[model_id] <= bounded_tau
    ]

    if eligible_models:
        selected_model = eligible_models[0]
        selected_tier_index = GENERATIVE_TIERS.index(selected_model)
        boundary_distances = [
            bounded_tau - shortfall_scores[selected_model]
        ]
        boundary_distances.extend(
            shortfall_scores[model_id] - bounded_tau
            for model_id in GENERATIVE_TIERS[:selected_tier_index]
            if model_id not in eligible_models
        )
        shortfall_margin = max(0.0, min(boundary_distances))
        failed_open = False
    else:
        selected_model = min(
            GENERATIVE_TIERS,
            key=lambda model_id: shortfall_scores[model_id],
        )
        selected_tier_index = GENERATIVE_TIERS.index(selected_model)
        shortfall_margin = 0.0
        failed_open = True

    return ShortfallMatchResult(
        tau=bounded_tau,
        selected_model=selected_model,
        selected_tier_index=selected_tier_index,
        shortfall_scores=shortfall_scores,
        eligible_models=eligible_models,
        shortfall_margin=shortfall_margin,
        failed_open=failed_open,
    )


def route_ladder(
    capabilities: CapabilityVector,
) -> dict[str, ShortfallMatchResult]:
    ladder = {
        preset: match_model(capabilities, tau)
        for preset, tau in TAU_PRESETS.items()
    }
    assert (
        ladder["Eco"].selected_tier_index
        <= ladder["Bal"].selected_tier_index
        <= ladder["Perf"].selected_tier_index
    ), "Shortfall ladder must be monotonic from Eco through Perf"
    return ladder
