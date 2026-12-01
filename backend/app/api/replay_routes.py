from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from app.core.config import Settings, get_settings
from app.core.schemas import ReplayRecord
from app.storage.db import ReplayAggregates, ReplayListResponse

router = APIRouter(prefix="/api", tags=["replay-and-eval"])

EXPECTED_PATHWAYS = {
    "fast_direct",
    "hybrid_rag",
    "tool_python",
    "tool_search",
    "multimodal_native",
    "high_stakes_verified",
}
_OFFLINE_METRIC_KEYS = (
    "avg_acc",
    "avg_cost",
    "cost_save_pct",
    "perf_gain_pct",
    "gap_to_oracle",
)


class ScenarioCard(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    badge: str = Field(min_length=1)
    expected_pathway: Literal[
        "fast_direct",
        "hybrid_rag",
        "tool_python",
        "tool_search",
        "multimodal_native",
        "high_stakes_verified",
    ]
    prompt: str = Field(min_length=1)
    default_tau: float = Field(ge=0.0, le=0.30)
    force_adversarial_check: Literal[False]
    requires_media: Literal["image", "audio"] | None
    sample_file: str | None
    description: str = Field(min_length=1)


class TrapCard(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    trap_category: str = Field(min_length=1)
    prompt: str = Field(min_length=1)
    default_tau: Literal[0.04, 0.14]
    force_adversarial_check: Literal[True]
    expected_trap_failure: str = Field(min_length=1)
    expected_verified_answer: str = Field(min_length=1)
    why_it_fools_small_models: str = Field(min_length=1)


class PresetsResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scenarios: list[ScenarioCard]
    adversarial_traps: list[TrapCard]

    @model_validator(mode="after")
    def validate_card_counts_and_pathways(self) -> PresetsResponse:
        if len(self.scenarios) != 6:
            raise ValueError("Exactly six pathway scenarios are required")
        pathways = [scenario.expected_pathway for scenario in self.scenarios]
        if len(set(pathways)) != len(pathways) or set(pathways) != EXPECTED_PATHWAYS:
            raise ValueError("Scenarios must cover each expected pathway exactly once")
        if len({scenario.id for scenario in self.scenarios}) != 6:
            raise ValueError("Scenario IDs must be unique")
        if len(self.adversarial_traps) != 5:
            raise ValueError("Exactly five adversarial traps are required")
        if len({trap.id for trap in self.adversarial_traps}) != 5:
            raise ValueError("Adversarial trap IDs must be unique")
        return self


def _read_json_object(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=f"{label} file is missing") from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Unable to read {label}") from exc
    except UnicodeError as exc:
        raise HTTPException(status_code=500, detail=f"{label} is not valid UTF-8") from exc
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=500, detail=f"{label} contains invalid JSON") from exc
    if not isinstance(value, dict):
        raise HTTPException(status_code=500, detail=f"{label} must be a JSON object")
    return value


def _ready_eval_payload(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        **payload,
        "status": "ready",
        "generated_at": payload.get("generated_at"),
        "strategies": payload.get("strategies", []),
        "category_breakdown": payload.get("category_breakdown", []),
        "confidence_auroc": payload.get("confidence_auroc"),
    }


def _compact_offline_baseline(manifest_path: Path) -> dict[str, Any] | None:
    if not manifest_path.exists():
        return None
    manifest = _read_json_object(manifest_path, "Router manifest")
    offline = manifest.get("offline_pareto")
    if offline is None:
        return None
    if not isinstance(offline, dict):
        raise HTTPException(
            status_code=500,
            detail="Router manifest offline_pareto must be a JSON object",
        )

    reference_models = offline.get("reference_models", {})
    metric_definitions = offline.get("metric_definitions", {})
    presets = offline.get("presets", {})
    if not isinstance(reference_models, dict) or not isinstance(metric_definitions, dict):
        raise HTTPException(
            status_code=500,
            detail="Router manifest offline_pareto metadata is invalid",
        )
    if not isinstance(presets, dict):
        raise HTTPException(
            status_code=500,
            detail="Router manifest offline_pareto presets must be an object",
        )

    compact_presets: dict[str, Any] = {}
    for preset_name, preset in presets.items():
        if not isinstance(preset, dict):
            raise HTTPException(
                status_code=500,
                detail=f"Router manifest preset {preset_name!r} must be an object",
            )
        strategies = preset.get("strategies", {})
        routing_thresholds = preset.get("routing_thresholds", {})
        if not isinstance(strategies, dict) or not isinstance(
            routing_thresholds, dict
        ):
            raise HTTPException(
                status_code=500,
                detail=f"Router manifest preset data for {preset_name!r} is invalid",
            )
        compact_strategies: dict[str, dict[str, Any]] = {}
        for strategy_name, metrics in strategies.items():
            if not isinstance(metrics, dict):
                raise HTTPException(
                    status_code=500,
                    detail=(
                        f"Router manifest strategy {strategy_name!r} "
                        f"for {preset_name!r} is invalid"
                    ),
                )
            compact_strategies[strategy_name] = {
                key: metrics[key]
                for key in _OFFLINE_METRIC_KEYS
                if key in metrics
            }
        compact_presets[preset_name] = {
            "routing_thresholds": routing_thresholds,
            "strategies": compact_strategies,
        }

    return {
        "reference_models": reference_models,
        "metric_definitions": metric_definitions,
        "presets": compact_presets,
    }


@router.get("/replay/aggregate", response_model=ReplayAggregates)
async def replay_aggregate(
    request: Request,
    window: Literal["all", "session", "today"] = Query("all"),
) -> ReplayAggregates:
    return await request.app.state.db.get_aggregates(window=window)


@router.get("/replay", response_model=ReplayListResponse)
async def replay_list(
    request: Request,
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    pathway: str | None = None,
    model: str | None = None,
    escalated_only: bool = False,
    search: str | None = None,
) -> ReplayListResponse:
    return await request.app.state.db.list_replays(
        limit=limit,
        offset=offset,
        pathway=pathway,
        model=model,
        escalated_only=escalated_only,
        search=search,
    )


@router.get("/replay/{run_id}", response_model=ReplayRecord)
async def replay_detail(request: Request, run_id: str) -> ReplayRecord:
    record = await request.app.state.db.get_replay(run_id)
    if record is None:
        raise HTTPException(
            status_code=404,
            detail=f"Replay run '{run_id}' not found",
        )
    return record


@router.get("/eval/pareto")
async def pareto_eval(request: Request) -> dict[str, Any]:
    settings: Settings = get_settings()
    eval_path = settings.eval_results_path
    if eval_path.exists():
        return _ready_eval_payload(_read_json_object(eval_path, "Pareto evaluation"))

    latest = await request.app.state.db.get_latest_pareto_eval()
    if latest is not None:
        return _ready_eval_payload(latest)

    return {
        "status": "pending_eval",
        "message": "Live 180-query Vertex AI evaluation pending CP-23 execution.",
        "generated_at": None,
        "strategies": [],
        "category_breakdown": [],
        "confidence_auroc": None,
        "offline_baseline": _compact_offline_baseline(
            settings.artifacts_dir / "manifest.json"
        ),
    }


@router.get("/presets/adversarial", response_model=PresetsResponse)
async def adversarial_presets() -> PresetsResponse:
    settings = get_settings()
    presets_path = (
        settings.artifacts_dir.parent / "presets" / "scenarios.json"
    )
    payload = _read_json_object(presets_path, "Adversarial presets")
    try:
        return PresetsResponse.model_validate(payload)
    except ValidationError as exc:
        raise HTTPException(
            status_code=500,
            detail="Adversarial preset data failed validation",
        ) from exc
