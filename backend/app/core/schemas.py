from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ContractModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class InferRequest(ContractModel):
    prompt: str = Field(min_length=1)
    tau: float = Field(default=0.04, ge=0.0, le=0.30)
    max_cost_usd: float = Field(default=0.08, ge=0.0)
    max_latency_ms: int = Field(default=25_000, gt=0)
    media_id: str | None = None
    force_adversarial_check: bool = False


class CapabilityVector(ContractModel):
    reasoning: float = Field(ge=0.0, le=1.0)
    coding: float = Field(ge=0.0, le=1.0)
    tool_use: float = Field(ge=0.0, le=1.0)
    multimodal: float = Field(ge=0.0, le=1.0)
    needs_rag: float = Field(ge=0.0, le=1.0)
    needs_verification: float = Field(ge=0.0, le=1.0)


class DAGNodeSpec(ContractModel):
    id: str = Field(min_length=1)
    kind: str = Field(min_length=1)
    label: str = Field(min_length=1)
    model_id: str | None = None
    thinking_level: str | None = None
    max_output_tokens: int | None = Field(default=None, gt=0)
    est_cost_usd: float = Field(ge=0.0)
    est_latency_ms: int = Field(ge=0)


class DAGPlan(ContractModel):
    pathway: str = Field(min_length=1)
    selected_model: str = Field(min_length=1)
    tau: float = Field(ge=0.0, le=0.30)
    nodes: list[DAGNodeSpec]
    edges: list[tuple[str, str]]
    decisions: dict[str, Any]
    est_cost_usd: float = Field(ge=0.0)
    est_latency_ms: int = Field(ge=0)


class TokenUsage(ContractModel):
    prompt_tokens: int = Field(ge=0)
    candidates_tokens: int = Field(ge=0)
    thoughts_tokens: int = Field(default=0, ge=0)
    cached_tokens: int = Field(default=0, ge=0)
    audio_input_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(ge=0)
    cost_usd: float = Field(ge=0.0)


class NodeExecutionRecord(ContractModel):
    node_id: str = Field(min_length=1)
    kind: str = Field(min_length=1)
    model_id: str | None
    status: str = Field(min_length=1)
    started_at_ms: int = Field(ge=0)
    ended_at_ms: int = Field(ge=0)
    latency_ms: int = Field(ge=0)
    usage: TokenUsage | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ConfidenceBreakdown(ContractModel):
    composite_score: float = Field(ge=0.0, le=1.0)
    active_signals: dict[str, float]
    weights_used: dict[str, float]
    whitebox_available: bool
    should_escalate: bool
    reasons: list[str] = Field(default_factory=list)


class VerifierResult(ContractModel):
    verdict: Literal["pass", "flag", "fail"]
    confidence_score: float = Field(ge=0.0, le=1.0)
    factual_risk: Literal["low", "medium", "high"]
    reasoning_gaps: list[str] = Field(default_factory=list)
    should_escalate: bool


class ReplayRecord(ContractModel):
    run_id: str = Field(min_length=1)
    created_at: datetime
    prompt: str
    tau: float = Field(ge=0.0, le=0.30)
    pathway: str
    selected_model: str
    final_model: str
    escalated: bool
    termination_reason: str
    dag_plan: DAGPlan
    nodes: list[NodeExecutionRecord]
    confidence: ConfidenceBreakdown
    answer: str
    pre_escalation_answer: str | None = None
    citations: list[dict[str, Any]] = Field(default_factory=list)
    total_cost_usd: float = Field(ge=0.0)
    counterfactual_frontier_usd: float = Field(ge=0.0)
    total_latency_ms: int = Field(ge=0)
