from __future__ import annotations

from typing import Any, TypedDict

from app.core.schemas import (
    DAGPlan,
    InferRequest,
    NodeExecutionRecord,
    ReplayRecord,
)
from app.engine.confidence import ConfidenceEvaluationResult
from app.router.complexity_estimator import ComplexityEstimate
from app.router.shortfall_matcher import ShortfallMatchResult
from app.services.rag_engine import RAGRetrievalResult
from app.tools.python_sandbox import PythonSandboxResult
from app.tools.search_grounding import SearchGroundingResult


class NeuroRouteState(TypedDict, total=False):
    run_id: str
    created_at: str
    started_at_ms: float
    request: InferRequest
    estimate: ComplexityEstimate
    shortfall_match: ShortfallMatchResult
    ladder_tiers: dict[str, str]
    dag_plan: DAGPlan
    rag_result: RAGRetrievalResult | None
    generated_code: str | None
    sandbox_result: PythonSandboxResult | None
    search_result: SearchGroundingResult | None
    media_modality: str | None
    primary_model: str
    final_model: str
    draft_answer: str
    pre_escalation_answer: str | None
    final_answer: str
    citations: list[dict[str, Any]]
    confidence_eval: ConfidenceEvaluationResult | None
    escalation_decision: Any
    escalated: bool
    escalations_used: int
    termination_reason: str
    nodes: list[NodeExecutionRecord]
    replay_record: ReplayRecord | None
    errors: list[str]


def safe_emit(event: str, data: dict[str, Any]) -> None:
    try:
        from langgraph.config import get_stream_writer

        writer = get_stream_writer()
    except (LookupError, RuntimeError):
        return
    writer({"event": event, "data": data})
