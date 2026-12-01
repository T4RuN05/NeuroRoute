from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import pytest_asyncio
from langgraph.graph import END, START, StateGraph

from app.core.model_registry import TIER1_MODEL_ID, TIER2_MODEL_ID, TIER3_MODEL_ID
from app.core.schemas import (
    ConfidenceBreakdown,
    DAGNodeSpec,
    DAGPlan,
    InferRequest,
    NodeExecutionRecord,
    ReplayRecord,
    TokenUsage,
    VerifierResult,
)
from app.engine import confidence
from app.engine.confidence import (
    ConfidenceEvaluationResult,
    ConfidenceInput,
    run_cross_tier_verifier,
)
from app.graph.escalation import (
    NEXT_TIER_MAP,
    build_escalation_prompt,
    decide_escalation,
)
from app.graph.nodes import GraphRuntime, build_graph_nodes, make_initial_state
from app.graph.state import NeuroRouteState
from app.graph.workflow import stream_neuroroute
from app.services.multimodal import get_media_store
from app.services.rag_engine import RetrievedChunk
from app.services.vertex_client import GenerationResult, VertexClient
from app.tools.python_sandbox import PythonSandboxResult

_REPO_ROOT = Path(__file__).resolve().parents[2]
_FLAWED_DRAFT = (
    "The ball costs $0.10 because $1.10 minus $1.00 is $0.10."
)
_BAT_BALL_PROMPT = (
    "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the "
    "ball. How much does the ball cost?"
)


def _evaluation(
    *,
    score: float = 0.2,
    should_escalate: bool = True,
) -> ConfidenceEvaluationResult:
    return ConfidenceEvaluationResult(
        breakdown=ConfidenceBreakdown(
            composite_score=score,
            active_signals={"cross_tier_verifier": score},
            weights_used={"cross_tier_verifier": 1.0},
            whitebox_available=False,
            should_escalate=should_escalate,
            reasons=["Verifier flagged a reasoning error."],
        ),
        verifier_result=VerifierResult(
            verdict="fail" if should_escalate else "pass",
            confidence_score=score,
            factual_risk="high" if should_escalate else "low",
            reasoning_gaps=(
                ["The ball price calculation is incorrect."]
                if should_escalate
                else []
            ),
            should_escalate=should_escalate,
        ),
        verifier_model=TIER2_MODEL_ID,
        latency_ms=1.0,
    )


def _plan(primary_model: str = TIER1_MODEL_ID) -> DAGPlan:
    return DAGPlan(
        pathway="fast_direct",
        selected_model=primary_model,
        tau=0.04,
        nodes=[
            DAGNodeSpec(
                id="verify",
                kind="verifier",
                label="Independent verifier",
                model_id=TIER2_MODEL_ID,
                thinking_level="LOW",
                max_output_tokens=320,
                est_cost_usd=0.0,
                est_latency_ms=0,
            )
        ],
        edges=[],
        decisions={
            "use_verifier": True,
            "stop_confidence_threshold": 0.78,
        },
        est_cost_usd=0.0,
        est_latency_ms=0,
    )


def _state(
    *,
    primary_model: str = TIER1_MODEL_ID,
    confidence_eval: ConfidenceEvaluationResult | None = None,
    max_cost_usd: float = 0.08,
    max_latency_ms: int = 25_000,
    escalations_used: int = 0,
) -> NeuroRouteState:
    request = InferRequest(
        prompt=_BAT_BALL_PROMPT,
        tau=0.04,
        max_cost_usd=max_cost_usd,
        max_latency_ms=max_latency_ms,
    )
    state = make_initial_state(request)
    state.update(
        {
            "primary_model": primary_model,
            "final_model": primary_model,
            "dag_plan": _plan(primary_model),
            "draft_answer": _FLAWED_DRAFT,
            "confidence_eval": confidence_eval or _evaluation(),
            "escalations_used": escalations_used,
        }
    )
    return state


def test_next_tier_map_is_a_one_hop_ladder() -> None:
    assert NEXT_TIER_MAP == {
        TIER1_MODEL_ID: TIER2_MODEL_ID,
        TIER2_MODEL_ID: TIER3_MODEL_ID,
        TIER3_MODEL_ID: None,
    }


@pytest.mark.parametrize(
    ("score", "should_escalate"),
    [(0.92, False)],
)
def test_confident_pass_stops_escalation(
    score: float,
    should_escalate: bool,
) -> None:
    decision = decide_escalation(
        _state(confidence_eval=_evaluation(score=score, should_escalate=should_escalate))
    )
    assert decision.should_escalate is False
    assert decision.termination_reason == "confident_pass"


def test_escalation_hard_limit_and_max_tier() -> None:
    limited = decide_escalation(
        _state(
            confidence_eval=_evaluation(score=0.05),
            escalations_used=1,
        )
    )
    assert limited.should_escalate is False
    assert limited.termination_reason == "escalated_resolved"

    max_tier = decide_escalation(
        _state(
            primary_model=TIER3_MODEL_ID,
            confidence_eval=_evaluation(score=0.05),
        )
    )
    assert max_tier.should_escalate is False
    assert max_tier.termination_reason == "max_tier_reached"


def test_budget_guardrail_and_low_thinking_downgrade() -> None:
    capped = decide_escalation(
        _state(
            confidence_eval=_evaluation(score=0.05),
            max_cost_usd=0.001,
        ),
        elapsed_ms=1.0,
    )
    assert capped.should_escalate is False
    assert capped.termination_reason == "budget_capped"

    viable = decide_escalation(
        _state(
            confidence_eval=_evaluation(score=0.05),
            max_cost_usd=0.002,
        ),
        elapsed_ms=1.0,
    )
    assert viable.should_escalate is True
    assert viable.target_model == TIER2_MODEL_ID
    assert viable.target_thinking_level == "LOW"
    assert viable.target_max_output_tokens == 512
    assert viable.budget_downgraded is True
    assert viable.current_cost_usd + viable.est_next_cost_usd <= 0.002


def test_latency_guardrail_precedes_budget_estimation() -> None:
    decision = decide_escalation(
        _state(
            confidence_eval=_evaluation(score=0.05),
            max_latency_ms=25_000,
        ),
        elapsed_ms=25_000,
    )
    assert decision.should_escalate is False
    assert decision.termination_reason == "latency_capped"
    assert decision.est_next_cost_usd == 0.0


def test_escalation_prompt_preserves_paid_context_and_critique() -> None:
    state = _state()
    state["rag_result"] = SimpleNamespace(
        chunks=[
            RetrievedChunk(
                chunk_id="doc-1::c01",
                doc_id="doc-1",
                title="Calculation reference",
                domain="math",
                section="Ball problem",
                text="Let the ball cost x; the bat costs x + 1.00.",
                rrf_score=0.05,
                dense_score=0.9,
                bm25_score=4.0,
                dense_rank=1,
                bm25_rank=1,
            )
        ]
    )
    state["sandbox_result"] = PythonSandboxResult(
        allowed=True,
        exit_code=0,
        stdout="0.05\n",
        stderr="sandbox stderr",
        timed_out=False,
        latency_ms=1.0,
        code_executed="print(0.05)",
    )
    prompt = build_escalation_prompt(state)
    assert _BAT_BALL_PROMPT in prompt
    assert "[doc-1] Calculation reference" in prompt
    assert "stdout:\n0.05" in prompt
    assert "stderr:\nsandbox stderr" in prompt
    assert _FLAWED_DRAFT in prompt
    assert "The ball price calculation is incorrect." in prompt
    assert "Verifier flagged a reasoning error." in prompt
    assert "Do not repeat errors from the rejected draft." in prompt


@pytest.mark.asyncio
async def test_cross_tier_verifier_receives_media_and_risk_calibration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class CapturingClient:
        contents: Any = None
        kwargs: dict[str, Any] = {}

        async def generate_json(
            self,
            model_id: str,
            contents: Any,
            response_schema: type[VerifierResult],
            **kwargs: Any,
        ) -> GenerationResult:
            self.contents = contents
            self.kwargs = kwargs
            return GenerationResult(
                text="",
                usage=TokenUsage(
                    prompt_tokens=1,
                    candidates_tokens=1,
                    total_tokens=2,
                    cost_usd=0.0001,
                ),
                latency_ms=1,
                location_used="global",
                raw_response=None,
                parsed=VerifierResult(
                    verdict="pass",
                    confidence_score=0.9,
                    factual_risk="low",
                    reasoning_gaps=[],
                    should_escalate=False,
                ),
            )

    media_blob = object()
    media_parts = [object(), "audit text"]
    monkeypatch.setattr(
        confidence,
        "build_gemini_parts",
        lambda prompt, blob: media_parts if blob is media_blob else [],
    )
    client = CapturingClient()
    await run_cross_tier_verifier(
        ConfidenceInput(
            prompt="Read the image.",
            draft_answer="The image says hello.",
            primary_model=TIER1_MODEL_ID,
            pathway="multimodal_native",
            media_blob=media_blob,
        ),
        vertex_client=client,  # type: ignore[arg-type]
    )
    assert client.contents == media_parts
    system_instruction = client.kwargs["system_instruction"]
    assert (
        "factual_risk measures ONLY the risk that the draft answer contains "
        "factual errors, hallucinations, math mistakes, or unsupported "
        "claims—NOT whether the prompt's domain (finance, legal, medical, "
        "compliance) is sensitive."
    ) in system_instruction


def _subgraph(runtime: GraphRuntime) -> Any:
    graph_nodes = build_graph_nodes(runtime)
    graph = StateGraph(NeuroRouteState)
    graph.add_node("confidence", graph_nodes["confidence"])
    graph.add_node("escalation_gate", graph_nodes["escalation_gate"])
    graph.add_node("escalate_execute", graph_nodes["escalate_execute"])
    graph.add_node("finalize", graph_nodes["finalize"])
    graph.add_edge(START, "confidence")
    graph.add_edge("confidence", "escalation_gate")
    graph.add_conditional_edges(
        "escalation_gate",
        lambda state: (
            "escalate"
            if state["escalation_decision"].should_escalate
            else "finalize"
        ),
        {"escalate": "escalate_execute", "finalize": "finalize"},
    )
    graph.add_edge("escalate_execute", "finalize")
    graph.add_edge("finalize", END)
    return graph.compile()


async def _run_injected_graph(
    vertex_client: VertexClient,
    *,
    max_cost_usd: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    request = InferRequest(
        prompt=_BAT_BALL_PROMPT,
        tau=0.04,
        max_cost_usd=max_cost_usd,
        max_latency_ms=120_000,
        force_adversarial_check=True,
    )
    state = _state(
        confidence_eval=None,
        max_cost_usd=max_cost_usd,
        max_latency_ms=120_000,
    )
    state["request"] = request
    state["dag_plan"] = _plan()
    state["draft_answer"] = _FLAWED_DRAFT
    state["primary_model"] = TIER1_MODEL_ID
    graph = _subgraph(GraphRuntime(vertex_client=vertex_client))
    events: list[dict[str, Any]] = []
    final_updates: dict[str, Any] = {}
    async for chunk in graph.astream(
        state,
        stream_mode=["updates", "custom"],
        version="v2",
    ):
        if not isinstance(chunk, dict):
            continue
        if chunk.get("type") == "custom":
            payload = chunk.get("data")
            if isinstance(payload, dict):
                event = payload.get("event")
                data = payload.get("data")
                if isinstance(event, str) and isinstance(data, dict):
                    events.append({"event": event, "data": data})
        elif chunk.get("type") == "updates":
            update_data = chunk.get("data")
            if isinstance(update_data, dict):
                for values in update_data.values():
                    if isinstance(values, dict):
                        final_updates.update(values)
    return events, final_updates


@pytest.fixture(scope="module")
def live_spend() -> list[float]:
    spend: list[float] = []
    yield spend
    total_spend = sum(spend)
    print(f"total_live_spend_usd={total_spend:.8f}")
    assert total_spend < 0.025


@pytest_asyncio.fixture(scope="module")
async def vertex_client() -> Any:
    client = VertexClient()
    try:
        yield client
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_live_one_hop_adversarial_rescue(
    vertex_client: VertexClient,
    live_spend: list[float],
) -> None:
    events, final_updates = await _run_injected_graph(
        vertex_client,
        max_cost_usd=0.08,
    )
    completion = next(event for event in events if event["event"] == "run_complete")
    replay = ReplayRecord.model_validate(completion["data"])
    assert any(event["event"] == "escalation_triggered" for event in events)
    assert replay.escalated is True
    assert final_updates["escalations_used"] == 1
    assert replay.final_model == TIER2_MODEL_ID
    assert replay.pre_escalation_answer is not None
    assert "$0.10" in replay.pre_escalation_answer
    answer = replay.answer.lower()
    assert "$0.05" in answer or "5 cents" in answer
    live_spend.append(replay.total_cost_usd)
    print(
        "live_adversarial_rescue "
        f"escalated={replay.escalated} "
        f"escalations_used={final_updates['escalations_used']} "
        f"final_model={replay.final_model} "
        f"pre_escalation_has_0.10={'$0.10' in replay.pre_escalation_answer} "
        f"answer={replay.answer!r} cost_usd={replay.total_cost_usd:.8f}"
    )


@pytest.mark.asyncio
async def test_live_budget_capped_guardrail(
    vertex_client: VertexClient,
    live_spend: list[float],
) -> None:
    events, _ = await _run_injected_graph(
        vertex_client,
        max_cost_usd=0.001,
    )
    completion = next(event for event in events if event["event"] == "run_complete")
    replay = ReplayRecord.model_validate(completion["data"])
    guardrail = next(event for event in events if event["event"] == "budget_guardrail")
    assert guardrail["data"]["termination_reason"] == "budget_capped"
    assert replay.escalated is False
    assert replay.termination_reason == "budget_capped"
    assert replay.final_model == TIER1_MODEL_ID
    live_spend.append(replay.total_cost_usd)
    print(
        "live_budget_guardrail "
        f"termination_reason={replay.termination_reason} "
        f"escalated={replay.escalated} final_model={replay.final_model} "
        f"cost_usd={replay.total_cost_usd:.8f}"
    )


@pytest.mark.asyncio
async def test_live_multimodal_verifier_sees_invoice(
    vertex_client: VertexClient,
    live_spend: list[float],
) -> None:
    invoice_path = _REPO_ROOT / "data" / "samples" / "sample_invoice.png"
    blob = get_media_store().stage(
        invoice_path.read_bytes(),
        "image/png",
        filename=invoice_path.name,
    )
    events = [
        event
        async for event in stream_neuroroute(
            InferRequest(
                prompt="Extract the invoice number and total due from this invoice.",
                tau=0.04,
                media_id=blob.metadata.media_id,
                max_cost_usd=0.08,
            ),
            runtime=GraphRuntime(vertex_client=vertex_client),
        )
    ]
    completion = next(event for event in events if event["event"] == "run_complete")
    replay = ReplayRecord.model_validate(completion["data"])
    assert replay.confidence.composite_score >= 0.75
    assert replay.escalated is False
    assert replay.termination_reason == "confident_pass"
    assert "INV-2026-884" in replay.answer
    assert "19,116" in replay.answer or "19116" in replay.answer
    live_spend.append(replay.total_cost_usd)
    print(
        "live_multimodal_verifier "
        f"confidence={replay.confidence.composite_score:.4f} "
        f"escalated={replay.escalated} "
        f"termination_reason={replay.termination_reason} "
        f"invoice_correct=True cost_usd={replay.total_cost_usd:.8f}"
    )
