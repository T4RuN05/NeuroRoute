from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from google.genai import errors

from app.core.model_registry import GEMINI_4_ARGON_MODEL_ID, TIER3_MODEL_ID
from app.core.schemas import InferRequest, ReplayRecord
from app.graph.workflow import stream_neuroroute
from app.services.multimodal import get_media_store
from app.services.vertex_client import VertexClient

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PATHWAY_CASES = [
    (
        "fast_direct",
        "What is the capital of Maharashtra?",
        0.04,
    ),
    (
        "hybrid_rag",
        "Explain Vertex AI gemini-3.1-flash-lite global pricing and why MINIMAL "
        "thinking is blocked on gemini-3.8-flash.",
        0.04,
    ),
    (
        "tool_python",
        "Compute the exact eigenvalues of matrix [[4, 1], [2, 3]] using Python "
        "and state both values.",
        0.04,
    ),
    (
        "tool_search",
        "What is the current RBI repo rate in India as of late 2026? Reply "
        "concisely.",
        0.04,
    ),
    (
        "multimodal_native",
        "Extract the invoice number and total due from this invoice.",
        0.04,
    ),
    (
        "high_stakes_verified",
        "Give a rigorous financial compliance and liability risk assessment for "
        "deploying an automated loan underwriting engine under RBI digital "
        "lending transparency principles in 5 concise bullet points.",
        0.01,
    ),
]


@pytest.mark.asyncio
async def test_gemini4_fast_429_failover_caches_successful_region() -> None:
    client = object.__new__(VertexClient)
    client._location = "global"
    client._preferred_locations = {}
    client._preferred_location_cache_hits = {}
    client._global_429_latency_ms = {}
    client._async_client_for_location = lambda location, **_: location
    calls: list[str] = []

    async def request(location: str) -> str:
        calls.append(location)
        if location == "global":
            raise errors.ClientError(
                429,
                {
                    "error": {
                        "code": 429,
                        "message": "Resource exhausted",
                        "status": "RESOURCE_EXHAUSTED",
                    }
                },
            )
        return "regional response"

    response, location = await client._generate_with_location(
        GEMINI_4_ARGON_MODEL_ID,
        request,
    )
    assert response == "regional response"
    assert location == "us"
    assert calls == ["global", "us"]
    diagnostics = client.get_failover_diagnostics(GEMINI_4_ARGON_MODEL_ID)
    assert diagnostics["preferred_location_cache_hit"] is False
    assert diagnostics["global_429_latency_ms"] < 20_000

    calls.clear()
    response, location = await client._generate_with_location(
        GEMINI_4_ARGON_MODEL_ID,
        request,
    )
    assert response == "regional response"
    assert location == "us"
    assert calls == ["us"]
    assert client.get_failover_diagnostics(GEMINI_4_ARGON_MODEL_ID)[
        "preferred_location_cache_hit"
    ] is True


@pytest.fixture(scope="module")
def live_spend() -> Any:
    spend: list[float] = []
    yield spend
    total_spend = sum(spend)
    print(f"total_live_spend_usd={total_spend:.8f}")
    assert total_spend < 0.05


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("expected_pathway", "prompt", "tau"),
    _PATHWAY_CASES,
    ids=[case[0] for case in _PATHWAY_CASES],
)
async def test_live_six_pathway_workflow(
    expected_pathway: str,
    prompt: str,
    tau: float,
    live_spend: list[float],
) -> None:
    media_id: str | None = None
    if expected_pathway == "multimodal_native":
        invoice_path = _REPO_ROOT / "data" / "samples" / "sample_invoice.png"
        blob = get_media_store().stage(
            invoice_path.read_bytes(),
            "image/png",
            filename=invoice_path.name,
        )
        media_id = blob.metadata.media_id

    events = [
        event
        async for event in stream_neuroroute(
            InferRequest(
                prompt=prompt,
                tau=tau,
                media_id=media_id,
                max_cost_usd=0.08,
            )
        )
    ]
    event_names = [event["event"] for event in events]
    assert "dag_compiled" in event_names
    assert "node_start" in event_names
    assert "node_complete" in event_names
    assert "confidence_scored" in event_names
    assert "run_complete" in event_names
    token_deltas = [event for event in events if event["event"] == "token_delta"]
    assert len(token_deltas) >= 1

    dag_event = next(event for event in events if event["event"] == "dag_compiled")
    assert dag_event["data"]["dag_plan"]["pathway"] == expected_pathway
    completion_index = event_names.index("run_complete")
    confidence_index = event_names.index("confidence_scored")
    assert confidence_index < completion_index
    assert event_names.index("dag_compiled") < event_names.index("token_delta")

    start_indices: dict[str, int] = {}
    complete_indices: dict[str, int] = {}
    for index, event in enumerate(events):
        node_id = event["data"].get("node_id")
        if not isinstance(node_id, str):
            continue
        if event["event"] == "node_start":
            start_indices[node_id] = index
        elif event["event"] == "node_complete":
            complete_indices[node_id] = index
    assert start_indices
    assert all(
        node_id in start_indices and start_indices[node_id] < index
        for node_id, index in complete_indices.items()
    )

    completion_event = next(
        event for event in events if event["event"] == "run_complete"
    )
    replay = ReplayRecord.model_validate(completion_event["data"])
    assert replay.pathway == expected_pathway
    assert replay.answer.strip()
    assert replay.total_cost_usd > 0.0
    assert replay.counterfactual_frontier_usd > 0.0
    frontier_latency_ms: int | None = None
    frontier_location = "n/a"
    global_429_latency_ms: float | None = None
    if expected_pathway == "high_stakes_verified":
        assert replay.selected_model == TIER3_MODEL_ID
        frontier_node = next(
            node
            for node in replay.nodes
            if node.node_id == "generate_frontier"
        )
        assert frontier_node.metadata["location_used"] == "global"
        frontier_latency_ms = frontier_node.latency_ms
        frontier_location = frontier_node.metadata["location_used"]
        failover = frontier_node.metadata["failover"]
        global_429_latency_ms = failover["global_429_latency_ms"]
    live_spend.append(replay.total_cost_usd)
    print(
        f"pathway={expected_pathway} selected_model={replay.selected_model} "
        f"events_count={len(events)} token_deltas={len(token_deltas)} "
        f"confidence={replay.confidence.composite_score:.4f} "
        f"latency_ms={replay.total_latency_ms} "
        f"cost_usd={replay.total_cost_usd:.8f} "
        f"frontier_usd={replay.counterfactual_frontier_usd:.8f} "
        f"frontier_latency_ms={frontier_latency_ms} "
        f"frontier_location={frontier_location} "
        f"global_429_ms={global_429_latency_ms}"
    )
