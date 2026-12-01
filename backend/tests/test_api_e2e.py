from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest
import pytest_asyncio

from app.core.config import get_settings
from app.core.model_registry import TIER3_MODEL_ID
from app.main import app
from app.storage import db as db_module

_REPO_ROOT = Path(__file__).resolve().parents[2]
_MAIN_HEADERS = {"X-Forwarded-For": "198.51.100.10"}
_RATE_LIMIT_HEADERS = {"X-Forwarded-For": "198.51.100.99"}
_EXPECTED_PATHWAYS = {
    "fast_direct",
    "hybrid_rag",
    "tool_python",
    "tool_search",
    "multimodal_native",
    "high_stakes_verified",
}


@pytest_asyncio.fixture
async def api_client(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncIterator[httpx.AsyncClient]:
    previous_db = db_module._DB_SINGLETON
    monkeypatch.setenv("SQLITE_PATH", str(tmp_path / "e2e_neuroroute.db"))
    get_settings.cache_clear()
    db_module._DB_SINGLETON = None
    try:
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport,
                base_url="http://testserver",
                timeout=180.0,
            ) as client:
                yield client
    finally:
        db_module._DB_SINGLETON = previous_db
        get_settings.cache_clear()


async def _stream_events(
    client: httpx.AsyncClient,
    path: str,
    payload: dict[str, Any],
) -> list[dict[str, Any]]:
    async with client.stream(
        "POST",
        path,
        json=payload,
        headers=_MAIN_HEADERS,
    ) as response:
        assert response.status_code == 200
        assert response.headers["cache-control"] == "no-cache, no-transform"
        assert response.headers["x-accel-buffering"] == "no"
        events: list[dict[str, Any]] = []
        current_event: str | None = None
        async for line in response.aiter_lines():
            if line.startswith("event: "):
                current_event = line[7:]
            elif line.startswith("data: ") and current_event is not None:
                events.append(
                    {
                        "event": current_event,
                        "data": json.loads(line[6:]),
                    }
                )
                current_event = None
        return events


def _event(events: list[dict[str, Any]], name: str) -> dict[str, Any]:
    return next(item for item in events if item["event"] == name)


@pytest.mark.asyncio
async def test_full_backend_api_e2e(
    api_client: httpx.AsyncClient,
) -> None:
    client = api_client

    health_response = await client.get("/api/health")
    assert health_response.status_code == 200
    health = health_response.json()
    assert health["status"] == "ok"
    assert health["fastembed_ready"] is True
    assert health["rag_docs"] == 32
    assert health["active_models"]["tier3"] == TIER3_MODEL_ID

    pareto_response = await client.get("/api/eval/pareto")
    assert pareto_response.status_code == 200
    pareto = pareto_response.json()
    assert pareto["status"] == "pending_eval"
    assert pareto["offline_baseline"] is not None

    presets_response = await client.get("/api/presets/adversarial")
    assert presets_response.status_code == 200
    presets = presets_response.json()
    scenario_pathways = {
        scenario["expected_pathway"] for scenario in presets["scenarios"]
    }
    assert len(presets["scenarios"]) == 6
    assert scenario_pathways == _EXPECTED_PATHWAYS
    assert len(presets["adversarial_traps"]) == 5

    prompt = (
        "Implement a Python function that computes the exact eigenvalues of "
        "[[4, 1], [2, 3]], then use it to verify the result."
    )
    budget_before_preview = await app.state.db.check_daily_budget()
    tier_indexes: list[int] = []
    warm_latencies_ms: list[float] = []
    for tau, preset in ((0.14, "Eco"), (0.04, "Bal"), (0.01, "Perf")):
        for repeat in range(2):
            started = time.perf_counter()
            preview_response = await client.post(
                "/api/route/preview",
                json={"prompt": prompt, "tau": tau},
                headers=_MAIN_HEADERS,
            )
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            assert preview_response.status_code == 200
            preview = preview_response.json()
            tier_indexes.append(
                preview["model_ladder"][preset]["selected_tier_index"]
            )
            if repeat == 1:
                warm_latencies_ms.append(elapsed_ms)
    assert tier_indexes[0] <= tier_indexes[2] <= tier_indexes[4]
    assert max(warm_latencies_ms) < 100.0
    budget_after_preview = await app.state.db.check_daily_budget()
    assert budget_after_preview.daily_spend_usd == pytest.approx(
        budget_before_preview.daily_spend_usd
    )

    invoice_path = _REPO_ROOT / "data" / "samples" / "sample_invoice.png"
    invoice_bytes = invoice_path.read_bytes()
    upload_response = await client.post(
        "/api/infer/upload",
        files={"file": (invoice_path.name, invoice_bytes, "image/png")},
        headers=_MAIN_HEADERS,
    )
    assert upload_response.status_code == 200
    upload = upload_response.json()
    media_id = upload["media_id"]
    assert media_id
    assert upload["modality"] == "image"

    spoofed_response = await client.post(
        "/api/infer/upload",
        files={
            "file": (
                "invoice.exe",
                b"MZ\x90\x00not a PNG image",
                "image/png",
            )
        },
        headers=_MAIN_HEADERS,
    )
    assert spoofed_response.status_code == 415
    mime_response = await client.post(
        "/api/infer/upload",
        files={
            "file": (
                "payload.exe",
                b"MZ\x90\x00executable",
                "application/x-msdownload",
            )
        },
        headers=_MAIN_HEADERS,
    )
    assert mime_response.status_code == 415

    pathway_cases = (
        (
            "fast_direct",
            "What is the capital of Maharashtra?",
            0.04,
            None,
        ),
        (
            "hybrid_rag",
            "Explain Vertex AI gemini-3.1-flash-lite global pricing and why "
            "MINIMAL thinking is blocked on gemini-3.8-flash.",
            0.04,
            None,
        ),
        (
            "tool_python",
            "Compute the exact eigenvalues of matrix [[4, 1], [2, 3]] using "
            "Python and state both values.",
            0.04,
            None,
        ),
        (
            "tool_search",
            "What is the current RBI repo rate in India as of late 2026? "
            "Answer concisely.",
            0.04,
            None,
        ),
        (
            "multimodal_native",
            "Extract the invoice number and total due from this invoice.",
            0.04,
            media_id,
        ),
        (
            "high_stakes_verified",
            "Give a rigorous financial compliance and liability risk assessment "
            "for deploying an automated loan underwriting engine under RBI "
            "digital lending transparency principles in 5 concise bullet points.",
            0.01,
            None,
        ),
    )
    total_e2e_spend = 0.0
    replay_ids: list[str] = []
    for expected_pathway, pathway_prompt, tau, request_media_id in pathway_cases:
        request_body: dict[str, Any] = {
            "prompt": pathway_prompt,
            "tau": tau,
            "max_cost_usd": 0.08,
        }
        if request_media_id is not None:
            request_body["media_id"] = request_media_id
        events = await _stream_events(
            client,
            "/api/infer/stream",
            request_body,
        )
        event_names = [item["event"] for item in events]
        for required in (
            "dag_compiled",
            "node_start",
            "token_delta",
            "node_complete",
            "confidence_scored",
            "run_complete",
        ):
            assert required in event_names
        assert event_names.count("token_delta") >= 1
        assert event_names.index("dag_compiled") < event_names.index("token_delta")
        assert event_names.index("confidence_scored") < event_names.index("run_complete")

        completion = _event(events, "run_complete")["data"]
        assert completion["pathway"] == expected_pathway
        assert completion["answer"].strip()
        replay_id = completion["run_id"]
        replay_ids.append(replay_id)
        total_e2e_spend += completion["total_cost_usd"]

        replay_response = await client.get(f"/api/replay/{replay_id}")
        assert replay_response.status_code == 200
        replay = replay_response.json()
        assert replay["run_id"] == replay_id
        assert replay["pathway"] == expected_pathway
        assert replay["total_cost_usd"] == pytest.approx(
            completion["total_cost_usd"]
        )
        assert replay["nodes"]
        assert replay["dag_plan"]["pathway"] == expected_pathway
        print(
            f"pathway={expected_pathway} final_model={replay['final_model']} "
            f"latency_ms={replay['total_latency_ms']} "
            f"cost_usd={replay['total_cost_usd']:.8f}"
        )

    bat_and_ball = next(
        trap
        for trap in presets["adversarial_traps"]
        if trap["id"] == "bat_and_ball"
    )
    adversarial_events = await _stream_events(
        client,
        "/api/infer/stream",
        {
            "prompt": bat_and_ball["prompt"],
            "tau": 0.04,
            "max_cost_usd": 0.08,
            "force_adversarial_check": True,
        },
    )
    adversarial_names = [item["event"] for item in adversarial_events]
    assert "confidence_scored" in adversarial_names
    assert "run_complete" in adversarial_names
    scoring = _event(adversarial_events, "confidence_scored")["data"]
    signals = scoring["breakdown"]["active_signals"]
    assert "cross_tier_verifier" in signals
    assert "blackbox_consistency" in signals
    assert scoring["verifier_result"] is not None
    adversarial_replay = _event(adversarial_events, "run_complete")["data"]
    assert "0.05" in adversarial_replay["answer"] or "5 cents" in (
        adversarial_replay["answer"].lower()
    )
    if adversarial_replay["escalated"]:
        assert adversarial_replay["pre_escalation_answer"]
        assert adversarial_replay["termination_reason"] == "escalated_resolved"
    total_e2e_spend += adversarial_replay["total_cost_usd"]
    print(
        "adversarial=bat_and_ball "
        f"escalated={adversarial_replay['escalated']} "
        f"cost_usd={adversarial_replay['total_cost_usd']:.8f}"
    )

    comparison_events = await _stream_events(
        client,
        "/api/compare/frontier",
        {
            "prompt": "Explain what a hash table collision is in 2 concise sentences.",
            "tau": 0.04,
            "max_cost_usd": 0.08,
        },
    )
    comparison_lanes = {
        event["data"]["lane"]
        for event in comparison_events
        if isinstance(event["data"], dict) and "lane" in event["data"]
    }
    assert comparison_lanes == {"neuroroute", "frontier"}
    delta_summary = _event(comparison_events, "delta_summary")["data"]
    assert delta_summary["frontier_model"] == TIER3_MODEL_ID
    assert delta_summary["usd_saved"] > 0.0
    assert delta_summary["pct_cost_saved"] > 0.0
    total_e2e_spend += (
        delta_summary["neuroroute_cost_usd"]
        + delta_summary["frontier_cost_usd"]
    )
    print(
        f"delta_summary usd_saved={delta_summary['usd_saved']:.8f} "
        f"pct_cost_saved={delta_summary['pct_cost_saved']:.2f}"
    )

    aggregate_response = await client.get("/api/replay/aggregate")
    assert aggregate_response.status_code == 200
    aggregate = aggregate_response.json()
    assert aggregate["total_runs"] >= 8
    assert _EXPECTED_PATHWAYS <= set(aggregate["pathway_counts"])
    assert aggregate["total_frontier_usd"] > aggregate["total_neuroroute_usd"]
    assert aggregate["net_savings_pct"] > 0.0

    filtered_response = await client.get(
        "/api/replay",
        params={"pathway": "hybrid_rag", "limit": 5},
    )
    assert filtered_response.status_code == 200
    filtered = filtered_response.json()
    assert filtered["items"]
    assert all(item["pathway"] == "hybrid_rag" for item in filtered["items"])

    missing_response = await client.get("/api/replay/does-not-exist")
    assert missing_response.status_code == 404

    budget = await app.state.db.check_daily_budget()
    await app.state.db.record_spend(
        max(0.0, budget.daily_cap_usd - budget.daily_spend_usd)
    )
    assert (await app.state.db.check_daily_budget()).status == "blocked"
    blocked_response = await client.post(
        "/api/infer/stream",
        json={"prompt": "This request must be blocked before Vertex.", "tau": 0.04},
        headers=_MAIN_HEADERS,
    )
    assert blocked_response.status_code == 429
    blocked = blocked_response.json()
    assert blocked["budget_status"] == "blocked"
    assert blocked["cached_replays"]

    rate_responses: list[int] = []
    for _ in range(21):
        response = await client.post(
            "/api/infer/upload",
            files={"file": ("empty.png", b"", "image/png")},
            headers=_RATE_LIMIT_HEADERS,
        )
        rate_responses.append(response.status_code)
    assert rate_responses[:20] == [400] * 20
    assert rate_responses[20] == 429
    assert "retry-after" in response.headers

    assert total_e2e_spend < 0.08
    print(f"total_e2e_spend_usd={total_e2e_spend:.8f}")
