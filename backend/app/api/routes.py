from __future__ import annotations

import asyncio
import json
import uuid
from contextlib import suppress
from typing import Any

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse

from app.api.rate_limit import enforce_rate_limit
from app.core.config import get_settings
from app.core.model_registry import (
    EMBEDDING_MODEL_ID,
    TIER1_MODEL_ID,
    TIER2_MODEL_ID,
    TIER3_MODEL_ID,
)
from app.core.schemas import InferRequest, ReplayRecord
from app.graph.workflow import stream_neuroroute
from app.router.complexity_estimator import estimate_async
from app.router.dag_compiler import compile_dag
from app.router.shortfall_matcher import (
    match_model,
    route_ladder,
)
from app.services.multimodal import (
    MAX_MEDIA_BYTES,
    MediaBlob,
    MediaValidationError,
    build_gemini_parts,
)
from app.storage.db import BudgetStatus

router = APIRouter()
_SENTINEL = object()
_STREAM_TIMEOUT_SECONDS = 15.0


def _event_frame(event: str, data: dict[str, Any]) -> str:
    return (
        f"event: {event}\ndata: "
        f"{json.dumps(data, default=str, separators=(',', ':'))}\n\n"
    )


def _get_media_blob(request: Request, media_id: str | None) -> MediaBlob | None:
    if media_id is None:
        return None
    media_blob = request.app.state.media_store.get(media_id)
    if media_blob is None:
        raise HTTPException(status_code=404, detail="Media not found or expired")
    return media_blob


def _budget_block_response(
    budget: BudgetStatus,
    cached_replays: list[dict[str, Any]],
) -> JSONResponse:
    return JSONResponse(
        status_code=429,
        content={
            "detail": "Daily USD budget cap reached",
            "budget_status": budget.status,
            "daily_spend_usd": budget.daily_spend_usd,
            "daily_cap_usd": budget.daily_cap_usd,
            "cached_replays": cached_replays,
        },
    )


async def _check_budget(
    request: Request,
) -> tuple[BudgetStatus, list[dict[str, Any]]]:
    budget = await request.app.state.db.check_daily_budget()
    if not budget.allow_request:
        replay_list = await request.app.state.db.list_replays(limit=5)
        cached_replays = [
            item.model_dump(mode="json") for item in replay_list.items
        ]
    else:
        cached_replays = []
    return budget, cached_replays


@router.get("/health")
async def health(request: Request) -> dict[str, Any]:
    budget = await request.app.state.db.check_daily_budget()
    settings = get_settings()
    return {
        "status": "ok",
        "project": settings.google_cloud_project,
        "location": settings.google_cloud_location,
        "budget_status": budget.status,
        "active_models": {
            "tier1": TIER1_MODEL_ID,
            "tier2": TIER2_MODEL_ID,
            "tier3": TIER3_MODEL_ID,
            "embedding": EMBEDDING_MODEL_ID,
        },
        "fastembed_ready": request.app.state.fastembed_ready,
        "rag_docs": request.app.state.rag_docs,
    }


@router.post("/route/preview", dependencies=[Depends(enforce_rate_limit)])
async def route_preview(
    payload: InferRequest,
    request: Request,
) -> dict[str, Any]:
    media_blob = _get_media_blob(request, payload.media_id)
    has_image = bool(media_blob and media_blob.metadata.modality == "image")
    has_audio = bool(media_blob and media_blob.metadata.modality == "audio")
    rag_hit, rag_score = request.app.state.rag_engine.has_bm25_hit(payload.prompt)
    estimate = await estimate_async(
        payload.prompt,
        has_image=has_image,
        has_audio=has_audio,
        corpus_bm25_hit=rag_hit,
        allow_layer3=False,
    )
    match = match_model(estimate.capabilities, tau=payload.tau)
    model_ladder = {
        name: result.model_dump(mode="json")
        for name, result in route_ladder(estimate.capabilities).items()
    }
    dag_plan = compile_dag(payload, estimate, match)
    return {
        "capabilities": estimate.capabilities.model_dump(mode="json"),
        "selected_model": match.selected_model,
        "confidence": estimate.raw_probabilities,
        "override_reasons": estimate.override_reasons,
        "model_ladder": model_ladder,
        "dag_plan": dag_plan.model_dump(mode="json"),
        "shortfall_scores": match.shortfall_scores,
        "rag_bm25_hit": rag_hit,
        "rag_bm25_score": rag_score,
        "estimator_latency_ms": estimate.estimator_latency_ms,
    }


@router.post("/infer/upload", dependencies=[Depends(enforce_rate_limit)])
async def upload_media(
    request: Request,
    file: UploadFile = File(...),
) -> dict[str, Any]:
    try:
        data = await file.read(MAX_MEDIA_BYTES + 1)
        if len(data) > MAX_MEDIA_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"Media payload exceeds {MAX_MEDIA_BYTES} bytes",
            )
        try:
            blob = request.app.state.media_store.stage(
                data,
                file.content_type or "",
                filename=file.filename or "upload",
            )
        except MediaValidationError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
        return blob.metadata.model_dump(mode="json")
    finally:
        await file.close()


@router.post("/infer/stream", dependencies=[Depends(enforce_rate_limit)])
async def infer_stream(
    payload: InferRequest,
    request: Request,
):
    budget, cached_replays = await _check_budget(request)
    if not budget.allow_request:
        return _budget_block_response(budget, cached_replays)
    effective_request = (
        payload.model_copy(update={"tau": max(payload.tau, 0.14)})
        if budget.force_economy
        else payload
    )
    _get_media_blob(request, effective_request.media_id)
    queue: asyncio.Queue[tuple[str, dict[str, Any]] | object] = asyncio.Queue(
        maxsize=64
    )

    async def produce() -> None:
        try:
            async for event in stream_neuroroute(
                effective_request,
                runtime=request.app.state.graph_runtime,
            ):
                event_name = event["event"]
                data = event["data"]
                if event_name == "run_complete":
                    record = ReplayRecord.model_validate(data)
                    record = await request.app.state.db.save_run_trace(record)
                    data = record.model_dump(mode="json")
                await queue.put((event_name, data))
        except Exception as exc:
            await queue.put(("error", {"message": str(exc)}))
        finally:
            await queue.put(_SENTINEL)

    async def response_events():
        producer = asyncio.create_task(produce())
        try:
            if budget.force_economy:
                yield _event_frame(
                    "budget_guardrail",
                    {
                        "status": budget.status,
                        "tau": effective_request.tau,
                        "daily_spend_usd": budget.daily_spend_usd,
                        "daily_cap_usd": budget.daily_cap_usd,
                    },
                )
            while True:
                try:
                    item = await asyncio.wait_for(
                        queue.get(), timeout=_STREAM_TIMEOUT_SECONDS
                    )
                except asyncio.TimeoutError:
                    yield ": ping\n\n"
                    continue
                if item is _SENTINEL:
                    break
                event_name, data = item
                yield _event_frame(event_name, data)
        finally:
            if not producer.done():
                producer.cancel()
            with suppress(asyncio.CancelledError):
                await producer

    return StreamingResponse(
        response_events(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/compare/frontier", dependencies=[Depends(enforce_rate_limit)])
async def frontier_compare(payload: InferRequest, request: Request):
    budget, cached_replays = await _check_budget(request)
    if not budget.allow_request:
        return _budget_block_response(budget, cached_replays)
    effective_request = (
        payload.model_copy(update={"tau": max(payload.tau, 0.14)})
        if budget.force_economy
        else payload
    )
    media_blob = _get_media_blob(request, effective_request.media_id)
    queue: asyncio.Queue[tuple[str, dict[str, Any]] | object] = asyncio.Queue(
        maxsize=128
    )
    lane_results: dict[str, Any] = {}
    compare_id = uuid.uuid4().hex

    async def run_neuroroute() -> None:
        try:
            async for event in stream_neuroroute(
                effective_request,
                runtime=request.app.state.graph_runtime,
            ):
                event_name = event["event"]
                data = event["data"]
                if event_name == "run_complete":
                    record = ReplayRecord.model_validate(data)
                    record = await request.app.state.db.save_run_trace(record)
                    lane_results["neuroroute"] = record
                    data = record.model_dump(mode="json")
                await queue.put((event_name, {**data, "lane": "neuroroute"}))
            record = lane_results.get("neuroroute")
            if record is not None:
                await queue.put(
                    (
                        "lane_complete",
                        {
                            "lane": "neuroroute",
                            "run_id": record.run_id,
                            "model": record.final_model,
                            "cost_usd": record.total_cost_usd,
                            "latency_ms": record.total_latency_ms,
                        },
                    )
                )
        except Exception as exc:
            await queue.put(
                ("error", {"lane": "neuroroute", "message": str(exc)})
            )
        finally:
            await queue.put(_SENTINEL)

    async def run_frontier() -> None:
        started = asyncio.get_running_loop().time()
        try:
            await queue.put(
                (
                    "node_start",
                    {
                        "lane": "frontier",
                        "node_id": "frontier",
                        "model_id": TIER3_MODEL_ID,
                    },
                )
            )
            contents = (
                build_gemini_parts(effective_request.prompt, media_blob)
                if media_blob is not None
                else effective_request.prompt
            )
            final_usage = None
            latency_ms = 0
            async for event in request.app.state.vertex_client.stream_text(
                TIER3_MODEL_ID,
                contents,
                thinking_level="MEDIUM",
                max_output_tokens=1024,
            ):
                if event.text:
                    await queue.put(
                        (
                            "token_delta",
                            {
                                "lane": "frontier",
                                "node_id": "frontier",
                                "model_id": TIER3_MODEL_ID,
                                "delta": event.text,
                            },
                        )
                    )
                if event.is_final:
                    final_usage = event.usage
                    latency_ms = event.latency_ms or int(
                        (asyncio.get_running_loop().time() - started) * 1000
                    )
            if final_usage is None:
                raise RuntimeError(
                    "Frontier stream ended without final usage metadata"
                )
            await request.app.state.db.record_spend(final_usage.cost_usd)
            lane_results["frontier"] = {
                "model": TIER3_MODEL_ID,
                "cost_usd": final_usage.cost_usd,
                "latency_ms": latency_ms,
                "run_id": compare_id,
            }
            await queue.put(
                (
                    "node_complete",
                    {
                        "lane": "frontier",
                        "node_id": "frontier",
                        "model_id": TIER3_MODEL_ID,
                        "status": "completed",
                        "usage": final_usage.model_dump(mode="json"),
                        "latency_ms": latency_ms,
                    },
                )
            )
            await queue.put(
                (
                    "lane_complete",
                    {
                        "lane": "frontier",
                        "run_id": compare_id,
                        "model": TIER3_MODEL_ID,
                        "cost_usd": final_usage.cost_usd,
                        "latency_ms": latency_ms,
                    },
                )
            )
        except Exception as exc:
            await queue.put(("error", {"lane": "frontier", "message": str(exc)}))
        finally:
            await queue.put(_SENTINEL)

    async def response_events():
        tasks = [
            asyncio.create_task(run_neuroroute()),
            asyncio.create_task(run_frontier()),
        ]
        sentinels = 0
        try:
            if budget.force_economy:
                yield _event_frame(
                    "budget_guardrail",
                    {
                        "status": budget.status,
                        "tau": effective_request.tau,
                        "daily_spend_usd": budget.daily_spend_usd,
                        "daily_cap_usd": budget.daily_cap_usd,
                    },
                )
            while sentinels < len(tasks):
                try:
                    item = await asyncio.wait_for(
                        queue.get(), timeout=_STREAM_TIMEOUT_SECONDS
                    )
                except asyncio.TimeoutError:
                    yield ": ping\n\n"
                    continue
                if item is _SENTINEL:
                    sentinels += 1
                    continue
                event_name, data = item
                yield _event_frame(event_name, data)

            neuroroute = lane_results.get("neuroroute")
            frontier = lane_results.get("frontier")
            if neuroroute is not None and frontier is not None:
                usd_saved = frontier["cost_usd"] - neuroroute.total_cost_usd
                ms_saved = frontier["latency_ms"] - neuroroute.total_latency_ms
                yield _event_frame(
                    "delta_summary",
                    {
                        "run_id": neuroroute.run_id,
                        "neuroroute_pathway": neuroroute.pathway,
                        "neuroroute_model": neuroroute.final_model,
                        "frontier_model": TIER3_MODEL_ID,
                        "neuroroute_cost_usd": neuroroute.total_cost_usd,
                        "frontier_cost_usd": frontier["cost_usd"],
                        "usd_saved": usd_saved,
                        "pct_cost_saved": (
                            usd_saved / frontier["cost_usd"] * 100.0
                            if frontier["cost_usd"] > 0
                            else 0.0
                        ),
                        "neuroroute_latency_ms": neuroroute.total_latency_ms,
                        "frontier_latency_ms": frontier["latency_ms"],
                        "ms_saved": ms_saved,
                        "pct_latency_saved": (
                            ms_saved / frontier["latency_ms"] * 100.0
                            if frontier["latency_ms"] > 0
                            else 0.0
                        ),
                        "inr_saved": usd_saved * 92.29,
                    },
                )
            else:
                yield _event_frame(
                    "error",
                    {"message": "A comparison lane ended without a completed result"},
                )
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            for task in tasks:
                with suppress(asyncio.CancelledError):
                    await task

    return StreamingResponse(
        response_events(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
