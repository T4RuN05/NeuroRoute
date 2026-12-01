from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Protocol

from app.core.model_registry import (
    EMBEDDING_MODEL_ID,
    TIER1_MODEL_ID,
    TIER3_MODEL_ID,
)
from app.core.schemas import (
    InferRequest,
    NodeExecutionRecord,
    ReplayRecord,
    TokenUsage,
)
from app.engine.confidence import ConfidenceEngine, ConfidenceInput
from app.graph.escalation import (
    EscalationDecision,
    build_escalation_prompt,
    decide_escalation,
)
from app.graph.state import NeuroRouteState, safe_emit
from app.router import complexity_estimator
from app.router.complexity_estimator import ComplexityEstimate
from app.router.dag_compiler import compile_dag
from app.router.shortfall_matcher import (
    ShortfallMatchResult,
    match_model,
    route_ladder,
)
from app.services.multimodal import (
    MediaStore,
    build_gemini_parts,
    get_media_store,
)
from app.services.rag_engine import HybridRAGEngine, get_rag_engine
from app.services.vertex_client import StreamTextEvent, VertexClient
from app.storage.db import compute_counterfactual_frontier_usd
from app.tools.python_sandbox import PythonSandboxResult, execute_python_sandbox
from app.tools.search_grounding import SearchGroundingResult, run_search_grounding


class Estimator(Protocol):
    async def estimate_async(
        self,
        prompt: str,
        *,
        has_image: bool = False,
        has_audio: bool = False,
        has_pdf: bool = False,
        corpus_bm25_hit: bool = False,
        vertex_client: VertexClient | None = None,
        shortfall_margin: float = 1.0,
        allow_layer3: bool = False,
    ) -> ComplexityEstimate: ...

    async def resolve_layer3_ambiguity(
        self,
        prompt: str,
        base_estimate: ComplexityEstimate,
        *,
        vertex_client: VertexClient | None,
        shortfall_margin: float,
        allow_layer3: bool = False,
    ) -> ComplexityEstimate: ...


_vertex_client: VertexClient | None = None
_vertex_client_lock = threading.Lock()


def get_vertex_client() -> VertexClient:
    global _vertex_client
    if _vertex_client is None:
        with _vertex_client_lock:
            if _vertex_client is None:
                _vertex_client = VertexClient()
    return _vertex_client


@dataclass(slots=True)
class GraphRuntime:
    vertex_client: VertexClient = field(default_factory=get_vertex_client)
    estimator: Estimator = field(default_factory=lambda: complexity_estimator)
    rag_engine: HybridRAGEngine = field(default_factory=get_rag_engine)
    media_store: MediaStore = field(default_factory=get_media_store)
    confidence_engine: ConfidenceEngine = field(default_factory=ConfidenceEngine)


def _start_node(node_id: str, *, model_id: str | None = None) -> float:
    safe_emit(
        "node_start",
        {"node_id": node_id, **({"model_id": model_id} if model_id else {})},
    )
    return time.perf_counter() * 1000.0


def _record_node(
    state: NeuroRouteState,
    *,
    node_id: str,
    kind: str,
    started_at_ms: float,
    model_id: str | None = None,
    usage: TokenUsage | None = None,
    status: str = "completed",
    metadata: dict[str, Any] | None = None,
) -> NodeExecutionRecord:
    ended_at_ms = time.perf_counter() * 1000.0
    record = NodeExecutionRecord(
        node_id=node_id,
        kind=kind,
        model_id=model_id,
        status=status,
        started_at_ms=max(0, int(started_at_ms)),
        ended_at_ms=max(0, int(ended_at_ms)),
        latency_ms=max(0, int(ended_at_ms - started_at_ms)),
        usage=usage,
        metadata=metadata or {},
    )
    state["nodes"] = [*state.get("nodes", []), record]
    return record


def _usage_payload(usage: TokenUsage | None) -> dict[str, Any] | None:
    return usage.model_dump(mode="json") if usage is not None else None


def _node_spec(state: NeuroRouteState, node_id: str):
    plan = state["dag_plan"]
    for node in plan.nodes:
        if node.id == node_id:
            return node
    raise RuntimeError(f"DAG plan is missing required node {node_id!r}")


def _append_error(state: NeuroRouteState, message: str) -> None:
    state["errors"] = [*state.get("errors", []), message]


def _emit_text_deltas(
    text: str,
    *,
    node_id: str,
    model_id: str,
) -> None:
    for offset in range(0, len(text), 80):
        safe_emit(
            "token_delta",
            {
                "node_id": node_id,
                "model_id": model_id,
                "delta": text[offset : offset + 80],
            },
        )


def build_graph_nodes(
    runtime: GraphRuntime,
) -> dict[str, Any]:
    async def estimate_node(state: NeuroRouteState) -> dict[str, Any]:
        started_at_ms = _start_node("estimate")
        request = state["request"]
        corpus_bm25_hit, bm25_score = runtime.rag_engine.has_bm25_hit(
            request.prompt
        )
        media_blob = (
            runtime.media_store.get(request.media_id)
            if request.media_id is not None
            else None
        )
        has_image = bool(media_blob and media_blob.metadata.modality == "image")
        has_audio = bool(media_blob and media_blob.metadata.modality == "audio")

        estimate = await runtime.estimator.estimate_async(
            request.prompt,
            has_image=has_image,
            has_audio=has_audio,
            corpus_bm25_hit=corpus_bm25_hit,
            vertex_client=runtime.vertex_client,
        )
        shortfall_match = match_model(estimate.capabilities, tau=request.tau)
        if shortfall_match.shortfall_margin < 0.015:
            upgraded = await runtime.estimator.resolve_layer3_ambiguity(
                request.prompt,
                estimate,
                vertex_client=runtime.vertex_client,
                shortfall_margin=shortfall_match.shortfall_margin,
                allow_layer3=True,
            )
            if upgraded.layer_used > estimate.layer_used:
                estimate = upgraded
                shortfall_match = match_model(
                    estimate.capabilities,
                    tau=request.tau,
                )

        ladder = route_ladder(estimate.capabilities)
        route_estimate = estimate
        high_stakes_priority = (
            request.tau <= 0.05
            and estimate.layer1_flags.get("HIGH_RISK_DOMAIN") == 1.0
        )
        if high_stakes_priority:
            route_estimate = estimate.model_copy(
                update={
                    "capabilities": estimate.capabilities.model_copy(
                        update={"needs_rag": 0.0}
                    ),
                    "layer1_flags": {
                        **estimate.layer1_flags,
                        "CORPUS_KEYWORD_HIT": 0.0,
                    },
                    "preferred_tool": "none",
                }
            )
        dag_plan = compile_dag(request, route_estimate, shortfall_match)
        if high_stakes_priority:
            plan_nodes = [
                node.model_copy(update={"thinking_level": "LOW"})
                if node.id == "generate_frontier"
                and node.model_id == dag_plan.selected_model
                and node.thinking_level == "HIGH"
                else node
                for node in dag_plan.nodes
            ]
            decisions = dict(dag_plan.decisions)
            decisions["thinking_level"] = next(
                (
                    node.thinking_level
                    for node in plan_nodes
                    if node.id == "generate_frontier"
                ),
                decisions.get("thinking_level"),
            )
            decisions["latency_budget_thinking_override"] = "HIGH->LOW"
            dag_plan = dag_plan.model_copy(
                update={"nodes": plan_nodes, "decisions": decisions}
            )
        ladder_tiers = {
            preset: result.selected_model for preset, result in ladder.items()
        }
        estimator_usage = (
            TokenUsage(
                prompt_tokens=0,
                candidates_tokens=0,
                thoughts_tokens=0,
                total_tokens=0,
                cost_usd=estimate.layer3_cost_usd,
            )
            if estimate.layer3_cost_usd > 0
            else None
        )
        _record_node(
            state,
            node_id="estimate",
            kind="estimator",
            started_at_ms=started_at_ms,
            model_id=TIER1_MODEL_ID if estimator_usage else None,
            usage=estimator_usage,
            metadata={
                "layer_used": estimate.layer_used,
                "estimator_latency_ms": estimate.estimator_latency_ms,
                "layer3_cost_usd": estimate.layer3_cost_usd,
                "bm25_hit": corpus_bm25_hit,
                "bm25_score": bm25_score,
                "has_image": has_image,
                "has_audio": has_audio,
                "shortfall_margin": shortfall_match.shortfall_margin,
                "high_stakes_priority": high_stakes_priority,
            },
        )
        safe_emit(
            "node_complete",
            {
                "node_id": "estimate",
                "layer_used": estimate.layer_used,
                "latency_ms": estimate.estimator_latency_ms,
                "usage": _usage_payload(estimator_usage),
            },
        )
        safe_emit(
            "dag_compiled",
            {
                "run_id": state["run_id"],
                "dag_plan": dag_plan.model_dump(mode="json"),
                "capabilities": estimate.capabilities.model_dump(mode="json"),
                "layer_used": estimate.layer_used,
                "shortfall_scores": shortfall_match.shortfall_scores,
                "ladder_tiers": ladder_tiers,
                "decisions": dag_plan.decisions,
            },
        )
        return {
            "estimate": estimate,
            "shortfall_match": shortfall_match,
            "ladder_tiers": ladder_tiers,
            "dag_plan": dag_plan,
            "primary_model": dag_plan.selected_model,
            "final_model": dag_plan.selected_model,
            "nodes": state["nodes"],
            "media_modality": (
                media_blob.metadata.modality if media_blob is not None else None
            ),
        }

    async def hybrid_rag_node(state: NeuroRouteState) -> dict[str, Any]:
        started_at_ms = _start_node("hybrid_rag")
        result = await runtime.rag_engine.retrieve(
            state["request"].prompt,
            vertex_client=runtime.vertex_client,
            k=5,
        )
        citations = [
            {
                "type": "rag",
                "doc_id": chunk.doc_id,
                "title": chunk.title,
                "section": chunk.section,
                "rrf_score": chunk.rrf_score,
                "excerpt": chunk.text[:320],
            }
            for chunk in result.chunks
        ]
        _record_node(
            state,
            node_id="hybrid_rag",
            kind="retrieval",
            started_at_ms=started_at_ms,
            model_id=EMBEDDING_MODEL_ID,
            usage=result.usage,
            metadata={
                "chunk_ids": [chunk.chunk_id for chunk in result.chunks],
                "top_score": result.top_score,
                "fusion_latency_ms": result.fusion_latency_ms,
            },
        )
        safe_emit(
            "node_complete",
            {
                "node_id": "hybrid_rag",
                "latency_ms": result.total_latency_ms,
                "usage": _usage_payload(result.usage),
                "chunk_count": len(result.chunks),
            },
        )
        return {
            "rag_result": result,
            "citations": citations,
            "nodes": state["nodes"],
        }

    async def python_code_node(state: NeuroRouteState) -> dict[str, Any]:
        node_id = "code_gen"
        spec = _node_spec(state, node_id)
        model_id = spec.model_id or state["primary_model"]
        started_at_ms = _start_node(node_id, model_id=model_id)
        generation = await runtime.vertex_client.generate_text(
            model_id,
            (
                "Write clean, self-contained Python code that solves the user "
                "request and prints the exact computed result. Use only math/data "
                "libraries from the sandbox allowlist (stdlib, NumPy, SciPy, or "
                "SymPy). Return only Python code, with no prose or Markdown.\n\n"
                f"User request:\n{state['request'].prompt}"
            ),
            thinking_level="LOW",
            temperature=0.0,
            max_output_tokens=(
                max(1024, spec.max_output_tokens or 0)
                if model_id == TIER3_MODEL_ID
                else 600
            ),
        )
        code = generation.text.strip()
        if not code:
            raise RuntimeError("Python code generation returned an empty response")
        _record_node(
            state,
            node_id=node_id,
            kind="code_generation",
            started_at_ms=started_at_ms,
            model_id=model_id,
            usage=generation.usage,
            metadata={"location_used": generation.location_used},
        )
        safe_emit(
            "node_complete",
            {
                "node_id": node_id,
                "model_id": model_id,
                "latency_ms": generation.latency_ms,
                "usage": _usage_payload(generation.usage),
            },
        )
        return {"generated_code": code, "nodes": state["nodes"]}

    async def python_sandbox_node(state: NeuroRouteState) -> dict[str, Any]:
        node_id = "python_sandbox"
        started_at_ms = _start_node(node_id)
        result = await execute_python_sandbox(
            state.get("generated_code") or "",
            timeout_seconds=5.0,
        )
        status = (
            "completed"
            if result.allowed and result.exit_code == 0 and not result.timed_out
            else "rejected"
            if not result.allowed
            else "failed"
        )
        metadata = {
            "exit_code": result.exit_code,
            "allowed": result.allowed,
            "timed_out": result.timed_out,
            "stdout": result.stdout,
            "stderr": result.stderr,
            "rejection_reason": result.rejection_reason,
        }
        _record_node(
            state,
            node_id=node_id,
            kind="tool",
            started_at_ms=started_at_ms,
            status=status,
            metadata=metadata,
        )
        if status != "completed":
            detail = result.rejection_reason or result.stderr or (
                f"Sandbox exited with code {result.exit_code}"
            )
            _append_error(state, f"Python sandbox: {detail}")
        safe_emit(
            "node_complete",
            {
                "node_id": node_id,
                "latency_ms": result.latency_ms,
                **metadata,
            },
        )
        return {
            "sandbox_result": result,
            "nodes": state["nodes"],
            "errors": state.get("errors", []),
        }

    async def search_grounding_node(state: NeuroRouteState) -> dict[str, Any]:
        node_id = "search_grounding"
        spec = _node_spec(state, node_id)
        model_id = spec.model_id or state["primary_model"]
        started_at_ms = _start_node(node_id, model_id=model_id)
        result = await run_search_grounding(
            state["request"].prompt,
            vertex_client=runtime.vertex_client,
            model_id=model_id,
            thinking_level=spec.thinking_level or "LOW",
            max_output_tokens=spec.max_output_tokens or 1024,
        )
        citations = [
            {
                "type": "web",
                "title": citation.title,
                "url": citation.url,
                "domain": citation.domain,
                "grounding_confidence": result.grounding_confidence,
            }
            for citation in result.citations
        ]
        _emit_text_deltas(
            result.text,
            node_id=node_id,
            model_id=model_id,
        )
        _record_node(
            state,
            node_id=node_id,
            kind="search_tool",
            started_at_ms=started_at_ms,
            model_id=model_id,
            usage=result.usage,
            metadata={
                "location_used": result.location_used,
                "web_search_queries": result.web_search_queries,
                "citation_count": len(result.citations),
                "grounding_confidence": result.grounding_confidence,
            },
        )
        safe_emit(
            "node_complete",
            {
                "node_id": node_id,
                "model_id": model_id,
                "latency_ms": result.latency_ms,
                "usage": _usage_payload(result.usage),
                "citation_count": len(result.citations),
            },
        )
        return {
            "draft_answer": result.text,
            "search_result": result,
            "citations": citations,
            "nodes": state["nodes"],
        }

    async def multimodal_node(state: NeuroRouteState) -> dict[str, Any]:
        request = state["request"]
        intake_id = "multimodal_intake"
        intake_started = _start_node(intake_id)
        blob = (
            runtime.media_store.get(request.media_id)
            if request.media_id is not None
            else None
        )
        if blob is None:
            message = (
                "Multimodal input is missing or expired"
                if request.media_id
                else "Multimodal pathway requires a media_id"
            )
            _record_node(
                state,
                node_id=intake_id,
                kind="media_intake",
                started_at_ms=intake_started,
                status="failed",
                metadata={"error": message},
            )
            _append_error(state, message)
            safe_emit("node_complete", {"node_id": intake_id, "error": message})
            safe_emit("error", {"node_id": intake_id, "message": message})
            return {
                "media_modality": None,
                "draft_answer": "",
                "nodes": state["nodes"],
                "errors": state.get("errors", []),
            }

        _record_node(
            state,
            node_id=intake_id,
            kind="media_intake",
            started_at_ms=intake_started,
            metadata={
                "media_id": blob.metadata.media_id,
                "mime_type": blob.metadata.mime_type,
                "size_bytes": blob.metadata.size_bytes,
                "preview_meta": blob.metadata.preview_meta,
            },
        )
        safe_emit(
            "node_complete",
            {
                "node_id": intake_id,
                "media_id": blob.metadata.media_id,
                "modality": blob.metadata.modality,
                "size_bytes": blob.metadata.size_bytes,
            },
        )

        node_id = "multimodal_generate"
        spec = _node_spec(state, node_id)
        model_id = spec.model_id or state["primary_model"]
        started_at_ms = _start_node(node_id, model_id=model_id)
        parts = build_gemini_parts(request.prompt, blob)
        answer_parts: list[str] = []
        final_event: StreamTextEvent | None = None
        async for event in runtime.vertex_client.stream_text(
            model_id,
            parts,
            thinking_level=spec.thinking_level,
            temperature=0.0,
            max_output_tokens=spec.max_output_tokens or 512,
        ):
            if event.is_final:
                final_event = event
            if event.text:
                answer_parts.append(event.text)
                safe_emit(
                    "token_delta",
                    {
                        "node_id": node_id,
                        "model_id": model_id,
                        "delta": event.text,
                    },
                )
        if final_event is None or final_event.usage is None:
            raise RuntimeError("Multimodal stream ended without final usage")
        answer = "".join(answer_parts)
        audio_input_tokens = final_event.usage.audio_input_tokens
        modality_tokens = (
            {"AUDIO": audio_input_tokens} if audio_input_tokens > 0 else {}
        )
        metadata = {
            "modality": blob.metadata.modality,
            "mime_type": blob.metadata.mime_type,
            "modality_tokens": modality_tokens,
            "audio_input_tokens": audio_input_tokens,
            "location_used": final_event.location_used,
        }
        _record_node(
            state,
            node_id=node_id,
            kind="multimodal_generation",
            started_at_ms=started_at_ms,
            model_id=model_id,
            usage=final_event.usage,
            metadata=metadata,
        )
        safe_emit(
            "node_complete",
            {
                "node_id": node_id,
                "model_id": model_id,
                "latency_ms": final_event.latency_ms,
                "usage": _usage_payload(final_event.usage),
                **metadata,
            },
        )
        return {
            "draft_answer": answer,
            "media_modality": blob.metadata.modality,
            "nodes": state["nodes"],
        }

    async def generate_node(state: NeuroRouteState) -> dict[str, Any]:
        plan = state["dag_plan"]
        candidates = {"generate", "synthesize", "generate_frontier"}
        spec = next((node for node in plan.nodes if node.id in candidates), None)
        if spec is None:
            raise RuntimeError("DAG plan has no response generation node")
        node_id = spec.id
        model_id = spec.model_id or state["primary_model"]
        started_at_ms = _start_node(node_id, model_id=model_id)
        prompt_parts = [
            "Answer the user request clearly and accurately.",
            f"User request:\n{state['request'].prompt}",
        ]
        rag_result = state.get("rag_result")
        if rag_result is not None:
            prompt_parts.append(
                "Use the retrieved passages as evidence. Cite claims inline using "
                "the exact [doc_id] marker for each supporting passage.\n"
                + "\n\n".join(
                    f"[{chunk.doc_id}] {chunk.title} — {chunk.section}\n"
                    f"{chunk.text[:2500]}"
                    for chunk in rag_result.chunks
                )
            )
        sandbox_result = state.get("sandbox_result")
        if sandbox_result is not None:
            prompt_parts.append(
                "Python sandbox execution evidence (report errors honestly; do "
                "not claim failed code succeeded):\n"
                f"allowed={sandbox_result.allowed}; "
                f"exit_code={sandbox_result.exit_code}; "
                f"timed_out={sandbox_result.timed_out}\n"
                f"stdout:\n{sandbox_result.stdout}\n"
                f"stderr:\n{sandbox_result.stderr}"
            )
        answer_parts: list[str] = []
        final_event: StreamTextEvent | None = None
        async for event in runtime.vertex_client.stream_text(
            model_id,
            "\n\n".join(prompt_parts),
            thinking_level=spec.thinking_level,
            temperature=0.0,
            max_output_tokens=(
                max(1024, spec.max_output_tokens or 0)
                if model_id == TIER3_MODEL_ID
                else spec.max_output_tokens or 600
            ),
        ):
            if event.is_final:
                final_event = event
            if event.text:
                answer_parts.append(event.text)
                safe_emit(
                    "token_delta",
                    {
                        "node_id": node_id,
                        "model_id": model_id,
                        "delta": event.text,
                    },
                )
        if final_event is None or final_event.usage is None:
            raise RuntimeError(f"Generation stream {node_id!r} ended without usage")
        answer = "".join(answer_parts)
        _record_node(
            state,
            node_id=node_id,
            kind=spec.kind,
            started_at_ms=started_at_ms,
            model_id=model_id,
            usage=final_event.usage,
            metadata={
                "location_used": final_event.location_used,
                "failover": runtime.vertex_client.get_failover_diagnostics(
                    model_id
                ),
            },
        )
        safe_emit(
            "node_complete",
            {
                "node_id": node_id,
                "model_id": model_id,
                "latency_ms": final_event.latency_ms,
                "usage": _usage_payload(final_event.usage),
            },
        )
        return {"draft_answer": answer, "nodes": state["nodes"]}

    async def confidence_node(state: NeuroRouteState) -> dict[str, Any]:
        request = state["request"]
        plan = state["dag_plan"]
        media_blob = (
            runtime.media_store.get(request.media_id)
            if request.media_id is not None
            else None
        )
        verify_node = next(
            (
                node
                for node in plan.nodes
                if node.id in {"verify", "verify_independent"}
            ),
            None,
        )
        run_verifier = bool(plan.decisions.get("use_verifier")) or (
            request.force_adversarial_check
        )
        if verify_node is not None:
            _start_node(verify_node.id, model_id=verify_node.model_id)
        confidence_started = _start_node("confidence_check")
        result = await runtime.confidence_engine.evaluate(
            ConfidenceInput(
                prompt=request.prompt,
                draft_answer=state.get("draft_answer", ""),
                primary_model=state["primary_model"],
                pathway=plan.pathway,
                confidence_threshold=float(
                    plan.decisions.get("stop_confidence_threshold", 0.78)
                ),
                run_verifier=run_verifier,
                run_blackbox=request.force_adversarial_check,
                force_adversarial_check=request.force_adversarial_check,
                rag_chunks=(
                    state["rag_result"].chunks
                    if state.get("rag_result") is not None
                    else None
                ),
                sandbox_result=state.get("sandbox_result"),
                search_result=state.get("search_result"),
                media_blob=media_blob,
            ),
            vertex_client=runtime.vertex_client,
        )
        usage_assigned = False
        if verify_node is not None:
            verifier_usage = result.usage if run_verifier else None
            _record_node(
                state,
                node_id=verify_node.id,
                kind=verify_node.kind,
                started_at_ms=confidence_started,
                model_id=result.verifier_model or verify_node.model_id,
                usage=verifier_usage,
                status=(
                    "completed"
                    if result.verifier_result is not None
                    else "skipped"
                ),
                metadata={
                    "verifier_result": (
                        result.verifier_result.model_dump(mode="json")
                        if result.verifier_result is not None
                        else None
                    ),
                    "verifier_model": result.verifier_model,
                    "usage": _usage_payload(verifier_usage),
                },
            )
            usage_assigned = verifier_usage is not None
            safe_emit(
                "node_complete",
                {
                    "node_id": verify_node.id,
                    "model_id": result.verifier_model or verify_node.model_id,
                    "verifier_result": (
                        result.verifier_result.model_dump(mode="json")
                        if result.verifier_result is not None
                        else None
                    ),
                    "usage": _usage_payload(verifier_usage),
                },
            )
        _record_node(
            state,
            node_id="confidence_check",
            kind="confidence",
            started_at_ms=confidence_started,
            usage=None if usage_assigned else result.usage,
            metadata={
                "composite_score": result.breakdown.composite_score,
                "active_signals": result.breakdown.active_signals,
                "verifier_model": result.verifier_model,
            },
        )
        safe_emit(
            "confidence_scored",
            {
                "breakdown": result.breakdown.model_dump(mode="json"),
                "verifier_result": (
                    result.verifier_result.model_dump(mode="json")
                    if result.verifier_result is not None
                    else None
                ),
                "verifier_model": result.verifier_model,
            },
        )
        safe_emit(
            "node_complete",
            {
                "node_id": "confidence_check",
                "latency_ms": result.latency_ms,
                "composite_score": result.breakdown.composite_score,
                "usage": _usage_payload(result.usage),
            },
        )
        return {"confidence_eval": result, "nodes": state["nodes"]}

    async def escalation_gate_node(state: NeuroRouteState) -> dict[str, Any]:
        started_at_ms = _start_node("escalation_gate")
        decision = decide_escalation(state)
        confidence_eval = state.get("confidence_eval")
        draft_answer = state.get("draft_answer", "")
        threshold = float(
            state["dag_plan"].decisions.get("stop_confidence_threshold", 0.78)
        )
        composite_confidence = (
            confidence_eval.breakdown.composite_score
            if confidence_eval is not None
            else None
        )
        reasoning_gaps = (
            confidence_eval.verifier_result.reasoning_gaps
            if confidence_eval is not None
            and confidence_eval.verifier_result is not None
            else []
        )
        if decision.should_escalate:
            safe_emit(
                "escalation_triggered",
                {
                    "from_model": decision.from_model,
                    "to_model": decision.target_model,
                    "thinking_level": decision.target_thinking_level,
                    "budget_downgraded": decision.budget_downgraded,
                    "est_next_cost_usd": decision.est_next_cost_usd,
                    "composite_confidence": composite_confidence,
                    "threshold": threshold,
                    "reasoning_gaps": reasoning_gaps,
                    "reasons": decision.reasons,
                },
            )
            _record_node(
                state,
                node_id="escalation_gate",
                kind="control",
                started_at_ms=started_at_ms,
                status="escalating",
                metadata={
                    "termination_reason": decision.termination_reason,
                    "decision": decision.model_dump(mode="json"),
                },
            )
            safe_emit(
                "node_complete",
                {
                    "node_id": "escalation_gate",
                    "should_escalate": True,
                    "termination_reason": decision.termination_reason,
                },
            )
            return {
                "escalation_decision": decision,
                "pre_escalation_answer": draft_answer,
                "nodes": state["nodes"],
            }

        if decision.termination_reason in {"budget_capped", "latency_capped"}:
            safe_emit(
                "budget_guardrail",
                {
                    "termination_reason": decision.termination_reason,
                    "current_cost_usd": decision.current_cost_usd,
                    "est_next_cost_usd": decision.est_next_cost_usd,
                    "max_cost_usd": state["request"].max_cost_usd,
                    "elapsed_ms": decision.elapsed_ms,
                    "max_latency_ms": state["request"].max_latency_ms,
                    "reasons": decision.reasons,
                },
            )
        _record_node(
            state,
            node_id="escalation_gate",
            kind="control",
            started_at_ms=started_at_ms,
            status="completed",
            metadata={
                "should_escalate": False,
                "termination_reason": decision.termination_reason,
                "decision": decision.model_dump(mode="json"),
            },
        )
        safe_emit(
            "node_complete",
            {
                "node_id": "escalation_gate",
                "should_escalate": False,
                "termination_reason": decision.termination_reason,
            },
        )
        return {
            "escalation_decision": decision,
            "final_answer": draft_answer,
            "final_model": state["primary_model"],
            "escalated": False,
            "escalations_used": state.get("escalations_used", 0),
            "termination_reason": decision.termination_reason,
            "nodes": state["nodes"],
        }

    async def escalate_execute_node(state: NeuroRouteState) -> dict[str, Any]:
        decision: EscalationDecision | None = state.get("escalation_decision")
        if (
            decision is None
            or not decision.should_escalate
            or decision.target_model is None
            or decision.target_thinking_level is None
            or decision.target_max_output_tokens is None
        ):
            raise RuntimeError("Escalation execution requires a complete decision")

        node_id = "escalate_execute"
        safe_emit(
            "node_start",
            {
                "node_id": node_id,
                "model_id": decision.target_model,
                "thinking_level": decision.target_thinking_level,
            },
        )
        started_at_ms = time.perf_counter() * 1000.0
        escalation_prompt = build_escalation_prompt(state)
        request = state["request"]
        media_blob = (
            runtime.media_store.get(request.media_id)
            if request.media_id is not None
            else None
        )
        contents: Any = (
            build_gemini_parts(escalation_prompt, media_blob)
            if media_blob is not None
            else escalation_prompt
        )
        answer_parts: list[str] = []
        final_event: StreamTextEvent | None = None
        async for event in runtime.vertex_client.stream_text(
            decision.target_model,
            contents,
            thinking_level=decision.target_thinking_level,
            temperature=0.0,
            max_output_tokens=decision.target_max_output_tokens,
        ):
            if event.is_final:
                final_event = event
            if event.text:
                answer_parts.append(event.text)
                safe_emit(
                    "token_delta",
                    {
                        "node_id": node_id,
                        "model_id": decision.target_model,
                        "delta": event.text,
                        "is_escalation": True,
                    },
                )
        if final_event is None or final_event.usage is None:
            raise RuntimeError("Escalation stream ended without final usage")
        final_answer = "".join(answer_parts)
        if not final_answer.strip():
            raise RuntimeError("Escalation model returned an empty answer")

        _record_node(
            state,
            node_id=node_id,
            kind="escalation_generation",
            started_at_ms=started_at_ms,
            model_id=decision.target_model,
            usage=final_event.usage,
            metadata={
                "location_used": final_event.location_used,
                "budget_downgraded": decision.budget_downgraded,
                "est_next_cost_usd": decision.est_next_cost_usd,
            },
        )
        safe_emit(
            "node_complete",
            {
                "node_id": node_id,
                "model_id": decision.target_model,
                "latency_ms": final_event.latency_ms,
                "usage": _usage_payload(final_event.usage),
                "is_escalation": True,
            },
        )
        return {
            "final_answer": final_answer,
            "final_model": decision.target_model,
            "pre_escalation_answer": state.get("draft_answer"),
            "escalated": True,
            "escalations_used": state.get("escalations_used", 0) + 1,
            "termination_reason": "escalated_resolved",
            "nodes": state["nodes"],
        }

    async def finalize_node(state: NeuroRouteState) -> dict[str, Any]:
        started_at_ms = _start_node("finalize")
        confidence_eval = state.get("confidence_eval")
        if confidence_eval is None:
            raise RuntimeError("Cannot finalize a run without confidence evaluation")
        node_record = NodeExecutionRecord(
            node_id="finalize",
            kind="finalize",
            model_id=None,
            status="completed",
            started_at_ms=max(0, int(started_at_ms)),
            ended_at_ms=max(0, int(time.perf_counter() * 1000.0)),
            latency_ms=max(
                0,
                int(time.perf_counter() * 1000.0 - started_at_ms),
            ),
            usage=None,
            metadata={},
        )
        nodes = [*state.get("nodes", []), node_record]
        total_cost_usd = sum(
            node.usage.cost_usd for node in nodes if node.usage is not None
        )
        total_latency_ms = max(
            0,
            int(time.perf_counter() * 1000.0 - state["started_at_ms"]),
        )
        answer = state.get("final_answer") or state.get("draft_answer", "")
        record = ReplayRecord(
            run_id=state["run_id"],
            created_at=datetime.fromisoformat(state["created_at"]),
            prompt=state["request"].prompt,
            tau=state["request"].tau,
            pathway=state["dag_plan"].pathway,
            selected_model=state["dag_plan"].selected_model,
            final_model=state.get("final_model", state["primary_model"]),
            escalated=state.get("escalated", False),
            termination_reason=state.get("termination_reason", "completed"),
            dag_plan=state["dag_plan"],
            nodes=nodes,
            confidence=confidence_eval.breakdown,
            answer=answer,
            pre_escalation_answer=state.get("pre_escalation_answer"),
            citations=state.get("citations", []),
            total_cost_usd=total_cost_usd,
            counterfactual_frontier_usd=0.0,
            total_latency_ms=total_latency_ms,
        )
        frontier_usd = compute_counterfactual_frontier_usd(record)
        record = record.model_copy(
            update={"counterfactual_frontier_usd": frontier_usd}
        )
        safe_emit(
            "node_complete",
            {
                "node_id": "finalize",
                "latency_ms": node_record.latency_ms,
                "total_cost_usd": total_cost_usd,
                "counterfactual_frontier_usd": frontier_usd,
            },
        )
        safe_emit("run_complete", record.model_dump(mode="json"))
        return {"nodes": nodes, "replay_record": record}

    return {
        "estimate": estimate_node,
        "hybrid_rag": hybrid_rag_node,
        "python_code": python_code_node,
        "python_sandbox": python_sandbox_node,
        "search_grounding": search_grounding_node,
        "multimodal": multimodal_node,
        "generate": generate_node,
        "confidence": confidence_node,
        "escalation_gate": escalation_gate_node,
        "escalate_execute": escalate_execute_node,
        "finalize": finalize_node,
    }


def make_initial_state(request: InferRequest) -> NeuroRouteState:
    return {
        "run_id": uuid.uuid4().hex,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "started_at_ms": time.perf_counter() * 1000.0,
        "request": request,
        "citations": [],
        "nodes": [],
        "errors": [],
        "escalated": False,
        "escalations_used": 0,
    }
