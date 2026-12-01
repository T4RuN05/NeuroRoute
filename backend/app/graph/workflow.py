from __future__ import annotations

import threading
from collections.abc import AsyncIterator
from typing import Any

from langgraph.graph import END, START, StateGraph

from app.core.schemas import InferRequest
from app.graph.nodes import (
    GraphRuntime,
    build_graph_nodes,
    make_initial_state,
)
from app.graph.state import NeuroRouteState

_PATHWAY_ENTRY_NODES = {
    "fast_direct": "generate",
    "hybrid_rag": "hybrid_rag",
    "tool_python": "python_code",
    "tool_search": "search_grounding",
    "multimodal_native": "multimodal",
    "high_stakes_verified": "generate",
}

_compiled_graph: Any | None = None
_compiled_graph_lock = threading.Lock()


def build_neuroroute_graph(runtime: GraphRuntime | None = None) -> Any:
    resolved_runtime = runtime or GraphRuntime()
    nodes = build_graph_nodes(resolved_runtime)
    graph = StateGraph(NeuroRouteState)
    for node_name, node_callable in nodes.items():
        graph.add_node(node_name, node_callable)
    graph.add_edge(START, "estimate")
    graph.add_conditional_edges(
        "estimate",
        lambda state: state["dag_plan"].pathway,
        _PATHWAY_ENTRY_NODES,
    )
    graph.add_edge("hybrid_rag", "generate")
    graph.add_edge("python_code", "python_sandbox")
    graph.add_edge("python_sandbox", "generate")
    graph.add_edge("search_grounding", "confidence")
    graph.add_edge("multimodal", "confidence")
    graph.add_edge("generate", "confidence")
    graph.add_edge("confidence", "escalation_gate")
    graph.add_conditional_edges(
        "escalation_gate",
        lambda state: (
            "escalate"
            if state["escalation_decision"].should_escalate
            else "finalize"
        ),
        {
            "escalate": "escalate_execute",
            "finalize": "finalize",
        },
    )
    graph.add_edge("escalate_execute", "finalize")
    graph.add_edge("finalize", END)
    return graph.compile()


def get_neuroroute_graph() -> Any:
    global _compiled_graph
    if _compiled_graph is None:
        with _compiled_graph_lock:
            if _compiled_graph is None:
                _compiled_graph = build_neuroroute_graph()
    return _compiled_graph


async def stream_neuroroute(
    request: InferRequest,
    *,
    runtime: GraphRuntime | None = None,
) -> AsyncIterator[dict[str, Any]]:
    graph = (
        build_neuroroute_graph(runtime)
        if runtime is not None
        else get_neuroroute_graph()
    )
    initial_state = make_initial_state(request)
    async for chunk in graph.astream(
        initial_state,
        stream_mode=["updates", "custom"],
        version="v2",
    ):
        if not isinstance(chunk, dict):
            continue
        if chunk.get("type") != "custom":
            continue
        payload = chunk.get("data")
        if not isinstance(payload, dict):
            continue
        event = payload.get("event")
        data = payload.get("data")
        if isinstance(event, str) and isinstance(data, dict):
            yield {"event": event, "data": data}
