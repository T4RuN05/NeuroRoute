from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import router as api_router
from app.api.replay_routes import router as replay_router
from app.graph.nodes import GraphRuntime
from app.graph.workflow import build_neuroroute_graph
from app.router import complexity_estimator
from app.services.multimodal import get_media_store
from app.services.rag_engine import get_rag_engine
from app.services.vertex_client import VertexClient
from app.storage.db import get_db


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    vertex_client: VertexClient | None = None
    try:
        db = get_db()
        await db.init_db()

        estimator = complexity_estimator
        await asyncio.to_thread(estimator.warmup)
        rag_engine = get_rag_engine()
        vertex_client = VertexClient()
        media_store = get_media_store()
        runtime = GraphRuntime(
            vertex_client=vertex_client,
            estimator=estimator,
            rag_engine=rag_engine,
            media_store=media_store,
        )

        app.state.db = db
        app.state.estimator = estimator
        app.state.rag_engine = rag_engine
        app.state.vertex_client = vertex_client
        app.state.media_store = media_store
        app.state.graph_runtime = runtime
        app.state.graph = build_neuroroute_graph(runtime)
        app.state.fastembed_ready = True
        app.state.rag_docs = len(
            {chunk["doc_id"] for chunk in rag_engine._chunks}
        )
        yield
    finally:
        if vertex_client is not None:
            await vertex_client.aclose()


def create_app() -> FastAPI:
    application = FastAPI(title="NeuroRoute API", lifespan=lifespan)
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    application.include_router(api_router, prefix="/api")
    application.include_router(replay_router)
    # CP-24 frontend static assets can be mounted here.
    return application


app = create_app()
