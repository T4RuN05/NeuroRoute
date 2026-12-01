from __future__ import annotations

import json
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import pytest_asyncio

from app.core.config import get_settings
from app.core.model_registry import EMBEDDING_MODEL_ID
from app.core.schemas import TokenUsage
from app.services.rag_engine import HybridRAGEngine, get_rag_engine
from app.services.vertex_client import VertexClient

ROOT = Path(__file__).resolve().parents[2]
_LIVE_QUERIES = (
    (
        "What are the configured global and regional Gemini 4 Argon input and output prices?",
        "vertex_model_tiers",
    ),
    (
        "Which asymmetric embedding task types should be used for corpus passages and retrieval questions?",
        "vertex_embedding_tasks",
    ),
    (
        "How should a failed UPI transaction status and customer dispute be resolved?",
        "rbi_upi_disputes",
    ),
    (
        "What borrower disclosures and data consent controls apply to digital lending?",
        "rbi_digital_lending",
    ),
    (
        "How do India's T+1 and optional T+0 equity settlement cycles differ?",
        "sebi_settlement_cycles",
    ),
    (
        "Which API access controls and kill switch safeguards apply to algorithmic trading?",
        "sebi_algo_controls",
    ),
    (
        "What causes SQLite WAL checkpoint starvation and how can write-lock contention be reduced?",
        "postmortem_sqlite_wal",
    ),
    (
        "How do exponential backoff and jitter prevent retry storms and a thundering herd?",
        "postmortem_retry_storm",
    ),
    (
        "What weighted capability-shortfall formula does HyDRA use and how does its tau ladder work?",
        "routing_hydra_shortfall",
    ),
    (
        "How are dense semantic rankings combined with BM25 using reciprocal rank fusion?",
        "routing_dense_bm25_rrf",
    ),
)


@pytest.fixture(scope="module")
def rag_engine() -> HybridRAGEngine:
    return get_rag_engine()


@pytest_asyncio.fixture(scope="module")
async def vertex_client() -> Any:
    client = VertexClient()
    try:
        yield client
    finally:
        await client.aclose()


def test_rag_artifact_integrity() -> None:
    artifacts_dir = get_settings().artifacts_dir
    metadata = json.loads(
        (artifacts_dir / "rag_chunks.json").read_text(encoding="utf-8")
    )
    with np.load(artifacts_dir / "rag_index.npz", allow_pickle=False) as index:
        embeddings = index["embeddings"]
        chunk_ids = index["chunk_ids"]

    chunks = metadata["chunks"]
    chunk_count = metadata["chunk_count"]
    assert metadata["embedding_model"] == EMBEDDING_MODEL_ID
    assert metadata["output_dimensionality"] == 768
    assert metadata["doc_count"] >= 30
    assert chunk_count >= 60
    assert len(chunks) == len(chunk_ids) == chunk_count
    assert embeddings.shape == (chunk_count, 768)
    assert embeddings.dtype == np.float32
    assert np.allclose(np.linalg.norm(embeddings, axis=1), 1.0, atol=1e-4)
    for chunk in chunks:
        for field in ("chunk_id", "doc_id", "title", "domain", "section", "text"):
            assert isinstance(chunk[field], str) and chunk[field]
        assert chunk["word_count"] > 0


def test_bm25_lexical_gate_precision_and_latency(
    rag_engine: HybridRAGEngine,
) -> None:
    in_corpus = (
        "Gemini 4 Argon global and regional pricing with the 1.10 multiplier.",
        "RETRIEVAL_DOCUMENT and RETRIEVAL_QUERY embeddings at 768 dimensions.",
        "UPI failed transaction dispute resolution and reconciliation.",
        "SEBI optional T+0 and T+1 settlement cycle.",
        "HyDRA weighted capability shortfall and monotonic tau ladder.",
    )
    off_corpus = (
        "What is the capital of Maharashtra?",
        "Write a haiku about monsoon rain.",
        "How do I boil pasta?",
        "Explain how to train a puppy to sit.",
        "Suggest a playlist for a quiet evening.",
    )
    for query in in_corpus:
        started = time.perf_counter()
        hit, score = rag_engine.has_bm25_hit(query)
        latency_ms = (time.perf_counter() - started) * 1000.0
        assert hit, (query, score)
        assert latency_ms < 5.0
    for query in off_corpus:
        started = time.perf_counter()
        hit, _ = rag_engine.has_bm25_hit(query)
        latency_ms = (time.perf_counter() - started) * 1000.0
        assert not hit, query
        assert latency_ms < 5.0

    lexical_results = rag_engine.retrieve_bm25_only(in_corpus[0], k=5)
    assert len(lexical_results) == 5
    assert all(result.bm25_rank is not None for result in lexical_results)


@pytest.mark.asyncio
async def test_hybrid_retrieval_uses_retrieval_query_embedding(
    rag_engine: HybridRAGEngine,
) -> None:
    settings = get_settings()
    with np.load(settings.artifacts_dir / "rag_index.npz", allow_pickle=False) as index:
        known_vector = index["embeddings"][0].tolist()
    usage = TokenUsage(
        prompt_tokens=8,
        candidates_tokens=0,
        total_tokens=8,
        cost_usd=0.000001,
    )

    class FakeVertexClient:
        async def embed_texts(
            self,
            texts: list[str],
            task_type: str = "RETRIEVAL_DOCUMENT",
            output_dimensionality: int = 768,
        ) -> tuple[list[list[float]], TokenUsage]:
            assert texts == ["a test retrieval query"]
            assert task_type == "RETRIEVAL_QUERY"
            assert output_dimensionality == 768
            return [known_vector], usage

    result = await rag_engine.retrieve(
        "a test retrieval query",
        vertex_client=FakeVertexClient(),
        k=3,
    )
    assert len(result.chunks) == 3
    assert result.usage == usage
    assert result.top_score == result.chunks[0].rrf_score
    for chunk in result.chunks:
        assert chunk.dense_rank is not None and chunk.bm25_rank is not None
        assert chunk.rrf_score == pytest.approx(
            1.0 / (60 + chunk.dense_rank)
            + 1.0 / (60 + chunk.bm25_rank)
        )


@pytest.mark.asyncio
async def test_live_ten_query_hybrid_rag_recall_and_cost(
    rag_engine: HybridRAGEngine,
    vertex_client: VertexClient,
) -> None:
    hits = 0
    total_cost_usd = 0.0
    total_latencies: list[float] = []
    for query, expected_doc_id in _LIVE_QUERIES:
        result = await rag_engine.retrieve(
            query,
            vertex_client=vertex_client,
            k=5,
        )
        hit_at_3 = any(
            chunk.doc_id == expected_doc_id for chunk in result.chunks[:3]
        )
        hits += int(hit_at_3)
        assert result.usage is not None
        total_cost_usd += result.usage.cost_usd
        total_latencies.append(result.total_latency_ms)
        assert result.fusion_latency_ms < 25.0
        assert result.chunks
        assert all(
            chunk.doc_id and chunk.title and chunk.section and chunk.rrf_score > 0.0
            for chunk in result.chunks
        )
        print(
            f"RAG query={expected_doc_id} hit@3={int(hit_at_3)} "
            f"fusion_ms={result.fusion_latency_ms:.2f} "
            f"total_ms={result.total_latency_ms:.2f} "
            f"cost_usd={result.usage.cost_usd:.8f}"
        )

    recall_at_3 = hits / len(_LIVE_QUERIES)
    p50_ms = statistics.median(total_latencies)
    p95_ms = float(np.percentile(total_latencies, 95))
    print(
        f"RAG SUMMARY: top3_recall={recall_at_3:.0%} "
        f"P50_total_ms={p50_ms:.2f} P95_total_ms={p95_ms:.2f} "
        f"live_spend_usd={total_cost_usd:.8f}"
    )
    assert recall_at_3 >= 0.90
    assert total_cost_usd < 0.005
