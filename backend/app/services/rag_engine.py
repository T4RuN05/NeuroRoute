from __future__ import annotations

import json
import math
import re
import threading
import time
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from rank_bm25 import BM25Okapi

from app.core.config import get_settings
from app.core.model_registry import EMBEDDING_MODEL_ID
from app.core.schemas import TokenUsage

_OUTPUT_DIMENSIONALITY = 768
_TOKEN_RE = re.compile(r"[a-z0-9]+")


class _TextEmbeddingClient(Protocol):
    async def embed_texts(
        self,
        texts: list[str],
        task_type: str = "RETRIEVAL_DOCUMENT",
        output_dimensionality: int = 768,
    ) -> tuple[list[list[float]], TokenUsage]: ...


class RetrievedChunk(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_id: str = Field(min_length=1)
    doc_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    domain: str = Field(min_length=1)
    section: str = Field(min_length=1)
    text: str = Field(min_length=1)
    rrf_score: float = Field(ge=0.0)
    dense_score: float
    bm25_score: float
    dense_rank: int | None = Field(default=None, ge=1)
    bm25_rank: int | None = Field(default=None, ge=1)


class RAGRetrievalResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1)
    chunks: list[RetrievedChunk]
    top_score: float = Field(ge=0.0)
    fusion_latency_ms: float = Field(ge=0.0)
    total_latency_ms: float = Field(ge=0.0)
    usage: TokenUsage | None = None


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class HybridRAGEngine:
    def __init__(self, artifacts_dir: Path | None = None) -> None:
        resolved_dir = artifacts_dir or get_settings().artifacts_dir
        index_path = resolved_dir / "rag_index.npz"
        metadata_path = resolved_dir / "rag_chunks.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("embedding_model") != EMBEDDING_MODEL_ID:
            raise ValueError("RAG index embedding model does not match runtime")
        if metadata.get("output_dimensionality") != _OUTPUT_DIMENSIONALITY:
            raise ValueError("RAG index embedding dimension does not match runtime")

        with np.load(index_path, allow_pickle=False) as index:
            embeddings = np.asarray(index["embeddings"])
            chunk_ids = np.asarray(index["chunk_ids"]).astype(str)
        chunks = metadata.get("chunks")
        if not isinstance(chunks, list):
            raise ValueError("RAG metadata must contain a chunks list")
        if embeddings.ndim != 2 or embeddings.shape[1] != _OUTPUT_DIMENSIONALITY:
            raise ValueError(f"Invalid RAG embedding shape: {embeddings.shape}")
        if len(chunks) != embeddings.shape[0] or len(chunk_ids) != len(chunks):
            raise ValueError("RAG chunk metadata and embeddings are misaligned")
        if [chunk.get("chunk_id") for chunk in chunks] != chunk_ids.tolist():
            raise ValueError("RAG chunk IDs do not align with embedding rows")
        required_fields = (
            "chunk_id",
            "doc_id",
            "title",
            "domain",
            "section",
            "text",
        )
        for index, chunk in enumerate(chunks):
            if any(not isinstance(chunk.get(field), str) or not chunk[field] for field in required_fields):
                raise ValueError(f"RAG chunk {index} has incomplete provenance")
        if embeddings.dtype != np.float32 or not np.all(np.isfinite(embeddings)):
            raise ValueError("RAG embeddings must be finite float32 values")
        norms = np.linalg.norm(embeddings, axis=1)
        if not np.allclose(norms, 1.0, atol=1e-4):
            raise ValueError("RAG embeddings must be L2-normalized")

        embeddings.setflags(write=False)
        self._embeddings = embeddings
        self._chunks: list[dict[str, Any]] = chunks
        self._chunk_ids = chunk_ids
        self._bm25 = BM25Okapi(
            [
                _tokens(f"{chunk['title']} {chunk['section']} {chunk['text']}")
                for chunk in chunks
            ]
        )

    def _bm25_scores(self, query: str) -> np.ndarray:
        return np.asarray(self._bm25.get_scores(_tokens(query)), dtype=np.float64)

    def has_bm25_hit(
        self, query: str, min_score: float = 10.0
    ) -> tuple[bool, float]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if not math.isfinite(min_score) or min_score < 0.0:
            raise ValueError("min_score must be finite and non-negative")
        scores = self._bm25_scores(query)
        top_score = float(np.max(scores)) if scores.size else 0.0
        return top_score >= min_score, top_score

    def retrieve_bm25_only(
        self, query: str, k: int = 5
    ) -> list[RetrievedChunk]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if k <= 0:
            raise ValueError("k must be positive")
        scores = self._bm25_scores(query)
        order = sorted(
            range(len(self._chunks)),
            key=lambda index: (
                -float(scores[index]),
                self._chunk_ids[index],
            ),
        )[:k]
        ranks = {
            chunk_index: rank
            for rank, chunk_index in enumerate(
                sorted(
                    range(len(self._chunks)),
                    key=lambda index: (
                        -float(scores[index]),
                        self._chunk_ids[index],
                    ),
                ),
                start=1,
            )
        }
        return [
            self._chunk_result(
                index,
                rrf_score=1.0 / (60 + ranks[index]),
                dense_score=0.0,
                bm25_score=float(scores[index]),
                dense_rank=None,
                bm25_rank=ranks[index],
            )
            for index in order
        ]

    def _chunk_result(
        self,
        index: int,
        *,
        rrf_score: float,
        dense_score: float,
        bm25_score: float,
        dense_rank: int | None,
        bm25_rank: int | None,
    ) -> RetrievedChunk:
        provenance = {
            field: self._chunks[index][field]
            for field in ("chunk_id", "doc_id", "title", "domain", "section", "text")
        }
        return RetrievedChunk(
            **provenance,
            rrf_score=rrf_score,
            dense_score=dense_score,
            bm25_score=bm25_score,
            dense_rank=dense_rank,
            bm25_rank=bm25_rank,
        )

    async def retrieve(
        self,
        query: str,
        *,
        vertex_client: _TextEmbeddingClient,
        k: int = 5,
        rrf_k: int = 60,
    ) -> RAGRetrievalResult:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if k <= 0:
            raise ValueError("k must be positive")
        if rrf_k <= 0:
            raise ValueError("rrf_k must be positive")
        total_started = time.perf_counter()
        vectors, usage = await vertex_client.embed_texts(
            [query],
            task_type="RETRIEVAL_QUERY",
            output_dimensionality=_OUTPUT_DIMENSIONALITY,
        )
        if len(vectors) != 1:
            raise ValueError(f"Expected one query embedding, received {len(vectors)}")
        query_vector = np.asarray(vectors[0], dtype=np.float32)
        if query_vector.shape != (_OUTPUT_DIMENSIONALITY,):
            raise ValueError(f"Invalid query embedding shape: {query_vector.shape}")
        if not np.all(np.isfinite(query_vector)):
            raise ValueError("Query embedding contains non-finite values")
        norm = float(np.linalg.norm(query_vector))
        if norm == 0.0:
            raise ValueError("Query embedding has zero norm")
        query_vector /= norm
        dense_scores = np.asarray(self._embeddings @ query_vector, dtype=np.float64)
        bm25_scores = self._bm25_scores(query)

        fusion_started = time.perf_counter()
        dense_order = sorted(
            range(len(self._chunks)),
            key=lambda index: (
                -float(dense_scores[index]),
                self._chunk_ids[index],
            ),
        )
        bm25_order = sorted(
            range(len(self._chunks)),
            key=lambda index: (
                -float(bm25_scores[index]),
                self._chunk_ids[index],
            ),
        )
        dense_ranks = [0] * len(self._chunks)
        bm25_ranks = [0] * len(self._chunks)
        for rank, index in enumerate(dense_order, start=1):
            dense_ranks[index] = rank
        for rank, index in enumerate(bm25_order, start=1):
            bm25_ranks[index] = rank
        rrf_scores = [
            1.0 / (rrf_k + dense_ranks[index])
            + 1.0 / (rrf_k + bm25_ranks[index])
            for index in range(len(self._chunks))
        ]
        result_order = sorted(
            range(len(self._chunks)),
            key=lambda index: (
                -rrf_scores[index],
                -float(dense_scores[index]),
                self._chunk_ids[index],
            ),
        )[:k]
        retrieved = [
            self._chunk_result(
                index,
                rrf_score=rrf_scores[index],
                dense_score=float(dense_scores[index]),
                bm25_score=float(bm25_scores[index]),
                dense_rank=dense_ranks[index],
                bm25_rank=bm25_ranks[index],
            )
            for index in result_order
        ]
        fusion_latency_ms = (time.perf_counter() - fusion_started) * 1000.0
        total_latency_ms = (time.perf_counter() - total_started) * 1000.0
        return RAGRetrievalResult(
            query=query,
            chunks=retrieved,
            top_score=retrieved[0].rrf_score if retrieved else 0.0,
            fusion_latency_ms=fusion_latency_ms,
            total_latency_ms=total_latency_ms,
            usage=usage,
        )


_rag_engine: HybridRAGEngine | None = None
_rag_engine_lock = threading.Lock()


def get_rag_engine() -> HybridRAGEngine:
    global _rag_engine
    if _rag_engine is None:
        with _rag_engine_lock:
            if _rag_engine is None:
                _rag_engine = HybridRAGEngine()
    return _rag_engine
