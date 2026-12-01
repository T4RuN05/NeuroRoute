from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.core.config import get_settings
from app.services.vertex_client import VertexClient

EMBEDDING_MODEL = "gemini-embedding-001"
OUTPUT_DIMENSIONALITY = 768
TARGET_WORDS = 330
OVERLAP_WORDS = 50
EMBED_BATCH_SIZE = 4
MAX_CONCURRENT_BATCHES = 4
_WORD_RE = re.compile(r"\b[\w'-]+\b")
_DOMAIN_BY_PREFIX = {
    "vertex": "vertex_cloudrun_operations",
    "cloudrun": "vertex_cloudrun_operations",
    "rbi": "indian_financial_regulatory_operations",
    "sebi": "indian_financial_regulatory_operations",
    "postmortem": "distributed_systems_postmortems",
    "routing": "ai_routing_verification_evaluation",
}


def _read_document(path: Path) -> dict[str, Any]:
    lines = path.read_text(encoding="utf-8").splitlines()
    title = ""
    section = "Overview"
    words: list[tuple[str, str]] = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("# "):
            title = stripped[2:].strip()
            continue
        if stripped.startswith("## "):
            section = stripped[3:].strip()
            continue
        if stripped.startswith("### ") or not stripped:
            continue
        words.extend((word, section) for word in stripped.split())

    if not title:
        raise ValueError(f"{path.name} must start with a '# Title' heading")
    word_count = len(_WORD_RE.findall(path.read_text(encoding="utf-8")))
    if not 400 <= word_count <= 650:
        raise ValueError(
            f"{path.name} has {word_count} words; expected 400-650"
        )
    prefix = path.stem.split("_", maxsplit=1)[0]
    try:
        domain = _DOMAIN_BY_PREFIX[prefix]
    except KeyError:
        raise ValueError(f"Unknown corpus document prefix: {path.name}") from None
    return {
        "doc_id": path.stem,
        "title": title,
        "domain": domain,
        "words": words,
    }


def _chunk_document(document: dict[str, Any]) -> list[dict[str, Any]]:
    words: list[tuple[str, str]] = document["words"]
    chunks: list[dict[str, Any]] = []
    start = 0
    chunk_number = 1
    step = TARGET_WORDS - OVERLAP_WORDS
    while start < len(words):
        end = min(start + TARGET_WORDS, len(words))
        window = words[start:end]
        text = " ".join(word for word, _ in window)
        sections = list(dict.fromkeys(section for _, section in window))
        section = " / ".join(sections)
        chunks.append(
            {
                "chunk_id": f"{document['doc_id']}::c{chunk_number:02d}",
                "doc_id": document["doc_id"],
                "title": document["title"],
                "domain": document["domain"],
                "section": section,
                "text": text,
                "word_count": len(_WORD_RE.findall(text)),
            }
        )
        if end == len(words):
            break
        start += step
        chunk_number += 1
    return chunks


def load_corpus(corpus_dir: Path) -> list[dict[str, Any]]:
    paths = sorted(corpus_dir.glob("*.md"), key=lambda path: path.name)
    if len(paths) != 32:
        raise ValueError(f"Expected 32 corpus documents, found {len(paths)}")
    documents = [_read_document(path) for path in paths]
    chunks = [
        chunk
        for document in documents
        for chunk in _chunk_document(document)
    ]
    if len(chunks) < 60:
        raise ValueError(f"Expected at least 60 passages, found {len(chunks)}")
    return chunks


async def _embed_batch(
    client: VertexClient,
    semaphore: asyncio.Semaphore,
    batch: list[dict[str, Any]],
) -> tuple[list[list[float]], Any]:
    texts = [
        f"# {chunk['title']}\n## {chunk['section']}\n{chunk['text']}"
        for chunk in batch
    ]
    async with semaphore:
        return await client.embed_texts(
            texts,
            task_type="RETRIEVAL_DOCUMENT",
            output_dimensionality=OUTPUT_DIMENSIONALITY,
        )


async def build_index() -> tuple[int, int, tuple[int, int], float, float]:
    started = time.perf_counter()
    settings = get_settings()
    corpus_dir = ROOT / "data" / "corpus"
    chunks = load_corpus(corpus_dir)
    batches = [
        chunks[start : start + EMBED_BATCH_SIZE]
        for start in range(0, len(chunks), EMBED_BATCH_SIZE)
    ]
    semaphore = asyncio.Semaphore(MAX_CONCURRENT_BATCHES)
    client = VertexClient(settings)
    try:
        results = await asyncio.gather(
            *(_embed_batch(client, semaphore, batch) for batch in batches)
        )
    finally:
        await client.aclose()

    vectors: list[list[float]] = []
    total_cost_usd = 0.0
    for batch_vectors, usage in results:
        vectors.extend(batch_vectors)
        total_cost_usd += usage.cost_usd

    embeddings = np.asarray(vectors, dtype=np.float32)
    if embeddings.shape != (len(chunks), OUTPUT_DIMENSIONALITY):
        raise ValueError(f"Unexpected embedding shape: {embeddings.shape}")
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    if np.any(~np.isfinite(norms)) or np.any(norms == 0.0):
        raise ValueError("Vertex returned a non-finite or zero embedding")
    embeddings = np.asarray(embeddings / norms, dtype=np.float32)
    if total_cost_usd >= 0.05:
        raise RuntimeError(
            f"Embedding spend ${total_cost_usd:.8f} exceeds the $0.05 limit"
        )

    artifacts_dir = settings.artifacts_dir
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    index_path = artifacts_dir / "rag_index.npz"
    chunks_path = artifacts_dir / "rag_chunks.json"
    np.savez_compressed(
        index_path,
        embeddings=embeddings,
        chunk_ids=np.asarray([chunk["chunk_id"] for chunk in chunks], dtype=str),
    )
    metadata = {
        "embedding_model": EMBEDDING_MODEL,
        "output_dimensionality": OUTPUT_DIMENSIONALITY,
        "doc_count": 32,
        "chunk_count": len(chunks),
        "chunks": chunks,
    }
    chunks_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    elapsed_seconds = time.perf_counter() - started
    return 32, len(chunks), embeddings.shape, elapsed_seconds, total_cost_usd


def main() -> None:
    parser = argparse.ArgumentParser(description="Build NeuroRoute's dense RAG index")
    parser.parse_args()
    doc_count, chunk_count, shape, elapsed, spend = asyncio.run(build_index())
    print(
        f"docs={doc_count} chunks={chunk_count} embeddings_shape={shape} "
        f"elapsed_seconds={elapsed:.2f} vertex_spend_usd={spend:.8f}"
    )


if __name__ == "__main__":
    main()
