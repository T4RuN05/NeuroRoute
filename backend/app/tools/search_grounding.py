from __future__ import annotations

import math
import time
from typing import Any
from urllib.parse import urlparse

from google.genai import types
from pydantic import BaseModel, ConfigDict, Field

from app.core.model_registry import TIER2_MODEL_ID
from app.core.schemas import TokenUsage
from app.services.vertex_client import VertexClient


class GroundingCitation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str
    url: str
    domain: str | None = None


class GroundingSupportSpan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    segment_text: str
    chunk_indices: list[int]
    confidence_scores: list[float]


class SearchGroundingResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str
    model_id: str
    location_used: str
    web_search_queries: list[str]
    citations: list[GroundingCitation]
    supports: list[GroundingSupportSpan]
    grounding_confidence: float = Field(ge=0.0, le=1.0)
    grounding_empty: bool
    usage: TokenUsage
    latency_ms: float = Field(ge=0.0)


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, (list, tuple)) else []


def parse_grounding_metadata(
    raw_response: Any,
) -> tuple[
    list[str],
    list[GroundingCitation],
    list[GroundingSupportSpan],
    float,
    bool,
]:
    candidates = _as_list(getattr(raw_response, "candidates", None))
    candidate = candidates[0] if candidates else None
    metadata = getattr(candidate, "grounding_metadata", None)

    web_search_queries = [
        query
        for query in _as_list(getattr(metadata, "web_search_queries", None))
        if isinstance(query, str) and query.strip()
    ]

    citations: list[GroundingCitation] = []
    for chunk in _as_list(getattr(metadata, "grounding_chunks", None)):
        web = getattr(chunk, "web", None)
        if web is None:
            continue
        title = getattr(web, "title", None)
        uri = getattr(web, "uri", None)
        if not isinstance(uri, str) or not uri.strip():
            continue
        hostname = urlparse(uri).hostname
        citations.append(
            GroundingCitation(
                title=title if isinstance(title, str) else "",
                url=uri,
                domain=hostname,
            )
        )

    supports: list[GroundingSupportSpan] = []
    numeric_scores: list[float] = []
    for support in _as_list(getattr(metadata, "grounding_supports", None)):
        segment = getattr(support, "segment", None)
        segment_text = getattr(segment, "text", None)
        raw_indices = _as_list(
            getattr(support, "grounding_chunk_indices", None)
        )
        chunk_indices = [
            index
            for index in raw_indices
            if isinstance(index, int) and not isinstance(index, bool)
        ]
        raw_scores = _as_list(getattr(support, "confidence_scores", None))
        confidence_scores = [
            float(score)
            for score in raw_scores
            if isinstance(score, (int, float))
            and not isinstance(score, bool)
            and math.isfinite(score)
        ]
        numeric_scores.extend(confidence_scores)
        supports.append(
            GroundingSupportSpan(
                segment_text=segment_text if isinstance(segment_text, str) else "",
                chunk_indices=chunk_indices,
                confidence_scores=confidence_scores,
            )
        )

    grounding_empty = not citations
    if grounding_empty:
        grounding_confidence = 0.45
    elif numeric_scores:
        grounding_confidence = min(
            1.0,
            max(0.0, round(sum(numeric_scores) / len(numeric_scores), 4)),
        )
    else:
        grounding_confidence = 0.72
    return (
        web_search_queries,
        citations,
        supports,
        grounding_confidence,
        grounding_empty,
    )


async def run_search_grounding(
    prompt: str,
    *,
    vertex_client: VertexClient,
    model_id: str = TIER2_MODEL_ID,
    thinking_level: str = "LOW",
    max_output_tokens: int = 1024,
    system_instruction: str | None = None,
) -> SearchGroundingResult:
    started = time.perf_counter()
    generation = await vertex_client.generate_text(
        model_id,
        prompt,
        system_instruction=system_instruction,
        thinking_level=thinking_level,
        temperature=1.0,
        max_output_tokens=max_output_tokens,
        tools=[types.Tool(google_search=types.GoogleSearch())],
    )
    (
        web_search_queries,
        citations,
        supports,
        grounding_confidence,
        grounding_empty,
    ) = parse_grounding_metadata(generation.raw_response)
    return SearchGroundingResult(
        text=generation.text,
        model_id=model_id,
        location_used=generation.location_used,
        web_search_queries=web_search_queries,
        citations=citations,
        supports=supports,
        grounding_confidence=grounding_confidence,
        grounding_empty=grounding_empty,
        usage=generation.usage,
        latency_ms=(time.perf_counter() - started) * 1000.0,
    )
