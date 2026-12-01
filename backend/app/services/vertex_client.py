import asyncio
import json
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, AsyncIterator

from google import genai
from google.genai import errors, types
from pydantic import BaseModel

from app.core.config import Settings, get_settings
from app.core.model_registry import (
    EMBEDDING_MODEL_ID,
    TIER3_MODEL_ID,
    clamp_thinking_level,
    compute_cost_usd,
    get_model_spec,
)
from app.core.schemas import TokenUsage


@dataclass(frozen=True, slots=True)
class GenerationResult:
    text: str
    usage: TokenUsage
    latency_ms: int
    location_used: str
    raw_response: Any
    parsed: BaseModel | None = None


@dataclass(frozen=True, slots=True)
class StreamTextEvent:
    text: str
    usage: TokenUsage | None = None
    latency_ms: int | None = None
    is_final: bool = False
    location_used: str | None = None


_EMBEDDING_LOCATION = "us-central1"
_GEMINI_4_FAILOVER_LOCATIONS = ("us", "eu")
_PREFERRED_LOCATION_TTL_SECONDS = 300.0
_STREAM_TEXT_CHUNK_CHARS = 32


def _text_chunks(text: str) -> list[str]:
    return [
        text[offset : offset + _STREAM_TEXT_CHUNK_CHARS]
        for offset in range(0, len(text), _STREAM_TEXT_CHUNK_CHARS)
    ]


def _token_usage(
    model_id: str, metadata: Any, location: str = "global"
) -> TokenUsage:
    if metadata is None:
        raise RuntimeError("Vertex response did not include usage_metadata")

    prompt_tokens = int(getattr(metadata, "prompt_token_count", 0) or 0)
    candidates_tokens = int(getattr(metadata, "candidates_token_count", 0) or 0)
    thoughts_tokens = int(getattr(metadata, "thoughts_token_count", 0) or 0)
    cached_tokens = int(getattr(metadata, "cached_content_token_count", 0) or 0)
    audio_input_tokens = 0
    for detail in getattr(metadata, "prompt_tokens_details", None) or []:
        modality = getattr(detail, "modality", None)
        modality_name = getattr(modality, "name", None) or getattr(
            modality, "value", modality
        )
        if str(modality_name).upper().endswith("AUDIO"):
            audio_input_tokens += int(getattr(detail, "token_count", 0) or 0)

    total_tokens = prompt_tokens + candidates_tokens + thoughts_tokens
    cost_usd = compute_cost_usd(
        model_id=model_id,
        prompt_tokens=prompt_tokens,
        candidates_tokens=candidates_tokens,
        thoughts_tokens=thoughts_tokens,
        audio_input_tokens=audio_input_tokens,
        location=location,
    )
    return TokenUsage(
        prompt_tokens=prompt_tokens,
        candidates_tokens=candidates_tokens,
        thoughts_tokens=thoughts_tokens,
        cached_tokens=cached_tokens,
        audio_input_tokens=audio_input_tokens,
        total_tokens=total_tokens,
        cost_usd=cost_usd,
    )


class VertexClient:
    def __init__(self, settings: Settings | None = None) -> None:
        resolved_settings = settings or get_settings()
        if not resolved_settings.google_cloud_project:
            raise ValueError("GOOGLE_CLOUD_PROJECT must be configured")
        if not resolved_settings.google_genai_use_enterprise:
            raise ValueError("VertexClient requires the Google Cloud enterprise API")

        self._project = resolved_settings.google_cloud_project
        self._location = resolved_settings.google_cloud_location
        self._regional_clients: dict[str, genai.Client] = {}
        self._preferred_locations: dict[str, tuple[str, float]] = {}
        self._preferred_location_cache_hits: dict[str, bool] = {}
        self._global_429_latency_ms: dict[str, float] = {}
        self._client = genai.Client(
            enterprise=True,
            project=self._project,
            location=self._location,
            http_options=types.HttpOptions(
                timeout=60_000,
                retry_options=types.HttpRetryOptions(
                    attempts=4,
                    initial_delay=1.0,
                    max_delay=10.0,
                    exp_base=2.0,
                ),
            ),
        )
        self._async_client = self._client.aio
        self._fast_failover_client = (
            genai.Client(
                enterprise=True,
                project=self._project,
                location="global",
                http_options=types.HttpOptions(
                    timeout=60_000,
                    retry_options=types.HttpRetryOptions(attempts=1)
                ),
            )
            if self._location == "global"
            else None
        )
        self._embedding_client = genai.Client(
            enterprise=True,
            project=self._project,
            location=_EMBEDDING_LOCATION,
            http_options=types.HttpOptions(
                timeout=60_000,
                retry_options=types.HttpRetryOptions(
                    attempts=4,
                    initial_delay=1.0,
                    max_delay=10.0,
                    exp_base=2.0,
                ),
            ),
        )
        self._embedding_async_client = self._embedding_client.aio

    @staticmethod
    def _generation_config(
        model_id: str,
        *,
        system_instruction: str | None,
        thinking_level: str | None,
        temperature: float | None,
        max_output_tokens: int,
        tools: list[Any] | None = None,
        response_schema: type[BaseModel] | None = None,
    ) -> types.GenerateContentConfig:
        if max_output_tokens <= 0:
            raise ValueError("max_output_tokens must be positive")

        config: dict[str, Any] = {
            "max_output_tokens": max_output_tokens,
            "thinking_config": types.ThinkingConfig(
                thinking_level=clamp_thinking_level(model_id, thinking_level)
            ),
        }
        if system_instruction is not None:
            config["system_instruction"] = system_instruction
        if temperature is not None:
            config["temperature"] = temperature
        if tools is not None:
            config["tools"] = tools
        if response_schema is not None:
            config["response_mime_type"] = "application/json"
            config["response_schema"] = response_schema
        return types.GenerateContentConfig(**config)

    @staticmethod
    def _validate_generation_model(model_id: str) -> None:
        spec = get_model_spec(model_id)
        if not spec.valid_thinking_levels:
            raise ValueError(f"Model {model_id} cannot generate text")

    def _async_client_for_location(
        self,
        location: str,
        *,
        fast_failover: bool = False,
    ) -> Any:
        if location == self._location:
            if fast_failover and self._fast_failover_client is not None:
                return self._fast_failover_client.aio
            return self._async_client
        client = self._regional_clients.get(location)
        if client is None:
            client = genai.Client(
                enterprise=True,
                project=self._project,
                location=location,
                http_options=types.HttpOptions(
                    retry_options=types.HttpRetryOptions(attempts=5, exp_base=2)
                ),
            )
            self._regional_clients[location] = client
        return client.aio

    def _cached_preferred_location(self, model_id: str) -> str | None:
        cached = self._preferred_locations.get(model_id)
        if cached is None:
            return None
        location, expires_at = cached
        if (
            expires_at <= time.monotonic()
            or location not in _GEMINI_4_FAILOVER_LOCATIONS
        ):
            self._preferred_locations.pop(model_id, None)
            return None
        return location

    def _cache_preferred_location(self, model_id: str, location: str) -> None:
        self._preferred_locations[model_id] = (
            location,
            time.monotonic() + _PREFERRED_LOCATION_TTL_SECONDS,
        )

    def get_failover_diagnostics(self, model_id: str) -> dict[str, Any]:
        return {
            "preferred_location_cache_hit": self._preferred_location_cache_hits.get(
                model_id,
                False,
            ),
            "global_429_latency_ms": self._global_429_latency_ms.get(model_id),
        }

    @staticmethod
    def _is_resource_exhausted(exc: errors.APIError) -> bool:
        return exc.code == 429 and "RESOURCE_EXHAUSTED" in str(exc)

    def _can_failover(self, model_id: str, exc: errors.APIError) -> bool:
        return (
            self._location == "global"
            and model_id.startswith("gemini-4-")
            and self._is_resource_exhausted(exc)
        )

    async def _generate_with_location(
        self,
        model_id: str,
        request: Callable[[Any], Awaitable[Any]],
    ) -> tuple[Any, str]:
        if self._location != "global" or not model_id.startswith("gemini-4-"):
            return await request(self._async_client), self._location

        last_error: errors.APIError | None = None
        preferred_location = self._cached_preferred_location(model_id)
        self._preferred_location_cache_hits[model_id] = False
        self._global_429_latency_ms.pop(model_id, None)
        if preferred_location is not None:
            try:
                response = await request(
                    self._async_client_for_location(preferred_location)
                )
                self._preferred_location_cache_hits[model_id] = True
                self._cache_preferred_location(model_id, preferred_location)
                return response, preferred_location
            except errors.APIError as exc:
                if not self._is_resource_exhausted(exc):
                    raise
                self._preferred_locations.pop(model_id, None)
                last_error = exc
            locations = tuple(
                location
                for location in _GEMINI_4_FAILOVER_LOCATIONS
                if location != preferred_location
            )
        else:
            global_started = time.perf_counter()
            try:
                response = await request(
                    self._async_client_for_location(
                        "global",
                        fast_failover=True,
                    )
                )
                return response, "global"
            except errors.APIError as exc:
                if self._is_resource_exhausted(exc):
                    self._global_429_latency_ms[model_id] = (
                        time.perf_counter() - global_started
                    ) * 1000.0
                if not self._can_failover(model_id, exc):
                    raise
                last_error = exc
            locations = _GEMINI_4_FAILOVER_LOCATIONS

        for location in locations:
            try:
                response = await request(self._async_client_for_location(location))
                self._cache_preferred_location(model_id, location)
                return response, location
            except errors.APIError as regional_error:
                if not self._is_resource_exhausted(regional_error):
                    raise
                last_error = regional_error
        if last_error is None:
            raise RuntimeError("Gemini 4 regional failover ended without an error")
        raise last_error

    async def generate_text(
        self,
        model_id: str,
        contents: Any,
        *,
        system_instruction: str | None = None,
        thinking_level: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int = 1024,
        tools: list[Any] | None = None,
    ) -> GenerationResult:
        self._validate_generation_model(model_id)
        config = self._generation_config(
            model_id,
            system_instruction=system_instruction,
            thinking_level=thinking_level,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            tools=tools,
        )
        started = time.perf_counter()
        response, location_used = await self._generate_with_location(
            model_id,
            lambda client: client.models.generate_content(
                model=model_id,
                contents=contents,
                config=config,
            ),
        )
        latency_ms = int((time.perf_counter() - started) * 1000)
        usage = _token_usage(model_id, response.usage_metadata, location_used)
        return GenerationResult(
            text=response.text or "",
            usage=usage,
            latency_ms=latency_ms,
            location_used=location_used,
            raw_response=response,
        )

    async def generate_json(
        self,
        model_id: str,
        contents: Any,
        response_schema: type[BaseModel],
        *,
        system_instruction: str | None = None,
        thinking_level: str | None = None,
        temperature: float | None = 0.0,
        max_output_tokens: int = 1024,
    ) -> GenerationResult:
        self._validate_generation_model(model_id)
        if not isinstance(response_schema, type) or not issubclass(
            response_schema, BaseModel
        ):
            raise TypeError("response_schema must be a Pydantic BaseModel class")

        config = self._generation_config(
            model_id,
            system_instruction=system_instruction,
            thinking_level=thinking_level,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            response_schema=response_schema,
        )
        started = time.perf_counter()
        response, location_used = await self._generate_with_location(
            model_id,
            lambda client: client.models.generate_content(
                model=model_id,
                contents=contents,
                config=config,
            ),
        )
        latency_ms = int((time.perf_counter() - started) * 1000)
        text = response.text
        if not text:
            raise ValueError("Vertex returned an empty JSON response")
        parsed = response_schema.model_validate(json.loads(text))
        usage = _token_usage(model_id, response.usage_metadata, location_used)
        return GenerationResult(
            text=text,
            usage=usage,
            latency_ms=latency_ms,
            location_used=location_used,
            raw_response=response,
            parsed=parsed,
        )

    async def stream_text(
        self,
        model_id: str,
        contents: Any,
        *,
        system_instruction: str | None = None,
        thinking_level: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int = 1024,
    ) -> AsyncIterator[StreamTextEvent]:
        self._validate_generation_model(model_id)
        config = self._generation_config(
            model_id,
            system_instruction=system_instruction,
            thinking_level=thinking_level,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
        )
        started = time.perf_counter()

        if self._location == "global" and model_id.startswith("gemini-4-"):
            preferred_location = self._cached_preferred_location(model_id)
            self._preferred_location_cache_hits[model_id] = False
            self._global_429_latency_ms.pop(model_id, None)
            locations = (
                (
                    preferred_location,
                    *(
                        location
                        for location in _GEMINI_4_FAILOVER_LOCATIONS
                        if location != preferred_location
                    ),
                )
                if preferred_location is not None
                else ("global", *_GEMINI_4_FAILOVER_LOCATIONS)
            )
            last_error: errors.APIError | None = None
            for location in locations:
                for attempt in range(3):
                    emitted_text = False
                    final_usage: TokenUsage | None = None
                    global_started = (
                        time.perf_counter() if location == "global" else None
                    )
                    try:
                        stream = await self._async_client_for_location(
                            location,
                            fast_failover=(location == "global"),
                        ).models.generate_content_stream(
                            model=model_id,
                            contents=contents,
                            config=config,
                        )
                        async for chunk in stream:
                            if chunk.usage_metadata is not None:
                                final_usage = _token_usage(
                                    model_id,
                                    chunk.usage_metadata,
                                    location,
                                )
                            text = chunk.text or ""
                            if text:
                                emitted_text = True
                                for text_part in _text_chunks(text):
                                    yield StreamTextEvent(
                                        text=text_part,
                                        location_used=location,
                                    )
                        if final_usage is None:
                            raise RuntimeError(
                                "Vertex stream ended without usage_metadata"
                            )
                        if location != "global":
                            self._cache_preferred_location(model_id, location)
                            if location == preferred_location:
                                self._preferred_location_cache_hits[model_id] = True
                        yield StreamTextEvent(
                            text="",
                            usage=final_usage,
                            latency_ms=int((time.perf_counter() - started) * 1000),
                            is_final=True,
                            location_used=location,
                        )
                        return
                    except errors.APIError as exc:
                        if emitted_text:
                            raise
                        if self._is_resource_exhausted(exc):
                            if global_started is not None:
                                self._global_429_latency_ms[model_id] = (
                                    time.perf_counter() - global_started
                                ) * 1000.0
                            self._preferred_locations.pop(model_id, None)
                            last_error = exc
                            break
                        if exc.code != 503 or attempt == 2:
                            raise
                        await asyncio.sleep(0.5 * (2**attempt))
            if last_error is not None:
                raise last_error
            raise RuntimeError("Gemini 4 stream failover ended without an error")

        for attempt in range(3):
            emitted_text = False
            final_usage: TokenUsage | None = None
            location_used = self._location
            try:
                stream, location_used = await self._generate_with_location(
                    model_id,
                    lambda client: client.models.generate_content_stream(
                        model=model_id,
                        contents=contents,
                        config=config,
                    ),
                )
                async for chunk in stream:
                    if chunk.usage_metadata is not None:
                        final_usage = _token_usage(
                            model_id, chunk.usage_metadata, location_used
                        )
                    text = chunk.text or ""
                    if text:
                        emitted_text = True
                        for text_part in _text_chunks(text):
                            yield StreamTextEvent(
                                text=text_part,
                                location_used=location_used,
                            )

                if final_usage is None:
                    raise RuntimeError(
                        "Vertex stream ended without usage_metadata"
                    )
                latency_ms = int((time.perf_counter() - started) * 1000)
                yield StreamTextEvent(
                    text="",
                    usage=final_usage,
                    latency_ms=latency_ms,
                    is_final=True,
                    location_used=location_used,
                )
                return
            except errors.APIError as exc:
                if emitted_text or exc.code not in {429, 503} or attempt == 2:
                    raise
                await asyncio.sleep(0.5 * (2**attempt))

    async def embed_texts(
        self,
        texts: list[str],
        task_type: str = "RETRIEVAL_DOCUMENT",
        output_dimensionality: int = 768,
    ) -> tuple[list[list[float]], TokenUsage]:
        spec = get_model_spec(EMBEDDING_MODEL_ID)
        if output_dimensionality <= 0:
            raise ValueError("output_dimensionality must be positive")
        if not texts:
            return [], TokenUsage(
                prompt_tokens=0,
                candidates_tokens=0,
                total_tokens=0,
                cost_usd=0.0,
            )
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("texts must contain non-empty strings")

        config = types.EmbedContentConfig(
            task_type=task_type,
            output_dimensionality=output_dimensionality,
        )
        try:
            response = await self._embedding_async_client.models.embed_content(
                model=spec.model_id,
                contents=texts,
                config=config,
            )
            vectors = self._embedding_vectors(response, len(texts), output_dimensionality)
            usage = _token_usage(
                spec.model_id, response.usage_metadata, _EMBEDDING_LOCATION
            )
            return vectors, usage
        except errors.APIError as exc:
            if exc.code != 400 or len(texts) == 1:
                raise

        vectors = []
        usages = []
        for text in texts:
            response = await self._embedding_async_client.models.embed_content(
                model=spec.model_id,
                contents=text,
                config=config,
            )
            vectors.extend(self._embedding_vectors(response, 1, output_dimensionality))
            usages.append(
                _token_usage(spec.model_id, response.usage_metadata, _EMBEDDING_LOCATION)
            )
        return vectors, self._combine_usage(
            spec.model_id, usages, _EMBEDDING_LOCATION
        )

    @staticmethod
    def _embedding_vectors(
        response: Any, expected_count: int, expected_dimensions: int
    ) -> list[list[float]]:
        embeddings = response.embeddings or []
        if len(embeddings) != expected_count:
            raise ValueError(
                f"Expected {expected_count} embeddings, received {len(embeddings)}"
            )
        vectors = [list(embedding.values or []) for embedding in embeddings]
        if any(len(vector) != expected_dimensions for vector in vectors):
            raise ValueError(
                f"Vertex returned embeddings with unexpected dimensionality; "
                f"expected {expected_dimensions}"
            )
        return vectors

    @staticmethod
    def _combine_usage(
        model_id: str, usages: list[TokenUsage], location: str = "global"
    ) -> TokenUsage:
        prompt_tokens = sum(usage.prompt_tokens for usage in usages)
        candidates_tokens = sum(usage.candidates_tokens for usage in usages)
        thoughts_tokens = sum(usage.thoughts_tokens for usage in usages)
        cached_tokens = sum(usage.cached_tokens for usage in usages)
        audio_input_tokens = sum(usage.audio_input_tokens for usage in usages)
        return TokenUsage(
            prompt_tokens=prompt_tokens,
            candidates_tokens=candidates_tokens,
            thoughts_tokens=thoughts_tokens,
            cached_tokens=cached_tokens,
            audio_input_tokens=audio_input_tokens,
            total_tokens=prompt_tokens + candidates_tokens + thoughts_tokens,
            cost_usd=compute_cost_usd(
                model_id,
                prompt_tokens,
                candidates_tokens,
                thoughts_tokens,
                audio_input_tokens,
                location,
            ),
        )

    async def aclose(self) -> None:
        clients = [
            self._async_client.aclose(),
            self._embedding_async_client.aclose(),
            *(client.aio.aclose() for client in self._regional_clients.values()),
        ]
        if self._fast_failover_client is not None:
            clients.append(self._fast_failover_client.aio.aclose())
        await asyncio.gather(*clients)
