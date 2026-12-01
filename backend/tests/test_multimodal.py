from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import pytest_asyncio

from app.core.model_registry import TIER1_MODEL_ID, TIER2_MODEL_ID
from app.services.multimodal import (
    ALLOWED_AUDIO_MIMES,
    DEFAULT_MEDIA_TTL_SECONDS,
    MAX_MEDIA_BYTES,
    MediaStore,
    MediaValidationError,
    build_gemini_parts,
    extract_modality_tokens,
    get_media_store,
)
from app.services.vertex_client import VertexClient

ROOT = Path(__file__).resolve().parents[2]
SAMPLES_DIR = ROOT / "data" / "samples"


def test_rejects_executable_mime() -> None:
    with pytest.raises(MediaValidationError) as exc_info:
        MediaStore().stage(b"MZ\x90\x00payload", "application/x-msdownload")
    assert exc_info.value.status_code == 415


def test_rejects_spoofed_png_signature() -> None:
    with pytest.raises(MediaValidationError) as exc_info:
        MediaStore().stage(b"MZ\x90\x00not a png", "image/png")
    assert exc_info.value.status_code == 415


def test_rejects_empty_and_oversized_payloads() -> None:
    store = MediaStore()
    with pytest.raises(MediaValidationError) as empty_error:
        store.stage(b"", "image/png")
    assert empty_error.value.status_code == 400

    with pytest.raises(MediaValidationError) as large_error:
        store.stage(b"x" * (MAX_MEDIA_BYTES + 1), "image/png")
    assert large_error.value.status_code == 413


def test_rejects_signature_mismatch_and_normalizes_audio_mime() -> None:
    store = MediaStore()
    with pytest.raises(MediaValidationError) as mismatch_error:
        store.stage(b"\x89PNG\r\n\x1a\ninvalid", "image/jpeg")
    assert mismatch_error.value.status_code == 415

    wav_data = (SAMPLES_DIR / "sample_audio.wav").read_bytes()
    blob = store.stage(wav_data, "audio/x-wav", "sample.wav")
    assert blob.metadata.mime_type == "audio/wav"
    assert blob.metadata.modality == "audio"
    assert blob.metadata.preview_meta["sample_rate"] == 16_000
    assert blob.metadata.preview_meta["duration_seconds"] > 0.0
    assert ALLOWED_AUDIO_MIMES >= {"audio/x-wav", "audio/mp3"}


def test_media_store_ttl_delete_prune_and_json_safe_metadata() -> None:
    png_data = (SAMPLES_DIR / "sample_invoice.png").read_bytes()
    store = MediaStore()
    blob = store.stage(png_data, "image/png", "invoice.png", ttl_seconds=0.05)

    assert blob.metadata.preview_meta["width"] > 0
    assert blob.metadata.preview_meta["height"] > 0
    assert blob.metadata.size_bytes == len(png_data)
    assert blob.metadata.expires_at_epoch - blob.metadata.created_at_epoch == pytest.approx(
        0.05
    )
    assert "data" not in blob.metadata.model_dump(mode="json")
    assert store.get(blob.metadata.media_id) == blob

    time.sleep(0.08)
    assert store.get(blob.metadata.media_id) is None
    assert store.prune_expired() == 0

    second = store.stage(png_data, "image/png", ttl_seconds=0.05)
    time.sleep(0.08)
    assert store.prune_expired() == 1
    assert store.delete(second.metadata.media_id) is False
    assert DEFAULT_MEDIA_TTL_SECONDS == 900


def test_media_store_delete_and_process_singleton() -> None:
    store = MediaStore()
    blob = store.stage(
        (SAMPLES_DIR / "sample_invoice.png").read_bytes(),
        "image/png",
    )
    assert store.delete(blob.metadata.media_id) is True
    assert store.delete(blob.metadata.media_id) is False
    assert get_media_store() is get_media_store()


def test_build_gemini_parts_and_extract_modality_tokens() -> None:
    image_data = (SAMPLES_DIR / "sample_chart.png").read_bytes()
    blob = MediaStore().stage(image_data, "image/png", "chart.png")
    parts = build_gemini_parts("Read the chart.", blob)

    assert len(parts) == 2
    assert parts[0].inline_data.mime_type == "image/png"
    assert parts[0].inline_data.data == image_data
    assert parts[1] == "Read the chart."

    response = SimpleNamespace(
        usage_metadata=SimpleNamespace(
            prompt_tokens_details=[
                SimpleNamespace(modality=SimpleNamespace(name="TEXT"), token_count=12),
                SimpleNamespace(modality=SimpleNamespace(name="IMAGE"), token_count=900),
                SimpleNamespace(modality=SimpleNamespace(name="AUDIO"), token_count=80),
                SimpleNamespace(modality=SimpleNamespace(name="IMAGE"), token_count=7),
            ]
        )
    )
    assert extract_modality_tokens(response) == {
        "TEXT": 12,
        "IMAGE": 907,
        "AUDIO": 80,
    }
    assert extract_modality_tokens(None) == {}
    assert extract_modality_tokens(SimpleNamespace(usage_metadata=None)) == {}


@pytest_asyncio.fixture(scope="module")
async def vertex_client() -> Any:
    client = VertexClient()
    try:
        yield client
    finally:
        await client.aclose()


@pytest.fixture(scope="module")
def live_spend() -> Any:
    spend = [0.0]
    yield spend
    print(f"total_live_spend_usd={spend[0]:.8f}")
    assert spend[0] < 0.01


def _print_live_usage(model_id: str, generation: Any, raw_response: Any) -> None:
    print(
        f"model={model_id} latency_ms={generation.latency_ms} "
        f"modality_tokens={extract_modality_tokens(raw_response)} "
        f"audio_input_tokens={generation.usage.audio_input_tokens} "
        f"cost_usd={generation.usage.cost_usd:.8f}"
    )


@pytest.mark.asyncio
async def test_live_invoice_vision(
    vertex_client: VertexClient,
    live_spend: list[float],
) -> None:
    blob = MediaStore().stage(
        (SAMPLES_DIR / "sample_invoice.png").read_bytes(),
        "image/png",
        "sample_invoice.png",
    )
    generation = await vertex_client.generate_text(
        TIER1_MODEL_ID,
        build_gemini_parts(
            "Read the invoice number and total due. Return both exactly.",
            blob,
        ),
        thinking_level="MINIMAL",
        temperature=0.0,
        max_output_tokens=160,
    )
    tokens = extract_modality_tokens(generation.raw_response)
    _print_live_usage(TIER1_MODEL_ID, generation, generation.raw_response)
    live_spend[0] += generation.usage.cost_usd

    assert "INV-2026-884" in generation.text
    assert "19,116" in generation.text or "19116" in generation.text
    assert tokens.get("IMAGE", 0) > 0
    assert generation.usage.cost_usd > 0.0


@pytest.mark.asyncio
async def test_live_chart_vision(
    vertex_client: VertexClient,
    live_spend: list[float],
) -> None:
    blob = MediaStore().stage(
        (SAMPLES_DIR / "sample_chart.png").read_bytes(),
        "image/png",
        "sample_chart.png",
    )
    generation = await vertex_client.generate_text(
        TIER2_MODEL_ID,
        build_gemini_parts(
            "Identify the Flash-Lite and 4 Argon latency values from the chart.",
            blob,
        ),
        thinking_level="LOW",
        temperature=0.0,
        max_output_tokens=160,
    )
    tokens = extract_modality_tokens(generation.raw_response)
    _print_live_usage(TIER2_MODEL_ID, generation, generation.raw_response)
    live_spend[0] += generation.usage.cost_usd

    assert "420" in generation.text
    assert "6400" in generation.text or "6,400" in generation.text
    assert tokens.get("IMAGE", 0) > 0
    assert generation.usage.cost_usd > 0.0


@pytest.mark.asyncio
async def test_live_spoken_audio(
    vertex_client: VertexClient,
    live_spend: list[float],
) -> None:
    blob = MediaStore().stage(
        (SAMPLES_DIR / "sample_audio.wav").read_bytes(),
        "audio/wav",
        "sample_audio.wav",
    )
    generation = await vertex_client.generate_text(
        TIER1_MODEL_ID,
        build_gemini_parts(
            "Transcribe the daily spend amount in dollars and tier one latency "
            "in milliseconds. Use digits.",
            blob,
        ),
        thinking_level="MINIMAL",
        temperature=0.0,
        max_output_tokens=160,
    )
    tokens = extract_modality_tokens(generation.raw_response)
    _print_live_usage(TIER1_MODEL_ID, generation, generation.raw_response)
    live_spend[0] += generation.usage.cost_usd

    response_text = generation.text.lower()
    assert "12.50" in response_text or "12.5" in response_text
    assert "340" in response_text
    assert tokens.get("AUDIO", 0) > 0
    assert generation.usage.audio_input_tokens > 0
    assert generation.usage.cost_usd > 0.0
