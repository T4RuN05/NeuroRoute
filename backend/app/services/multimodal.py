from __future__ import annotations

import math
import struct
import threading
import time
import uuid
import wave
from dataclasses import dataclass
from io import BytesIO
from typing import Any, Literal

from google.genai import types
from pydantic import BaseModel, ConfigDict

MAX_MEDIA_BYTES = 10 * 1024 * 1024
DEFAULT_MEDIA_TTL_SECONDS = 900
ALLOWED_IMAGE_MIMES = {"image/png", "image/jpeg", "image/webp"}
ALLOWED_AUDIO_MIMES = {
    "audio/wav",
    "audio/x-wav",
    "audio/mp3",
    "audio/mpeg",
    "audio/webm",
    "audio/ogg",
}

_MIME_ALIASES = {
    "audio/x-wav": "audio/wav",
    "audio/mp3": "audio/mpeg",
}
_ALLOWED_MIMES = ALLOWED_IMAGE_MIMES | ALLOWED_AUDIO_MIMES


class MediaValidationError(ValueError):
    def __init__(self, message: str, *, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code


class MediaMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    media_id: str
    filename: str
    mime_type: str
    modality: Literal["image", "audio"]
    size_bytes: int
    created_at_epoch: float
    expires_at_epoch: float
    preview_meta: dict[str, Any]


@dataclass(frozen=True, slots=True)
class MediaBlob:
    metadata: MediaMetadata
    data: bytes


def _normalize_mime(mime_type: str) -> str:
    normalized = mime_type.split(";", maxsplit=1)[0].strip().lower()
    return _MIME_ALIASES.get(normalized, normalized)


def _has_matching_signature(data: bytes, mime_type: str) -> bool:
    if mime_type == "image/png":
        return data.startswith(b"\x89PNG\r\n\x1a\n")
    if mime_type == "image/jpeg":
        return data.startswith(b"\xff\xd8\xff")
    if mime_type == "image/webp":
        return len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP"
    if mime_type == "audio/wav":
        return len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WAVE"
    if mime_type == "audio/mpeg":
        return data.startswith(b"ID3") or (
            len(data) >= 2 and data[0] == 0xFF and data[1] & 0xE0 == 0xE0
        )
    if mime_type == "audio/ogg":
        return data.startswith(b"OggS")
    if mime_type == "audio/webm":
        return data.startswith(b"\x1a\x45\xdf\xa3")
    return False


def _preview_metadata(data: bytes, mime_type: str) -> dict[str, Any]:
    if mime_type == "image/png" and len(data) >= 24:
        width, height = struct.unpack(">II", data[16:24])
        return {"width": width, "height": height}
    if mime_type == "audio/wav":
        try:
            with wave.open(BytesIO(data), "rb") as audio_file:
                frame_count = audio_file.getnframes()
                sample_rate = audio_file.getframerate()
                return {
                    "duration_seconds": (
                        frame_count / sample_rate if sample_rate else 0.0
                    ),
                    "frame_count": frame_count,
                    "sample_rate": sample_rate,
                    "channels": audio_file.getnchannels(),
                    "sample_width_bytes": audio_file.getsampwidth(),
                }
        except (EOFError, OSError, wave.Error):
            return {}
    return {}


class MediaStore:
    def __init__(self) -> None:
        self._blobs: dict[str, MediaBlob] = {}
        self._lock = threading.RLock()

    def stage(
        self,
        data: bytes,
        mime_type: str,
        filename: str = "upload",
        ttl_seconds: float = DEFAULT_MEDIA_TTL_SECONDS,
    ) -> MediaBlob:
        if not isinstance(data, bytes):
            raise MediaValidationError(
                "Media payload must be bytes", status_code=400
            )
        if not data:
            raise MediaValidationError("Media payload is empty", status_code=400)
        if len(data) > MAX_MEDIA_BYTES:
            raise MediaValidationError(
                f"Media payload exceeds {MAX_MEDIA_BYTES} bytes",
                status_code=413,
            )
        if not isinstance(mime_type, str):
            raise MediaValidationError("Unsupported media MIME type", status_code=415)
        normalized_mime = _normalize_mime(mime_type)
        supplied_mime = mime_type.split(";", maxsplit=1)[0].strip().lower()
        if supplied_mime not in _ALLOWED_MIMES or normalized_mime not in _ALLOWED_MIMES:
            raise MediaValidationError("Unsupported media MIME type", status_code=415)
        if not _has_matching_signature(data, normalized_mime):
            raise MediaValidationError(
                "Media signature does not match the declared MIME type",
                status_code=415,
            )
        if (
            isinstance(ttl_seconds, bool)
            or not math.isfinite(ttl_seconds)
            or ttl_seconds < 0.0
        ):
            raise ValueError("ttl_seconds must be finite and non-negative")

        created_at = time.time()
        media_id = uuid.uuid4().hex
        modality: Literal["image", "audio"] = (
            "image" if normalized_mime in ALLOWED_IMAGE_MIMES else "audio"
        )
        metadata = MediaMetadata(
            media_id=media_id,
            filename=filename or "upload",
            mime_type=normalized_mime,
            modality=modality,
            size_bytes=len(data),
            created_at_epoch=created_at,
            expires_at_epoch=created_at + ttl_seconds,
            preview_meta=_preview_metadata(data, normalized_mime),
        )
        blob = MediaBlob(metadata=metadata, data=data)
        with self._lock:
            self._blobs[media_id] = blob
        return blob

    def get(self, media_id: str) -> MediaBlob | None:
        now = time.time()
        with self._lock:
            blob = self._blobs.get(media_id)
            if blob is None:
                return None
            if blob.metadata.expires_at_epoch <= now:
                del self._blobs[media_id]
                return None
            return blob

    def delete(self, media_id: str) -> bool:
        with self._lock:
            return self._blobs.pop(media_id, None) is not None

    def prune_expired(self) -> int:
        now = time.time()
        with self._lock:
            expired_ids = [
                media_id
                for media_id, blob in self._blobs.items()
                if blob.metadata.expires_at_epoch <= now
            ]
            for media_id in expired_ids:
                del self._blobs[media_id]
        return len(expired_ids)


_media_store: MediaStore | None = None
_media_store_lock = threading.Lock()


def get_media_store() -> MediaStore:
    global _media_store
    if _media_store is None:
        with _media_store_lock:
            if _media_store is None:
                _media_store = MediaStore()
    return _media_store


def build_gemini_parts(prompt: str, media_blob: MediaBlob) -> list[Any]:
    return [
        types.Part.from_bytes(
            data=media_blob.data,
            mime_type=media_blob.metadata.mime_type,
        ),
        prompt,
    ]


def extract_modality_tokens(raw_response: Any) -> dict[str, int]:
    usage_metadata = getattr(raw_response, "usage_metadata", None)
    details = getattr(usage_metadata, "prompt_tokens_details", None) or []
    modality_tokens: dict[str, int] = {}
    for detail in details:
        modality = getattr(detail, "modality", None)
        modality_name = (
            getattr(modality, "name", None)
            or getattr(modality, "value", None)
            or modality
        )
        if modality_name is None:
            continue
        normalized_name = str(modality_name).upper()
        for known_modality in ("TEXT", "IMAGE", "AUDIO"):
            if normalized_name.endswith(known_modality):
                normalized_name = known_modality
                break
        token_count = getattr(detail, "token_count", None)
        if (
            isinstance(token_count, int)
            and not isinstance(token_count, bool)
            and token_count >= 0
        ):
            modality_tokens[normalized_name] = (
                modality_tokens.get(normalized_name, 0) + token_count
            )
    return modality_tokens
