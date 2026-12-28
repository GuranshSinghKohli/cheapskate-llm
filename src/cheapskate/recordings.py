"""Saves answers to disk and replays them, so an experiment can be repeated for free.

Recordings belong to single model calls, not to whole client requests. A request that makes
two calls has two recordings, and each can be reused by any other request that needs it.

Each answer is stored at <folder>/<upstream>/<tenant>/<request hash>/<sample>.json. The mock
and OpenRouter have separate folders, so a fake answer can't pass for a real one.
"""

import hashlib
import logging
import os
import re
from collections.abc import AsyncIterator, Callable
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import httpx
from pydantic import ValidationError

from cheapskate.config import StrictModel
from cheapskate.errors import GatewayError
from cheapskate.upstream import UpstreamStream
from cheapskate.usage import Usage

logger = logging.getLogger(__name__)


class Recording(StrictModel):
    """One answer, exactly as the provider sent it. The prompt is not stored."""

    recorded_at: datetime
    content_type: str
    body: str


def saved_answer(recording: Recording) -> httpx.Response:
    """Turn a recording back into what the provider sent."""
    headers = {"content-type": recording.content_type}
    return httpx.Response(200, headers=headers, content=recording.body.encode())


def saved_stream(recording: Recording) -> UpstreamStream:
    """A recorded stream arrives all at once, without its original delays."""

    async def nothing_more() -> AsyncIterator[bytes]:
        return
        yield b""  # Never reached. It makes this function a generator.

    return UpstreamStream(saved_answer(recording), recording.body.encode(), nothing_more())


def missing_recording_error(sample: int) -> GatewayError:
    return GatewayError(
        404,
        f"There is no recording of this request (sample {sample}), and the gateway "
        "never calls the provider in replay mode.",
        type="invalid_request_error",
        code="recording_not_found",
    )


def read_sample(header: str | None) -> int:
    """Samples let the same request have several recorded answers, to measure randomness."""
    if header is None:
        return 0
    if not re.fullmatch(r"[0-9]{1,6}", header):
        raise GatewayError(
            400,
            "'X-Cheapskate-Sample' must be a whole number from 0 to 999999.",
            type="invalid_request_error",
        )
    return int(header)


def recording_path(folder: Path, tenant: str, body: bytes, sample: int) -> Path:
    # Hash the exact bytes. Any difference at all, even in key order, is a new request, so
    # we can miss a recording but never return the answer to a different question.
    return folder / tenant / hashlib.sha256(body).hexdigest() / f"{sample}.json"


def load_recording(path: Path) -> Recording | None:
    try:
        return Recording.model_validate_json(path.read_bytes())
    except FileNotFoundError:
        return None
    except (OSError, ValidationError) as exc:
        # Don't quietly pay for a new answer. Someone should look at the file.
        raise GatewayError(
            500,
            "The recording for this request can't be read.",
            type="server_error",
            code="recording_unreadable",
        ) from exc


def save_recording(path: Path, content_type: str, body: bytes) -> None:
    """Save an answer. If that fails, warn, because the client can still use the answer."""
    try:
        recording = Recording(
            recorded_at=datetime.now(UTC), content_type=content_type, body=body.decode()
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        # Write to a temporary file first, so a crash can't leave half a recording.
        temporary = path.with_suffix(".tmp")
        temporary.write_text(recording.model_dump_json(indent=2))
        os.replace(temporary, path)
    except (OSError, UnicodeDecodeError) as exc:
        logger.error("Could not save a recording: %s", type(exc).__name__)


def record_stream(
    stream: UpstreamStream, path: Path, on_finish: Callable[[str, Usage], None]
) -> tuple[UpstreamStream, Callable[[str, Usage], None]]:
    """Keep a copy of a stream as it passes, and save it if it arrives complete."""
    chunks = [stream.first_chunk]

    async def copy_chunks() -> AsyncIterator[bytes]:
        async for chunk in stream.other_chunks:
            chunks.append(chunk)
            yield chunk

    def finish_and_save(status: str, usage: Usage) -> None:
        on_finish(status, usage)
        body = b"".join(chunks)
        # Without the closing [DONE], the answer may have been cut short.
        if status == "ok" and body.rstrip().endswith(b"data: [DONE]"):
            save_recording(path, stream.response.headers.get("content-type", ""), body)

    return replace(stream, other_chunks=copy_chunks()), finish_and_save
