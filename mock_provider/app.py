"""A fake OpenRouter with delays, errors and token usage you can control.

PUT /mock/script    choose how it behaves, and forget earlier requests
GET /mock/requests  see what it received
"""

import asyncio
import json
import time
from collections import deque
from collections.abc import AsyncIterator
from typing import Any, Literal

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.types import Receive, Scope, Send

DISCONNECT_POLL_SECONDS = 0.01
STALL_SECONDS = 3600
MAX_REMEMBERED_REQUESTS = 100


class Behavior(BaseModel):
    """How the mock answers one request."""

    model_config = ConfigDict(extra="forbid")

    # To simulate a timeout, set a delay longer than the client will wait.
    delay_ms: int = Field(default=0, ge=0)
    chunk_delay_ms: int = Field(default=0, ge=0)
    keepalive_comments: int = Field(default=0, ge=0)

    chunks: list[str] = ["Hello", " from", " the", " mock", "."]
    prompt_tokens: int = Field(default=10, ge=0)
    completion_tokens: int = Field(default=5, ge=0)
    cached_tokens: int = Field(default=0, ge=0)
    reasoning_tokens: int = Field(default=0, ge=0)
    include_usage: bool = True
    # OpenRouter reports what it charged. None leaves it out.
    reported_cost: float | None = Field(default=None, ge=0)

    # Fail before sending anything.
    error_status: int | None = Field(default=None, ge=400, le=599)
    retry_after_seconds: int | None = Field(default=None, ge=0)
    # Send status 200 with only an error inside, as OpenRouter does for late failures.
    error_in_body: int | None = Field(default=None, ge=400, le=599)

    # Fail partway through a stream.
    stream_failure: Literal["error_event", "drop", "stall"] | None = None
    fail_after_chunks: int = Field(default=1, ge=0)


class Script(BaseModel):
    """`next` is used up one request at a time, then `default` applies."""

    model_config = ConfigDict(extra="forbid")

    default: Behavior = Behavior()
    next: list[Behavior] = []


class ReceivedRequest(BaseModel):
    body: str
    authorization: str | None
    finished: bool = False
    cancelled: bool = False


class ClientGone(Exception):
    """The client closed the connection before we finished."""


class ConnectionDropped(Exception):
    """Raised on purpose, so the server cuts the connection mid-stream."""


async def pause(request: Request, milliseconds: int) -> None:
    """Sleep, but notice quickly if the client disconnects.

    Checks at least once even with no delay. After a disconnect the web server silently
    discards what we send, so a stream would otherwise race to the end and look finished.
    """
    deadline = time.monotonic() + milliseconds / 1000
    while True:
        if await request.is_disconnected():
            raise ClientGone
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        await asyncio.sleep(min(remaining, DISCONNECT_POLL_SECONDS))


def usage(behavior: Behavior) -> dict[str, Any]:
    body: dict[str, Any] = {
        "prompt_tokens": behavior.prompt_tokens,
        "completion_tokens": behavior.completion_tokens,
        "total_tokens": behavior.prompt_tokens + behavior.completion_tokens,
        "prompt_tokens_details": {"cached_tokens": behavior.cached_tokens},
        "completion_tokens_details": {"reasoning_tokens": behavior.reasoning_tokens},
    }
    if behavior.reported_cost is not None:
        body["cost"] = behavior.reported_cost
    return body


def completion(model: str, behavior: Behavior) -> dict[str, Any]:
    message = {"role": "assistant", "content": "".join(behavior.chunks)}
    body: dict[str, Any] = {
        "id": "gen-mock",
        "object": "chat.completion",
        "provider": "Mock",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
    }
    if behavior.include_usage:
        body["usage"] = usage(behavior)
    return body


def sse(data: dict[str, Any]) -> str:
    return f"data: {json.dumps(data)}\n\n"


def chunk(model: str, content: str, finish_reason: str | None = None) -> dict[str, Any]:
    delta = {"role": "assistant", "content": content}
    return {
        "id": "gen-mock",
        "object": "chat.completion.chunk",
        "provider": "Mock",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }


async def stream_events(request: Request, model: str, behavior: Behavior) -> AsyncIterator[str]:
    """Yield everything except the closing [DONE], in the order OpenRouter documents."""
    for _ in range(behavior.keepalive_comments):
        yield ": OPENROUTER PROCESSING\n\n"
        await pause(request, behavior.chunk_delay_ms)

    for index, text in enumerate(behavior.chunks):
        if behavior.stream_failure and index == behavior.fail_after_chunks:
            break
        if index > 0:
            await pause(request, behavior.chunk_delay_ms)
        yield sse(chunk(model, text))

    if behavior.stream_failure == "drop":
        raise ConnectionDropped
    if behavior.stream_failure == "stall":
        await pause(request, STALL_SECONDS * 1000)
    if behavior.stream_failure == "error_event":
        error = {"code": 502, "message": "Mock provider failed mid-stream"}
        yield sse({**chunk(model, "", "error"), "error": error})
        return

    yield sse(chunk(model, "", "stop"))
    if behavior.include_usage:
        # OpenRouter repeats the finish reason here instead of sending empty choices.
        yield sse({**chunk(model, "", "stop"), "usage": usage(behavior)})


async def stream(
    request: Request, model: str, behavior: Behavior, received: ReceivedRequest
) -> AsyncIterator[str]:
    try:
        async for event in stream_events(request, model, behavior):
            yield event
    except ClientGone:
        return
    except ConnectionDropped:
        received.finished = True
        raise
    received.finished = True
    if behavior.stream_failure is None:
        yield "data: [DONE]\n\n"


class TrackedStream(StreamingResponse):
    """Marks the request as cancelled if the client leaves before the end.

    This can't be done in stream(), which is paused and unaware while data is being sent.
    """

    def __init__(self, events: AsyncIterator[str], received: ReceivedRequest) -> None:
        super().__init__(events, media_type="text/event-stream")
        self.received = received

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            self.received.cancelled = not self.received.finished


def create_app() -> FastAPI:
    app = FastAPI(title="Mock provider")
    script = Script()
    received_requests: deque[ReceivedRequest] = deque(maxlen=MAX_REMEMBERED_REQUESTS)

    @app.put("/mock/script", status_code=204)
    async def set_script(new_script: Script) -> None:
        nonlocal script
        script = new_script
        received_requests.clear()

    @app.get("/mock/requests")
    async def get_requests() -> list[ReceivedRequest]:
        return list(received_requests)

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Response:
        raw_body = await request.body()
        received = ReceivedRequest(
            body=raw_body.decode(), authorization=request.headers.get("authorization")
        )
        received_requests.append(received)
        behavior = script.next.pop(0) if script.next else script.default
        body = json.loads(raw_body)
        model = body["model"]

        try:
            await pause(request, behavior.delay_ms)
        except ClientGone:
            received.cancelled = True
            return Response(status_code=499)

        if behavior.error_status is not None:
            received.finished = True
            headers = {}
            if behavior.retry_after_seconds is not None:
                headers["Retry-After"] = str(behavior.retry_after_seconds)
            error = {"code": behavior.error_status, "message": "Mock provider error"}
            return JSONResponse({"error": error}, behavior.error_status, headers)

        if body.get("stream"):
            return TrackedStream(stream(request, model, behavior, received), received)
        received.finished = True
        if behavior.error_in_body is not None:
            error = {"code": behavior.error_in_body, "message": "Mock provider failed late"}
            return JSONResponse({"id": "gen-mock", "error": error})
        return JSONResponse(completion(model, behavior))

    return app


app = create_app()
