"""POST /v1/chat/completions"""

import asyncio
import json
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from functools import partial
from pathlib import Path

import httpx
from fastapi import APIRouter, Request, Response

from cheapskate.auth import authenticate
from cheapskate.config import Settings
from cheapskate.disconnect import cancel_on_disconnect
from cheapskate.errors import GatewayError
from cheapskate.pricing import PriceList, cost_of
from cheapskate.recordings import (
    Recording,
    load_recording,
    read_sample,
    record_stream,
    recording_path,
    save_recording,
)
from cheapskate.request_log import PendingRecord, RequestLog
from cheapskate.resilience import ResilientCaller
from cheapskate.spending import Charge
from cheapskate.upstream import ForwardedStream, open_stream, send
from cheapskate.usage import Usage, read_usage

router = APIRouter()


@dataclass(frozen=True)
class Gateway:
    """What a request needs. Created once at startup and shared by every request."""

    settings: Settings
    prices: PriceList
    tenants: dict[str, str]  # key hash -> tenant name
    http: httpx.AsyncClient
    caller: ResilientCaller
    request_log: RequestLog
    recordings_folder: Path


@dataclass(frozen=True)
class ChatRequest:
    """The only parts of a request that the gateway looks at."""

    model: str
    stream: bool


def read_request(body: bytes) -> ChatRequest:
    """Check only what the gateway relies on. The provider checks everything else."""
    try:
        request = json.loads(body)
    except (ValueError, RecursionError) as exc:
        raise GatewayError(
            400, "The request body is not valid JSON.", type="invalid_request_error"
        ) from exc
    if not isinstance(request, dict):
        raise GatewayError(
            400, "The request body must be a JSON object.", type="invalid_request_error"
        )
    model = request.get("model")
    if not isinstance(model, str) or not model:
        raise GatewayError(
            400, "'model' must be a non-empty string.", type="invalid_request_error", param="model"
        )
    return ChatRequest(model=model, stream=request.get("stream") is True)


@router.post("/v1/chat/completions")
async def chat_completions(request: Request) -> Response:
    gateway: Gateway = request.app.state.gateway
    tenant = authenticate(request.headers.get("authorization"), gateway.tenants)
    body = await request.body()
    chat = read_request(body)
    sample = read_sample(request.headers.get("x-cheapskate-sample"))
    mode = gateway.settings.recordings
    record = gateway.request_log.start(
        tenant, chat.model, "replay" if mode == "replay" else gateway.settings.upstream
    )
    try:
        if mode is None:
            return await answer(gateway, request, chat, body, record)
        path = recording_path(gateway.recordings_folder, tenant, body, sample)
        recording = load_recording(path)
        if recording is not None:
            return replay(gateway, recording, chat, record)
        if mode == "replay":
            raise GatewayError(
                404,
                f"There is no recording of this request (sample {sample}), and the gateway "
                "never calls the provider in replay mode.",
                type="invalid_request_error",
                code="recording_not_found",
            )
        return await answer(gateway, request, chat, body, record, save_to=path)
    except GatewayError as error:
        record.finish(error.code or error.type)
        raise
    except Exception:
        record.finish("internal_error")
        raise


def replay(
    gateway: Gateway, recording: Recording, chat: ChatRequest, record: PendingRecord
) -> Response:
    """Send a saved answer. A recorded stream arrives all at once, without its delays."""
    usage = recording.usage(chat.stream)
    record.upstream = "replay"
    # Log what the answer cost originally. "replay" shows that nothing was spent this time.
    record.finish("ok", usage, price(gateway, usage))
    return Response(recording.body, media_type=recording.content_type)


async def answer(
    gateway: Gateway,
    request: Request,
    chat: ChatRequest,
    body: bytes,
    record: PendingRecord,
    save_to: Path | None = None,
) -> Response:
    """Call the provider."""
    deadline = asyncio.get_running_loop().time() + gateway.settings.timeouts.total_seconds
    if chat.stream:
        start_stream = partial(open_stream, gateway.http)
        upstream, charge = await cancel_on_disconnect(
            request, gateway.caller.call(start_stream, chat.model, body, deadline)
        )
        on_finish: Callable[[str, Usage], None] = partial(finish, gateway, record, charge)
        if save_to is not None:
            upstream, on_finish = record_stream(upstream, save_to, on_finish)
        return ForwardedStream(upstream, deadline, on_finish)
    response, charge = await cancel_on_disconnect(
        request, gateway.caller.call(partial(send, gateway.http), chat.model, body, deadline)
    )
    finish(gateway, record, charge, "ok", read_usage(response.content))
    content_type = response.headers.get("content-type", "")
    if save_to is not None:
        save_recording(save_to, content_type, response.content)
    return Response(response.content, media_type=content_type)


def finish(
    gateway: Gateway, record: PendingRecord, charge: Charge, status: str, usage: Usage
) -> None:
    """Count what an answer cost towards the cap, and log it."""
    cost = price(gateway, usage)
    charge.settle(cost)
    record.finish(status, usage, cost)


def price(gateway: Gateway, usage: Usage) -> Decimal | None:
    # Without a model name there is nothing to price.
    return cost_of(usage, gateway.prices) if usage.model else None
