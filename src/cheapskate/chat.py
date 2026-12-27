"""POST /v1/chat/completions"""

import asyncio
import json
from dataclasses import dataclass
from functools import partial

import httpx
from fastapi import APIRouter, Request, Response

from cheapskate.auth import authenticate
from cheapskate.config import Settings
from cheapskate.disconnect import cancel_on_disconnect
from cheapskate.errors import GatewayError
from cheapskate.pricing import PriceList, cost_of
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
    record = gateway.request_log.start(tenant, chat.model, gateway.settings.upstream)
    try:
        return await answer(gateway, request, chat, body, record)
    except GatewayError as error:
        record.finish(error.code or error.type)
        raise
    except Exception:
        record.finish("internal_error")
        raise


async def answer(
    gateway: Gateway, request: Request, chat: ChatRequest, body: bytes, record: PendingRecord
) -> Response:
    deadline = asyncio.get_running_loop().time() + gateway.settings.timeouts.total_seconds
    if chat.stream:
        start_stream = partial(open_stream, gateway.http)
        upstream, charge = await cancel_on_disconnect(
            request, gateway.caller.call(start_stream, chat.model, body, deadline)
        )
        return ForwardedStream(upstream, deadline, partial(finish, gateway, record, charge))
    response, charge = await cancel_on_disconnect(
        request, gateway.caller.call(partial(send, gateway.http), chat.model, body, deadline)
    )
    finish(gateway, record, charge, "ok", read_usage(response.content))
    return Response(response.content, media_type=response.headers.get("content-type"))


def finish(
    gateway: Gateway, record: PendingRecord, charge: Charge, status: str, usage: Usage
) -> None:
    """Count what an answer cost towards the cap, and log it."""
    # Without a model name there is nothing to price.
    cost = cost_of(usage, gateway.prices) if usage.model else None
    charge.settle(cost)
    record.finish(status, usage, cost)
