"""POST /v1/chat/completions"""

import asyncio
import json
from dataclasses import dataclass

from fastapi import APIRouter, Request, Response

from cheapskate.auth import authenticate
from cheapskate.config import Settings
from cheapskate.disconnect import cancel_on_disconnect
from cheapskate.errors import GatewayError
from cheapskate.model_calls import CallContext, ModelCaller
from cheapskate.recordings import read_sample
from cheapskate.request_log import RequestLog
from cheapskate.upstream import ForwardedStream

router = APIRouter()


@dataclass(frozen=True)
class Gateway:
    """What a request needs. Created once at startup and shared by every request."""

    settings: Settings
    tenants: dict[str, str]  # key hash -> tenant name
    caller: ModelCaller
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
    settings = gateway.settings
    tenant = authenticate(request.headers.get("authorization"), gateway.tenants)
    body = await request.body()
    chat = read_request(body)
    sample = read_sample(request.headers.get("x-cheapskate-sample"))
    upstream = "replay" if settings.recordings == "replay" else settings.upstream
    record = gateway.request_log.start(tenant, chat.model, upstream)
    deadline = asyncio.get_running_loop().time() + settings.timeouts.total_seconds
    try:
        return await answer(
            gateway.caller, request, chat, body, CallContext(tenant, sample, deadline, record)
        )
    except GatewayError as error:
        record.finish(error.code or error.type)
        raise
    except Exception:
        record.finish("internal_error")
        raise


async def answer(
    caller: ModelCaller, request: Request, chat: ChatRequest, body: bytes, context: CallContext
) -> Response:
    if chat.stream:
        stream, on_finish = await cancel_on_disconnect(
            request, caller.open_stream(chat.model, body, context)
        )
        return ForwardedStream(stream, context.deadline, on_finish)
    response = await cancel_on_disconnect(request, caller.complete(chat.model, body, context))
    context.record.finish("ok")
    return Response(response.content, media_type=response.headers.get("content-type"))
