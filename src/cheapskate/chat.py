"""POST /v1/chat/completions"""

import asyncio
import json
from dataclasses import dataclass

import httpx
from fastapi import APIRouter, Request, Response

from cheapskate.auth import authenticate
from cheapskate.config import Settings
from cheapskate.disconnect import cancel_on_disconnect
from cheapskate.errors import GatewayError
from cheapskate.resilience import call_with_retries
from cheapskate.upstream import ForwardedStream, open_stream, send

router = APIRouter()


@dataclass(frozen=True)
class Gateway:
    """What a request needs. Created once at startup and shared by every request."""

    settings: Settings
    tenants: dict[str, str]  # key hash -> tenant name
    http: httpx.AsyncClient


def wants_stream(body: bytes) -> bool:
    """Check only what the gateway relies on. The provider checks everything else."""
    try:
        request = json.loads(body)
    except ValueError as exc:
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
    return request.get("stream") is True


@router.post("/v1/chat/completions")
async def chat_completions(request: Request) -> Response:
    gateway: Gateway = request.app.state.gateway
    authenticate(request.headers.get("authorization"), gateway.tenants)
    body = await request.body()
    retries = gateway.settings.retries
    deadline = asyncio.get_running_loop().time() + gateway.settings.timeouts.total_seconds
    if wants_stream(body):
        upstream = await cancel_on_disconnect(
            request, call_with_retries(lambda: open_stream(gateway.http, body), retries, deadline)
        )
        return ForwardedStream(upstream, deadline)
    response = await cancel_on_disconnect(
        request, call_with_retries(lambda: send(gateway.http, body), retries, deadline)
    )
    return Response(response.content, media_type=response.headers.get("content-type"))
