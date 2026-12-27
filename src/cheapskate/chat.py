"""POST /v1/chat/completions"""

import json
from dataclasses import dataclass

import httpx
from fastapi import APIRouter, Request, Response

from cheapskate.auth import authenticate
from cheapskate.disconnect import cancel_on_disconnect
from cheapskate.errors import GatewayError
from cheapskate.upstream import ForwardedStream, open_stream, send

router = APIRouter()


@dataclass(frozen=True)
class Gateway:
    """What a request needs. Created once at startup and shared by every request."""

    tenants: dict[str, str]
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
    if wants_stream(body):
        upstream = await cancel_on_disconnect(request, open_stream(gateway.http, body))
        return ForwardedStream(upstream)
    response = await cancel_on_disconnect(request, send(gateway.http, body))
    return Response(response.content, media_type=response.headers.get("content-type"))
