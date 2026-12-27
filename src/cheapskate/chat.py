"""POST /v1/chat/completions"""

import json
from dataclasses import dataclass

import httpx
from fastapi import APIRouter, Request, Response

from cheapskate.auth import authenticate
from cheapskate.errors import GatewayError
from cheapskate.upstream import send

router = APIRouter()


@dataclass(frozen=True)
class Gateway:
    """What a request needs. Created once at startup and shared by every request."""

    tenants: dict[str, str]
    http: httpx.AsyncClient


def check_body(body: bytes) -> None:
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


@router.post("/v1/chat/completions")
async def chat_completions(request: Request) -> Response:
    gateway: Gateway = request.app.state.gateway
    authenticate(request.headers.get("authorization"), gateway.tenants)
    body = await request.body()
    check_body(body)
    response = await send(gateway.http, body)
    return Response(response.content, media_type=response.headers.get("content-type"))
