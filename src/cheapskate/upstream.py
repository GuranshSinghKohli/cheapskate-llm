"""Talks to the model provider."""

import json
from collections.abc import AsyncIterator, Iterator
from contextlib import contextmanager

import anyio
import httpx
from fastapi.responses import StreamingResponse
from starlette.types import Receive, Scope, Send

from cheapskate.errors import GatewayError

TIMEOUT = httpx.Timeout(60.0, connect=5.0)
LIMITS = httpx.Limits(max_connections=1000, max_keepalive_connections=100)


def create_client(base_url: str) -> httpx.AsyncClient:
    # trust_env=False: ignore proxy settings and saved logins from the machine we run on.
    return httpx.AsyncClient(base_url=base_url, timeout=TIMEOUT, limits=LIMITS, trust_env=False)


async def send(client: httpx.AsyncClient, body: bytes) -> httpx.Response:
    """Send the request and read the whole answer. Raise a GatewayError if it fails."""
    response = await open_stream(client, body)
    try:
        with clean_errors():
            await response.aread()
    finally:
        await response.aclose()
    return response


async def open_stream(client: httpx.AsyncClient, body: bytes) -> httpx.Response:
    """Send the request body exactly as received, and return before reading the answer.

    The caller must close the response. The client's own headers are not forwarded,
    because they contain its gateway key.
    """
    request = client.build_request(
        "POST",
        "/chat/completions",
        content=body,
        # Compression could hold back small chunks, so ask for none.
        headers={"Content-Type": "application/json", "Accept-Encoding": "identity"},
    )
    with clean_errors():
        response = await client.send(request, stream=True)
        if response.is_error:
            try:
                await response.aread()
            finally:
                await response.aclose()
            raise error_from_upstream(response)
    return response


class ForwardedStream(StreamingResponse):
    """Passes a provider's stream to the client as it arrives."""

    def __init__(self, upstream: httpx.Response) -> None:
        super().__init__(forward(upstream), media_type=upstream.headers.get("content-type"))
        self.upstream = upstream

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            # Starlette stops this call when the client disconnects.
            await super().__call__(scope, receive, send)
        finally:
            # If the client stopped reading, forward() is paused and can't clean up itself.
            # Python's garbage collector would usually close the connection for us, but
            # an open connection can cost money, so don't leave it to chance. The shield
            # lets the close finish even though this request is being cancelled.
            with anyio.CancelScope(shield=True):
                await self.upstream.aclose()


async def forward(upstream: httpx.Response) -> AsyncIterator[bytes]:
    try:
        with clean_errors():
            async for chunk in upstream.aiter_bytes():
                yield chunk
    except GatewayError as error:
        # The 200 status has already been sent, so report the failure inside the stream.
        yield f"data: {json.dumps(error.body())}\n\n".encode()


@contextmanager
def clean_errors() -> Iterator[None]:
    """Convert network failures into errors a client can understand."""
    try:
        yield
    except (httpx.ReadTimeout, httpx.WriteTimeout) as exc:
        raise GatewayError(
            504,
            "The model provider took too long to respond.",
            type="upstream_error",
            code="upstream_timeout",
        ) from exc
    except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout) as exc:
        # The provider never received the request.
        raise GatewayError(
            502,
            "Could not reach the model provider.",
            type="upstream_error",
            code="upstream_unavailable",
        ) from exc
    except httpx.TransportError as exc:
        raise GatewayError(
            502,
            "The connection to the model provider was lost.",
            type="upstream_error",
            code="upstream_connection_lost",
        ) from exc


def error_from_upstream(response: httpx.Response) -> GatewayError:
    """Convert a provider error into OpenAI's format."""
    status = response.status_code
    if status in (401, 402):
        # The gateway's own key or credit is the problem. Passing on a 401 would make
        # the client think its gateway key is wrong.
        return GatewayError(
            502,
            "The model provider rejected the gateway's account.",
            type="upstream_error",
            code="upstream_account_error",
        )
    if status == 429:
        error_type = "rate_limit_error"
    elif status < 500:
        error_type = "invalid_request_error"
    else:
        error_type = "upstream_error"
    return GatewayError(status, upstream_message(response), type=error_type, code=str(status))


def upstream_message(response: httpx.Response) -> str:
    try:
        return str(response.json()["error"]["message"])
    except (json.JSONDecodeError, UnicodeDecodeError, KeyError, TypeError):
        return f"The model provider returned an error ({response.status_code})."
