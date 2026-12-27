"""Talks to the model provider."""

import asyncio
import json
import math
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import anyio
import httpx
from fastapi.responses import StreamingResponse
from pydantic import SecretStr
from starlette.types import Receive, Scope, Send

from cheapskate.config import Timeouts
from cheapskate.errors import GatewayError
from cheapskate.resilience import total_timeout_error
from cheapskate.usage import StreamUsageReader, Usage, as_dict, is_error

OPENROUTER_URL = "https://openrouter.ai/api/v1"
LIMITS = httpx.Limits(max_connections=1000, max_keepalive_connections=100)
RETRYABLE_STATUSES = {408, 429, 500, 502, 503, 504}
# Extra time for a slow client to read the timeout error before we hang up.
SLOW_CLIENT_GRACE_SECONDS = 1.0


def create_client(
    base_url: str, timeouts: Timeouts, key: SecretStr | None = None
) -> httpx.AsyncClient:
    headers = {"Authorization": f"Bearer {key.get_secret_value()}"} if key else {}
    timeout = httpx.Timeout(
        timeouts.idle_seconds, connect=timeouts.connect_seconds, pool=timeouts.connect_seconds
    )
    # trust_env=False: ignore proxy settings and saved logins from the machine we run on.
    return httpx.AsyncClient(
        base_url=base_url, headers=headers, timeout=timeout, limits=LIMITS, trust_env=False
    )


def build_request(client: httpx.AsyncClient, body: bytes) -> httpx.Request:
    """Send the body exactly as received.

    The client's own headers are not forwarded, because they contain its gateway key.
    """
    return client.build_request(
        "POST",
        "/chat/completions",
        content=body,
        # Compression could hold back small chunks, so ask for none.
        headers={"Content-Type": "application/json", "Accept-Encoding": "identity"},
    )


async def send(client: httpx.AsyncClient, body: bytes) -> httpx.Response:
    """Make one call and read the whole answer. Raise a GatewayError if it fails."""
    with clean_errors():
        response = await client.send(build_request(client, body))
    if response.is_error:
        raise error_from_upstream(response, response.status_code)
    # OpenRouter sends the 200 before the model has answered. If the model then fails, the
    # body holds only an error, so the status alone can't be trusted.
    if b'"error"' in response.content and is_error(response.content):
        error = error_from_upstream(response, status_in_body(response))
        error.may_be_charged = True
        raise error
    return response


@dataclass(frozen=True)
class UpstreamStream:
    """A stream that has started. Whoever holds it must close the response."""

    response: httpx.Response
    first_chunk: bytes
    other_chunks: AsyncIterator[bytes]


async def open_stream(client: httpx.AsyncClient, body: bytes) -> UpstreamStream:
    """Make one call and wait for the first chunk.

    Waiting for it means that a provider which accepts the request and then fails can
    still be retried, because the client hasn't been sent anything yet.
    """
    with clean_errors():
        response = await client.send(build_request(client, body), stream=True)
        try:
            if response.is_error:
                await response.aread()
                raise error_from_upstream(response, response.status_code)
            chunks = response.aiter_bytes()
            first_chunk = await anext(chunks, None)
            if first_chunk is None:
                raise httpx.RemoteProtocolError("The stream was empty.")
            return UpstreamStream(response, first_chunk, chunks)
        except BaseException:
            with anyio.CancelScope(shield=True):
                await response.aclose()
            raise


class ForwardedStream(StreamingResponse):
    """Passes a provider's stream to the client as it arrives.

    Calls `on_finish` exactly once, with how the stream ended and what it used.
    """

    def __init__(
        self, upstream: UpstreamStream, deadline: float, on_finish: Callable[[str, Usage], None]
    ) -> None:
        super().__init__(self.forward(), media_type=upstream.response.headers.get("content-type"))
        self.upstream = upstream
        self.deadline = deadline
        self.on_finish = on_finish
        self.reader = StreamUsageReader()
        self.status = "client_disconnected"  # Unless forward() gets to the end.

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            # Starlette stops this call when the client disconnects. forward() enforces the
            # deadline, but it can't when it is stuck behind a client that stopped reading.
            with anyio.move_on_at(self.deadline + SLOW_CLIENT_GRACE_SECONDS) as time_limit:
                await super().__call__(scope, receive, send)
            if time_limit.cancelled_caught:
                self.status = "client_too_slow"
        finally:
            # If the client stopped reading, forward() is paused and can't clean up itself.
            # Python's garbage collector would usually close the connection for us, but
            # an open connection can cost money, so don't leave it to chance. The shield
            # lets the close finish even though this request is being cancelled.
            with anyio.CancelScope(shield=True):
                await self.upstream.response.aclose()
            # A client may hang up as soon as it sees [DONE]. That's a success.
            status = "ok" if self.reader.finished else self.status
            self.on_finish(status, self.reader.usage)

    async def forward(self) -> AsyncIterator[bytes]:
        self.reader.feed(self.upstream.first_chunk)
        yield self.upstream.first_chunk
        try:
            while True:
                with clean_errors():
                    # The deadline matters even while data arrives: keep-alive comments
                    # could otherwise hold a dead stream open forever.
                    async with asyncio.timeout_at(self.deadline):
                        chunk = await anext(self.upstream.other_chunks, None)
                if chunk is None:
                    break
                self.reader.feed(chunk)
                yield chunk
            self.status = "upstream_stream_error" if self.reader.failed else "ok"
        except TimeoutError:
            error = total_timeout_error()
            self.status = str(error.code)
            yield error_event(error)
        except GatewayError as error:
            self.status = str(error.code)
            yield error_event(error)


def error_event(error: GatewayError) -> bytes:
    """The 200 status has already been sent, so report the failure inside the stream."""
    return f"data: {json.dumps(error.body())}\n\n".encode()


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
            retryable=True,
            may_be_charged=True,
        ) from exc
    except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout) as exc:
        # The provider never received the request.
        raise GatewayError(
            502,
            "Could not reach the model provider.",
            type="upstream_error",
            code="upstream_unavailable",
            retryable=True,
        ) from exc
    except httpx.TransportError as exc:
        raise GatewayError(
            502,
            "The connection to the model provider was lost.",
            type="upstream_error",
            code="upstream_connection_lost",
            retryable=True,
            may_be_charged=True,
        ) from exc


def error_from_upstream(response: httpx.Response, status: int) -> GatewayError:
    """Convert a provider error into OpenAI's format."""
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
    return GatewayError(
        status,
        upstream_message(response, status),
        type=error_type,
        code=str(status),
        retryable=status in RETRYABLE_STATUSES,
        retry_after=retry_after_seconds(response),
    )


def status_in_body(response: httpx.Response) -> int:
    code = as_dict(as_dict(response.json()).get("error")).get("code")
    return code if isinstance(code, int) and 400 <= code <= 599 else 502


def upstream_message(response: httpx.Response, status: int) -> str:
    try:
        return str(response.json()["error"]["message"])
    except (json.JSONDecodeError, UnicodeDecodeError, KeyError, TypeError):
        return f"The model provider returned an error ({status})."


def retry_after_seconds(response: httpx.Response) -> float | None:
    """Read Retry-After if it is a number of seconds. The rarer date form is ignored."""
    try:
        seconds = float(response.headers["retry-after"])
    except (KeyError, ValueError):
        return None
    return seconds if math.isfinite(seconds) and seconds >= 0 else None
