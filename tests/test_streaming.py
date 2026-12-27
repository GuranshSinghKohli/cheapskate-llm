"""Streaming through the gateway, and cancelling when the client leaves."""

import asyncio
import re
import socket
import time
from collections.abc import AsyncIterator

import httpx
import openai
import pytest
from starlette.types import Message

from cheapskate.upstream import ForwardedStream, open_stream
from tests.conftest import GatewayServer, MockProvider, wait_until

BODY = b'{"model": "test/model", "messages": []}'
STREAM_BODY = b'{"model": "test/model", "messages": [], "stream": true}'


def without_timestamps(text: str) -> str:
    return re.sub(r'"created": \d+', '"created": 0', text)


def test_sdk_streams_unchanged(gateway: GatewayServer, mock_provider: MockProvider) -> None:
    client = openai.OpenAI(base_url=gateway.base_url, api_key=gateway.key)

    chunks = list(
        client.chat.completions.create(
            model="test/model", messages=[{"role": "user", "content": "Hi"}], stream=True
        )
    )

    text = "".join(chunk.choices[0].delta.content or "" for chunk in chunks)
    assert text == "Hello from the mock."
    assert chunks[-1].usage is not None
    assert chunks[-1].usage.total_tokens == 15


def test_async_sdk_streams(gateway: GatewayServer, mock_provider: MockProvider) -> None:
    async def ask() -> str:
        async with openai.AsyncOpenAI(base_url=gateway.base_url, api_key=gateway.key) as client:
            stream = await client.chat.completions.create(
                model="test/model", messages=[{"role": "user", "content": "Hi"}], stream=True
            )
            return "".join([chunk.choices[0].delta.content or "" async for chunk in stream])

    assert asyncio.run(ask()) == "Hello from the mock."


def test_stream_is_the_same_as_calling_the_provider_directly(
    gateway: GatewayServer, mock_provider: MockProvider
) -> None:
    mock_provider.script(default={"keepalive_comments": 2})

    direct = httpx.post(f"{mock_provider.base_url}/chat/completions", content=STREAM_BODY)
    through_gateway = gateway.post(STREAM_BODY)

    assert without_timestamps(through_gateway.text) == without_timestamps(direct.text)
    assert through_gateway.headers["content-type"] == direct.headers["content-type"]


def test_chunks_are_not_held_back(gateway: GatewayServer, mock_provider: MockProvider) -> None:
    mock_provider.script({"chunks": ["a", "b", "c"], "chunk_delay_ms": 200})

    started = time.monotonic()
    arrivals = [
        time.monotonic() - started
        for _ in gateway.sdk().chat.completions.create(
            model="test/model", messages=[{"role": "user", "content": "Hi"}], stream=True
        )
    ]

    # The mock sends chunks at about 0, 200 and 400 ms.
    assert arrivals[0] < 0.15
    assert arrivals[1] < 0.35
    assert arrivals[2] >= 0.35


def test_leaving_mid_stream_cancels_the_provider(
    gateway: GatewayServer, mock_provider: MockProvider
) -> None:
    # The next chunk is 10 s away, so the gateway must notice without one arriving.
    mock_provider.script({"chunk_delay_ms": 10_000})

    stream = gateway.sdk().chat.completions.create(
        model="test/model", messages=[{"role": "user", "content": "Hi"}], stream=True
    )
    next(iter(stream))
    stream.close()

    wait_until(lambda: mock_provider.requests()[0]["cancelled"], timeout=2)


@pytest.mark.parametrize("body", [BODY, STREAM_BODY], ids=["normal", "stream"])
def test_leaving_before_the_answer_starts_cancels_the_provider(
    gateway: GatewayServer, mock_provider: MockProvider, body: bytes
) -> None:
    mock_provider.script({"delay_ms": 10_000})

    with pytest.raises(httpx.ReadTimeout):
        httpx.post(
            f"{gateway.base_url}/chat/completions",
            content=body,
            headers={"Authorization": f"Bearer {gateway.key}"},
            timeout=0.3,
        )

    wait_until(lambda: mock_provider.requests()[0]["cancelled"], timeout=2)


def test_leaving_after_not_reading_cancels_the_provider(
    gateway: GatewayServer, mock_provider: MockProvider
) -> None:
    # 20 MB is more than the network buffers hold, so the gateway gets stuck sending.
    mock_provider.script({"chunks": ["x" * 500_000] * 40})
    url = httpx.URL(gateway.url)
    head = (
        "POST /v1/chat/completions HTTP/1.1\r\nHost: test\r\n"
        f"Authorization: Bearer {gateway.key}\r\nContent-Length: {len(STREAM_BODY)}\r\n\r\n"
    )

    with socket.create_connection((url.host, url.port or 80)) as sock:
        sock.sendall(head.encode() + STREAM_BODY)
        assert sock.recv(12) == b"HTTP/1.1 200"
        time.sleep(0.5)
        assert not mock_provider.requests()[0]["cancelled"]

    wait_until(lambda: mock_provider.requests()[0]["cancelled"], timeout=2)


def test_provider_connection_is_closed_without_relying_on_garbage_collection() -> None:
    async def endless_chunks() -> AsyncIterator[bytes]:
        while True:
            yield b"data: {}\n\n"

    async def leave_while_the_gateway_is_stuck_sending() -> bool:
        stuck = asyncio.Event()

        async def send(message: Message) -> None:
            if message["type"] == "http.response.body":
                stuck.set()
                await asyncio.Event().wait()  # Never finishes.

        async def receive() -> Message:
            await stuck.wait()
            return {"type": "http.disconnect"}

        transport = httpx.MockTransport(lambda _: httpx.Response(200, content=endless_chunks()))
        async with httpx.AsyncClient(base_url="http://mock/v1", transport=transport) as client:
            upstream = await open_stream(client, STREAM_BODY)
            # Keeping this variable stops the garbage collector from cleaning up for us.
            response = ForwardedStream(
                upstream, asyncio.get_running_loop().time() + 60, on_finish=lambda *_: None
            )
            await response({"type": "http"}, receive, send)
            return upstream.response.is_closed

    assert asyncio.run(leave_while_the_gateway_is_stuck_sending())


def test_gateway_still_works_after_clients_leave(
    gateway: GatewayServer, mock_provider: MockProvider
) -> None:
    mock_provider.script(*[{"chunk_delay_ms": 10_000}] * 20)
    for _ in range(20):
        stream = gateway.sdk().chat.completions.create(
            model="test/model", messages=[{"role": "user", "content": "Hi"}], stream=True
        )
        next(iter(stream))
        stream.close()

    wait_until(lambda: all(request["cancelled"] for request in mock_provider.requests()))
    assert gateway.post(BODY).status_code == 200


def test_failure_before_the_stream_starts_has_a_real_status(
    gateway: GatewayServer, mock_provider: MockProvider
) -> None:
    mock_provider.script(default={"error_status": 503})

    response = gateway.post(STREAM_BODY)

    assert response.status_code == 503
    assert response.json()["error"]["type"] == "upstream_error"


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        ("error_event", "Mock provider failed mid-stream"),
        ("drop", "The connection to the model provider was lost."),
    ],
)
def test_sdk_raises_when_a_stream_breaks(
    gateway: GatewayServer, mock_provider: MockProvider, failure: str, message: str
) -> None:
    mock_provider.script({"stream_failure": failure, "fail_after_chunks": 2})
    stream = gateway.sdk().chat.completions.create(
        model="test/model", messages=[{"role": "user", "content": "Hi"}], stream=True
    )

    received = []
    with pytest.raises(openai.APIError, match=message):
        for chunk in stream:
            received.append(chunk.choices[0].delta.content)

    assert received == ["Hello", " from"]
