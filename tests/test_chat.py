"""Normal (non-streaming) requests through the gateway."""

import asyncio
import json
import socket

import httpx
import openai
import pytest

from cheapskate.errors import GatewayError
from cheapskate.upstream import send
from tests.conftest import GatewayServer, MockProvider, run_gateway

BODY = b'{"model": "test/model", "messages": [{"role": "user", "content": "Hi"}]}'


def test_sdk_works_with_only_url_and_key_changed(
    gateway: GatewayServer, mock_provider: MockProvider
) -> None:
    client = openai.OpenAI(base_url=gateway.base_url, api_key=gateway.key)

    response = client.chat.completions.create(
        model="test/model", messages=[{"role": "user", "content": "Hi"}]
    )

    assert response.choices[0].message.content == "Hello from the mock."
    assert response.usage is not None
    assert response.usage.total_tokens == 15


def test_async_sdk_works(gateway: GatewayServer, mock_provider: MockProvider) -> None:
    async def ask() -> str | None:
        async with openai.AsyncOpenAI(base_url=gateway.base_url, api_key=gateway.key) as client:
            response = await client.chat.completions.create(
                model="test/model", messages=[{"role": "user", "content": "Hi"}]
            )
            return response.choices[0].message.content

    assert asyncio.run(ask()) == "Hello from the mock."


def test_sdk_extra_fields_reach_the_provider(
    gateway: GatewayServer, mock_provider: MockProvider
) -> None:
    gateway.sdk().chat.completions.create(
        model="test/model",
        messages=[{"role": "user", "content": "Hi"}],
        extra_body={"provider": {"order": ["a", "b"]}, "made_up_field": 1},
    )

    [received] = mock_provider.requests()
    sent = json.loads(received["body"])
    assert sent["provider"] == {"order": ["a", "b"]}
    assert sent["made_up_field"] == 1


def test_body_is_forwarded_byte_for_byte(
    gateway: GatewayServer, mock_provider: MockProvider
) -> None:
    # Odd spacing, 1.50 and the escaped é would all change if we parsed and rebuilt the JSON.
    body = b'{"model":"test/model",   "messages":[], "x":1.50, "y":"\\u00e9"}'

    assert gateway.post(body).status_code == 200

    [received] = mock_provider.requests()
    assert received["body"] == body.decode()


def test_response_is_the_same_as_calling_the_provider_directly(
    gateway: GatewayServer, mock_provider: MockProvider
) -> None:
    direct = httpx.post(f"{mock_provider.base_url}/chat/completions", content=BODY)
    through_gateway = gateway.post(BODY)

    expected, actual = direct.json(), through_gateway.json()
    # The mock stamps each response with the current second.
    expected.pop("created")
    actual.pop("created")
    assert actual == expected
    assert through_gateway.headers["content-type"] == direct.headers["content-type"]


def test_gateway_key_is_not_sent_to_the_provider(
    gateway: GatewayServer, mock_provider: MockProvider
) -> None:
    gateway.post(BODY)

    [received] = mock_provider.requests()
    assert received["authorization"] is None


def test_wrong_key_never_reaches_the_provider(
    gateway: GatewayServer, mock_provider: MockProvider
) -> None:
    response = gateway.post(BODY, key="wrong-key")

    assert response.status_code == 401
    assert mock_provider.requests() == []


@pytest.mark.parametrize(
    ("body", "param"),
    [
        (b"not json", None),
        (b"\xff\xfe", None),
        (b"[]", None),
        (b"{}", "model"),
        (b'{"model": 5}', "model"),
        (b'{"model": ""}', "model"),
    ],
    ids=["not json", "not text", "not an object", "no model", "model not text", "empty model"],
)
def test_bad_request_never_reaches_the_provider(
    gateway: GatewayServer, mock_provider: MockProvider, body: bytes, param: str | None
) -> None:
    response = gateway.post(body)

    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"
    assert response.json()["error"]["param"] == param
    assert mock_provider.requests() == []


@pytest.mark.parametrize(
    ("upstream_status", "status", "error_type"),
    [
        (400, 400, "invalid_request_error"),
        (404, 404, "invalid_request_error"),
        (429, 429, "rate_limit_error"),
        (500, 500, "upstream_error"),
        (503, 503, "upstream_error"),
        # Problems with the gateway's own account must not look like the client's fault.
        (401, 502, "upstream_error"),
        (402, 502, "upstream_error"),
    ],
)
def test_provider_errors_use_openai_format(
    gateway: GatewayServer,
    mock_provider: MockProvider,
    upstream_status: int,
    status: int,
    error_type: str,
) -> None:
    mock_provider.script(default={"error_status": upstream_status})

    response = gateway.post(BODY)

    assert response.status_code == status
    assert response.json()["error"]["type"] == error_type
    assert isinstance(response.json()["error"]["code"], str)


def test_provider_that_is_down_gives_a_clean_error() -> None:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    # The port is closed now, so connections to it are refused.
    with run_gateway(f"http://127.0.0.1:{port}/v1") as gateway:
        response = gateway.post(BODY)

    assert response.status_code == 502
    assert response.json()["error"]["code"] == "upstream_unavailable"


@pytest.mark.parametrize(
    ("failure", "status", "code"),
    [
        (httpx.ConnectTimeout("never connected"), 502, "upstream_unavailable"),
        (httpx.ReadTimeout("connected, then silence"), 504, "upstream_timeout"),
    ],
    ids=["never connected", "no answer"],
)
def test_never_connecting_is_different_from_never_answering(
    failure: httpx.TransportError, status: int, code: str
) -> None:
    def fail(request: httpx.Request) -> httpx.Response:
        raise failure

    async def call() -> None:
        transport = httpx.MockTransport(fail)
        async with httpx.AsyncClient(base_url="http://mock/v1", transport=transport) as client:
            await send(client, BODY)

    with pytest.raises(GatewayError) as caught:
        asyncio.run(call())

    assert (caught.value.status, caught.value.code) == (status, code)
