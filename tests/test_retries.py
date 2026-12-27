"""Timeouts and retries."""

import socket
import time
from collections.abc import Iterator

import httpx
import openai
import pytest

from cheapskate.config import Retries, Timeouts
from cheapskate.resilience import backoff_seconds
from tests.conftest import GatewayServer, MockProvider, run_gateway, wait_until

BODY = b'{"model": "test/model", "messages": []}'
STREAM_BODY = b'{"model": "test/model", "messages": [], "stream": true}'
both_kinds = pytest.mark.parametrize("body", [BODY, STREAM_BODY], ids=["normal", "stream"])


@pytest.fixture(scope="module")
def impatient_gateway(mock_server_url: str) -> Iterator[GatewayServer]:
    """Gives up after 0.3 s of silence, or 1.5 s in total."""
    timeouts = Timeouts(idle_seconds=0.3, total_seconds=1.5)
    with run_gateway(f"{mock_server_url}/v1", timeouts=timeouts) as server:
        yield server


@pytest.fixture(scope="module")
def patient_gateway(mock_server_url: str) -> Iterator[GatewayServer]:
    """Willing to wait up to 2 s between retries."""
    retries = Retries(base_delay_seconds=0.01, max_delay_seconds=2)
    with run_gateway(f"{mock_server_url}/v1", retries=retries) as server:
        yield server


@both_kinds
@pytest.mark.parametrize("status", [429, 500, 502, 503, 504])
def test_recovers_from_a_temporary_failure(
    gateway: GatewayServer, mock_provider: MockProvider, status: int, body: bytes
) -> None:
    mock_provider.script({"error_status": status}, {"error_status": status})

    response = gateway.post(body)

    assert response.status_code == 200
    assert "Hello" in response.text
    assert len(mock_provider.requests()) == 3


@both_kinds
def test_gives_up_after_two_retries(
    gateway: GatewayServer, mock_provider: MockProvider, body: bytes
) -> None:
    mock_provider.script(default={"error_status": 503})

    assert gateway.post(body).status_code == 503
    assert len(mock_provider.requests()) == 3


@pytest.mark.parametrize("status", [400, 401, 402, 403, 404])
def test_does_not_retry_what_cannot_succeed(
    gateway: GatewayServer, mock_provider: MockProvider, status: int
) -> None:
    mock_provider.script(default={"error_status": status})

    gateway.post(BODY)

    assert len(mock_provider.requests()) == 1


def test_sdk_does_not_multiply_our_retries(
    gateway: GatewayServer, mock_provider: MockProvider
) -> None:
    mock_provider.script(default={"error_status": 503})
    client = openai.OpenAI(base_url=gateway.base_url, api_key=gateway.key)
    assert client.max_retries == 2

    with pytest.raises(openai.InternalServerError):
        client.chat.completions.create(model="m", messages=[{"role": "user", "content": "Hi"}])

    assert len(mock_provider.requests()) == 3


def test_retries_a_stream_that_dies_before_its_first_byte(
    gateway: GatewayServer, mock_provider: MockProvider
) -> None:
    # The mock sends a 200 status and then drops the connection.
    mock_provider.script({"stream_failure": "drop", "fail_after_chunks": 0})

    response = gateway.post(STREAM_BODY)

    assert response.text.endswith("data: [DONE]\n\n")
    assert len(mock_provider.requests()) == 2


@pytest.mark.parametrize(
    "behavior",
    [{"fail_after_chunks": 1}, {"fail_after_chunks": 0, "keepalive_comments": 1}],
    ids=["after a chunk", "after a keep-alive comment"],
)
def test_never_retries_after_the_first_byte(
    gateway: GatewayServer, mock_provider: MockProvider, behavior: dict[str, int]
) -> None:
    mock_provider.script({"stream_failure": "drop", **behavior})

    response = gateway.post(STREAM_BODY)

    assert "upstream_connection_lost" in response.text
    assert len(mock_provider.requests()) == 1


@both_kinds
def test_retries_after_a_timeout(
    impatient_gateway: GatewayServer, mock_provider: MockProvider, body: bytes
) -> None:
    mock_provider.script({"delay_ms": 10_000})

    assert impatient_gateway.post(body).status_code == 200
    assert len(mock_provider.requests()) == 2


@both_kinds
def test_provider_that_never_answers_gives_a_timeout_error(
    impatient_gateway: GatewayServer, mock_provider: MockProvider, body: bytes
) -> None:
    mock_provider.script(default={"delay_ms": 10_000})

    started = time.monotonic()
    response = impatient_gateway.post(body)

    assert response.status_code == 504
    assert response.json()["error"]["code"] == "upstream_timeout"
    assert time.monotonic() - started < 1.5
    wait_until(lambda: [r["cancelled"] for r in mock_provider.requests()] == [True] * 3)


def test_stream_that_goes_silent_ends_with_an_error(
    impatient_gateway: GatewayServer, mock_provider: MockProvider
) -> None:
    mock_provider.script({"stream_failure": "stall"})

    response = impatient_gateway.post(STREAM_BODY)

    assert "Hello" in response.text
    assert "upstream_timeout" in response.text
    assert len(mock_provider.requests()) == 1


def test_keepalive_comments_cannot_hold_a_stream_open_forever(
    impatient_gateway: GatewayServer, mock_provider: MockProvider
) -> None:
    # A comment every 100 ms means the idle timeout never triggers.
    mock_provider.script({"keepalive_comments": 1000, "chunk_delay_ms": 100})

    started = time.monotonic()
    response = impatient_gateway.post(STREAM_BODY)

    assert "request_timeout" in response.text
    assert 1.4 < time.monotonic() - started < 2.5
    wait_until(lambda: mock_provider.requests()[0]["cancelled"])


def test_total_time_limits_retries(mock_server_url: str, mock_provider: MockProvider) -> None:
    mock_provider.script(default={"delay_ms": 10_000})
    timeouts = Timeouts(idle_seconds=0.4, total_seconds=0.6)

    with run_gateway(f"{mock_server_url}/v1", timeouts=timeouts) as gateway:
        response = gateway.post(BODY)

    assert response.status_code == 504
    assert response.json()["error"]["code"] == "request_timeout"
    assert len(mock_provider.requests()) == 2


def test_client_that_stops_reading_is_cut_off(
    impatient_gateway: GatewayServer, mock_provider: MockProvider
) -> None:
    mock_provider.script({"chunks": ["x" * 500_000] * 40})
    url = httpx.URL(impatient_gateway.url)
    head = (
        "POST /v1/chat/completions HTTP/1.1\r\nHost: test\r\n"
        f"Authorization: Bearer {impatient_gateway.key}\r\n"
        f"Content-Length: {len(STREAM_BODY)}\r\n\r\n"
    )

    with socket.create_connection((url.host, url.port or 80)) as sock:
        sock.sendall(head.encode() + STREAM_BODY)
        # We stay connected but never read. The gateway must still let go of the provider.
        wait_until(lambda: bool(mock_provider.requests()))
        wait_until(lambda: mock_provider.requests()[0]["cancelled"], timeout=4)


def test_waits_as_long_as_the_provider_asks(
    patient_gateway: GatewayServer, mock_provider: MockProvider
) -> None:
    mock_provider.script({"error_status": 429, "retry_after_seconds": 1})

    started = time.monotonic()
    response = patient_gateway.post(BODY)

    assert response.status_code == 200
    assert time.monotonic() - started >= 1


def test_a_long_wait_is_left_to_the_client(
    patient_gateway: GatewayServer, mock_provider: MockProvider
) -> None:
    mock_provider.script(default={"error_status": 429, "retry_after_seconds": 60})

    response = patient_gateway.post(BODY)

    assert response.status_code == 429
    assert response.headers["retry-after"] == "60"
    assert "x-should-retry" not in response.headers
    assert len(mock_provider.requests()) == 1


def test_no_retry_if_the_client_leaves_while_we_wait(
    patient_gateway: GatewayServer, mock_provider: MockProvider
) -> None:
    mock_provider.script({"error_status": 429, "retry_after_seconds": 1})

    with pytest.raises(httpx.ReadTimeout):
        httpx.post(
            f"{patient_gateway.base_url}/chat/completions",
            content=BODY,
            headers={"Authorization": f"Bearer {patient_gateway.key}"},
            timeout=0.3,
        )

    time.sleep(1.2)
    assert len(mock_provider.requests()) == 1


def test_backoff_grows_is_random_and_has_a_limit() -> None:
    retries = Retries(base_delay_seconds=1, max_delay_seconds=3)

    for retry_number, limit in [(0, 1), (1, 2), (2, 3), (3, 3)]:
        delays = [backoff_seconds(retry_number, retries) for _ in range(500)]
        assert all(0 <= delay <= limit for delay in delays)
        assert max(delays) > limit * 0.8
        assert min(delays) < limit * 0.2
