import json
from collections.abc import Iterator
from typing import Any

import pytest

from cheapskate.config import CircuitBreakerSettings
from tests.conftest import GatewayServer, MockProvider, run_gateway

BODY = b'{"model": "main/model", "messages": [], "temperature": 0.5, "made_up": [1]}'
STREAM_BODY = b'{"model": "main/model", "messages": [], "stream": true}'
DOWN: dict[str, Any] = {"error_status": 503}


@pytest.fixture
def fallback_gateway(mock_server_url: str) -> Iterator[GatewayServer]:
    """A new gateway for each test, so that every circuit starts closed."""
    with run_gateway(
        f"{mock_server_url}/v1",
        circuit_breaker=CircuitBreakerSettings(failure_threshold=3, open_seconds=60),
        fallback_model="backup/model",
    ) as server:
        yield server


def models_called(mock: MockProvider) -> list[str]:
    return [json.loads(request["body"])["model"] for request in mock.requests()]


@pytest.mark.parametrize("body", [BODY, STREAM_BODY], ids=["normal", "stream"])
def test_fallback_answers_when_the_main_model_is_down(
    fallback_gateway: GatewayServer, mock_provider: MockProvider, body: bytes
) -> None:
    mock_provider.script(DOWN, DOWN, DOWN)

    response = fallback_gateway.post(body)

    assert response.status_code == 200
    assert "backup/model" in response.text  # The client can see which model answered.
    assert models_called(mock_provider) == ["main/model"] * 3 + ["backup/model"]


def test_fallback_request_changes_only_the_model(
    fallback_gateway: GatewayServer, mock_provider: MockProvider
) -> None:
    mock_provider.script(DOWN, DOWN, DOWN)

    fallback_gateway.post(BODY)

    sent = json.loads(mock_provider.requests()[-1]["body"])
    assert sent == {**json.loads(BODY), "model": "backup/model"}


def test_open_circuit_goes_straight_to_the_fallback(
    fallback_gateway: GatewayServer, mock_provider: MockProvider
) -> None:
    mock_provider.script(DOWN, DOWN, DOWN)
    fallback_gateway.post(BODY)
    mock_provider.script()

    assert fallback_gateway.post(BODY).status_code == 200
    assert models_called(mock_provider) == ["backup/model"]


def test_if_both_fail_the_client_sees_the_main_model_error(
    fallback_gateway: GatewayServer, mock_provider: MockProvider
) -> None:
    mock_provider.script(DOWN, DOWN, DOWN, default={"error_status": 500})

    response = fallback_gateway.post(BODY)

    assert response.status_code == 503
    assert models_called(mock_provider) == ["main/model"] * 3 + ["backup/model"] * 3


@pytest.mark.parametrize("status", [400, 402, 404])
def test_no_fallback_for_errors_another_model_cannot_fix(
    fallback_gateway: GatewayServer, mock_provider: MockProvider, status: int
) -> None:
    mock_provider.script(default={"error_status": status})

    fallback_gateway.post(BODY)

    assert models_called(mock_provider) == ["main/model"]


def test_no_fallback_after_the_first_byte(
    fallback_gateway: GatewayServer, mock_provider: MockProvider
) -> None:
    mock_provider.script({"stream_failure": "drop"})

    response = fallback_gateway.post(STREAM_BODY)

    assert "upstream_connection_lost" in response.text
    assert models_called(mock_provider) == ["main/model"]


def test_fallback_model_is_not_its_own_fallback(
    fallback_gateway: GatewayServer, mock_provider: MockProvider
) -> None:
    mock_provider.script(default=DOWN)

    fallback_gateway.post(b'{"model": "backup/model", "messages": []}')

    assert models_called(mock_provider) == ["backup/model"] * 3


def test_fallback_is_off_by_default(gateway: GatewayServer, mock_provider: MockProvider) -> None:
    mock_provider.script(default=DOWN)

    assert gateway.post(BODY).status_code == 503
    assert models_called(mock_provider) == ["main/model"] * 3
